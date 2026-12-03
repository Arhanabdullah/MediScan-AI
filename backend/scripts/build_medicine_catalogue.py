"""Build ``app/data/medicines.json`` from a curated CSV catalogue.

The CSV is the editable source of truth. It carries the generic name, brand
names, strength, form, drug class, provenance and a human ``verified`` flag.
Brand names and known handwriting misspellings are merged into the catalogue's
``aliases`` field so the existing fuzzy matcher can use them.

Run from ``backend/``:

    python -m scripts.build_medicine_catalogue
    python -m scripts.build_medicine_catalogue --check
    python -m scripts.build_medicine_catalogue --mapping-report data/catalogue_source/rxhand_brand_mapping.json

Every generated row keeps ``verified=false`` unless the CSV explicitly says
otherwise. Do not mark a row verified without citing an authoritative source
(CDSCO, NLEM India, Indian Pharmacopoeia, WHO Essential Medicines List, etc.).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import BACKEND_DIR, settings
from app.services.medicines.loader import load_from_json
from app.services.medicines.models import Medicine
from app.services.medicines.validation import validate_records

REQUIRED_COLUMNS = (
    "generic_name",
    "brand_names",
    "strength",
    "form",
    "drug_class",
    "source",
    "verified",
)
OPTIONAL_COLUMNS = ("id", "name", "aliases", "min_score")
KNOWN_COLUMNS = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS)
ALIAS_SEPARATOR = ";"
TRUE_VALUES = {"1", "true", "yes", "y", "verified"}
FALSE_VALUES = {"0", "false", "no", "n", "unverified"}

DEFAULT_SOURCE = Path("data/catalogue_source/medicines.csv")
DEFAULT_OUTPUT = Path("app/data/medicines.json")
DEFAULT_MANIFEST_GLOB = "data/handwriting/*manifest*.json"


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else BACKEND_DIR / candidate


def _split_aliases(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in re.split(r"[;|]", value) if item.strip()]


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = value.strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _slugify(value: str) -> str:
    text = value.lower().replace("+", " ").replace("/", " ")
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def _strength_slug(strength: str) -> str:
    text = strength.lower().replace("%", " ")
    text = re.sub(r"\bmg\b", " ", text)
    text = text.replace("/", "-").replace(".", "-")
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def _normalise_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _parse_verified(value: str | None, row_number: int) -> bool:
    text = (value or "").strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ValueError(
        f"row {row_number}: verified must be one of "
        f"{sorted(TRUE_VALUES | FALSE_VALUES)}, got {value!r}"
    )


def _parse_min_score(value: str | None, row_number: int) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        score = float(text)
    except ValueError as error:
        raise ValueError(f"row {row_number}: min_score must be a number") from error
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"row {row_number}: min_score must be between 0 and 1")
    return score


def load_catalogue_csv(path: Path | str) -> list[Medicine]:
    """Read and validate the curated catalogue CSV."""
    source = Path(path)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(
                f"{source} is missing required column(s): {', '.join(missing)}"
            )
        unknown = sorted(fieldnames - KNOWN_COLUMNS)
        if unknown:
            raise ValueError(f"{source} has unknown column(s): {', '.join(unknown)}")

        records: list[dict[str, Any]] = []
        seen_ids: dict[str, int] = {}
        for row_number, raw_row in enumerate(reader, start=2):
            row = {
                (key or "").strip(): (value or "").strip()
                for key, value in raw_row.items()
                if key is not None
            }
            if not any(row.values()):
                continue

            generic_name = row.get("generic_name", "")
            strength = row.get("strength", "")
            form = row.get("form", "")
            drug_class = row.get("drug_class", "")
            provenance = row.get("source", "")
            if not generic_name:
                raise ValueError(f"row {row_number}: generic_name is required")
            if not strength:
                raise ValueError(f"row {row_number}: strength is required")
            if not form:
                raise ValueError(f"row {row_number}: form is required")
            if not drug_class:
                raise ValueError(f"row {row_number}: drug_class is required")
            if not provenance:
                raise ValueError(f"row {row_number}: source is required")

            name = row.get("name", "") or generic_name
            identifier = row.get("id", "")
            if not identifier:
                identifier = f"{_slugify(generic_name)}-{_strength_slug(strength)}"
                if not identifier or identifier.endswith("-"):
                    raise ValueError(
                        f"row {row_number}: cannot derive an id from "
                        f"{generic_name!r} {strength!r}; add an id column value"
                    )
            if identifier in seen_ids:
                raise ValueError(
                    f"row {row_number}: duplicate id {identifier!r} "
                    f"(first seen on row {seen_ids[identifier]})"
                )
            seen_ids[identifier] = row_number

            aliases = _dedupe(
                _split_aliases(row.get("brand_names"))
                + _split_aliases(row.get("aliases"))
            )

            records.append(
                {
                    "id": identifier,
                    "name": name,
                    "generic_name": generic_name,
                    "strength": strength,
                    "form": form,
                    "aliases": aliases,
                    "min_score": _parse_min_score(row.get("min_score"), row_number),
                    "drug_class": drug_class,
                    "source": provenance,
                    "verified": _parse_verified(row.get("verified"), row_number),
                }
            )

    if not records:
        raise ValueError(f"{source} does not contain any catalogue rows")
    return validate_records(records, check_duplicates=True, require_generic_name=True)


def alias_conflicts(medicines: list[Medicine]) -> list[tuple[str, list[str]]]:
    """Aliases mapped to more than one distinct generic name are ambiguous."""
    owners: dict[str, set[str]] = {}
    display: dict[str, str] = {}
    for medicine in medicines:
        generic = medicine.generic_name or medicine.name
        for name in medicine.search_names:
            key = _normalise_name(name)
            if not key:
                continue
            owners.setdefault(key, set()).add(generic)
            display.setdefault(key, name)
    return [
        (display[key], sorted(generics))
        for key, generics in sorted(owners.items())
        if len(generics) > 1
    ]


def levenshtein(left: str, right: str) -> int:
    """Plain Levenshtein distance used for look-alike validation."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def lookalike_violations(
    medicines: list[Medicine],
    *,
    max_distance: int,
    lookalike_min_score: float,
) -> list[tuple[str, str, int, float | None, float | None]]:
    """Return look-alike pairs whose per-entry thresholds are too low."""
    violations: list[tuple[str, str, int, float | None, float | None]] = []
    for index, left in enumerate(medicines):
        left_name = _normalise_name(left.generic_name or left.name)
        for right in medicines[index + 1 :]:
            right_name = _normalise_name(right.generic_name or right.name)
            if not left_name or not right_name or left_name == right_name:
                continue
            distance = levenshtein(left_name, right_name)
            if distance > max_distance:
                continue
            for medicine in (left, right):
                if medicine.min_score is None or medicine.min_score < lookalike_min_score:
                    violations.append(
                        (
                            left.id,
                            right.id,
                            distance,
                            left.min_score,
                            right.min_score,
                        )
                    )
                    break
    return violations


def manifest_labels(paths: Iterable[Path | str]) -> list[str]:
    labels: set[str] = set()
    for path in paths:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        samples = data.get("samples") if isinstance(data, dict) else data
        if not isinstance(samples, list):
            raise ValueError(f"{source} does not contain a sample list")
        for sample in samples:
            if isinstance(sample, dict) and sample.get("label"):
                labels.add(str(sample["label"]).strip())
    return sorted(labels, key=str.casefold)


def manifest_coverage(
    medicines: list[Medicine],
    paths: Iterable[Path | str],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Map manifest labels to catalogue entries through names and aliases."""
    index: dict[str, Medicine] = {}
    for medicine in medicines:
        for name in medicine.search_names:
            key = _normalise_name(name)
            if key:
                index.setdefault(key, medicine)

    mapped: dict[str, dict[str, str]] = {}
    unmapped: list[str] = []
    for label in manifest_labels(paths):
        medicine = index.get(_normalise_name(label))
        if medicine is None:
            unmapped.append(label)
        else:
            mapped[label] = {
                "medicine_id": medicine.id,
                "generic_name": medicine.generic_name or medicine.name,
            }
    return mapped, unmapped


def write_catalogue(medicines: list[Medicine], output: Path | str) -> None:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = [medicine.model_dump(exclude_none=True) for medicine in medicines]
    target.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Re-read through the repository loader so a broken file is never left
    # behind silently.
    load_from_json(target)


def write_mapping_report(
    mapped: dict[str, dict[str, str]],
    unmapped: list[str],
    manifests: Iterable[Path | str],
    output: Path | str,
) -> None:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": (
            "Generated by scripts/build_medicine_catalogue.py. Labels are matched "
            "against catalogue names and aliases. Unmapped labels are not guessed."
        ),
        "manifests": [
            Path(path).resolve().relative_to(BACKEND_DIR).as_posix() for path in manifests
        ],
        "label_count": len(mapped) + len(unmapped),
        "mapped_count": len(mapped),
        "unmapped_count": len(unmapped),
        "mapped": mapped,
        "unmapped": unmapped,
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _default_manifests() -> list[Path]:
    return sorted(BACKEND_DIR.glob(DEFAULT_MANIFEST_GLOB))


def validate_catalogue(
    medicines: list[Medicine],
    *,
    max_distance: int | None = None,
    lookalike_min_score: float | None = None,
) -> None:
    """Reject ambiguous aliases and look-alike names without a raised threshold."""
    matching = settings.matching
    distance = int(
        max_distance
        if max_distance is not None
        else matching.get("lookalike_max_distance", 2)
    )
    threshold = float(
        lookalike_min_score
        if lookalike_min_score is not None
        else matching.get("lookalike_min_score", 0.85)
    )

    conflicts = alias_conflicts(medicines)
    if conflicts:
        details = "; ".join(
            f"{alias!r} -> {', '.join(generics)}" for alias, generics in conflicts
        )
        raise ValueError(f"ambiguous aliases across medicines: {details}")

    violations = lookalike_violations(
        medicines, max_distance=distance, lookalike_min_score=threshold
    )
    if violations:
        details = "; ".join(
            f"{left} / {right} (distance {pair_distance}, "
            f"min_score {left_score} / {right_score})"
            for left, right, pair_distance, left_score, right_score in violations
        )
        raise ValueError(
            f"look-alike entries need min_score >= {threshold}: {details}"
        )


def build_catalogue(
    source: Path | str,
    output: Path | str,
    *,
    manifests: Iterable[Path | str] | None = None,
    mapping_report: Path | str | None = None,
    check: bool = False,
    max_distance: int | None = None,
    lookalike_min_score: float | None = None,
) -> list[Medicine]:
    """Validate the CSV, optionally compare, then write JSON and a report."""
    medicines = load_catalogue_csv(source)
    validate_catalogue(
        medicines,
        max_distance=max_distance,
        lookalike_min_score=lookalike_min_score,
    )

    target = _resolve(output)
    if check:
        existing = [item.model_dump(exclude_none=True) for item in load_from_json(target)]
        generated = [item.model_dump(exclude_none=True) for item in medicines]
        if existing != generated:
            raise ValueError(
                f"{target} is out of date; run build_medicine_catalogue.py without --check"
            )
        print(f"OK: {len(medicines)} catalogue record(s) match {target}")
        return medicines

    write_catalogue(medicines, target)

    manifest_paths = list(manifests) if manifests else _default_manifests()
    mapped, unmapped = manifest_coverage(medicines, manifest_paths)
    if mapping_report:
        write_mapping_report(mapped, unmapped, manifest_paths, _resolve(mapping_report))

    print(f"wrote {len(medicines)} catalogue record(s) to {target}")
    print(
        f"RxHand labels: {len(mapped) + len(unmapped)} total, "
        f"{len(mapped)} mapped, {len(unmapped)} unmapped"
    )
    if unmapped:
        print("unmapped labels (not guessed): " + ", ".join(unmapped))
    return medicines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the medicine JSON catalogue from the curated CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--manifest",
        action="append",
        help="RxHand manifest to check (repeatable; defaults to data/handwriting/*manifest*.json)",
    )
    parser.add_argument("--mapping-report")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed JSON does not match the CSV.",
    )
    parser.add_argument("--max-edit-distance", type=int)
    parser.add_argument("--lookalike-min-score", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        build_catalogue(
            _resolve(args.source),
            _resolve(args.output),
            manifests=[_resolve(path) for path in args.manifest] if args.manifest else None,
            mapping_report=args.mapping_report,
            check=args.check,
            max_distance=args.max_edit_distance,
            lookalike_min_score=args.lookalike_min_score,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
