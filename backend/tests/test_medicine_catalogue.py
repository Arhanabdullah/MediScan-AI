"""Stage 6 tests: curated catalogue, CSV build, look-alike guards and CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from app.config import BACKEND_DIR, settings
from app.services.medicines import (
    Medicine,
    SqlMedicineRepository,
    get_repository,
    match_medicine,
    set_repository,
)
from app.services.medicines.loader import export_to_csv, load_from_csv, load_from_json
import build_medicine_catalogue as catalogue_builder
import manage_medicines

CATALOGUE_JSON = BACKEND_DIR / "app" / "data" / "medicines.json"
CATALOGUE_CSV = BACKEND_DIR / "data" / "catalogue_source" / "medicines.csv"
RXHAND_MANIFEST = BACKEND_DIR / "data" / "handwriting" / "rxhand_manifest.json"

# Ids shipped before the catalogue expansion. They must remain stable so saved
# prescriptions and frontend history keep resolving.
ORIGINAL_IDS = {
    "amoxicillin-500",
    "paracetamol-650",
    "cetirizine-10",
    "ibuprofen-400",
    "azithromycin-500",
    "omeprazole-20",
    "pantoprazole-40",
    "metformin-500",
    "atorvastatin-10",
    "amlodipine-5",
    "salbutamol-100",
    "loratadine-10",
}


def _dump(medicines: list[Medicine]) -> list[dict]:
    return [medicine.model_dump(exclude_none=True) for medicine in medicines]


def test_catalogue_is_expanded_and_keeps_original_ids() -> None:
    medicines = load_from_json(CATALOGUE_JSON)
    assert len(medicines) >= 300
    assert ORIGINAL_IDS <= {medicine.id for medicine in medicines}


def test_catalogue_rows_carry_schema_and_provenance() -> None:
    medicines = load_from_json(CATALOGUE_JSON)
    for medicine in medicines:
        assert medicine.generic_name, medicine.id
        assert medicine.strength, medicine.id
        assert medicine.form, medicine.id
        assert medicine.drug_class, medicine.id
        assert medicine.source, medicine.id
        assert isinstance(medicine.verified, bool)
    # Seeded rows are deliberately unverified: no authoritative source was
    # cited, so nothing may claim pharmacist/regulatory verification yet.
    assert not any(medicine.verified for medicine in medicines)


def test_csv_source_builds_the_committed_json() -> None:
    generated = catalogue_builder.load_catalogue_csv(CATALOGUE_CSV)
    committed = load_from_json(CATALOGUE_JSON)
    assert _dump(generated) == _dump(committed)


def test_catalogue_passes_alias_and_lookalike_validation() -> None:
    medicines = load_from_json(CATALOGUE_JSON)
    catalogue_builder.validate_catalogue(medicines)
    assert catalogue_builder.alias_conflicts(medicines) == []


def test_matching_prefers_the_requested_strength_variant() -> None:
    # Regression: a leading-number stripping bug made every strength compare
    # as "mg", so whichever Paracetamol row appeared first won.
    assert match_medicine("Paracetmol", "650 mg")["id"] == "paracetamol-650"
    assert match_medicine("Paracetmol", "500 mg")["id"] == "paracetamol-500"


def test_lookalike_pairs_need_a_raised_entry_threshold() -> None:
    left = Medicine(id="look-1", name="Alpha", generic_name="Alpha", strength="1 mg", form="tablet")
    right = Medicine(id="look-2", name="Alpah", generic_name="Alpah", strength="1 mg", form="tablet")

    violations = catalogue_builder.lookalike_violations(
        [left, right], max_distance=2, lookalike_min_score=0.85
    )
    assert violations, "close names without a raised threshold must be rejected"

    left.min_score = 0.85
    right.min_score = 0.85
    assert (
        catalogue_builder.lookalike_violations(
            [left, right], max_distance=2, lookalike_min_score=0.85
        )
        == []
    )


def test_duplicate_aliases_across_generics_are_rejected() -> None:
    left = Medicine(id="a", name="Alpha", generic_name="Alpha", aliases=["Shared"])
    right = Medicine(id="b", name="Beta", generic_name="Beta", aliases=["Shared"])
    assert catalogue_builder.alias_conflicts([left, right]) == [("Shared", ["Alpha", "Beta"])]


def test_rxhand_labels_map_only_when_confident() -> None:
    medicines = load_from_json(CATALOGUE_JSON)
    mapped, unmapped = catalogue_builder.manifest_coverage(
        medicines, [RXHAND_MANIFEST]
    )
    assert mapped["alcet"]["generic_name"] == "Cetirizine"
    assert mapped["actrapid"]["generic_name"] == "Insulin human"
    assert mapped["amitip"]["generic_name"] == "Amitriptyline"
    # Form words and unrelated clinical text must never be guessed as medicines.
    for label in ("capsule", "tab", "syrup", "cbc", "normal", "diet"):
        assert label in unmapped


def test_csv_export_round_trips_catalogue_fields(tmp_path: Path) -> None:
    medicine = Medicine(
        id="round-trip-1",
        name="Roundmed",
        generic_name="Roundmed",
        strength="10 mg",
        form="tablet",
        aliases=["RM", "Round"],
        min_score=0.85,
        drug_class="Test class",
        source="Test source",
        verified=True,
    )
    path = tmp_path / "medicines.csv"
    export_to_csv([medicine], path)

    reloaded = load_from_csv(path)
    assert reloaded[0].id == "round-trip-1"
    assert reloaded[0].aliases == ["RM", "Round"]
    assert reloaded[0].min_score == 0.85
    assert reloaded[0].drug_class == "Test class"
    assert reloaded[0].source == "Test source"
    assert reloaded[0].verified is True


def test_sqlite_persists_catalogue_metadata(tmp_path: Path) -> None:
    repo = SqlMedicineRepository(tmp_path / "catalogue.db")
    medicine = Medicine(
        id="sql-1",
        name="Sqlmed",
        generic_name="Sqlmed",
        strength="5 mg",
        form="capsule",
        drug_class="Test class",
        source="Test source",
        verified=True,
    )
    assert repo.replace_all([medicine]) == 1
    stored = repo.get("sql-1")
    assert stored is not None
    assert stored.drug_class == "Test class"
    assert stored.source == "Test source"
    assert stored.verified is True


def test_manage_medicines_catalogue_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert manage_medicines.main(["validate-catalogue"]) == 0
    output = capsys.readouterr().out
    assert "valid catalogue record" in output

    assert manage_medicines.main(["build-catalogue", "--check"]) == 0
    assert "catalogue record(s) match" in capsys.readouterr().out

    db_path = tmp_path / "catalogue.db"
    assert (
        manage_medicines.main(
            [
                "import",
                str(CATALOGUE_CSV),
                "--sqlite-path",
                str(db_path),
            ]
        )
        == 0
    )
    assert "imported" in capsys.readouterr().out

    stored = SqlMedicineRepository(db_path).get("paracetamol-650")
    assert stored is not None
    assert stored.drug_class == "Analgesic/antipyretic"
    assert stored.verified is False

    snapshot = tmp_path / "snapshot.csv"
    original = get_repository()
    try:
        set_repository(SqlMedicineRepository(db_path))
        assert manage_medicines.main(["export-csv", str(snapshot)]) == 0
    finally:
        set_repository(original)
    assert "paracetamol-650" in snapshot.read_text(encoding="utf-8")
    assert "exported" in capsys.readouterr().out


def test_catalogue_config_exposes_lookalike_guard() -> None:
    assert settings.matching["lookalike_max_distance"] == 2
    assert settings.matching["lookalike_min_score"] == 0.85
    assert settings.matching["min_score"] >= 0.75
