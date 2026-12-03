"""Test environment defaults applied before any application module is imported.

Pytest imports test modules in collection order, which is not guaranteed to be
alphabetical. Setting these variables in a conftest keeps ``app.config.settings``
deterministic no matter which module happens to import it first.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("ENV", "test")
os.environ.setdefault("OCR_BACKEND", "demo")

_db_path = Path(tempfile.gettempdir()) / "mediscan-test.db"
_db_path.unlink(missing_ok=True)
os.environ["DATABASE_URL"] = f"sqlite:///{_db_path}"

_upload_dir = Path(tempfile.gettempdir()) / "mediscan-test-uploads"
os.environ["UPLOAD_DIR"] = str(_upload_dir)
