"""Shared test fixtures."""
import shutil

import pytest

from app.config import PROJECT_DIR


@pytest.fixture(autouse=True)
def _cleanup_real_input_dirs():
    """Remove anything a test uploads into the real input/{audio,video}/.

    Some API tests post to /api/upload without isolating project_dir; since
    every upload now gets its own input/{type}/{job_id}/ folder, leftovers
    would otherwise accumulate across runs.
    """
    dirs = [PROJECT_DIR / "input" / "audio", PROJECT_DIR / "input" / "video"]
    before = {d: set(d.iterdir()) if d.is_dir() else set() for d in dirs}
    yield
    for d, existing in before.items():
        if not d.is_dir():
            continue
        for entry in set(d.iterdir()) - existing:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
