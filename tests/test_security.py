"""Security tests for path traversal and upload validation."""
import pytest
from fastapi.testclient import TestClient

from app.config import get_config
from app.main import app, jobs
from app.models import Job, JobStatus

client = TestClient(app)

_TRANSCRIPT_TEXT = "Bonjour tout le monde\n"


@pytest.fixture
def download_job(monkeypatch, tmp_path):
    """A transcribed job whose outputs live under an isolated project dir."""
    monkeypatch.setattr(get_config(), "project_dir", tmp_path)
    job_id = "sec-dl-job"
    job_dir = tmp_path / "output" / "jobs" / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "transcript.txt").write_text(_TRANSCRIPT_TEXT, encoding="utf-8")
    # A sensitive file one level above the job folders, to make traversal
    # attempts meaningful if any of them ever resolved.
    (tmp_path / "output" / "secret.txt").write_text("SECRET", encoding="utf-8")
    jobs[job_id] = Job(
        id=job_id,
        filename="meeting.mp3",
        status=JobStatus.TRANSCRIBED,
        transcript_path=str(job_dir / "transcript.txt"),
    )
    yield job_id
    jobs.pop(job_id, None)


class TestDownloadPathTraversal:
    """Exercise GET /api/jobs/{job_id}/download/{file_type}."""

    def test_valid_download_succeeds(self, download_job):
        # Proves the fixture/route are wired, so the negative tests below
        # are not passing just because the route is unreachable.
        resp = client.get(f"/api/jobs/{download_job}/download/txt")
        assert resp.status_code == 200
        assert resp.text == _TRANSCRIPT_TEXT
        assert "meeting.txt" in resp.headers.get("content-disposition", "")

    def test_rejects_invalid_file_type(self, download_job):
        resp = client.get(f"/api/jobs/{download_job}/download/exe")
        assert resp.status_code == 400

    def test_rejects_invalid_file_type_unknown_job(self):
        resp = client.get("/api/jobs/does-not-exist/download/exe")
        assert resp.status_code == 400

    def test_unknown_job_valid_type_is_404(self):
        resp = client.get("/api/jobs/does-not-exist/download/txt")
        assert resp.status_code == 404

    @pytest.mark.parametrize("file_type", [
        "..%2F..%2Fsecret.txt",
        "..%2F..%2F..%2Fetc%2Fpasswd",
        "txt%00",
        "%2E%2E",
        "TXT",
    ])
    def test_rejects_traversal_in_file_type(self, download_job, file_type):
        resp = client.get(f"/api/jobs/{download_job}/download/{file_type}")
        assert resp.status_code in (400, 404, 422)
        assert "SECRET" not in resp.text

    @pytest.mark.parametrize("job_id", [
        "..",
        "..%2F..%2Fetc",
        "..%2Foutput",
        "%2Fetc%2Fpasswd",
    ])
    def test_rejects_traversal_in_job_id(self, download_job, job_id):
        resp = client.get(f"/api/jobs/{job_id}/download/txt")
        assert resp.status_code in (400, 404, 422)
        assert "SECRET" not in resp.text
        assert "root:" not in resp.text

    def test_rejects_raw_dot_dot_path(self, download_job):
        resp = client.get(f"/api/jobs/{download_job}/download/../../secret.txt")
        assert resp.status_code in (400, 404, 422)
        assert "SECRET" not in resp.text


class TestUploadSanitization:
    """Verify that upload filenames are sanitized."""

    def test_rejects_empty_filename(self):
        resp = client.post(
            "/api/upload",
            files={"file": ("", b"fake", "audio/mpeg")},
        )
        assert resp.status_code in (400, 422)

    def test_rejects_unsupported_extension(self):
        resp = client.post(
            "/api/upload",
            files={"file": ("test.exe", b"fake", "application/octet-stream")},
        )
        assert resp.status_code == 400
