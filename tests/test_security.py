"""Security tests for path traversal and upload validation."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestDownloadPathTraversal:
    """Verify that path traversal attempts are rejected."""

    def test_rejects_dot_dot_slash(self):
        resp = client.get("/api/download/txt/../../etc/passwd")
        assert resp.status_code in (400, 404, 422)

    def test_rejects_encoded_traversal(self):
        resp = client.get("/api/download/txt/..%2F..%2Fetc%2Fpasswd")
        assert resp.status_code in (400, 404, 422)

    def test_rejects_absolute_path(self):
        resp = client.get("/api/download/txt//etc/passwd")
        assert resp.status_code in (400, 404, 422)

    def test_rejects_invalid_file_type(self):
        resp = client.get("/api/download/exe/test.exe")
        assert resp.status_code == 400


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
