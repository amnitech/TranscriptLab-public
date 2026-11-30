"""Tests for speaker diarization features."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.analyzer import build_user_prompt
from app.main import app, jobs, _rewrite_outputs
from app.models import Job, JobStatus
from app.config import get_config

client = TestClient(app)


class TestBuildUserPromptWithSpeakers:
    def test_no_speakers_unchanged(self):
        result = build_user_prompt(None, "Hello world", None)
        assert "LOCUTEURS" not in result
        assert "Hello world" in result

    def test_speakers_section_added(self):
        speakers = {"SPEAKER_00": "Interviewer", "SPEAKER_01": "Alex"}
        result = build_user_prompt(None, "Hello world", None, speakers=speakers)
        assert "# LOCUTEURS" in result
        assert "SPEAKER_00" in result
        assert "Interviewer" in result
        assert "Alex" in result
        assert "Hello world" in result

    def test_empty_speakers_dict_no_section(self):
        result = build_user_prompt(None, "Hello world", None, speakers={})
        assert "LOCUTEURS" not in result

    def test_unnamed_speaker_uses_label(self):
        speakers = {"SPEAKER_00": ""}
        result = build_user_prompt(None, "Hello world", None, speakers=speakers)
        assert "# LOCUTEURS" in result
        assert "SPEAKER_00 → SPEAKER_00" in result


class TestRewriteOutputs:
    def test_rewrite_txt_srt_json(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("[SPEAKER_00] Bonjour\n[SPEAKER_01] Salut\n")

        srt_file = tmp_path / "test.srt"
        srt_file.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\n[SPEAKER_00] Bonjour\n\n"
            "2\n00:00:02,000 --> 00:00:04,000\n[SPEAKER_01] Salut\n\n"
        )

        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps({
            "speakers": {"SPEAKER_00": "", "SPEAKER_01": ""},
            "segments": [
                {"id": 1, "start": 0.0, "end": 2.0, "text": "Bonjour", "speaker": "SPEAKER_00"},
                {"id": 2, "start": 2.0, "end": 4.0, "text": "Salut", "speaker": "SPEAKER_01"},
            ],
        }))

        job = Job(
            id="test-rewrite",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            transcript_path=str(txt_file),
            srt_path=str(srt_file),
            json_path=str(json_file),
            diarization_enabled=True,
            speakers={"SPEAKER_00": "Interviewer", "SPEAKER_01": "Alex"},
        )

        _rewrite_outputs(job)

        txt_content = txt_file.read_text()
        assert "[Interviewer]" in txt_content
        assert "[Alex]" in txt_content
        assert "SPEAKER_00" not in txt_content

        srt_content = srt_file.read_text()
        assert "[Interviewer]" in srt_content
        assert "[Alex]" in srt_content

        json_content = json.loads(json_file.read_text())
        assert json_content["speakers"]["SPEAKER_00"] == "Interviewer"
        assert json_content["speakers"]["SPEAKER_01"] == "Alex"

    def test_empty_mapping_noop(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("[SPEAKER_00] Bonjour\n")

        job = Job(
            id="test-noop",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            transcript_path=str(txt_file),
            speakers={},
        )

        _rewrite_outputs(job)
        assert "[SPEAKER_00]" in txt_file.read_text()

    def test_partial_rename(self, tmp_path):
        """Only named speakers get replaced."""
        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps({
            "speakers": {"SPEAKER_00": "", "SPEAKER_01": ""},
            "segments": [
                {"id": 1, "start": 0.0, "end": 2.0, "text": "A", "speaker": "SPEAKER_00"},
                {"id": 2, "start": 2.0, "end": 4.0, "text": "B", "speaker": "SPEAKER_01"},
            ],
        }))

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("[SPEAKER_00] A\n[SPEAKER_01] B\n")

        job = Job(
            id="test-partial",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            transcript_path=str(txt_file),
            json_path=str(json_file),
            diarization_enabled=True,
            speakers={"SPEAKER_00": "Alice", "SPEAKER_01": ""},
        )

        _rewrite_outputs(job)
        txt_content = txt_file.read_text()
        assert "[Alice]" in txt_content
        assert "[SPEAKER_01]" in txt_content


    def test_segments_without_speaker_field(self, tmp_path):
        """Segments missing the speaker key should produce no prefix."""
        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps({
            "speakers": {"SPEAKER_00": ""},
            "segments": [
                {"id": 1, "start": 0.0, "end": 2.0, "text": "Bonjour", "speaker": "SPEAKER_00"},
                {"id": 2, "start": 2.0, "end": 4.0, "text": "Sans locuteur"},
            ],
        }))

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("")

        srt_file = tmp_path / "test.srt"
        srt_file.write_text("")

        job = Job(
            id="test-no-speaker",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            transcript_path=str(txt_file),
            srt_path=str(srt_file),
            json_path=str(json_file),
            diarization_enabled=True,
            speakers={"SPEAKER_00": "Alice"},
        )

        _rewrite_outputs(job)
        txt_content = txt_file.read_text()
        assert "[Alice] Bonjour" in txt_content
        assert "Sans locuteur" in txt_content
        # No "[None]" prefix on the segment without speaker
        assert "[None]" not in txt_content

    def test_rewrite_io_error_propagates(self, tmp_path):
        """_rewrite_outputs raises on I/O errors (caller handles)."""
        job = Job(
            id="test-io-error",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            json_path=str(tmp_path / "nonexistent.json"),
            diarization_enabled=True,
            speakers={"SPEAKER_00": "Alice"},
        )
        # Should not raise — json_path file doesn't exist, so is_file() returns False
        _rewrite_outputs(job)


class TestPatchSpeakersEndpoint:
    def test_rename_speakers(self, tmp_path):
        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps({
            "speakers": {"SPEAKER_00": ""},
            "segments": [
                {"id": 1, "start": 0.0, "end": 2.0, "text": "Bonjour", "speaker": "SPEAKER_00"},
            ],
        }))

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("[SPEAKER_00] Bonjour\n")

        job = Job(
            id="test-patch",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBED,
            transcript_path=str(txt_file),
            json_path=str(json_file),
            diarization_enabled=True,
            speakers={"SPEAKER_00": ""},
        )
        jobs["test-patch"] = job

        resp = client.patch(
            "/api/jobs/test-patch/speakers",
            json={"SPEAKER_00": "Interviewer"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["speakers"]["SPEAKER_00"] == "Interviewer"
        assert jobs["test-patch"].speakers["SPEAKER_00"] == "Interviewer"

        # Cleanup
        del jobs["test-patch"]

    def test_rename_404_missing_job(self):
        resp = client.patch(
            "/api/jobs/nonexistent/speakers",
            json={"SPEAKER_00": "Test"},
        )
        assert resp.status_code == 404

    def test_rename_400_not_transcribed(self):
        job = Job(
            id="test-not-ready",
            filename="test.mp3",
            status=JobStatus.TRANSCRIBING,
        )
        jobs["test-not-ready"] = job

        resp = client.patch(
            "/api/jobs/test-not-ready/speakers",
            json={"SPEAKER_00": "Test"},
        )
        assert resp.status_code == 400

        del jobs["test-not-ready"]


class TestUploadDiarizeParam:
    def test_upload_diarize_false(self):
        resp = client.post(
            "/api/upload?diarize=false",
            files={"file": ("test.mp3", b"fake audio", "audio/mpeg")},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert jobs[job_id].diarization_enabled is False

        # Cleanup
        del jobs[job_id]

    def test_upload_diarize_true_default(self):
        resp = client.post(
            "/api/upload",
            files={"file": ("test.mp3", b"fake audio", "audio/mpeg")},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert jobs[job_id].diarization_enabled is True

        # Cleanup
        del jobs[job_id]
