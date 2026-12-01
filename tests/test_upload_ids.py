"""Each upload must be its own job, even when filenames collide."""
import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app import transcriber
from app.config import get_config
from app.main import (
    _derive_job_id,
    _load_jobs_from_disk,
    _migrate_legacy_outputs,
    _new_job_id,
    app,
    job_events,
    jobs,
)

client = TestClient(app)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Isolated project dir, no real transcription, and a clean job store."""
    monkeypatch.setattr(get_config(), "project_dir", tmp_path)

    async def _no_transcribe(job_id: str) -> None:
        return None

    monkeypatch.setattr(main_mod, "_transcribe_job", _no_transcribe)
    before = set(jobs)
    yield tmp_path
    for job_id in set(jobs) - before:
        jobs.pop(job_id, None)
        job_events.pop(job_id, None)


def _upload(name: str, content: bytes):
    return client.post(
        "/api/upload?diarize=false",
        files={"file": (name, content, "audio/mpeg")},
    )


class TestUniqueJobPerUpload:
    def test_same_filename_gives_two_jobs_and_two_files(self, isolated):
        r1 = _upload("meeting.mp3", b"recording A")
        r2 = _upload("meeting.mp3", b"recording B")
        assert r1.status_code == 200 and r2.status_code == 200

        id1, id2 = r1.json()["job_id"], r2.json()["job_id"]
        assert id1 != id2
        assert r1.json()["filename"] == r2.json()["filename"] == "meeting.mp3"

        j1, j2 = jobs[id1], jobs[id2]
        assert j1.file_path != j2.file_path
        assert Path(j1.file_path).read_bytes() == b"recording A"
        assert Path(j2.file_path).read_bytes() == b"recording B"
        assert j1.filename == j2.filename == "meeting.mp3"

        listed = {j["id"] for j in client.get("/api/jobs").json()}
        assert {id1, id2} <= listed

    def test_stored_in_per_job_folder_with_original_name(self, isolated):
        r = _upload("Interview Final.mp3", b"x")
        job_id = r.json()["job_id"]
        stored = Path(jobs[job_id].file_path)
        assert stored.parent == isolated / "input" / "audio" / job_id
        assert stored.name == "Interview Final.mp3"

    def test_job_id_shape(self, isolated):
        job_id = _upload("a.mp3", b"x").json()["job_id"]
        assert len(job_id) == 12
        int(job_id, 16)  # hex

    def test_path_components_in_filename_stay_inside_input_dir(self, isolated):
        r = _upload("../../evil.mp3", b"x")
        assert r.status_code == 200
        stored = Path(jobs[r.json()["job_id"]].file_path).resolve()
        assert stored.is_relative_to((isolated / "input" / "audio").resolve())
        assert stored.name == "evil.mp3"


class TestNewJobId:
    def test_skips_ids_in_memory_and_on_disk(self, isolated, monkeypatch):
        output_dir = isolated / "output"
        (output_dir / "jobs" / ("b" * 12)).mkdir(parents=True)
        jobs["a" * 12] = main_mod.Job(id="a" * 12, filename="x.mp3")
        seq = iter([
            uuid.UUID("a" * 32),   # clashes with in-memory job
            uuid.UUID("b" * 32),   # clashes with on-disk folder
            uuid.UUID("c" * 32),
        ])
        monkeypatch.setattr(main_mod.uuid, "uuid4", lambda: next(seq))
        assert _new_job_id(output_dir) == "c" * 12


class TestDiskReload:
    def _write_transcript(self, job_dir: Path, data: dict) -> None:
        job_dir.mkdir(parents=True)
        (job_dir / "transcript.json").write_text(json.dumps(data), encoding="utf-8")

    def test_reload_new_layout_keeps_original_filename(self, isolated):
        job_id = "0123456789ab"
        source = isolated / "input" / "audio" / job_id / "meeting.mp3"
        self._write_transcript(isolated / "output" / "jobs" / job_id, {
            "job_id": job_id, "source": str(source), "duration_s": 3.0,
        })
        _load_jobs_from_disk()
        assert jobs[job_id].filename == "meeting.mp3"
        assert jobs[job_id].file_type == "audio"

    def test_reload_legacy_json_without_job_id_uses_folder_name(self, isolated):
        legacy_id = _derive_job_id("old-talk")
        self._write_transcript(isolated / "output" / "jobs" / legacy_id, {
            "source": str(isolated / "input" / "audio" / "old-talk.mp3"),
        })
        _load_jobs_from_disk()
        assert jobs[legacy_id].filename == "old-talk.mp3"

    def test_migration_of_flat_legacy_json_uses_derived_id(self, isolated):
        legacy_json = isolated / "output" / "json"
        legacy_json.mkdir(parents=True)
        (legacy_json / "old-talk.json").write_text(
            json.dumps({"source": "input/audio/old-talk.mp3"}), encoding="utf-8"
        )
        _migrate_legacy_outputs()
        expected = isolated / "output" / "jobs" / _derive_job_id("old-talk") / "transcript.json"
        assert expected.is_file()
        assert json.loads(expected.read_text())["job_id"] == _derive_job_id("old-talk")


class TestExtractAudioTempName:
    def test_uses_job_id(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(transcriber.subprocess, "run", lambda cmd, check: calls.append(cmd))
        out = transcriber._extract_audio(tmp_path / "talk.mp4", tmp_path, "abc123abc123")
        assert out.name == "_extracted_abc123abc123.wav"
        assert str(out) in calls[0]

    def test_falls_back_to_stem(self, tmp_path, monkeypatch):
        monkeypatch.setattr(transcriber.subprocess, "run", lambda cmd, check: None)
        out = transcriber._extract_audio(tmp_path / "talk.mp4", tmp_path)
        assert out.name == "_extracted_talk.wav"
