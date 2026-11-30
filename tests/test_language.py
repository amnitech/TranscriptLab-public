"""Tests for per-job transcription language selection (fr / en / auto)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import transcriber
from app.config import get_config
from app.main import app, jobs
from app.transcriber import resolve_language

client = TestClient(app)


class TestResolveLanguage:
    def test_explicit_values(self):
        cfg = get_config()
        assert resolve_language("fr", cfg) == "fr"
        assert resolve_language("en", cfg) == "en"
        assert resolve_language("auto", cfg) == "auto"

    def test_case_insensitive(self):
        assert resolve_language("EN", get_config()) == "en"

    def test_none_falls_back_to_config(self):
        cfg = get_config()
        assert resolve_language(None, cfg) == cfg.whisper["language"]

    def test_rejects_unsupported(self):
        with pytest.raises(ValueError):
            resolve_language("de", get_config())


class TestUploadLanguageParam:
    def _upload(self, query: str = ""):
        return client.post(
            "/api/upload" + query,
            files={"file": ("test-lang.mp3", b"fake audio", "audio/mpeg")},
        )

    @pytest.mark.parametrize("lang", ["fr", "en", "auto"])
    def test_language_stored_on_job(self, lang):
        resp = self._upload(f"?language={lang}")
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert jobs[job_id].language == lang
        del jobs[job_id]

    def test_default_language_from_config(self):
        resp = self._upload()
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert jobs[job_id].language == get_config().whisper["language"]
        del jobs[job_id]

    def test_rejects_unsupported_language(self):
        resp = self._upload("?language=klingon")
        assert resp.status_code == 400


class _FakeFasterWhisper:
    """Minimal stand-in for faster_whisper.WhisperModel."""

    def __init__(self):
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append(kwargs)
        seg = SimpleNamespace(start=0.0, end=1.5, text=" Hello there ")
        info = SimpleNamespace(
            duration=1.5,
            language=kwargs.get("language") or "en",
            language_probability=0.99,
        )
        return iter([seg]), info


class TestTranscribeSyncLanguage:
    @pytest.fixture
    def fake_model(self, monkeypatch, tmp_path):
        fake = _FakeFasterWhisper()
        monkeypatch.setattr(transcriber, "_use_whisperx", False)
        monkeypatch.setattr(transcriber, "_get_model", lambda config: fake)
        cfg = get_config()
        monkeypatch.setattr(cfg, "project_dir", tmp_path)
        audio = tmp_path / "clip.wav"
        audio.write_bytes(b"")
        return fake, cfg, audio

    @pytest.mark.parametrize(
        "lang, expected_lang, prompt_word",
        [("fr", "fr", "français"), ("en", "en", "English"), ("auto", None, None)],
    )
    def test_language_and_prompt_passed_to_model(self, fake_model, lang, expected_lang, prompt_word):
        fake, cfg, audio = fake_model
        meta = transcriber._transcribe_sync(audio, cfg, job_id="lang-test", language=lang)

        call = fake.calls[-1]
        assert call["language"] == expected_lang
        if prompt_word:
            assert prompt_word in call["initial_prompt"]
        else:
            assert call["initial_prompt"] is None
        assert meta["requested_language"] == lang
