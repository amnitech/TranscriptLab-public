"""Async transcription wrapper — WhisperX with faster-whisper fallback.

Pipeline: whisperx.load_model() → transcribe() → align() → DiarizationPipeline()
→ assign_word_speakers(). Falls back to faster-whisper if whisperx is unavailable.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from app.config import Config

logger = logging.getLogger(__name__)

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".wma", ".aac"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv", ".ts"}

# Module-level flags
_use_whisperx = True

# Singleton model holders
_whisper_model = None
_whisper_model_name: str | None = None

_diarization_pipeline = None
_diarization_model_name: str | None = None

# The model singletons above are shared and loaded lazily; running two
# transcriptions at once would race on them and exhaust VRAM. This lock makes
# transcription strictly one-at-a-time for every caller of transcribe_file
# (app.main additionally queues jobs so waiters don't hold pool threads).
_TRANSCRIBE_LOCK = threading.Lock()

# Languages selectable per job. "auto" lets Whisper detect the language.
SUPPORTED_LANGUAGES = ("fr", "en", "auto")

# Biases faster-whisper towards the right language/punctuation style.
_INITIAL_PROMPTS = {
    "fr": "Présentation technique en français.",
    "en": "Technical presentation in English.",
}


def resolve_language(language: str | None, config: Config) -> str:
    """Return the job language, falling back to the config default."""
    lang = (language or config.whisper.get("language") or "auto").lower()
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {lang!r} (expected one of {SUPPORTED_LANGUAGES})")
    return lang


def ts(seconds: float) -> str:
    """Seconds -> SRT timestamp (HH:MM:SS,mmm)."""
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _get_model(config: Config):
    """Load whisper model once, reuse on subsequent calls."""
    global _whisper_model, _whisper_model_name, _use_whisperx
    model_name = config.whisper["model"]
    if _whisper_model is not None and _whisper_model_name == model_name:
        return _whisper_model

    try:
        import whisperx
        _whisper_model = whisperx.load_model(
            model_name,
            device=config.whisper["device"],
            compute_type=config.whisper["compute_type"],
            # Language is chosen per job at transcribe() time, not at load time.
            language=None,
        )
        _use_whisperx = True
        logger.info("Loaded WhisperX model: %s", model_name)
    except ImportError:
        logger.warning("whisperx not available, falling back to faster-whisper")
        _use_whisperx = False
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel(
            model_name,
            device=config.whisper["device"],
            compute_type=config.whisper["compute_type"],
        )

    _whisper_model_name = model_name
    return _whisper_model


def _get_diarization_pipeline(config: Config):
    """Load diarization pipeline once, reuse on subsequent calls."""
    global _diarization_pipeline, _diarization_model_name

    diar_cfg = config.whisper.get("diarization", {})
    model_name = diar_cfg.get("model", "pyannote/speaker-diarization-3.1")

    if _diarization_pipeline is not None and _diarization_model_name == model_name:
        return _diarization_pipeline

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        logger.warning("HF_TOKEN not set — diarization will be skipped")
        return None

    try:
        import whisperx
        # whisperx >=3.4 moved DiarizationPipeline under whisperx.diarize.
        DiarizationPipeline = getattr(whisperx, "DiarizationPipeline", None)
        if DiarizationPipeline is None:
            from whisperx.diarize import DiarizationPipeline  # type: ignore
        # whisperx >=3.4 renamed use_auth_token -> token.
        try:
            _diarization_pipeline = DiarizationPipeline(
                model_name=model_name,
                token=hf_token,
                device=config.whisper["device"],
            )
        except TypeError:
            _diarization_pipeline = DiarizationPipeline(
                model_name=model_name,
                use_auth_token=hf_token,
                device=config.whisper["device"],
            )
        _diarization_model_name = model_name
        logger.info("Loaded diarization pipeline: %s", model_name)
        return _diarization_pipeline
    except Exception:
        logger.exception("Failed to load diarization pipeline")
        return None


def _extract_audio(video_path: Path, project_dir: Path, job_id: str | None = None) -> Path:
    """Extract audio from video via ffmpeg, returns path to temp WAV.

    The temp name uses the job id when available so two videos sharing a
    filename never clobber each other's extracted audio.
    """
    tmp_wav = project_dir / "input" / "audio" / f"_extracted_{job_id or video_path.stem}.wav"
    tmp_wav.parent.mkdir(parents=True, exist_ok=True)
    if tmp_wav.exists():
        tmp_wav.unlink()
    subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", str(tmp_wav), "-y", "-loglevel", "error"],
        check=True,
    )
    return tmp_wav


def _transcribe_sync(
    file_path: Path,
    config: Config,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    diarize: bool = False,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    job_id: str | None = None,
    language: str | None = None,
) -> dict:
    """Synchronous transcription — runs in thread pool."""
    project_dir = config.project_dir
    is_video = file_path.suffix.lower() in VIDEO_EXTS
    audio_path = _extract_audio(file_path, project_dir, job_id) if is_video else file_path
    extracted = is_video

    model = _get_model(config)
    requested_lang = resolve_language(language, config)
    lang = None if requested_lang == "auto" else requested_lang

    stem = file_path.stem
    output_dir = project_dir / "output"
    # Each job lives in its own folder: output/jobs/{job_id}/
    # When job_id is missing (legacy callers), fall back to stem-based folder.
    job_dir = output_dir / "jobs" / (job_id or stem)
    (job_dir / "analyses").mkdir(parents=True, exist_ok=True)

    txt_path = job_dir / "transcript.txt"
    srt_path = job_dir / "transcript.srt"
    json_path = job_dir / "transcript.json"

    t0 = time.time()
    speakers_found: dict[str, str] = {}

    if _use_whisperx:
        # ---- WhisperX pipeline ----
        import whisperx

        audio = whisperx.load_audio(str(audio_path))
        # The whisperx pipeline caches its tokenizer language after the first
        # call, so "auto" must detect explicitly or it would reuse the previous
        # job's language.
        if lang is None:
            lang = model.detect_language(audio)
        result = model.transcribe(audio, batch_size=16, language=lang)

        if on_progress:
            on_progress(0, 3, "Transcription terminée, alignement...")

        # Align
        if on_stage:
            on_stage("aligning")

        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"], device=config.whisper["device"]
        )
        result = whisperx.align(
            result["segments"], model_a, metadata, audio,
            config.whisper["device"], return_char_alignments=False,
        )
        del model_a  # Free VRAM before diarization

        if on_progress:
            on_progress(1, 3, "Alignement terminé" + (", diarization..." if diarize else ""))

        # Diarize (optional)
        if diarize:
            if on_stage:
                on_stage("diarizing")

            pipeline = _get_diarization_pipeline(config)
            if pipeline is not None:
                try:
                    diarize_segments = pipeline(
                        audio,
                        min_speakers=min_speakers,
                        max_speakers=max_speakers,
                    )
                    result = whisperx.assign_word_speakers(diarize_segments, result)
                    # Collect unique speakers
                    for seg in result["segments"]:
                        spk = seg.get("speaker")
                        if spk and spk not in speakers_found:
                            speakers_found[spk] = ""
                except Exception:
                    logger.exception("Diarization failed, continuing without speaker labels")

        # Write outputs
        segments_data = []
        with open(txt_path, "w", encoding="utf-8") as ftxt, \
             open(srt_path, "w", encoding="utf-8") as fsrt:
            for i, seg in enumerate(result["segments"], 1):
                text = seg["text"].strip()
                speaker = seg.get("speaker")
                prefix = f"[{speaker}] " if speaker else ""

                ftxt.write(f"{prefix}{text}\n")
                fsrt.write(f"{i}\n{ts(seg['start'])} --> {ts(seg['end'])}\n{prefix}{text}\n\n")
                segments_data.append({
                    "id": i,
                    "start": round(seg["start"], 3),
                    "end": round(seg["end"], 3),
                    "text": text,
                    "speaker": speaker,
                })

        if on_progress:
            on_progress(2, 3, "Écriture des fichiers terminée")

    else:
        # ---- Faster-whisper fallback (no diarization) ----
        prompt = _INITIAL_PROMPTS.get(requested_lang)

        segments_gen, info = model.transcribe(
            str(audio_path),
            language=lang,
            vad_filter=config.whisper["vad_filter"],
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=config.whisper["beam_size"],
            condition_on_previous_text=True,
            initial_prompt=prompt,
        )

        estimated_total = max(1, int(info.duration / 7))
        segments_data = []
        with open(txt_path, "w", encoding="utf-8") as ftxt, \
             open(srt_path, "w", encoding="utf-8") as fsrt:
            for i, seg in enumerate(segments_gen, 1):
                text = seg.text.strip()
                ftxt.write(text + "\n")
                fsrt.write(f"{i}\n{ts(seg.start)} --> {ts(seg.end)}\n{text}\n\n")
                segments_data.append({
                    "id": i, "start": round(seg.start, 3),
                    "end": round(seg.end, 3), "text": text,
                })
                if on_progress:
                    on_progress(i, estimated_total, text)

    elapsed = time.time() - t0

    # Build metadata — use info from WhisperX result or faster-whisper info
    if _use_whisperx:
        # Compute audio duration from segment end times (WhisperX has no info.duration)
        audio_duration = max(s["end"] for s in segments_data) if segments_data else elapsed
        meta = {
            "source": str(file_path),
            "duration_s": round(audio_duration, 1),
            "language": result.get("language", lang or "unknown") if isinstance(result, dict) else (lang or "unknown"),
            "model": config.whisper["model"],
            "device": config.whisper["device"],
            "compute_type": config.whisper["compute_type"],
            "transcription_time_s": round(elapsed, 1),
            "segments_count": len(segments_data),
            "date": datetime.now().isoformat(timespec="seconds"),
            "requested_language": requested_lang,
            "diarization_enabled": diarize,
            "speakers": speakers_found,
            "segments": segments_data,
            "txt_path": str(txt_path),
            "srt_path": str(srt_path),
            "json_path": str(json_path),
        }
    else:
        meta = {
            "source": str(file_path),
            "duration_s": round(info.duration, 1),
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "requested_language": requested_lang,
            "model": config.whisper["model"],
            "device": config.whisper["device"],
            "compute_type": config.whisper["compute_type"],
            "transcription_time_s": round(elapsed, 1),
            "segments_count": len(segments_data),
            "date": datetime.now().isoformat(timespec="seconds"),
            "diarization_enabled": False,
            "speakers": {},
            "segments": segments_data,
            "txt_path": str(txt_path),
            "srt_path": str(srt_path),
            "json_path": str(json_path),
        }

    if job_id:
        meta["job_id"] = job_id

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Clean up extracted audio
    if extracted and audio_path.exists():
        audio_path.unlink()

    return meta


async def transcribe_file(
    file_path: Path,
    config: Config,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    diarize: bool = False,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    job_id: str | None = None,
    language: str | None = None,
) -> dict:
    """Async wrapper — runs blocking transcription in a thread pool executor.

    Transcriptions are serialized by _TRANSCRIBE_LOCK (taken in the worker
    thread), so concurrent callers run one after another.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, _transcribe_exclusive, file_path, config, on_progress, on_stage,
        diarize, min_speakers, max_speakers, job_id, language,
    )


def _transcribe_exclusive(*args) -> dict:
    """Run _transcribe_sync while holding the global transcription lock."""
    with _TRANSCRIBE_LOCK:
        return _transcribe_sync(*args)
