"""FastAPI application — TranscriptLab MVP backend.

Routes: upload, jobs, SSE streaming, analysis, patterns, profiles, config, downloads.
Serves the static dashboard at /.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.analyzer import run_analysis
from app.config import get_config
from app.models import (
    Analysis,
    AnalyzeRequest,
    Job,
    JobStatus,
    UploadResponse,
)
from app.patterns import Pattern
from app.profiles import Profile
from app.transcriber import AUDIO_EXTS, SUPPORTED_LANGUAGES, VIDEO_EXTS, resolve_language, transcribe_file

logger = logging.getLogger(__name__)

app = FastAPI(title="TranscriptLab")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory stores
jobs: dict[str, Job] = {}
job_events: dict[str, asyncio.Queue] = {}

# Strong references to fire-and-forget tasks: the event loop only keeps weak
# references, and a queued transcription may wait a long time.
_background_tasks: set[asyncio.Task] = set()

# Transcription queue: one transcription at a time (GPU + shared model
# singletons in app.transcriber). Hard-coded concurrency of 1 on purpose.
# asyncio.Lock wakes waiters in FIFO order, so jobs run in arrival order.
_transcription_lock: asyncio.Lock | None = None
_transcription_lock_loop: asyncio.AbstractEventLoop | None = None
_transcriptions_in_flight = 0  # jobs waiting for or holding the lock


def _get_transcription_lock() -> asyncio.Lock:
    """Return the transcription lock for the running event loop.

    Created lazily (and recreated if the loop changes, e.g. across test
    clients) so it is never bound to a different/closed loop.
    """
    global _transcription_lock, _transcription_lock_loop
    loop = asyncio.get_running_loop()
    if _transcription_lock is None or _transcription_lock_loop is not loop:
        _transcription_lock = asyncio.Lock()
        _transcription_lock_loop = loop
    return _transcription_lock


def _spawn(coro) -> asyncio.Task:
    """create_task that keeps a strong reference until the task finishes."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


# ---------------------------------------------------------------------------
# Persistence — reload jobs from disk on startup
# ---------------------------------------------------------------------------

def _derive_job_id(stem: str) -> str:
    """Stable 12-char id derived from a transcript filename stem.

    Only used by the legacy migration, for JSON outputs that predate the
    job_id field. New uploads get a random id from `_new_job_id`.
    """
    return hashlib.md5(stem.encode("utf-8")).hexdigest()[:12]


def _new_job_id(output_dir: Path) -> str:
    """Random 12-hex-char id for a new upload (same shape as legacy ids).

    Each upload is its own job, even when two files share a name, so the id
    must not be derived from the filename. Retries on the (astronomically
    unlikely) clash with an in-memory job or an existing output folder.
    """
    while True:
        job_id = uuid.uuid4().hex[:12]
        if job_id not in jobs and not (output_dir / "jobs" / job_id).exists():
            return job_id


_ANALYSIS_NAME_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})_(?P<pattern>[^_]+)_(?P<profile>.+)$"
)


def _parse_analysis_filename(stem: str) -> dict | None:
    """Parse {ts}_{pattern}_{profile} stems from analysis files. Returns None
    if the filename doesn't match the expected layout."""
    m = _ANALYSIS_NAME_RE.match(stem)
    if not m:
        return None
    return {
        "id": stem,
        "timestamp": m.group("ts").replace("-", ":", 2).replace("T", " ", 1).replace("-", ":"),
        "pattern": m.group("pattern"),
        "profile": m.group("profile"),
    }


def _load_analyses_for_job(job_dir: Path) -> list[Analysis]:
    """List analyses inside output/jobs/{job_id}/analyses/.
    Returns most-recent first."""
    analyses_dir = job_dir / "analyses"
    if not analyses_dir.is_dir():
        return []
    out: list[Analysis] = []
    for md in sorted(analyses_dir.glob("*.md"), reverse=True):
        parsed = _parse_analysis_filename(md.stem)
        if parsed is None:
            # Older flat name (e.g. {pattern}.md). Still surface it.
            pattern = md.stem
            profile = ""
        else:
            pattern = parsed["pattern"]
            profile = parsed["profile"]
        try:
            content = md.read_text(encoding="utf-8")
        except Exception:
            content = ""
        out.append(Analysis(
            pattern=pattern,
            profile=profile,
            status="done",
            content=content,
            output_path=str(md),
        ))
    return out


def _migrate_legacy_outputs() -> None:
    """One-shot migration of the pre-existing flat layout into the per-job
    folder layout. Safe to call repeatedly: skips files already migrated.

    Old layout:
        output/{txt,srt,json}/{stem}.{ext}
        output/analysis/{job_id}_{pattern}.md

    New layout:
        output/jobs/{job_id}/transcript.{txt,srt,json}
        output/jobs/{job_id}/analyses/{ts}_{pattern}_{profile}.md
        output/legacy_analyses/{job_id}_{pattern}.md   (uuids non-recoverable)
    """
    config = get_config()
    output_dir = config.project_dir / "output"
    legacy_json = output_dir / "json"
    if legacy_json.is_dir():
        for json_path in sorted(legacy_json.glob("*.json")):
            stem = json_path.stem
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            job_id = data.get("job_id") or _derive_job_id(stem)
            job_dir = output_dir / "jobs" / job_id
            (job_dir / "analyses").mkdir(parents=True, exist_ok=True)
            new_json = job_dir / "transcript.json"
            new_txt = job_dir / "transcript.txt"
            new_srt = job_dir / "transcript.srt"

            old_txt = output_dir / "txt" / f"{stem}.txt"
            old_srt = output_dir / "srt" / f"{stem}.srt"

            if not new_json.exists():
                # Update path fields inside the JSON to point at the new layout.
                data["job_id"] = job_id
                data["txt_path"] = str(new_txt)
                data["srt_path"] = str(new_srt)
                data["json_path"] = str(new_json)
                new_json.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                try:
                    json_path.unlink()
                except OSError:
                    pass
            if old_txt.is_file() and not new_txt.exists():
                old_txt.replace(new_txt)
            if old_srt.is_file() and not new_srt.exists():
                old_srt.replace(new_srt)

    # Move orphan analyses (uuids that don't match any current job_id) into
    # output/legacy_analyses/ so the analysis/ folder isn't a dump.
    legacy_analysis = output_dir / "analysis"
    if legacy_analysis.is_dir():
        target = output_dir / "legacy_analyses"
        target.mkdir(parents=True, exist_ok=True)
        for md in list(legacy_analysis.glob("*.md")):
            dest = target / md.name
            if dest.exists():
                continue
            try:
                md.replace(dest)
            except OSError:
                pass
        # Remove the empty folder if applicable
        try:
            legacy_analysis.rmdir()
        except OSError:
            pass


def _load_jobs_from_disk() -> None:
    """Populate `jobs` from output/jobs/*/transcript.json on startup so
    transcripts survive container restarts. Never overwrites an in-memory job."""
    config = get_config()
    output_dir = config.project_dir / "output"
    jobs_root = output_dir / "jobs"
    if not jobs_root.is_dir():
        return

    loaded = 0
    for job_dir in sorted(jobs_root.iterdir()):
        if not job_dir.is_dir():
            continue
        json_path = job_dir / "transcript.json"
        if not json_path.is_file():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable JSON %s: %s", json_path, exc)
            continue

        job_id = data.get("job_id") or job_dir.name
        if job_id in jobs:
            continue

        source = data.get("source") or ""
        filename = Path(source).name if source else job_dir.name
        ext = Path(source).suffix.lower() if source else ""
        if ext in AUDIO_EXTS:
            file_type = "audio"
        elif ext in VIDEO_EXTS:
            file_type = "video"
        else:
            file_type = "audio"

        txt_path = data.get("txt_path") or str(job_dir / "transcript.txt")
        srt_path = data.get("srt_path") or str(job_dir / "transcript.srt")

        analyses = _load_analyses_for_job(job_dir)

        try:
            created_at = datetime.fromisoformat(data.get("date") or "")
        except (TypeError, ValueError):
            created_at = datetime.fromtimestamp(json_path.stat().st_mtime)

        job = Job(
            id=job_id,
            filename=filename,
            status=JobStatus.DONE if analyses else JobStatus.TRANSCRIBED,
            created_at=created_at,
            file_type=file_type,
            file_path=source,
            duration_s=float(data.get("duration_s") or 0.0),
            transcript_path=txt_path,
            srt_path=srt_path,
            json_path=str(json_path),
            language=data.get("requested_language") or "auto",
            detected_language=data.get("language"),
            diarization_enabled=bool(data.get("diarization_enabled")),
            speakers=dict(data.get("speakers") or {}),
            analyses=analyses,
        )
        jobs[job_id] = job
        loaded += 1

    if loaded:
        logger.info("Loaded %d jobs from disk", loaded)


@app.on_event("startup")
async def _startup_load_jobs() -> None:
    try:
        _migrate_legacy_outputs()
        _load_jobs_from_disk()
    except Exception:
        logger.exception("Failed to bootstrap jobs from disk on startup")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _push_event(
    job_id: str,
    event: dict,
    loop: asyncio.AbstractEventLoop | None = None,
) -> None:
    """Push an SSE event to the job's queue (thread-safe)."""
    queue = job_events.get(job_id)
    if not queue:
        return
    try:
        asyncio.get_running_loop()
        queue.put_nowait(event)
    except RuntimeError:
        # Called from a worker thread — schedule on the provided loop
        if loop is not None:
            loop.call_soon_threadsafe(queue.put_nowait, event)


# Seconds without events before an SSE stream is considered idle.
_SSE_IDLE_TIMEOUT_S = 300

# Statuses during which more events are still expected. A queued job can wait
# far longer than the idle timeout, so such streams get keepalives instead of
# being closed with a timeout event.
_ACTIVE_STATUSES = {
    JobStatus.UPLOADING,
    JobStatus.QUEUED,
    JobStatus.TRANSCRIBING,
    JobStatus.ALIGNING,
    JobStatus.DIARIZING,
    JobStatus.ANALYZING,
}


async def _sse_generator(job_id: str):
    """Async generator that reads from the job event queue and yields SSE lines."""
    queue = job_events.setdefault(job_id, asyncio.Queue())
    while True:
        try:
            event = await asyncio.wait_for(queue.get(), timeout=_SSE_IDLE_TIMEOUT_S)
        except asyncio.TimeoutError:
            job = jobs.get(job_id)
            if job is not None and job.status in _ACTIVE_STATUSES:
                # SSE comment line: ignored by EventSource, keeps it open.
                yield ": keepalive\n\n"
                continue
            yield f"data: {json.dumps({'type': 'timeout'})}\n\n"
            return
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        if event.get("type") in ("transcription_error", "analysis_done", "error"):
            return


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

async def _transcribe_job(job_id: str) -> None:
    """Background task: wait for the transcription slot, then transcribe.

    Only one transcription runs at a time. A job that arrives while another
    is waiting or running is marked `queued` (and an SSE status event is
    pushed) until its turn comes.
    """
    global _transcriptions_in_flight
    job = jobs.get(job_id)
    if job is None:
        return
    lock = _get_transcription_lock()
    if _transcriptions_in_flight > 0:
        job.status = JobStatus.QUEUED
        _push_event(job_id, {"type": "status", "status": "queued"})
    _transcriptions_in_flight += 1
    try:
        async with lock:
            if job_id not in jobs:
                # Deleted (DELETE /api/jobs/{id}) while waiting in the queue.
                logger.info("Skipping transcription of deleted job %s", job_id)
                return
            await _run_transcription(job_id)
    finally:
        _transcriptions_in_flight -= 1


async def _run_transcription(job_id: str) -> None:
    """Transcribe one job. Caller must hold the transcription lock."""
    job = jobs[job_id]
    job.status = JobStatus.TRANSCRIBING
    _push_event(job_id, {"type": "status", "status": "transcribing"})

    config = get_config()
    loop = asyncio.get_running_loop()

    def on_progress(seg_idx: int, total_est: int, text: str) -> None:
        _push_event(job_id, {
            "type": "transcription_progress",
            "segment": seg_idx,
            "total_estimate": total_est,
            "text": text,
        }, loop=loop)

    def on_stage(stage: str) -> None:
        job.status = JobStatus(stage)
        _push_event(job_id, {"type": "status", "status": stage}, loop=loop)

    try:
        meta = await transcribe_file(
            Path(job.file_path), config, on_progress, on_stage,
            diarize=job.diarization_enabled,
            min_speakers=job.min_speakers,
            max_speakers=job.max_speakers,
            job_id=job.id,
            language=job.language,
        )
        job.status = JobStatus.TRANSCRIBED
        job.detected_language = meta.get("language")
        job.duration_s = meta["duration_s"]
        job.transcript_path = meta["txt_path"]
        job.srt_path = meta["srt_path"]
        job.json_path = meta["json_path"]
        job.speakers = meta.get("speakers", {})
        _push_event(job_id, {
            "type": "transcription_done",
            "duration_s": meta["duration_s"],
            "segments_count": meta["segments_count"],
            "language": meta.get("language"),
            "speakers": meta.get("speakers", {}),
        })
    except Exception as exc:
        logger.exception("Transcription failed for job %s", job_id)
        job.status = JobStatus.ERROR
        job.error = str(exc)
        _push_event(job_id, {"type": "transcription_error", "error": str(exc)})


async def _analyze_job(
    job_id: str, pattern: str, profile: str, angle_override: str | None
) -> None:
    """Background task: run analysis and stream results."""
    job = jobs[job_id]
    job.status = JobStatus.ANALYZING

    analysis = Analysis(pattern=pattern, profile=profile, status="running")
    job.analyses.append(analysis)
    _push_event(job_id, {"type": "status", "status": "analyzing"})

    config = get_config()
    transcript = Path(job.transcript_path).read_text(encoding="utf-8")

    collected: list[str] = []
    try:
        async for event in run_analysis(
            pattern, profile, transcript, angle_override, config,
            speakers=job.speakers if job.diarization_enabled else None,
        ):
            if event["type"] == "chunk":
                collected.append(event["text"])
                _push_event(job_id, {"type": "analysis_chunk", "text": event["text"]})
            elif event["type"] == "warning":
                _push_event(job_id, {"type": "analysis_warning", "message": event["message"]})
            elif event["type"] == "done":
                break

        output_text = "".join(collected)
        analysis.content = output_text
        analysis.status = "done"

        # Save to file under the per-job folder, with timestamp + profile so
        # the full history is preserved (multiple runs of the same pattern
        # never overwrite each other).
        output_dir = config.project_dir / "output" / "jobs" / job_id / "analyses"
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        profile_slug = (profile or "default").strip() or "default"
        output_path = output_dir / f"{ts}_{pattern}_{profile_slug}.md"
        output_path.write_text(output_text, encoding="utf-8")
        analysis.output_path = str(output_path)

        job.status = JobStatus.DONE
        _push_event(job_id, {"type": "analysis_done", "output_path": str(output_path)})
    except Exception as exc:
        logger.exception("Analysis failed for job %s", job_id)
        analysis.status = "error"
        job.status = JobStatus.ERROR
        job.error = str(exc)
        _push_event(job_id, {"type": "error", "error": str(exc)})


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.post("/api/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    diarize: bool = Query(default=True),
    min_speakers: int | None = Query(default=None, ge=1, le=20),
    max_speakers: int | None = Query(default=None, ge=1, le=20),
    language: str | None = Query(
        default=None,
        description="Transcription language: fr | en | auto (default: whisper.language from config)",
    ),
):
    """Accept audio/video file upload, start transcription."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nom de fichier manquant")

    try:
        job_language = resolve_language(language, get_config())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Langue non supportée: {language}. Valeurs acceptées: {', '.join(SUPPORTED_LANGUAGES)}",
        )

    ext = Path(file.filename).suffix.lower()
    if ext in AUDIO_EXTS:
        file_type = "audio"
    elif ext in VIDEO_EXTS:
        file_type = "video"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Type de fichier non supporté: {ext}. "
                   f"Formats acceptés: {', '.join(sorted(AUDIO_EXTS | VIDEO_EXTS))}",
        )

    config = get_config()
    input_dir = config.project_dir / "input" / file_type
    input_dir.mkdir(parents=True, exist_ok=True)

    MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB

    safe_name = Path(file.filename).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Nom de fichier invalide")
    # Every upload is a distinct job with its own input folder, so two files
    # sharing a name never overwrite each other's input or outputs. The
    # original basename is kept so the displayed filename (also derived from
    # the stored path when reloading jobs from disk) stays the original one.
    job_id = _new_job_id(config.project_dir / "output")
    job_input_dir = input_dir / job_id
    job_input_dir.mkdir(parents=True, exist_ok=False)
    file_path = job_input_dir / safe_name
    with open(file_path, "wb") as f:
        total = 0
        while chunk := await file.read(8192):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                f.close()
                file_path.unlink(missing_ok=True)
                shutil.rmtree(job_input_dir, ignore_errors=True)
                raise HTTPException(status_code=413, detail="Fichier trop volumineux (max 2 Go)")
            f.write(chunk)

    job = Job(
        id=job_id,
        filename=file.filename,
        status=JobStatus.UPLOADING,
        file_type=file_type,
        file_path=str(file_path),
        language=job_language,
        diarization_enabled=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    jobs[job_id] = job
    job_events[job_id] = asyncio.Queue()

    _spawn(_transcribe_job(job_id))

    return UploadResponse(job_id=job_id, filename=file.filename, status="uploading")


@app.get("/api/jobs")
async def list_jobs():
    """Return all jobs."""
    return list(jobs.values())


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Return a single job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    return jobs[job_id]


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, delete_files: bool = Query(default=False)):
    """Remove a job from memory.

    With delete_files=true, also remove the entire output/jobs/{job_id}/
    folder (transcripts + every stored analysis). The original input
    audio/video file is intentionally left untouched.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")

    removed: list[str] = []
    if delete_files:
        config = get_config()
        job_dir = config.project_dir / "output" / "jobs" / job_id
        if job_dir.is_dir():
            for child in job_dir.rglob("*"):
                if child.is_file():
                    removed.append(str(child))
            try:
                shutil.rmtree(job_dir)
            except OSError as exc:
                logger.warning("Failed to delete %s: %s", job_dir, exc)

    jobs.pop(job_id, None)
    job_events.pop(job_id, None)
    return {"deleted": True, "job_id": job_id, "files_removed": removed}


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """SSE endpoint for job events."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    return StreamingResponse(
        _sse_generator(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.patch("/api/jobs/{job_id}/speakers")
async def rename_speakers(job_id: str, speakers: dict[str, str] = Body(...)):
    """Rename speaker labels and rewrite output files."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    job = jobs[job_id]
    if job.status not in (JobStatus.TRANSCRIBED, JobStatus.DONE):
        raise HTTPException(status_code=400, detail="Job pas encore transcrit")

    try:
        job.speakers.update(speakers)
        _rewrite_outputs(job)
    except Exception as exc:
        logger.exception("Failed to rewrite outputs for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Erreur lors de la réécriture: {exc}")

    return {"status": "ok", "speakers": job.speakers}


def _rewrite_outputs(job: Job) -> None:
    """Rewrite txt/srt/json output files replacing speaker labels with renamed names."""
    mapping = job.speakers
    if not mapping:
        return

    # Rewrite from JSON source (canonical SPEAKER_XX labels) to avoid re-rename issues
    if job.json_path:
        json_path = Path(job.json_path)
        if json_path.is_file():
            data = json.loads(json_path.read_text(encoding="utf-8"))

            # Update speakers map in JSON
            if "speakers" in data:
                for label, name in mapping.items():
                    if label in data["speakers"] and name:
                        data["speakers"][label] = name

            # Rebuild txt and srt from JSON segments with new speaker names
            if job.transcript_path:
                txt_path = Path(job.transcript_path)
                with open(txt_path, "w", encoding="utf-8") as ftxt:
                    for seg in data.get("segments", []):
                        text = seg.get("text", "").strip()
                        speaker = seg.get("speaker")
                        if speaker and speaker in mapping and mapping[speaker]:
                            prefix = f"[{mapping[speaker]}] "
                        elif speaker:
                            prefix = f"[{speaker}] "
                        else:
                            prefix = ""
                        ftxt.write(f"{prefix}{text}\n")

            if job.srt_path:
                srt_path = Path(job.srt_path)
                from app.transcriber import ts as srt_ts
                with open(srt_path, "w", encoding="utf-8") as fsrt:
                    for seg in data.get("segments", []):
                        text = seg.get("text", "").strip()
                        speaker = seg.get("speaker")
                        if speaker and speaker in mapping and mapping[speaker]:
                            prefix = f"[{mapping[speaker]}] "
                        elif speaker:
                            prefix = f"[{speaker}] "
                        else:
                            prefix = ""
                        fsrt.write(
                            f"{seg['id']}\n"
                            f"{srt_ts(seg['start'])} --> {srt_ts(seg['end'])}\n"
                            f"{prefix}{text}\n\n"
                        )

            json_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


@app.post("/api/jobs/{job_id}/analyze", status_code=202)
async def analyze_job(job_id: str, request: AnalyzeRequest):
    """Start analysis on a transcribed job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    job = jobs[job_id]
    if job.status not in (JobStatus.TRANSCRIBED, JobStatus.DONE):
        raise HTTPException(
            status_code=400,
            detail=f"Job pas encore transcrit (status: {job.status.value})",
        )
    if not job.transcript_path:
        raise HTTPException(status_code=400, detail="Transcript introuvable")

    _spawn(
        _analyze_job(job_id, request.pattern, request.profile, request.angle_override)
    )
    return {"status": "analyzing", "job_id": job_id, "pattern": request.pattern}


@app.get("/api/patterns")
async def list_patterns():
    """List all available patterns."""
    config = get_config()
    patterns_dir = config.project_dir / "patterns"
    result = []
    if patterns_dir.is_dir():
        for p in sorted(patterns_dir.iterdir()):
            if p.is_dir() and (p / "system.md").is_file():
                try:
                    pat = Pattern.load(p)
                    result.append({
                        "name": pat.name,
                        "description": pat.description,
                        "provider": pat.provider,
                        "requires_profile": pat.requires_profile,
                    })
                except Exception as exc:
                    logger.warning("Failed to load pattern %s: %s", p.name, exc)
    return result


SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


class ProfileCreate(BaseModel):
    slug: str = Field(..., description="Filename slug (a-z, 0-9, -)")
    name: str
    description: str = ""
    identity: str = ""
    vision: str = ""
    default_angle: str = ""
    output_guidance: str = ""


@app.get("/api/profiles")
async def list_profiles():
    """List all available profiles."""
    config = get_config()
    profiles_dir = config.project_dir / "profiles"
    result = []
    if profiles_dir.is_dir():
        for p in sorted(profiles_dir.iterdir()):
            if p.is_file() and p.suffix in (".yaml", ".yml"):
                try:
                    prof = Profile.load(p)
                    result.append({
                        "slug": p.stem,
                        "name": prof.name,
                        "description": prof.description,
                    })
                except Exception as exc:
                    logger.warning("Failed to load profile %s: %s", p.name, exc)
    return result


@app.get("/api/profiles/template")
async def profile_template():
    """Return an empty profile template with field hints."""
    return {
        "slug": "",
        "name": "",
        "description": "",
        "identity": "",
        "vision": "",
        "default_angle": "",
        "output_guidance": "",
        "hints": {
            "slug": "Identifiant de fichier : a-z, 0-9, tirets. Ex: mon-profil",
            "name": "Nom lisible affiché dans l'UI",
            "description": "1-2 phrases — qui est cet utilisateur, dans quel contexte",
            "identity": "Je suis [métier/fonction]...",
            "vision": "Le projet ou la mission portée (peut rester vide)",
            "default_angle": "POV par défaut que Claude doit adopter",
            "output_guidance": "Longueur, ton, structure attendus",
        },
    }


@app.post("/api/profiles", status_code=201)
async def create_profile(payload: ProfileCreate):
    """Create a new profile YAML from structured fields."""
    config = get_config()
    profiles_dir = config.project_dir / "profiles"

    slug = payload.slug.strip().lower()
    if not SLUG_RE.match(slug):
        raise HTTPException(
            status_code=400,
            detail="Slug invalide : a-z, 0-9, tirets uniquement (2-63 caractères).",
        )
    if not payload.name.strip():
        raise HTTPException(status_code=400, detail="Le champ 'name' est requis.")

    target = profiles_dir / f"{slug}.yaml"
    if target.exists():
        raise HTTPException(status_code=409, detail=f"Le profil '{slug}' existe déjà.")

    data = {
        "name": payload.name.strip(),
        "description": payload.description.strip(),
        "identity": payload.identity.strip(),
        "vision": payload.vision.strip(),
        "default_angle": payload.default_angle.strip(),
        "reference_docs": [],
        "output_guidance": payload.output_guidance.strip(),
    }

    profiles_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )

    return {"slug": slug, "name": data["name"], "description": data["description"]}


@app.get("/api/config")
async def get_config_route():
    """Return current config (read-only, safe fields)."""
    config = get_config()
    return {
        "whisper": config.whisper,
        "patterns": config.patterns,
        "profiles": config.profiles,
        "server": config.server,
        "ai": {
            "default_provider": config.ai["default_provider"],
            "ollama": {"url": config.ai["ollama"]["url"], "default_model": config.ai["ollama"]["default_model"]},
        },
    }


@app.get("/api/jobs/{job_id}/download/{file_type}")
async def download_transcript(job_id: str, file_type: str):
    """Serve a transcript file (txt|srt|json) for a given job."""
    # Validate the type against the allow-list before anything else so a bad
    # type is always a 400, whether or not the job exists.
    if file_type not in {"txt", "srt", "json"}:
        raise HTTPException(status_code=400, detail="Type invalide (txt|srt|json)")
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    job = jobs[job_id]
    config = get_config()
    job_dir = (config.project_dir / "output" / "jobs" / job_id).resolve()
    file_path = (job_dir / f"transcript.{file_type}").resolve()
    if not str(file_path).startswith(str(job_dir) + "/"):
        raise HTTPException(status_code=400, detail="Chemin invalide")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Fichier introuvable")
    download_name = f"{Path(job.filename).stem or job_id}.{file_type}"
    return FileResponse(
        path=str(file_path),
        filename=download_name,
        media_type="application/octet-stream",
    )


@app.get("/api/jobs/{job_id}/analyses")
async def list_job_analyses(job_id: str):
    """List analyses for a job (most recent first), without their content."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    config = get_config()
    job_dir = config.project_dir / "output" / "jobs" / job_id
    analyses_dir = job_dir / "analyses"
    if not analyses_dir.is_dir():
        return []
    out = []
    for md in sorted(analyses_dir.glob("*.md"), reverse=True):
        parsed = _parse_analysis_filename(md.stem)
        if parsed:
            entry = {
                "id": parsed["id"],
                "pattern": parsed["pattern"],
                "profile": parsed["profile"],
                "timestamp": parsed["timestamp"],
            }
        else:
            entry = {"id": md.stem, "pattern": md.stem, "profile": "", "timestamp": ""}
        try:
            preview = md.read_text(encoding="utf-8")[:200]
        except Exception:
            preview = ""
        entry["preview"] = preview
        entry["size"] = md.stat().st_size
        out.append(entry)
    return out


@app.get("/api/jobs/{job_id}/analyses/{analysis_id}")
async def get_job_analysis(job_id: str, analysis_id: str, download: bool = Query(default=False)):
    """Return the content of a stored analysis. download=true forces a file
    attachment with a sensible name."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    # Sanity-check the id: the on-disk filename is exactly analysis_id + ".md".
    if "/" in analysis_id or analysis_id.startswith("."):
        raise HTTPException(status_code=400, detail="Analysis id invalide")
    config = get_config()
    job_dir = (config.project_dir / "output" / "jobs" / job_id).resolve()
    analyses_dir = (job_dir / "analyses").resolve()
    file_path = (analyses_dir / f"{analysis_id}.md").resolve()
    if not str(file_path).startswith(str(analyses_dir) + "/"):
        raise HTTPException(status_code=400, detail="Chemin invalide")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    if download:
        return FileResponse(
            path=str(file_path),
            filename=f"{analysis_id}.md",
            media_type="text/markdown",
        )
    return {
        "id": analysis_id,
        "content": file_path.read_text(encoding="utf-8"),
    }


@app.delete("/api/jobs/{job_id}/analyses/{analysis_id}")
async def delete_job_analysis(job_id: str, analysis_id: str):
    """Remove a single stored analysis from disk."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job introuvable")
    if "/" in analysis_id or analysis_id.startswith("."):
        raise HTTPException(status_code=400, detail="Analysis id invalide")
    config = get_config()
    job_dir = (config.project_dir / "output" / "jobs" / job_id).resolve()
    analyses_dir = (job_dir / "analyses").resolve()
    file_path = (analyses_dir / f"{analysis_id}.md").resolve()
    if not str(file_path).startswith(str(analyses_dir) + "/"):
        raise HTTPException(status_code=400, detail="Chemin invalide")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    file_path.unlink()
    # Refresh in-memory analyses list to stay in sync
    job = jobs[job_id]
    job.analyses = [a for a in job.analyses if a.output_path != str(file_path)]
    return {"deleted": True, "analysis_id": analysis_id}


# ---------------------------------------------------------------------------
# Static files + index fallback
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    """Serve the dashboard."""
    config = get_config()
    index_path = config.project_dir / "app" / "static" / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Dashboard introuvable")
    return FileResponse(str(index_path), media_type="text/html")


# Mount static files LAST (catch-all)
_static_dir = Path(__file__).resolve().parent / "static"
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")
