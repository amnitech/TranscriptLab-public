"""Pydantic models for TranscriptLab API."""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    UPLOADING = "uploading"
    QUEUED = "queued"  # waiting for the (single) transcription slot
    TRANSCRIBING = "transcribing"
    ALIGNING = "aligning"
    DIARIZING = "diarizing"
    TRANSCRIBED = "transcribed"
    ANALYZING = "analyzing"
    DONE = "done"
    ERROR = "error"


class Analysis(BaseModel):
    pattern: str
    profile: str = ""
    status: str = "pending"
    output_path: str | None = None
    content: str = ""


class Job(BaseModel):
    id: str
    filename: str
    status: JobStatus = JobStatus.UPLOADING
    created_at: datetime = Field(default_factory=datetime.now)
    file_type: str = ""
    file_path: str = ""
    duration_s: float = 0.0
    transcript_path: str = ""
    srt_path: str = ""
    json_path: str = ""
    language: str = "auto"  # requested language: fr | en | auto
    detected_language: str | None = None
    diarization_enabled: bool = False
    min_speakers: int | None = None
    max_speakers: int | None = None
    speakers: dict[str, str] = Field(default_factory=dict)
    analyses: list[Analysis] = Field(default_factory=list)
    error: str | None = None


class UploadResponse(BaseModel):
    job_id: str
    filename: str
    status: str


class AnalyzeRequest(BaseModel):
    pattern: str
    profile: str = "default"
    angle_override: str | None = None
