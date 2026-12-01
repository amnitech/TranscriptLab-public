"""Transcriptions must run one at a time, with waiting jobs shown as queued."""
import asyncio
import threading
import time
from pathlib import Path

import pytest

import app.main as main_mod
from app import transcriber
from app.config import get_config
from app.main import _sse_generator, _transcribe_job, job_events, jobs
from app.models import Job, JobStatus


class _OverlapRecorder:
    """Fake transcribe_file that records how many calls overlap."""

    def __init__(self, delay: float = 0.05, fail_for: set[str] | None = None):
        self.delay = delay
        self.fail_for = fail_for or set()
        self.active = 0
        self.max_active = 0
        self.order: list[str] = []
        self.statuses_seen_by_others: list[dict[str, JobStatus]] = []

    async def __call__(self, file_path, config, on_progress=None, on_stage=None, **kw):
        job_id = kw["job_id"]
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.order.append(job_id)
        try:
            await asyncio.sleep(self.delay / 2)
            # Snapshot every other job's status while this one is running
            # (after yielding, so the other tasks have started waiting).
            self.statuses_seen_by_others.append(
                {jid: j.status for jid, j in jobs.items() if jid != job_id}
            )
            await asyncio.sleep(self.delay / 2)
            if job_id in self.fail_for:
                raise RuntimeError("CUDA out of memory (fake)")
            return {
                "duration_s": 1.0,
                "segments_count": 1,
                "language": "fr",
                "speakers": {},
                "txt_path": f"/tmp/{job_id}.txt",
                "srt_path": f"/tmp/{job_id}.srt",
                "json_path": f"/tmp/{job_id}.json",
            }
        finally:
            self.active -= 1


@pytest.fixture
def queue_env(monkeypatch):
    """Register jobs + event queues; restore the global stores afterwards."""
    created: list[str] = []

    def make_jobs(n: int) -> list[str]:
        ids = []
        for i in range(n):
            job_id = f"queue-test-{len(created)}"
            jobs[job_id] = Job(id=job_id, filename="same.mp3", file_path=f"/x/{i}/same.mp3")
            created.append(job_id)
            ids.append(job_id)
        return ids

    yield make_jobs
    for job_id in created:
        jobs.pop(job_id, None)
        job_events.pop(job_id, None)


def _drain_events(job_id: str, q: asyncio.Queue) -> list[dict]:
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


async def _run_jobs(job_ids: list[str]) -> dict[str, asyncio.Queue]:
    queues = {jid: asyncio.Queue() for jid in job_ids}
    job_events.update(queues)
    await asyncio.gather(*(_transcribe_job(jid) for jid in job_ids))
    return queues


class TestJobQueue:
    def test_jobs_never_transcribe_concurrently(self, queue_env, monkeypatch):
        fake = _OverlapRecorder()
        monkeypatch.setattr(main_mod, "transcribe_file", fake)
        ids = queue_env(3)

        asyncio.run(_run_jobs(ids))

        assert fake.max_active == 1
        assert fake.order == ids  # FIFO
        assert all(jobs[j].status == JobStatus.TRANSCRIBED for j in ids)

    def test_waiting_jobs_are_queued_then_transcribing(self, queue_env, monkeypatch):
        fake = _OverlapRecorder()
        monkeypatch.setattr(main_mod, "transcribe_file", fake)
        first, second, third = queue_env(3)

        queues = asyncio.run(_run_jobs([first, second, third]))

        # While the first job ran, the others were visibly queued.
        assert fake.statuses_seen_by_others[0][second] == JobStatus.QUEUED
        assert fake.statuses_seen_by_others[0][third] == JobStatus.QUEUED

        ev_first = [e for e in _drain_events(first, queues[first])]
        ev_second = [e for e in _drain_events(second, queues[second])]
        statuses_first = [e["status"] for e in ev_first if e["type"] == "status"]
        statuses_second = [e["status"] for e in ev_second if e["type"] == "status"]

        # An idle server starts right away: no "queued" flash.
        assert statuses_first == ["transcribing"]
        assert statuses_second == ["queued", "transcribing"]
        assert ev_second[-1]["type"] == "transcription_done"

    def test_failure_releases_the_slot(self, queue_env, monkeypatch):
        first, second = queue_env(2)
        fake = _OverlapRecorder(fail_for={first})
        monkeypatch.setattr(main_mod, "transcribe_file", fake)

        asyncio.run(_run_jobs([first, second]))

        assert jobs[first].status == JobStatus.ERROR
        assert "out of memory" in jobs[first].error
        assert jobs[second].status == JobStatus.TRANSCRIBED
        assert fake.max_active == 1
        assert main_mod._transcriptions_in_flight == 0

    def test_job_deleted_while_queued_is_skipped(self, queue_env, monkeypatch):
        first, second = queue_env(2)
        fake = _OverlapRecorder()

        async def deleting_fake(*a, **kw):
            await asyncio.sleep(0)  # let the second job start waiting
            assert jobs[second].status == JobStatus.QUEUED
            jobs.pop(second, None)  # user deletes the waiting job
            return await fake(*a, **kw)

        monkeypatch.setattr(main_mod, "transcribe_file", deleting_fake)
        asyncio.run(_run_jobs([first, second]))

        assert fake.order == [first]
        assert main_mod._transcriptions_in_flight == 0

    def test_lock_survives_multiple_event_loops(self, queue_env, monkeypatch):
        fake = _OverlapRecorder(delay=0.01)
        monkeypatch.setattr(main_mod, "transcribe_file", fake)
        asyncio.run(_run_jobs(queue_env(2)))
        asyncio.run(_run_jobs(queue_env(2)))  # new loop: must not raise
        assert fake.max_active == 1
        assert len(fake.order) == 4


class TestTranscriberThreadLock:
    """transcribe_file itself serializes _transcribe_sync across threads."""

    def test_concurrent_transcribe_file_calls_do_not_overlap(self, monkeypatch):
        state = {"active": 0, "max": 0, "calls": 0}
        guard = threading.Lock()

        def fake_sync(file_path, *args):
            with guard:
                state["active"] += 1
                state["calls"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return {"source": str(file_path)}

        monkeypatch.setattr(transcriber, "_transcribe_sync", fake_sync)

        async def run_many():
            cfg = get_config()
            return await asyncio.gather(*(
                transcriber.transcribe_file(Path(f"/x/{i}.mp3"), cfg, job_id=str(i))
                for i in range(3)
            ))

        results = asyncio.run(run_many())
        assert state["calls"] == 3
        assert state["max"] == 1
        assert [r["source"] for r in results] == [f"/x/{i}.mp3" for i in range(3)]


class TestSseKeepalive:
    def _collect(self, job_id: str, n: int) -> list[str]:
        async def run():
            gen = _sse_generator(job_id)
            out = []
            async for line in gen:
                out.append(line)
                if len(out) >= n:
                    break
            await gen.aclose()
            return out
        return asyncio.run(run())

    def test_queued_job_gets_keepalive_not_timeout(self, queue_env, monkeypatch):
        monkeypatch.setattr(main_mod, "_SSE_IDLE_TIMEOUT_S", 0.01)
        (job_id,) = queue_env(1)
        jobs[job_id].status = JobStatus.QUEUED
        lines = self._collect(job_id, 2)
        assert lines == [": keepalive\n\n", ": keepalive\n\n"]

    def test_idle_finished_job_times_out(self, queue_env, monkeypatch):
        monkeypatch.setattr(main_mod, "_SSE_IDLE_TIMEOUT_S", 0.01)
        (job_id,) = queue_env(1)
        jobs[job_id].status = JobStatus.TRANSCRIBED
        lines = self._collect(job_id, 5)
        assert lines == ['data: {"type": "timeout"}\n\n']
