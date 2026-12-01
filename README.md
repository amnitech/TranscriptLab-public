# TranscriptLab

**Local audio/video transcription with speaker detection, plus AI analysis patterns — in French or English.**

Drop a recording into a web dashboard, get a timestamped transcript with speakers labelled, then run reusable analysis "patterns" on it (meeting summary, action items, user pain points, competitive teardown…), optionally framed by a profile describing who you are and what you're building. Inspired by [Fabric](https://github.com/danielmiessler/fabric).

> 🇫🇷 L'interface est disponible en français et en anglais (bouton FR | EN en haut à droite). Le document de conception détaillé est en français : [DESIGN.md](DESIGN.md).

## Features

- **Transcription on your own GPU** with [WhisperX](https://github.com/m-bain/whisperX) (`large-v3`), word-level alignment, and SRT/TXT/JSON exports. Falls back to [faster-whisper](https://github.com/SYSTRAN/faster-whisper) when WhisperX isn't installed.
- **French, English, or auto-detect**, chosen per upload.
- **Speaker diarization** via [pyannote](https://huggingface.co/pyannote/speaker-diarization-3.1), with renaming (`SPEAKER_00` → `Alice`) propagated to every export.
- **Analysis patterns**: Markdown system prompts + YAML metadata in `patterns/`, streamed live into the UI. Answers come back in the transcript's language.
- **Profiles**: YAML files in `profiles/` that give strategic patterns your context (identity, vision, default angle). Create them from the UI.
- **Job history** persisted on disk; every analysis run is kept.
- **Queue**: one GPU transcription at a time; further uploads wait with a `queued` status.
- **Bilingual dashboard** (FR/EN), single HTML file, no build step.

## How it works

```
upload (.mp3 .m4a .wav .mp4 .mkv …)
   │
   ▼
ffmpeg (video → audio) ─► WhisperX transcribe ─► align ─► pyannote diarize
                                                              │
                         output/jobs/<job_id>/transcript.{txt,srt,json}
                                                              │
   pattern (system.md) + profile (optional) + transcript ─────┘
   │
   ▼
OpenRouter (Claude & others)  or  local Ollama ─► streamed to the UI (SSE)
                                                ─► output/jobs/<job_id>/analyses/*.md
```

## Requirements

- Linux with an **NVIDIA GPU** and a recent driver (8 GB+ of VRAM recommended for `large-v3`; smaller models work with less, set in `config.yaml`).
- **Docker** Engine 20.10+ with the Compose v2 plugin and the **NVIDIA Container Toolkit** — or Python 3.10+ and `ffmpeg` to run without Docker.
- A **Hugging Face token** for speaker diarization. Accept the model terms first:
  [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and
  [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0). Without it, transcription still works but speakers aren't detected.
- For AI analysis: an **[OpenRouter](https://openrouter.ai/keys) API key** and/or a local **[Ollama](https://ollama.com)** (see [Analysis providers](#analysis-providers)).

## Quick start (Docker)

```bash
# 1. One-time: let Docker use the GPU
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi   # sanity check

# 2. Get the code and configure secrets
git clone https://github.com/amnitech/TranscriptLab-public.git
cd TranscriptLab-public
cp .env.example .env        # then edit .env: HF_TOKEN=..., OPENROUTER_API_KEY=...

# 3. Run
docker compose up --build
```

Open **http://127.0.0.1:8501**. The first transcription downloads about 4 GB of models into the `model-cache` Docker volume, so it is slow once and fast afterwards.

## Run without Docker

```bash
./setup.sh                  # creates venv/, installs requirements, creates .env
source venv/bin/activate
python -m uvicorn app.main:app --host 127.0.0.1 --port 8501
```

## Analysis providers

Each pattern declares its provider in `patterns/<name>/pattern.yaml`:

| Pattern | Default provider | What it does |
|---|---|---|
| `summarize_meeting` | Ollama (`magistral`) | Structured summary: key points, decisions, next steps |
| `extract_tasks` | Ollama (`magistral`) | Action items, decisions, deadlines |
| `clean_transcript` | Ollama (`magistral`) | Remove hesitations and repetitions, keep meaning |
| `strategic_reframe` | OpenRouter | Re-read the conversation through your profile's vision |
| `competitive_teardown` | OpenRouter | Strengths, weaknesses and positioning vs. a competitor |
| `user_pain_extraction` | OpenRouter | Real user pains vs. stated wishes |

- If OpenRouter fails, OpenRouter patterns fall back to Ollama.
- **Ollama patterns have no fallback.** If you don't run Ollama, set `provider: openrouter` (or `auto`, which uses `ai.default_provider` from `config.yaml`) in those three `pattern.yaml` files.
- **Ollama options:**
  - *On the host*: works out of the box without Docker (`http://localhost:11434`). From Docker, the container reaches the host at `http://host.docker.internal:11434`; on Linux, Ollama must listen beyond 127.0.0.1 (e.g. `OLLAMA_HOST=0.0.0.0` — firewall it).
  - *Bundled container*: set `OLLAMA_URL=http://ollama:11434` in `.env`, then
    `docker compose --profile ollama up --build` and `docker compose exec ollama ollama pull magistral`.

## Configuration

| Where | What |
|---|---|
| `.env` | `HF_TOKEN`, `OPENROUTER_API_KEY`, optional `OLLAMA_URL` (overrides `ai.ollama.url`) |
| `config.yaml` → `whisper` | model, device, compute type, **default transcription language** (`fr` / `en` / `auto`), diarization |
| `config.yaml` → `ai` | default provider, OpenRouter model, Ollama URL and model |
| `config.yaml` → `patterns`, `profiles` | default pattern and profile |

## Writing your own patterns and profiles

**Pattern**: create `patterns/<name>/` with
- `system.md`: the system prompt. The transcript is appended to the user message.
- `pattern.yaml`: `name`, `description`, `provider` (`openrouter` / `ollama` / `auto`), `model`, `requires_profile`, …

Copy an existing pattern as a starting point.

**Profile**: use **New profile** in the UI, or copy `profiles/TEMPLATE.yaml.example`. `profiles/exemple-fondateur.yaml` is a fictional worked example. Sample transcripts to try patterns on are in `fixtures/`.

## Command-line transcription

```bash
python transcribe.py                       # transcribe everything in input/audio and input/video
python transcribe.py recording.mp3 --language en --diarize
python transcribe.py --help                # model, device, compute type, diarization options…
```

## HTTP API

The dashboard is a thin client over a small FastAPI API (interactive docs at `/docs`):

| Method & path | Purpose |
|---|---|
| `POST /api/upload?language=fr\|en\|auto&diarize=true&min_speakers=&max_speakers=` | Upload a file (multipart `file`, max 2 GB) and start transcription |
| `GET /api/jobs`, `GET /api/jobs/{id}`, `DELETE /api/jobs/{id}` | List, inspect, delete jobs |
| `GET /api/jobs/{id}/stream` | Server-sent events: status, progress, analysis chunks |
| `PATCH /api/jobs/{id}/speakers` | Rename speakers (`{"SPEAKER_00": "Alice"}`) |
| `POST /api/jobs/{id}/analyze` | Run a pattern (`pattern`, `profile`, optional `angle_override`) |
| `GET /api/jobs/{id}/download/{txt\|srt\|json}` | Download the transcript |
| `GET /api/jobs/{id}/analyses`, `GET`/`DELETE /api/jobs/{id}/analyses/{analysis_id}` | Analysis history |
| `GET /api/patterns`, `GET /api/profiles`, `POST /api/profiles`, `GET /api/config` | Metadata |

## Security

TranscriptLab has **no authentication**. Docker Compose publishes it on `127.0.0.1` only. Don't expose it on a network without putting an authenticating reverse proxy in front: anyone who can reach it can upload files and spend your OpenRouter credit.

## Development

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

The tests don't need a GPU or the Whisper models. Transcription is faked where needed.

```
app/            FastAPI backend (main.py), transcriber, analyzer, provider runners, static UI
patterns/       analysis patterns (system.md + pattern.yaml)
profiles/       user profiles (YAML)
fixtures/       fictional sample transcripts (FR / EN)
tests/          pytest suite
transcribe.py   standalone CLI
DESIGN.md       design document (French)
```

## Status and known limitations

- The Docker setup has been validated against the Compose spec but not yet smoke-tested end-to-end on a fresh GPU host. Please open an issue if `docker compose up` doesn't work for you.
- Transcription languages are limited to French and English (plus auto-detect) in the UI, although Whisper supports many more.
- Server error messages and some log/progress text are still in French.

## License

No license has been chosen yet, so all rights are reserved by default. Open an issue if you'd like to use or contribute to the project.
