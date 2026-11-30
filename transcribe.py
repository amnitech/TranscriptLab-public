#!/usr/bin/env python3
"""
Transcription locale FR/multi-langue avec faster-whisper.
- Accepte un fichier unique OU traite tout le contenu de input/audio et input/video
- Extrait l'audio des vidéos via ffmpeg
- Produit .txt, .srt et .json dans output/, organisés par sous-dossier daté
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_AUDIO = PROJECT_DIR / "input" / "audio"
INPUT_VIDEO = PROJECT_DIR / "input" / "video"
OUTPUT_DIR = PROJECT_DIR / "output"
LOGS_DIR = PROJECT_DIR / "logs"

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".wma", ".aac"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv", ".ts"}


def parse_args():
    p = argparse.ArgumentParser(description="Transcription audio/vidéo locale")
    p.add_argument("file", nargs="?", help="Fichier unique à transcrire (optionnel)")
    p.add_argument("--model", default="large-v3", help="Modèle Whisper (default: large-v3)")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device (default: cuda)")
    p.add_argument("--compute", default="float16", help="Compute type (float16, int8, int8_float16)")
    p.add_argument("--language", default="fr", help="Langue (default: fr, 'auto' pour détection)")
    p.add_argument("--prompt", default="", help="Prompt initial pour guider la transcription")
    p.add_argument("--diarize", action="store_true", default=False,
                    help="Activer la diarization (détection des locuteurs)")
    p.add_argument("--no-diarize", action="store_true", default=False,
                    help="Forcer la désactivation de la diarization")
    p.add_argument("--min-speakers", type=int, default=None,
                    help="Nombre minimum de locuteurs attendu")
    p.add_argument("--max-speakers", type=int, default=None,
                    help="Nombre maximum de locuteurs attendu")
    return p.parse_args()


def ts(s):
    """Secondes -> timestamp SRT (HH:MM:SS,mmm)."""
    ms = int(s * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def extract_audio(video_path: Path) -> Path:
    """Extrait l'audio d'une vidéo en WAV temporaire via ffmpeg."""
    tmp_wav = PROJECT_DIR / "input" / "audio" / f"_extracted_{video_path.stem}.wav"
    if tmp_wav.exists():
        tmp_wav.unlink()
    print(f"  Extraction audio de {video_path.name}...", flush=True)
    subprocess.run(
        ["ffmpeg", "-i", str(video_path), "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", str(tmp_wav), "-y", "-loglevel", "error"],
        check=True,
    )
    return tmp_wav


def collect_files(single_file: str | None) -> list[Path]:
    """Collecte les fichiers à transcrire."""
    if single_file:
        p = Path(single_file).resolve()
        if not p.exists():
            sys.exit(f"Fichier introuvable : {p}")
        return [p]

    files = []
    for d, exts in [(INPUT_AUDIO, AUDIO_EXTS), (INPUT_VIDEO, VIDEO_EXTS)]:
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in exts and not f.name.startswith("_extracted_"):
                    files.append(f)
    if not files:
        sys.exit(
            "Aucun fichier trouvé.\n"
            f"  Place tes audios dans : {INPUT_AUDIO}\n"
            f"  Place tes vidéos dans : {INPUT_VIDEO}\n"
            "  Ou passe un fichier en argument : python transcribe.py mon_fichier.mp3"
        )
    return files


def transcribe_file(file_path: Path, model, args) -> dict:
    """Transcrit un fichier et retourne les métadonnées."""
    is_video = file_path.suffix.lower() in VIDEO_EXTS
    audio_path = extract_audio(file_path) if is_video else file_path
    extracted = is_video

    lang = None if args.language == "auto" else args.language
    use_diarize = getattr(args, "diarize", False) and not getattr(args, "no_diarize", False)

    # Créer le sous-dossier de sortie : output/{txt,srt,json}/
    stem = file_path.stem
    for sub in ["txt", "srt", "json"]:
        (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    txt_path = OUTPUT_DIR / "txt" / f"{stem}.txt"
    srt_path = OUTPUT_DIR / "srt" / f"{stem}.srt"
    json_path = OUTPUT_DIR / "json" / f"{stem}.json"

    print(f"  Transcription en cours...", flush=True)
    t0 = time.time()
    speakers_found: dict[str, str] = {}

    if use_diarize:
        # ---- WhisperX pipeline with diarization ----
        import whisperx

        audio = whisperx.load_audio(str(audio_path))
        result = model.transcribe(audio, batch_size=16, language=lang)

        print("  Alignement...", flush=True)
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"], device=args.device
        )
        result = whisperx.align(
            result["segments"], model_a, metadata, audio,
            args.device, return_char_alignments=False,
        )
        del model_a  # Free VRAM

        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            print("  Diarization...", flush=True)
            diarize_model = whisperx.DiarizationPipeline(
                use_auth_token=hf_token, device=args.device
            )
            diarize_segments = diarize_model(
                audio,
                min_speakers=getattr(args, "min_speakers", None),
                max_speakers=getattr(args, "max_speakers", None),
            )
            result = whisperx.assign_word_speakers(diarize_segments, result)
            for seg in result["segments"]:
                spk = seg.get("speaker")
                if spk and spk not in speakers_found:
                    speakers_found[spk] = ""
        else:
            print("  ⚠ HF_TOKEN non défini — diarization ignorée", flush=True)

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
                    "id": i, "start": round(seg["start"], 3),
                    "end": round(seg["end"], 3), "text": text,
                    "speaker": speaker,
                })
                print(f"    [{ts(seg['start'])}] {prefix}{text}")

    else:
        # ---- Faster-whisper path (no diarization) ----
        prompt = args.prompt or ("Présentation technique en français." if args.language == "fr" else None)

        segments_gen, info = model.transcribe(
            str(audio_path),
            language=lang,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=5,
            condition_on_previous_text=True,
            initial_prompt=prompt,
        )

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
                print(f"    [{ts(seg.start)}] {text}")

    elapsed = time.time() - t0

    # Compute audio duration from segments (WhisperX) or info (faster-whisper)
    if use_diarize:
        audio_duration = max(s["end"] for s in segments_data) if segments_data else 0.0
    else:
        audio_duration = info.duration

    meta = {
        "source": str(file_path),
        "duration_s": round(audio_duration, 1),
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute,
        "transcription_time_s": round(elapsed, 1),
        "segments_count": len(segments_data),
        "date": datetime.now().isoformat(timespec="seconds"),
        "diarization_enabled": use_diarize,
        "speakers": speakers_found,
        "segments": segments_data,
    }
    # Add language info from faster-whisper (not available in whisperx path)
    if not use_diarize:
        meta["language"] = info.language
        meta["language_probability"] = round(info.language_probability, 3)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Nettoyage audio extrait temporaire
    if extracted and audio_path.exists():
        audio_path.unlink()

    return meta


def main():
    args = parse_args()
    files = collect_files(args.file)

    print(f"{'='*60}")
    print(f"  Fichiers à traiter : {len(files)}")
    print(f"  Modèle : {args.model} | Device : {args.device} | Compute : {args.compute}")
    print(f"  Langue : {args.language}")
    print(f"{'='*60}\n")

    use_diarize = args.diarize and not args.no_diarize
    if use_diarize:
        import whisperx
        print(f"Chargement du modèle WhisperX {args.model}...", flush=True)
        lang = None if args.language == "auto" else args.language
        model = whisperx.load_model(args.model, device=args.device, compute_type=args.compute, language=lang)
    else:
        from faster_whisper import WhisperModel
        print(f"Chargement du modèle {args.model}...", flush=True)
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute)

    results = []
    total_t0 = time.time()

    for idx, f in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] {f.name}")
        try:
            meta = transcribe_file(f, model, args)
            results.append(meta)
            print(f"  OK — {meta['duration_s']}s audio en {meta['transcription_time_s']}s")
        except Exception as e:
            print(f"  ERREUR: {e}")
            results.append({"source": str(f), "error": str(e)})

    total_elapsed = time.time() - total_t0

    # Log du batch
    log_path = LOGS_DIR / f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_files": len(files),
            "total_time_s": round(total_elapsed, 1),
            "results": [{k: v for k, v in r.items() if k != "segments"} for r in results],
        }, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  Terminé — {len(files)} fichier(s) en {total_elapsed:.0f}s")
    print(f"  Sorties dans : {OUTPUT_DIR}/")
    print(f"  Log : {log_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
