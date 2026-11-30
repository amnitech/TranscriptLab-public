# TranscriptLab — Design Document

## Vision

Un outil local, privé et user-friendly pour transcrire de l'audio/vidéo et en extraire de l'intelligence via des patterns AI — inspiré de [Fabric](https://github.com/danielmiessler/fabric) par Daniel Miessler.

**Philosophie** : L'IA a un problème d'intégration, pas de capacité. TranscriptLab rend l'analyse de contenu audio aussi simple qu'un drag & drop.

---

## Stack technique

| Composant | Choix | Raison |
|---|---|---|
| Transcription | **faster-whisper** (large-v3) | Rapide sur GPU CUDA (~3 min pour 39 min d'audio sur un GPU grand public récent) |
| Analyse AI (principale) | **Claude CLI** (abonnement OAuth, subprocess) | Pas d'API key, zéro coût marginal, qualité Sonnet/Opus. Mode `--bare --print --tools ""` = pure inférence, pas d'agent. |
| Analyse AI (fallback) | **Ollama** (magistral 23.6B) | Backup local si CLI indisponible ou hors-ligne. Utilisé aussi pour patterns "mécaniques" (clean_transcript). |
| Backend | **FastAPI** | Déjà installé, async natif, WebSocket/SSE |
| Frontend | **HTML/CSS/JS vanilla** | Zéro build, zéro npm, un seul fichier HTML |
| Patterns | **Fichiers Markdown + YAML** | À la Fabric, étendu avec injection de contexte et profils utilisateur |

---

## Architecture

```
TranscriptLab/
│
├── app/
│   ├── main.py              # FastAPI — routes API + sert le frontend
│   ├── transcriber.py       # Worker async faster-whisper
│   ├── analyzer.py          # Pipeline : charge pattern + profil → Claude CLI / Ollama
│   ├── claude_runner.py     # Subprocess wrapper Claude CLI (stream-json)
│   ├── ollama_runner.py     # HTTP client Ollama (fallback)
│   ├── profiles.py          # Gestion des profils utilisateur (YAML)
│   ├── models.py            # Pydantic models (Job, Pattern, Profile, etc.)
│   └── static/
│       └── index.html       # Dashboard SPA (drag & drop + résultats)
│
├── patterns/                # Fabric-style étendu : dossier par pattern
│   ├── summarize_meeting/   # Mécanique (Ollama OK)
│   │   └── system.md
│   ├── extract_tasks/       # Mécanique (Ollama OK)
│   │   └── system.md
│   ├── clean_transcript/    # Mécanique (Ollama OK)
│   │   └── system.md
│   ├── strategic_reframe/   # Stratégique (Claude)
│   │   ├── system.md        # Prompt système (persona d'analyse, structure output)
│   │   ├── pattern.yaml     # Métadonnées : provider préféré, modèle, paramètres
│   │   └── schema.md        # Format de sortie attendu (facultatif)
│   ├── competitive_teardown/ # Stratégique : démonter un concurrent
│   │   └── system.md
│   ├── user_pain_extraction/ # Stratégique : sortir les vraies douleurs utilisateur
│   │   └── system.md
│   └── custom/              # Patterns utilisateur (prioritaires)
│
├── profiles/                # Profils utilisateur réutilisables
│   ├── exemple-fondateur.yaml    # Qui suis-je + vision + docs de réf
│   └── default.yaml
│
├── input/
│   ├── audio/               # Drop zone audio (.mp3, .m4a, .wav, .flac...)
│   └── video/               # Drop zone vidéo (.mp4, .mkv, .mov...)
│
├── output/
│   ├── txt/                 # Transcripts texte brut
│   ├── srt/                 # Sous-titres SRT
│   ├── json/                # Métadonnées + segments
│   └── analysis/            # Résultats des patterns AI
│
├── logs/                    # Logs de batch
├── transcribe.py            # CLI standalone (existant, toujours fonctionnel)
├── config.yaml              # Configuration globale
└── venv/
```

---

## Système de Patterns (inspiré de Fabric)

### Principe

Chaque pattern est un **fichier Markdown** (`system.md`) dans un dossier nommé. Zéro code à écrire pour ajouter un nouveau type d'analyse.

### Format d'un pattern

```markdown
# IDENTITY and PURPOSE

Tu es un expert en [domaine]. Ton rôle est de [objectif].

# STEPS

- Lis attentivement le transcript complet.
- Identifie les [éléments ciblés].
- ...

# OUTPUT SECTIONS

- **RÉSUMÉ** : 3-5 phrases, maximum 100 mots.
- **POINTS CLÉS** : 5-10 items, 1 phrase chacun.
- ...

# OUTPUT INSTRUCTIONS

- Réponds en français.
- Utilise du Markdown.
- Ne répète pas les informations.
- Sois concis et factuel.

# INPUT

INPUT:
```

Le contenu du transcript est injecté après `INPUT:` automatiquement.

### Patterns de base inclus

**Patterns mécaniques** (tournent sur Ollama local par défaut, rapides, peu coûteux) :

| Pattern | Description | Cas d'usage |
|---|---|---|
| `summarize_meeting` | Résumé structuré d'une réunion/appel | Défaut pour tout audio |
| `extract_tasks` | Extraire les actions, décisions, deadlines | Suivi post-meeting |
| `clean_transcript` | Nettoyer le transcript brut (hésitations, répétitions) | Avant partage |

**Patterns stratégiques** (tournent sur Claude CLI par défaut, synthèse profonde) :

| Pattern | Description | Cas d'usage |
|---|---|---|
| `strategic_reframe` | Relire la conversation à travers une vision/POV définie, extraire les leviers actionnables | Discovery produit, entretiens clients, meetings stratégiques |
| `competitive_teardown` | Démonter un concurrent pour identifier les gaps exploitables dans ma propre offre | Veille concurrentielle, repositionnement produit |
| `user_pain_extraction` | Sortir les vraies douleurs utilisateur vs les déclarations de surface | Recherche UX, validation de besoins |

### Métadonnées d'un pattern (`pattern.yaml`)

Chaque pattern peut déclarer ses préférences :

```yaml
# patterns/strategic_reframe/pattern.yaml
provider: claude          # claude | ollama | auto
model: sonnet             # alias Claude ou nom de modèle Ollama
requires_context: true    # Si true, l'UI force la saisie du profil utilisateur
requires_profile: true    # Si true, un profil doit être sélectionné
max_tokens: 8192
description: >
  Relit la conversation à travers la vision et le POV définis dans le profil
  utilisateur, identifie les leviers stratégiques et reformule les douleurs
  réelles vs les déclarations de surface.
```

### Patterns custom

Créer un dossier dans `patterns/custom/mon_pattern/system.md` → il apparaît automatiquement dans le dashboard. Les patterns custom sont prioritaires sur les built-in.

---

## Profils utilisateur (injection de contexte)

### Principe

Un pattern stratégique sans contexte produit de la soupe. Pour des analyses utiles, l'analyseur doit savoir **qui tu es, quel projet tu portes, quelle est ta vision**. Ces informations sont stockées dans des **profils** réutilisables plutôt que retapées à chaque analyse.

### Format d'un profil (`profiles/exemple-fondateur.yaml`, fictif)

```yaml
name: Exemple — fondatrice d'un outil de planification pour boulangeries
description: Fondatrice qui analyse des entretiens utilisateurs pour affiner son produit.

# Qui suis-je (court, injecté en tête du prompt user)
identity: |
  Je suis fondatrice de « FourniPlan » (projet fictif), un outil qui aide les
  boulangeries artisanales à planifier leurs fournées.

# Le projet / la vision (expliqué en détail)
vision: |
  FourniPlan vise à réduire le gaspillage et les ruptures en proposant chaque
  soir une prévision de fournées simple (historique, météo, événements locaux).

# Angle d'analyse par défaut (peut être overridé au runtime)
default_angle: |
  Adopte le point de vue du gérant de boulangerie. Ses priorités :
  1. Réduire le pain jeté en fin de journée
  2. Éviter les ruptures aux heures de pointe
  3. Ne pas ajouter de charge administrative

# Documents de référence (attachés comme contexte supplémentaire)
reference_docs: []
  # - path: /path/to/prd.md

# Sortie attendue (orientation, pas format strict)
output_guidance: |
  Pousse à la reformulation profonde, pas au résumé. Identifie les leviers
  concrets exploitables. Challenge les solutions existantes sur leurs limites
  réelles vs leur promesse.
```

### Sélection au runtime

Le dashboard charge la liste des profils disponibles. Avant de lancer un pattern stratégique :

1. Sélectionner un profil (ou "default")
2. Surcharger l'angle d'analyse ponctuellement si besoin (override `default_angle`)
3. Ajouter/retirer des docs de référence
4. Lancer l'analyse

Le profil est injecté dans le prompt user sous forme structurée, avant le transcript.

---

## Mode batch contextuel

Pour les phases de discovery où tu enchaînes 5-10 entretiens de même nature (ex: 10 utilisateurs interviewés sur leurs besoins), le mode batch permet de lancer le **même pattern + même profil** sur un lot de transcripts :

```
Dashboard → "Analyse batch" :
  Profil : [Exemple-fondateur ▼]
  Pattern : [strategic_reframe ▼]
  Transcripts sélectionnés : ☑ entretien-alex.txt ☑ entretien-marc.txt ...
  [Lancer]
```

Chaque transcript produit un output indépendant. Un **méta-pattern optionnel** peut ensuite synthétiser les N analyses en une vue consolidée (patterns récurrents, contradictions, insights partagés).

---

## Flow utilisateur

### 1. Upload (Drag & Drop)

```
┌─────────────────────────────────────────────┐
│                                             │
│     Glisse tes fichiers audio/vidéo ici     │
│         .mp3 .m4a .wav .mp4 .mkv           │
│                                             │
└─────────────────────────────────────────────┘
```

Le fichier est automatiquement classé dans `input/audio/` ou `input/video/` selon son extension.

### 2. Transcription automatique

- Démarre automatiquement après l'upload
- Progression en temps réel via Server-Sent Events (SSE)
- Barre de progression : segments traités / durée audio
- Utilise le GPU ; langue choisie à l'upload : français, anglais ou détection auto (défaut : `whisper.language` dans `config.yaml`)

### 3. Sélection du pattern

Après transcription, l'utilisateur choisit un ou plusieurs patterns :

```
[✓] Résumé de réunion     [ ] Extraire les tâches
[ ] Extraire la sagesse    [ ] Nettoyer le transcript
                    [Analyser]
```

Option "auto" : applique `summarize_meeting` par défaut.

### 4. Analyse AI

- Le transcript est injecté dans le pattern sélectionné
- Envoyé à Ollama (magistral) ou Claude SDK selon la config
- Résultat streamé en temps réel dans le dashboard
- Sauvegardé dans `output/analysis/{filename}_{pattern}.md`

### 5. Affichage des résultats

Dashboard en 2 panneaux :

```
┌──────────────────────┬──────────────────────┐
│   TRANSCRIPT         │   ANALYSE            │
│                      │                      │
│ [00:00:12] On ouvre  │ ## Résumé            │
│ à six heures. Le gros│ Entretien avec une   │
│ du travail, c'est... │ gérante de boulange- │
│                      │ rie...               │
│ [00:01:45] Soit on   │ ## Points clés       │
│ jette du pain le     │ - Erreurs de quanti- │
│ soir, soit...        │   tés le week-end... │
│                      │                      │
│  ▼ Télécharger SRT   │ ## Actions           │
│  ▼ Télécharger TXT   │ - Configurer les...  │
│                      │  ▼ Télécharger MD    │
└──────────────────────┴──────────────────────┘
```

---

## API Backend (FastAPI)

### Endpoints

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload fichier → input/ |
| `GET` | `/api/jobs` | Liste des jobs (en cours + terminés) |
| `GET` | `/api/jobs/{id}` | Détail d'un job (status, transcript, analysis) |
| `GET` | `/api/jobs/{id}/stream` | SSE — progression temps réel |
| `POST` | `/api/jobs/{id}/analyze` | Lancer une analyse pattern sur un job |
| `GET` | `/api/patterns` | Liste des patterns disponibles |
| `GET` | `/api/patterns/{name}` | Contenu d'un pattern |
| `GET` | `/api/config` | Config actuelle (modèle, device, etc.) |
| `POST` | `/api/config` | Modifier la config |
| `GET` | `/api/download/{type}/{filename}` | Télécharger un fichier output |

### Modèle de données (Job)

```python
class Job:
    id: str                    # UUID
    filename: str              # Nom original
    status: str                # uploading | transcribing | transcribed | analyzing | done | error
    created_at: datetime
    file_type: str             # audio | video
    file_path: str             # Chemin input/
    duration_s: float          # Durée audio
    transcript_path: str       # Chemin output/txt/
    srt_path: str              # Chemin output/srt/
    json_path: str             # Chemin output/json/
    analyses: list[Analysis]   # Résultats des patterns appliqués
    error: str | None
```

---

## Configuration (config.yaml)

```yaml
# Transcription
whisper:
  model: large-v3
  device: cuda
  compute_type: float16
  language: fr
  beam_size: 5
  vad_filter: true

# Analyse AI
ai:
  default_provider: claude   # claude | ollama — utilisé si pattern.yaml ne spécifie pas
  claude:
    binary_path: claude
    default_model: sonnet    # sonnet | opus | haiku ou nom complet
    max_concurrent: 1        # Throttle pour respecter les quotas d'abonnement
  ollama:
    url: http://localhost:11434
    default_model: magistral

# Patterns
patterns:
  default: summarize_meeting
  auto_analyze: false        # true = lance l'analyse auto après transcription

# Profils utilisateur
profiles:
  default: default   # Profil actif par défaut

# Serveur
server:
  host: 0.0.0.0
  port: 8501
```

---

## Intégration Claude CLI (abonnement)

**Choix architectural** : pas d'API key. On utilise le `claude` CLI déjà installé et authentifié via OAuth sur l'abonnement Claude de l'utilisateur. Zéro coût marginal, qualité Sonnet/Opus disponible.

### Mode d'appel

Subprocess Python avec les flags suivants :

| Flag | Rôle |
|---|---|
| `--print` / `-p` | Mode non-interactif (une passe prompt → réponse) |
| `--bare` | Skip hooks, plugins, memory, CLAUDE.md auto-discovery — pure inférence |
| `--tools ""` | Désactive tous les outils — pas d'agent, juste du LLM |
| `--output-format stream-json` | Stream token-par-token → SSE direct |
| `--include-partial-messages` | Chunks au fil de l'eau, pas par message complet |
| `--no-session-persistence` | Stateless — pas de pollution dans l'historique Claude Code |
| `--system-prompt <str>` | Le `system.md` du pattern |
| `--model <alias>` | `sonnet`, `opus`, `haiku` ou modèle complet |

### Implémentation

```python
# app/claude_runner.py
import asyncio, json

CLAUDE_BIN = "claude"

async def stream_claude(
    user_prompt: str,
    system_prompt: str,
    model: str = "sonnet",
):
    proc = await asyncio.create_subprocess_exec(
        CLAUDE_BIN,
        "--print", "--bare",
        "--tools", "",
        "--output-format", "stream-json",
        "--include-partial-messages",
        "--no-session-persistence",
        "--system-prompt", system_prompt,
        "--model", model,
        user_prompt,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    async for line in proc.stdout:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if event.get("type") == "assistant":
                for block in event["message"].get("content", []):
                    if block.get("type") == "text":
                        yield block["text"]
        except json.JSONDecodeError:
            continue
    await proc.wait()
```

### Fallback Ollama

Si le CLI crash, renvoie un code non-zéro, ou est explicitement désactivé dans `config.yaml`, l'analyzer bascule sur Ollama avec un warning UI. Aucun fail silencieux : l'utilisateur voit clairement quel provider a été utilisé.

---

## Intégration Ollama (défaut)

```python
import httpx

async def analyze_with_ollama(transcript: str, pattern: str) -> AsyncGenerator:
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST", f"{config.ollama.url}/api/generate",
            json={
                "model": config.ollama.model,
                "system": pattern_content,
                "prompt": transcript,
                "stream": True,
            }
        ) as response:
            async for line in response.aiter_lines():
                yield json.loads(line)["response"]
```

---

## Plan d'implémentation

### Phase 0 — POC moteur d'analyse (validation avant build complet)
- [x] Claude CLI installé et disponible
- [ ] `app/claude_runner.py` — subprocess wrapper stream-json
- [ ] Pattern `strategic_reframe` + profil d'exemple
- [ ] Script CLI de test : transcript fixture → analyse → comparaison qualité
- [ ] Go/No-Go sur la qualité avant de construire le backend complet

### Phase 1 — MVP (après POC validé)
- [ ] Backend FastAPI avec upload + transcription async
- [ ] Patterns mécaniques (summarize_meeting, extract_tasks, clean_transcript) via Ollama
- [ ] Patterns stratégiques (strategic_reframe, competitive_teardown, user_pain_extraction) via Claude CLI
- [ ] Système de profils utilisateur (YAML, CRUD simple)
- [ ] Dashboard HTML : drag & drop, progression, sélection pattern + profil, résultats streamés
- [ ] Config YAML + fallback provider
- [ ] Téléchargement des outputs

### Phase 2 — Enrichissements
- [ ] Mode batch contextuel (N transcripts, même pattern + profil)
- [ ] Méta-patterns (synthèse transverse de plusieurs analyses)
- [ ] Chaînage de patterns (pattern1 → pattern2, à la pipe Fabric)
- [ ] Historique des jobs persistant (SQLite)
- [ ] Diarisation (qui parle quand) via whisperx + pyannote

### Phase 3 — Polish
- [ ] Watch mode : surveille input/ et transcrit automatiquement
- [x] Choix de la langue à l'upload : français / anglais / détection auto
- [ ] Export PDF des analyses
- [ ] Patterns marketplace (import depuis Fabric)

---

## Références

- [Fabric](https://github.com/danielmiessler/fabric) — Framework de patterns AI par Daniel Miessler
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — Implémentation CTranslate2 de Whisper
- [Ollama](https://ollama.com) — Serveur de modèles locaux
- [Anthropic Claude SDK](https://docs.anthropic.com/en/docs/sdks) — SDK Python pour Claude
