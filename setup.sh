#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== Création de l'environnement virtuel ==="
python3 -m venv venv
source venv/bin/activate

echo "=== Installation des dépendances ==="
pip install --upgrade pip
pip install -r requirements.txt

echo ""
if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo "✓ .env créé depuis .env.example — renseignez HF_TOKEN et OPENROUTER_API_KEY"
fi
if [ -f .env ] && grep -q "^OPENROUTER_API_KEY=sk-or-v1-[^.]" .env; then
  echo "✓ OPENROUTER_API_KEY trouvé dans .env"
else
  echo "⚠ Pour l'analyse IA, ajoutez votre clé OpenRouter dans .env (https://openrouter.ai/keys)"
  echo "  (optionnel : Ollama local sur http://localhost:11434, voir OLLAMA_URL dans .env.example)"
fi
if [ -f .env ] && grep -q "^HF_TOKEN=hf_[^.]" .env; then
  echo "✓ HF_TOKEN trouvé dans .env"
else
  echo "⚠ Pour la diarization (détection des locuteurs), ajoutez votre token HuggingFace :"
  echo "  éditez .env : HF_TOKEN=hf_votre_token"
  echo "  (Obtenez-le sur https://huggingface.co/settings/tokens)"
  echo "  Acceptez les conditions : https://huggingface.co/pyannote/speaker-diarization-3.1"
  echo "                           https://huggingface.co/pyannote/segmentation-3.0"
fi
echo ""
echo "=== Setup terminé ==="
echo "Pour activer : source venv/bin/activate"
echo ""
echo "Usage :"
echo "  python transcribe.py                          # CLI transcription"
echo "  python transcribe.py mon_fichier.mp3          # fichier unique"
echo "  python -m uvicorn app.main:app --host 127.0.0.1 --port 8501  # serveur web (http://127.0.0.1:8501)"
