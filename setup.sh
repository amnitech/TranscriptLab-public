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
if [ -f .env ] && grep -q "HF_TOKEN" .env; then
  echo "✓ HF_TOKEN trouvé dans .env"
else
  echo "⚠ Pour la diarization (détection des locuteurs), ajoutez votre token HuggingFace :"
  echo "  echo 'HF_TOKEN=hf_votre_token' >> .env"
  echo "  (Obtenez-le sur https://huggingface.co/settings/tokens)"
  echo "  Acceptez les conditions : https://huggingface.co/pyannote/speaker-diarization-3.1"
fi
echo ""
echo "=== Setup terminé ==="
echo "Pour activer : source venv/bin/activate"
echo ""
echo "Usage :"
echo "  python transcribe.py                          # CLI transcription"
echo "  python transcribe.py mon_fichier.mp3          # fichier unique"
echo "  python -m uvicorn app.main:app --host 0.0.0.0 --port 8501  # serveur web"
