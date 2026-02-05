#!/bin/bash
# Start Gradio UI for Voxtral transcription

cd "$(dirname "$0")"
source .venv/bin/activate

echo "Starting Voxtral Transcription UI on http://localhost:7860"
python app.py
