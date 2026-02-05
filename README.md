# Voxtral Transcription UI

A web-based interface for audio transcription using Mistral's Voxtral models.

Supports two modes:
- **Local**: Run Voxtral Realtime (4B) on your own GPU via vLLM
- **Cloud**: Use Mistral's API with Voxtral Transcribe 2

## Features

- Upload audio files or record from microphone
- Real-time streaming transcription (local mode)
- Support for 13 languages: English, Chinese, Hindi, Spanish, Arabic, French, Portuguese, Russian, German, Japanese, Korean, Italian, Dutch
- Simple web UI built with Gradio

## Requirements

### For Local Mode
- NVIDIA GPU with **16GB+ VRAM** (tested on RTX 5060 Ti)
- Python 3.11+
- CUDA 12.0+

### For Cloud Mode
- Mistral API key from [console.mistral.ai](https://console.mistral.ai)
- Pricing: ~$0.003/minute

## Installation

```bash
# Clone or download this repository
cd voxstral-ui

# Create virtual environment and install dependencies
uv venv .venv
source .venv/bin/activate

# Install vLLM with audio support (nightly build)
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# Install audio dependencies
uv pip install soxr librosa soundfile gradio httpx websockets
```

## Usage

### Local Mode (vLLM)

1. **Start the vLLM server** (first terminal):
   ```bash
   ./start_server.sh
   ```

   This downloads the model (~8GB) on first run and starts the inference server.

2. **Start the web UI** (second terminal):
   ```bash
   ./start_ui.sh
   ```

3. Open http://localhost:7860 in your browser

4. Upload audio or record from your microphone, then click "Transcribe Locally"

### Cloud Mode (Mistral API)

1. **Start the web UI**:
   ```bash
   ./start_ui.sh
   ```

2. Open http://localhost:7860 in your browser

3. Go to the "Cloud (Mistral API)" tab

4. Enter your Mistral API key

5. Upload audio or record from your microphone, then click "Transcribe via API"

## Configuration

### Memory Optimization

The local server uses memory optimizations to fit in 16GB VRAM:

```bash
--max-model-len 16384      # Reduced context (supports ~15 min audio)
--gpu-memory-utilization 0.95  # Use 95% of available VRAM
```

To adjust these settings, edit `start_server.sh`.

### Network Access

By default, both servers bind to `0.0.0.0`:
- vLLM server: port 8000
- Gradio UI: port 7860

To restrict access to localhost only, edit the startup scripts.

## File Structure

```
voxstral-ui/
├── app.py              # Main Gradio application
├── start_server.sh     # Script to start vLLM server
├── start_ui.sh         # Script to start web UI
├── .venv/              # Python virtual environment
└── README.md           # This file
```

## API Reference

### Local WebSocket API

The vLLM server exposes a WebSocket endpoint at `ws://localhost:8000/v1/realtime`:

```python
# Session flow:
1. Connect to WebSocket
2. Receive: {"type": "session.created", ...}
3. Send: {"type": "session.update", "model": "mistralai/Voxtral-Mini-4B-Realtime-2602"}
4. Send audio chunks: {"type": "input_audio_buffer.append", "audio": "<base64 PCM16>"}
5. Commit: {"type": "input_audio_buffer.commit", "final": false}
6. Receive: {"type": "transcription.delta", "delta": "..."}
7. Receive: {"type": "transcription.done", "text": "..."}
```

Audio format: 16kHz mono PCM16 encoded as base64.

### Mistral Cloud API

See [Mistral API Documentation](https://docs.mistral.ai/capabilities/audio/) for details.

## Troubleshooting

### "CUDA out of memory" error

- Ensure no other processes are using GPU memory
- Try reducing `--max-model-len` further (e.g., 8192)
- Check GPU memory with `nvidia-smi`

### "Cannot connect to vLLM server"

- Ensure the server is running: `./start_server.sh`
- Check server logs for errors
- Verify port 8000 is not in use: `ss -tlnp | grep 8000`

### Transcription stops early

- The model may timeout waiting for audio chunks
- Try shorter audio files (under 5 minutes)
- Check server logs for timeout errors

## Models

| Model | Parameters | Mode | VRAM | Notes |
|-------|-----------|------|------|-------|
| Voxtral-Mini-4B-Realtime | 4B | Local | 16GB | Real-time streaming |
| voxtral-mini-transcribe-2 | - | Cloud | - | Batch API, $0.003/min |

## License

This UI is provided as-is for personal use. The underlying Voxtral models are released under Apache 2.0 by Mistral AI.

## Credits

- [Mistral AI](https://mistral.ai) - Voxtral models
- [vLLM](https://github.com/vllm-project/vllm) - Inference engine
- [Gradio](https://gradio.app) - Web UI framework
