#!/usr/bin/env python3
"""
Voxtral Transcription UI
A Gradio-based interface for audio transcription using:
- Local: Voxtral Realtime via vLLM
- Cloud: Mistral API (Voxtral Transcribe 2)
"""

import asyncio
import base64
import json
import os

import gradio as gr
import httpx
import librosa
import numpy as np
import websockets


# ============================================================================
# Local Transcription (Voxtral Realtime via vLLM)
# ============================================================================

async def transcribe_local_realtime(audio_path: str, host: str = "localhost", port: int = 8000) -> str:
    """Transcribe audio using local Voxtral Realtime via WebSocket."""

    if audio_path is None:
        return "No audio provided."

    # Load and convert audio to PCM16
    audio_data, sr = librosa.load(audio_path, sr=16000, mono=True)
    pcm16 = (audio_data * 32767).astype(np.int16)
    audio_bytes = pcm16.tobytes()

    uri = f"ws://{host}:{port}/v1/realtime"
    transcription = []

    try:
        async with websockets.connect(uri) as ws:
            # Wait for session creation
            response = await asyncio.wait_for(ws.recv(), timeout=30)
            session_data = json.loads(response)

            if session_data.get("type") != "session.created":
                return f"Error: Unexpected response: {session_data}"

            # Send session update with model
            await ws.send(json.dumps({
                "type": "session.update",
                "model": "mistralai/Voxtral-Mini-4B-Realtime-2602"
            }))

            # Stream audio in chunks
            chunk_size = 16000 * 2  # 1 second of PCM16 audio

            async def send_audio():
                for i in range(0, len(audio_bytes), chunk_size):
                    chunk = audio_bytes[i:i + chunk_size]
                    chunk_base64 = base64.b64encode(chunk).decode("utf-8")
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": chunk_base64
                    }))
                    await asyncio.sleep(0.05)

                await ws.send(json.dumps({
                    "type": "input_audio_buffer.commit",
                    "final": False
                }))

            async def receive_transcription():
                while True:
                    try:
                        response = await asyncio.wait_for(ws.recv(), timeout=120)
                        data = json.loads(response)

                        if data.get("type") == "transcription.delta":
                            delta = data.get("delta", "")
                            transcription.append(delta)
                        elif data.get("type") == "transcription.done":
                            if data.get("text"):
                                transcription.clear()
                                transcription.append(data.get("text"))
                            return
                        elif data.get("type") == "error":
                            transcription.append(f"Error: {data.get('error', 'Unknown error')}")
                            return

                    except asyncio.TimeoutError:
                        return

            await asyncio.gather(send_audio(), receive_transcription())

    except websockets.exceptions.ConnectionClosed:
        if not transcription:
            return "Connection closed before receiving transcription."
    except ConnectionRefusedError:
        return "Error: Cannot connect to vLLM server. Make sure it's running with ./start_server.sh"
    except Exception as e:
        return f"Error: {str(e)}"

    return "".join(transcription) if transcription else "No transcription received."


def transcribe_local(audio):
    """Wrapper for local async transcription."""
    if audio is None:
        return "Please provide an audio file or record audio."
    return asyncio.run(transcribe_local_realtime(audio))


# ============================================================================
# Cloud Transcription (Mistral API - Voxtral Transcribe 2)
# ============================================================================

async def transcribe_cloud_api(audio_path: str, api_key: str, model: str = "voxtral-mini-transcribe-2-2502") -> str:
    """Transcribe audio using Mistral's Voxtral Transcribe 2 API."""

    if audio_path is None:
        return "No audio provided."

    if not api_key or api_key.strip() == "":
        return "Please provide a Mistral API key."

    # Load audio and convert to base64
    audio_data, sr = librosa.load(audio_path, sr=16000, mono=True)
    pcm16 = (audio_data * 32767).astype(np.int16)
    audio_bytes = pcm16.tobytes()
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    # Prepare request
    url = "https://api.mistral.ai/v1/audio/transcriptions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Build messages with audio
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {
                            "url": f"data:audio/wav;base64,{audio_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": "Transcribe this audio."
                    }
                ]
            }
        ]
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload, headers=headers)

            if response.status_code == 401:
                return "Error: Invalid API key. Please check your Mistral API key."
            elif response.status_code == 402:
                return "Error: Insufficient credits. Please add credits to your Mistral account."
            elif response.status_code != 200:
                return f"Error: API returned status {response.status_code}: {response.text}"

            result = response.json()

            # Extract transcription from response
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            elif "text" in result:
                return result["text"]
            else:
                return f"Unexpected response format: {json.dumps(result, indent=2)}"

    except httpx.TimeoutException:
        return "Error: Request timed out. The audio file may be too large."
    except Exception as e:
        return f"Error: {str(e)}"


def transcribe_cloud(audio, api_key, model):
    """Wrapper for cloud async transcription."""
    if audio is None:
        return "Please provide an audio file or record audio."
    return asyncio.run(transcribe_cloud_api(audio, api_key, model))


# ============================================================================
# Gradio Interface
# ============================================================================

with gr.Blocks(title="Voxtral Transcription") as demo:
    gr.Markdown("""
    # Voxtral Audio Transcription

    Transcribe audio using Mistral's Voxtral models - locally or via API.
    """)

    with gr.Tabs():
        # ===== Local Tab =====
        with gr.TabItem("Local (vLLM)"):
            gr.Markdown("""
            ### Local Transcription with Voxtral Realtime

            Uses Voxtral-Mini-4B-Realtime running locally via vLLM.

            **Requirements:**
            - NVIDIA GPU with 16GB+ VRAM
            - vLLM server running (`./start_server.sh`)
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    local_audio = gr.Audio(
                        label="Audio Input",
                        type="filepath",
                        sources=["upload", "microphone"]
                    )
                    local_btn = gr.Button("Transcribe Locally", variant="primary", size="lg")

                with gr.Column(scale=1):
                    local_output = gr.Textbox(
                        label="Transcription",
                        placeholder="Transcription will appear here...",
                        lines=10,
                        max_lines=20
                    )

            local_btn.click(
                fn=transcribe_local,
                inputs=[local_audio],
                outputs=[local_output]
            )

        # ===== Cloud Tab =====
        with gr.TabItem("Cloud (Mistral API)"):
            gr.Markdown("""
            ### Cloud Transcription with Voxtral Transcribe 2

            Uses Mistral's API for transcription. Requires an API key from [console.mistral.ai](https://console.mistral.ai).

            **Pricing:** ~$0.003/min for voxtral-mini-transcribe-2
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    cloud_api_key = gr.Textbox(
                        label="Mistral API Key",
                        placeholder="Enter your Mistral API key...",
                        type="password"
                    )
                    cloud_model = gr.Dropdown(
                        label="Model",
                        choices=[
                            "voxtral-mini-transcribe-2-2502",
                            "voxtral-mini-3b-2507"
                        ],
                        value="voxtral-mini-transcribe-2-2502"
                    )
                    cloud_audio = gr.Audio(
                        label="Audio Input",
                        type="filepath",
                        sources=["upload", "microphone"]
                    )
                    cloud_btn = gr.Button("Transcribe via API", variant="primary", size="lg")

                with gr.Column(scale=1):
                    cloud_output = gr.Textbox(
                        label="Transcription",
                        placeholder="Transcription will appear here...",
                        lines=10,
                        max_lines=20
                    )

            cloud_btn.click(
                fn=transcribe_cloud,
                inputs=[cloud_audio, cloud_api_key, cloud_model],
                outputs=[cloud_output]
            )

    gr.Markdown("""
    ---
    **Supported languages:** English, Chinese, Hindi, Spanish, Arabic, French, Portuguese, Russian, German, Japanese, Korean, Italian, Dutch

    *Powered by [Mistral's Voxtral](https://mistral.ai/news/voxtral)*
    """)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
