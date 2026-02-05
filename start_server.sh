#!/bin/bash
# Start vLLM server with Voxtral Realtime model

cd "$(dirname "$0")"
source .venv/bin/activate

echo "Starting vLLM server with Voxtral-Mini-4B-Realtime..."
echo "This will download the model on first run (~8GB)."
echo ""

VLLM_DISABLE_COMPILE_CACHE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
    --compilation_config '{"cudagraph_mode": "PIECEWISE"}' \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.95
