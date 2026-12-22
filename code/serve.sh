#!/usr/bin/env bash
# Serve one model behind an OpenAI-compatible API (vLLM, or aacbench.hf_server for `engine: hf` models).
#   GPUS=0,1 PORT=8811 bash serve.sh qwen3-omni-30b-a3b
#   GPUS=0 bash serve.sh kimi-audio-7b              # engine: hf (transformers + the model's own package)
# Downloads the weights from HuggingFace if they are missing. Ready when the log says "Application startup complete";
# then, in another terminal:  python -m aacbench.runner --model <name> --base-url http://127.0.0.1:$PORT/v1 --out results/<name>
# VLLM_BIN = the vllm executable to use (default: vllm on PATH). API_SERVERS = vLLM API server processes (audio decoding).
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ $# -ge 1 ] || { sed -n '2,7p' "$0"; exit 1; }
MODEL=$1
GPUS=${GPUS:-0}
PORT=${PORT:-8811}
HOST=${HOST:-127.0.0.1}
PY=${PY:-python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
$PY -m aacbench.models check "$MODEL" --download
# several GPUs on a machine whose hostname does not resolve: let the workers talk over loopback
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo} VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
CMD=$($PY -m aacbench.models serve-cmd "$MODEL" --gpus "$GPUS" --port "$PORT" --host "$HOST" \
      --vllm-bin "${VLLM_BIN:-vllm}" --api-servers "${API_SERVERS:-1}")
echo "=== GPUs $GPUS, port $PORT"
echo "=== $CMD"
CUDA_VISIBLE_DEVICES=$GPUS exec bash -c "exec $CMD"
