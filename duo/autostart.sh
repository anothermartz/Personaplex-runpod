#!/bin/bash
# Starts the "two characters taking turns" test page on a RunPod pod.
# Needs about 48 GB of GPU memory and 80 GB on /workspace. NOT YET TRIED ON A REAL POD.
#
# Settings (environment variables):
#   DUO_BRANCH   branch of this repository to run (default: main)
#   LLM_MODEL    model that writes the lines (default: gemma4:31b-it-qat)
#   TTS_MODEL    model that speaks them (default: the unofficial 4-bit Drama 3)
#   TTS_MEMORY / VOCODER_MEMORY   share of the GPU each part of Drama 3 may take
#   MAX_HOURS    stop the pod this long after it started (default: 3, 0 = never).
#                A stopped pod still costs a little for its drive, until it is terminated.
sleep 5  # let RunPod set up the network ports

BRANCH="${DUO_BRANCH:-main}"
export LLM_MODEL="${LLM_MODEL:-gemma4:31b-it-qat}"
TTS_MODEL="${TTS_MODEL:-fishaudio/drama-3-int4}"
TTS_MEMORY="${TTS_MEMORY:-0.48}"
VOCODER_MEMORY="${VOCODER_MEMORY:-0.10}"
MAX_HOURS="${MAX_HOURS:-3}"
SGLANG_OMNI_VERSION="0.3.0"

REPO_URL="https://github.com/anothermartz/Personaplex-runpod.git"
APP_DIR="/workspace/duo-app"      # its own copy, so PersonaPlex on the same drive is untouched
DATA_DIR="/workspace/duo-data"    # voices, models and logs
export HF_HOME="/workspace/huggingface_cache"
export OLLAMA_MODELS="$DATA_DIR/ollama"
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_KEEP_ALIVE="-1"
export OLLAMA_NUM_PARALLEL="1"
export PYTHONUNBUFFERED=1
export TMPDIR="/workspace/tmp"
mkdir -p "$TMPDIR" "$DATA_DIR/voices" "$DATA_DIR/logs" "$OLLAMA_MODELS"

# RunPod starts this script again when it ends, so after a problem it waits instead.
fail() {
    echo "ERROR: $1"
    echo "Setup stopped here. The pod is still running and costing money: restart it to try again, or terminate it."
    sleep infinity
}

# --- 0. TIME LIMIT ---
# First of all, so that it also covers a setup that gets stuck.
if [ "$MAX_HOURS" != "0" ]; then
    command -v runpodctl > /dev/null || echo "WARNING: runpodctl is missing, so this pod will NOT stop by itself."
    (
        sleep "${MAX_HOURS}h"
        echo "The time limit of $MAX_HOURS hours was reached. Stopping the pod..."
        runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID" \
            || echo "WARNING: Could not stop the pod. Please stop it yourself."
    ) &
fi

# --- 1. GPU ---
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
    || fail "No working GPU found on this pod. Terminate it and deploy a new one."
MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$MEMORY" -ge 46000 ] || fail "This GPU has $MEMORY MiB of memory. The two models need a 48 GB card."

# --- 2. THIS REPOSITORY ---
if [ ! -d "$APP_DIR/.git" ]; then
    rm -rf "$APP_DIR"
    git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR" || fail "Could not download $REPO_URL."
else
    { GIT_TERMINAL_PROMPT=0 timeout 60 git -C "$APP_DIR" fetch origin "$BRANCH" \
        && git -C "$APP_DIR" checkout -q -B "$BRANCH" FETCH_HEAD; } \
        || echo "WARNING: Could not update. Starting with the copy already on this drive."
fi

# --- 3. PROGRAMS ---
command -v uv > /dev/null || pip install -q uv || fail "Could not install uv."
export UV_CACHE_DIR="$TMPDIR/uv" UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR="$DATA_DIR/python"

PAGE_ENV="$DATA_DIR/venv-page"
[ -x "$PAGE_ENV/bin/python" ] || uv venv -q -p 3.12 "$PAGE_ENV" || fail "Could not set up Python."
uv pip install -q -p "$PAGE_ENV/bin/python" -r "$APP_DIR/duo/requirements.txt" || fail "Could not install the page."

# The page comes first, so that it can show how far the rest is.
"$PAGE_ENV/bin/python" "$APP_DIR/duo/server.py" --port 8998 --voices "$DATA_DIR/voices" &
PAGE=$!

if ! command -v ollama > /dev/null; then
    echo "Installing Ollama..."
    command -v zstd > /dev/null || { apt-get update -qq && apt-get install -y -qq zstd; } || fail "Could not install zstd."
    curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar x -C /usr \
        || fail "Could not install Ollama."
fi

TTS_ENV="$DATA_DIR/venv-speech-$SGLANG_OMNI_VERSION"
if [ ! -f "$TTS_ENV/complete" ]; then
    echo "Installing the speech server. This takes a while the first time..."
    rm -rf "$TTS_ENV"
    uv venv -q -p 3.12 "$TTS_ENV" \
        && uv pip install --prerelease=allow -p "$TTS_ENV/bin/python" "sglang-omni[fishaudio]==$SGLANG_OMNI_VERSION" \
        || fail "Could not install the speech server."
    touch "$TTS_ENV/complete"
    rm -rf "$UV_CACHE_DIR"
fi
"$TTS_ENV/bin/python" -c "import torch; torch.ones(1, device='cuda').add_(1).item()" \
    || fail "The speech server can't use this GPU. Its driver is probably too old: choose a pod with CUDA 13 or newer."

# --- 4. MODELS ---
ollama serve > "$DATA_DIR/logs/ollama.log" 2>&1 &
OLLAMA=$!
echo "Downloading the speech model (22 GB the first time)..."
"$TTS_ENV/bin/hf" download "$TTS_MODEL" > /dev/null || fail "Could not download $TTS_MODEL."
echo "Downloading the writer (19 GB the first time)..."
timeout 30 bash -c 'until ollama list > /dev/null 2>&1; do sleep 1; done' || fail "Ollama did not start. See $DATA_DIR/logs/ollama.log"
ollama pull "$LLM_MODEL" > "$DATA_DIR/logs/pull.log" 2>&1 || fail "Could not download $LLM_MODEL. See $DATA_DIR/logs/pull.log"

# Drama 3 goes first: it sizes its memory as a share of what is free, and the writer takes what it needs.
echo "Loading the speech model..."
"$TTS_ENV/bin/sgl-omni" serve --model-path "$TTS_MODEL" --port 8000 \
    --tts_engine.gpu_memory_fraction "$TTS_MEMORY" --vocoder.gpu_memory_fraction "$VOCODER_MEMORY" \
    > "$DATA_DIR/logs/speech.log" 2>&1 &
SPEECH=$!
for _ in $(seq 180); do
    curl -fs -o /dev/null http://127.0.0.1:8000/health && READY=1 && break
    kill -0 $SPEECH 2>/dev/null || break
    sleep 5
done
if [ -z "$READY" ]; then tail -50 "$DATA_DIR/logs/speech.log"; fail "The speech model did not start."; fi

echo "Loading the writer..."
# The same context size as duo/server.py asks for, otherwise Ollama loads the model again.
curl -fsS -o /dev/null http://127.0.0.1:11434/api/generate \
    -d "{\"model\": \"$LLM_MODEL\", \"keep_alive\": -1, \"options\": {\"num_ctx\": 8192}}" \
    || { tail -50 "$DATA_DIR/logs/ollama.log"; fail "The writer did not load."; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ollama ps  # "100% GPU" is what we want. Anything else means it did not fit and will be slow.
echo "Ready. Open port 8998 in the pod's Connect tab."

# --- 5. KEEP GOING ---
wait -n $PAGE $OLLAMA $SPEECH
tail -20 "$DATA_DIR/logs/speech.log"
fail "One of the programs ended. The logs are in $DATA_DIR/logs"
