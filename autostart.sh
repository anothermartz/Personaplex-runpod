#!/bin/bash
# Wait 5 seconds for RunPod to initialize network ports
sleep 5

# --- 1. GLOBAL VARIABLES ---
# (Fill in your token before saving!)
export HF_TOKEN="${HF_TOKEN}"
export HF_HOME="/workspace/huggingface_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TMPDIR="/workspace/tmp"
export PYTHONUNBUFFERED=1  # Show server messages in the pod's Logs tab straight away
mkdir -p $TMPDIR

# --- 2. REPOSITORY CHECK (The Fresh Drive Fix) ---
REPO_URL="https://github.com/anothermartz/Personaplex-runpod.git"
APP_DIR="/workspace/Personaplex-runpod"
OLD_APP_DIR="/workspace/Personaplex-oneclicker"

if [ ! -d "$APP_DIR" ]; then
    echo "App not found on this drive. Cloning repository..."
    # Clone to a temporary name first, so an interrupted download is retried on the next boot
    rm -rf "$APP_DIR.partial"
    if ! git clone "$REPO_URL" "$APP_DIR.partial" || ! mv "$APP_DIR.partial" "$APP_DIR"; then
        echo "ERROR: Could not download $REPO_URL. Restart the pod to try again."
        exit 1
    fi
else
    echo "Repository found. Checking for updates..."
    # Only moves forward cleanly: if you edited the files, or GitHub is down, the current copy is kept
    if ! GIT_TERMINAL_PROMPT=0 timeout 60 git -C "$APP_DIR" pull --ff-only; then
        echo "WARNING: Could not update. Starting with the copy already on this drive."
    fi
fi

# Drives set up by the older version of this script still have its folder
if [ -d "$OLD_APP_DIR" ]; then
    echo "NOTE: $OLD_APP_DIR is no longer used. To free up space, delete it with: rm -rf $OLD_APP_DIR"
fi

cd "$APP_DIR" || exit 1

# Set the Python path now that we are in the right folder
export PYTHONPATH="$APP_DIR/moshi"

# --- 3. HARDWARE AND PYTHON ENVIRONMENT CHECK ---
if ! nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader; then
    echo "ERROR: No working GPU found on this pod. Terminate it and deploy a new one."
    exit 1
fi

# Reuse the PyTorch that comes with the pod's image when it can really run on this GPU. That is much faster.
# RTX 50-series and RTX PRO Blackwell cards need PyTorch 2.7 or newer, which older images don't have.
if python3 -c "import torch; torch.ones(1, device='cuda').add_(1).item(); print('Using the image\'s PyTorch', torch.__version__)"; then
    ENV_DIR="venv_standard"
else
    echo "This image's PyTorch does not run on this GPU, so a separate copy is needed."
    ENV_DIR="venv_blackwell"
fi

build_env() {
    if [ "$ENV_DIR" = "venv_standard" ]; then
        python3 -m venv "$ENV_DIR" --system-site-packages || return 1
        source "$ENV_DIR/bin/activate"
    else
        python3 -m venv "$ENV_DIR" || return 1
        source "$ENV_DIR/bin/activate"
        pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 || return 1
    fi
    # No other package may replace the PyTorch chosen above. requirements.txt and the app ask for a version below
    # 2.5, and new releases of accelerate ask for a newer one. So leave torch out of the list, hold it at the
    # version already there (pip then picks an accelerate that fits), and install the app without its dependencies.
    python -c "from importlib.metadata import version; print('torch==' + version('torch'))" > "$TMPDIR/keep-torch.txt" || return 1
    grep -v '^torch' ./moshi/requirements.txt > "$TMPDIR/requirements-no-torch.txt"
    pip install -r "$TMPDIR/requirements-no-torch.txt" accelerate -c "$TMPDIR/keep-torch.txt" || return 1
    pip install --no-deps ./moshi/. || return 1
}

# Passes only if every package is there and PyTorch can really run on this GPU
check_env() {
    "$ENV_DIR/bin/python" -c "
import accelerate, aiohttp, einops, huggingface_hub, numpy, safetensors, sentencepiece, sphn, torch
torch.ones(1, device='cuda').add_(1).item()
print('Environment OK: PyTorch', torch.__version__, 'on', torch.cuda.get_device_name(0))"
}

# Rebuild when the environment is missing, unfinished, unusable on this GPU, or made for other requirements
REQUIREMENTS_ID="v3 $(sha256sum < ./moshi/requirements.txt)"
STAMP="$ENV_DIR/requirements.id"
if [ -d "$ENV_DIR" ] && { [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" = "$REQUIREMENTS_ID" ]; } && check_env; then
    source "$ENV_DIR/bin/activate"
else
    if [ "$ENV_DIR" = "venv_blackwell" ]; then
        echo "Building $ENV_DIR. This can take up to 40 minutes, because PyTorch has to be installed too..."
    else
        echo "Building $ENV_DIR (this takes a few minutes)..."
    fi
    rm -rf "$ENV_DIR"
    if ! build_env || ! check_env; then
        echo "ERROR: Setup did not finish, see the messages above. Restart the pod to try again, or try a different GPU."
        exit 1
    fi
fi
echo "$REQUIREMENTS_ID" > "$STAMP"

# --- 4. VOICE MODEL CHECK ---
if [ ! -d "$APP_DIR/voices" ]; then
    echo "Voice models missing. Downloading 16GB Moshi model (this will take a few minutes)..."
    python -c "import os; from huggingface_hub import hf_hub_download; import tarfile; from pathlib import Path; voices_tgz = hf_hub_download('nvidia/personaplex-7b-v1', 'voices.tgz', token=os.environ.get('HF_TOKEN')); voices_tgz = Path(voices_tgz); voices_dir = Path.cwd() / 'voices'; voices_dir.mkdir(exist_ok=True); tarfile.open(voices_tgz, 'r:gz').extractall(path=voices_dir); print('Voices extracted successfully.')"
fi

# --- 5. LAUNCH THE SERVER ---
echo "All checks passed. Launching PersonaPlex..."
python -m moshi.server --host 0.0.0.0 --port 8998 --static none --voice-prompt-dir voices
