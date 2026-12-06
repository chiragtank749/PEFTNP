#!/usr/bin/env bash
# PEFT course - one-time lab setup for Ubuntu 22.04 / 24.04 with an NVIDIA GPU
#
# Usage:
#   bash setup_peft_lab.sh              # core setup + Qwen2.5-1.5B-Instruct
#   WITH_7B=1 bash setup_peft_lab.sh    # also downloads Qwen2.5-7B-Instruct (for QLoRA, Session 6)
#   LAB_DIR=/data/peft-lab bash setup_peft_lab.sh   # install somewhere other than ~/peft-lab
#
# Safe to run again: it skips what is already there.

set -euo pipefail

LAB_DIR="${LAB_DIR:-$HOME/peft-lab}"
VENV="$LAB_DIR/.venv"
MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
MODEL_7B_ID="Qwen/Qwen2.5-7B-Instruct"

step() { echo; echo "==== $* ===="; }
fail() { echo "ERROR: $*" >&2; exit 1; }

# ------------------------------------------------------------------
step "1/7 Checking the machine"
# shellcheck disable=SC1091
. /etc/os-release
echo "OS: ${PRETTY_NAME:-unknown}"
[ "$(uname -m)" = "x86_64" ] || echo "WARNING: not x86_64 - PyTorch GPU wheels may not install."

FREE_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
echo "Free disk space: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 20 ]; then
  echo "WARNING: less than 20 GB free. Libraries + 1.5B model need about 12 GB (30+ GB with the 7B model)."
fi

# ------------------------------------------------------------------
step "2/7 Checking the NVIDIA driver"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "No working NVIDIA driver found."
  echo "Install it with:   apt-get update && sudo ubuntu-drivers install && sudo reboot"
  echo "Then run this script again."
  exit 1
fi

# ------------------------------------------------------------------
step "3/7 Installing system packages"
apt-get update
apt-get install -y python3 python3-venv python3-pip python3-dev \
                        git curl wget build-essential

python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || fail "Python 3.10 or newer is needed (found $(python3 --version))."

# ------------------------------------------------------------------
step "4/7 Creating the Python environment in $VENV"
mkdir -p "$LAB_DIR/models" "$LAB_DIR/notebooks"
[ -d "$VENV" ] || python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# ------------------------------------------------------------------
step "5/7 Installing PyTorch and the PEFT libraries"
# On Linux, the default PyTorch wheel already includes CUDA support.
pip install torch
pip install transformers peft trl datasets accelerate bitsandbytes \
            huggingface_hub safetensors jupyterlab ipykernel pandas matplotlib

# Make the environment show up as a kernel in Jupyter
python -m ipykernel install --user --name peft-lab --display-name "PEFT Lab (Python)"

# ------------------------------------------------------------------
step "6/7 Downloading models (so class works even if the internet is slow)"
download() {
  python - "$1" "$2" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, target = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo, local_dir=target)
print("Saved", repo, "->", target)
PY
}

download "$MODEL_ID" "$LAB_DIR/models/Qwen2.5-1.5B-Instruct"
download "Qwen/Qwen2.5-0.5B-Instruct" "$LAB_DIR/models/Qwen2.5-0.5B-Instruct"   # Session 2 memory test
if [ "${WITH_7B:-0}" = "1" ]; then
  download "$MODEL_7B_ID" "$LAB_DIR/models/Qwen2.5-7B-Instruct"
fi

# ------------------------------------------------------------------
step "7/7 Checking everything"
python - <<'PY'
import torch, transformers, peft, trl, datasets, accelerate

ok = torch.cuda.is_available()
print("GPU available:", ok)
if ok:
    p = torch.cuda.get_device_properties(0)
    print("GPU:", p.name, "|", round(p.total_memory / 1e9, 1), "GB")
    x = torch.randn(1024, 1024, device="cuda")
    (x @ x).sum().item()
    print("GPU maths test: OK")

for lib in (torch, transformers, peft, trl, datasets, accelerate):
    print(f"{lib.__name__:<14}{lib.__version__}")

try:
    import bitsandbytes as bnb
    print(f"{'bitsandbytes':<14}{bnb.__version__}")
except Exception as e:
    print("bitsandbytes problem (QLoRA in Session 6 will fail):", e)

if not ok:
    raise SystemExit("GPU not visible to PyTorch. Check the driver with nvidia-smi.")
PY

echo
echo "All set. To start the lab:"
echo "  source $VENV/bin/activate"
echo "  cd $LAB_DIR/notebooks && jupyter lab"
echo
echo "In Cell 2 of the setup notebook, use the local copy of the model:"
echo "  model_id = \"$LAB_DIR/models/Qwen2.5-1.5B-Instruct\""
