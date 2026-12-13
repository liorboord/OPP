#!/bin/bash
# Set up a Linux GPU machine (CUDA, Python 3.10+, about 60 GB free disk) to run OPP on MiniCPM-o 4.5:
# a venv on top of the system's torch, the model's own requirements (from its demo repository, which also holds the reference
# voice), the pinned model revision, and this package. Run from the repository root: bash opp_minicpmo/setup_gpu.sh
# Then: export OPP_VOICE=$PWD/.demo/assets/ref_audio/ref_en_dlc_1.wav (printed at the end).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VENV:-$ROOT/.venv}
DEMO=${DEMO:-$ROOT/.demo}
export HF_HUB_ENABLE_HF_TRANSFER=1
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
export PATH=$VENV/bin:$PATH
[ -d "$DEMO" ] || git clone -q https://github.com/OpenBMB/MiniCPM-o-Demo "$DEMO"
grep -vE "^[[:space:]]*(minicpmo-utils|librosa)" "$DEMO/requirements.txt" > "$VENV/demo-requirements.txt"
pip install -q "torch==2.8.0" "torchaudio==2.8.0" "torchvision==0.23.0" -r "$VENV/demo-requirements.txt" \
  "minicpmo-utils[all]==1.0.5" "setuptools<81" hf_transfer soundfile pytest 2>&1 | grep -viE "warning|notice" | tail -3 || true
command -v ffmpeg >/dev/null || (apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null)
pip install -q -e "$ROOT"
python -c "from opp_minicpmo import config; from huggingface_hub import snapshot_download; print(snapshot_download(config.MODEL['repo'], revision=config.MODEL['revision']))"
pip freeze > "$VENV/freeze.txt"
echo "SETUP_DONE"
echo "export OPP_VOICE=$DEMO/assets/ref_audio/ref_en_dlc_1.wav"
