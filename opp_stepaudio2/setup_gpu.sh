#!/bin/bash
# Set up a Linux GPU machine (CUDA, Python 3.10+, about 40 GB free disk) to run OPP on Step-Audio 2 mini: a venv on top of
# the system's torch, the model's code repository (which holds token2wav and the default voices), the pinned model revision,
# and this package. Run from the repository root: bash opp_stepaudio2/setup_gpu.sh
# The adapter finds the code repository at .stepaudio2/ (or OPP_STEPAUDIO2_CODE) and the model in the Hugging Face cache.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VENV:-$ROOT/.venv-stepaudio2}
CODE=${CODE:-$ROOT/.stepaudio2}
CODE_COMMIT=76e272b56c3917a8d7188f18bbb5a65dfc8a0845
REVISION=e36fdd5d71e0ea22f09dd94bbab9bfc544ca1e36
export HF_HUB_ENABLE_HF_TRANSFER=1
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
export PATH=$VENV/bin:$PATH
[ -d "$CODE" ] || git clone -q https://github.com/stepfun-ai/Step-Audio2 "$CODE"
git -C "$CODE" checkout -q "$CODE_COMMIT"
# the model's README: transformers==4.49.0 torchaudio librosa onnxruntime s3tokenizer diffusers hyperpyyaml
pip install -q "transformers==4.49.0" torchaudio librosa onnxruntime-gpu s3tokenizer diffusers hyperpyyaml soundfile \
  hf_transfer huggingface_hub pytest 2>&1 | grep -viE "warning|notice" | tail -3 || true
pip install -q -e "$ROOT"
MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('stepfun-ai/Step-Audio-2-mini', revision='$REVISION'))")
python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-large-v3-turbo')" >/dev/null
pip freeze > "$VENV/freeze.txt"
echo "SETUP_DONE"
echo "python opp_stepaudio2/render_clips.py --record    # the catalog's clips in the default female voice"
echo "python opp_stepaudio2/smoke_call.py runs/stepaudio2-smoke"
echo "python opp_stepaudio2/feasibility.py --model $MODEL --code $CODE runs/stepaudio2    # the first feasibility run"
