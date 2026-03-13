#!/usr/bin/env bash
# =============================================================================
# rexseek_fresh_install.sh
# Run this on any fresh Ubuntu machine to get RexSeek running.
# Assumes: NVIDIA driver installed, conda/miniforge installed.
#
# Usage:
#   chmod +x rexseek_fresh_install.sh
#   bash rexseek_fresh_install.sh
# =============================================================================

set -euo pipefail

RED='\033[0;31m'; GRN='\033[0;32m'; YEL='\033[1;33m'; CYN='\033[0;36m'; NC='\033[0m'
info() { echo -e "${CYN}▶ $*${NC}"; }
ok()   { echo -e "${GRN}✓ $*${NC}"; }
die()  { echo -e "${RED}✗ $*${NC}" >&2; exit 1; }

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR="$HOME/Documents/Projects/RexSeek"
CONDA_ENV="rexseek"
SITE_PACKAGES="$HOME/miniforge3/envs/${CONDA_ENV}/lib/python3.10/site-packages"

# Detect GPU arch automatically
detect_arch() {
    python -c "
import subprocess, re
out = subprocess.check_output(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader']).decode().strip()
cap = out.split('\n')[0].replace('.','')
# Map compute capability to TORCH_CUDA_ARCH_LIST value
mapping = {'75':'7.5','80':'8.0','86':'8.6','87':'8.7','89':'8.9','90':'9.0'}
print(mapping.get(cap, '8.6'))
" 2>/dev/null || echo "8.6"
}

info "Detecting GPU architecture..."
GPU_ARCH=$(detect_arch)
ok "GPU arch: sm_$(echo $GPU_ARCH | tr -d '.')  → TORCH_CUDA_ARCH_LIST=${GPU_ARCH}"

# ── Step 1: Create conda env ──────────────────────────────────────────────────
info "Creating conda environment '${CONDA_ENV}' with Python 3.10..."
conda create -n "${CONDA_ENV}" python=3.10 -y
ok "Conda env created"

# ── Step 2: Install packages ──────────────────────────────────────────────────
info "Installing packages..."

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

PYTHON="$HOME/miniforge3/envs/${CONDA_ENV}/bin/python"

$PYTHON -m pip install "setuptools<70"
$PYTHON -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
$PYTHON -m pip install "numpy==1.26.4"
$PYTHON -m pip install transformers==4.44.2 accelerate==1.5.2 timm==1.0.15 "safetensors==0.5.3" "Pillow==11.1.0"
$PYTHON -m pip install "supervision==0.25.1"
$PYTHON -m pip install "numpy==1.26.4" "opencv-python==4.8.1.78" --no-deps --force-reinstall
$PYTHON -m pip install "spacy==3.8.3"
$PYTHON -m spacy download en_core_web_sm
$PYTHON -m pip install open_clip_torch==2.31.0 pycocotools==2.0.8 deepspeed==0.16.4
$PYTHON -m pip install tabulate==0.9.0 termcolor==2.5.0 typer==0.15.2 shortuuid==1.0.13 huggingface_hub addict yapf

ok "Packages installed"

# ── Step 3: Clone repos ───────────────────────────────────────────────────────
info "Cloning repos..."
mkdir -p "$HOME/Documents/Projects"

if [ -d "${PROJECT_DIR}" ]; then
    ok "RexSeek already cloned"
else
    git clone https://github.com/IDEA-Research/RexSeek.git "${PROJECT_DIR}"
fi

if [ -d "${PROJECT_DIR}/demos/GroundingDINO" ]; then
    ok "GroundingDINO already cloned"
else
    git clone https://github.com/IDEA-Research/GroundingDINO.git "${PROJECT_DIR}/demos/GroundingDINO"
fi

# ── Step 4: Build GroundingDINO CUDA ops ─────────────────────────────────────
info "Building GroundingDINO CUDA extensions (arch=${GPU_ARCH})..."

export CUDA_HOME=/usr/local/cuda
export BUILD_WITH_CUDA=True
export TORCH_CUDA_ARCH_LIST="${GPU_ARCH}"
export PIP_USER=false
export LD_LIBRARY_PATH="${SITE_PACKAGES}/torch/lib:${LD_LIBRARY_PATH:-}"

cd "${PROJECT_DIR}/demos/GroundingDINO"

# Patch setup.py
$PYTHON -c "
import re
content = open('setup.py').read()
patched = re.sub(r'^(\s*)install_torch\(\)\s*$', r'\1# install_torch()  # patched', content, flags=re.MULTILINE)
open('setup.py', 'w').write(patched)
print('setup.py patched')
"

# Clean stale artifacts
rm -rf build/ dist/ groundingdino.egg-info/ 2>/dev/null || true
find groundingdino/ -name "_C*.so" -delete 2>/dev/null || true

# Build
$PYTHON setup.py build_ext --inplace 2>&1 | tail -5

# Verify
$PYTHON -c "import groundingdino._C; print('CUDA ops: OK')" || die "CUDA build failed"
ok "GroundingDINO CUDA ops built"

# Register .pth
echo "${PROJECT_DIR}/demos/GroundingDINO" > "${SITE_PACKAGES}/groundingdino.pth"
$PYTHON -c "import groundingdino; print('groundingdino:', groundingdino.__file__)"
ok ".pth registered"

# ── Step 5: Install RexSeek package ──────────────────────────────────────────
cd "${PROJECT_DIR}"
$PYTHON -m pip install -e . --no-deps
ok "RexSeek package installed"

# ── Step 6: Download GroundingDINO weights ────────────────────────────────────
GDINO_WEIGHTS="${PROJECT_DIR}/demos/GroundingDINO/weights/groundingdino_swint_ogc.pth"
if [ -f "${GDINO_WEIGHTS}" ]; then
    ok "GroundingDINO weights already present"
else
    info "Downloading GroundingDINO weights..."
    mkdir -p "${PROJECT_DIR}/demos/GroundingDINO/weights"
    wget -q --show-progress \
        https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
        -O "${GDINO_WEIGHTS}"
    ok "GroundingDINO weights downloaded"
fi

# ── Step 7: Download RexSeek-3B weights ──────────────────────────────────────
REXSEEK_WEIGHTS="${PROJECT_DIR}/weights/RexSeek-3B"
if [ -d "${REXSEEK_WEIGHTS}" ] && [ "$(ls -A ${REXSEEK_WEIGHTS} 2>/dev/null)" ]; then
    ok "RexSeek-3B weights already present"
else
    info "Downloading RexSeek-3B weights (~7.4GB, this will take a while)..."
    $PYTHON -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='IDEA-Research/RexSeek-3B', local_dir='${REXSEEK_WEIGHTS}')
print('Done')
"
    ok "RexSeek-3B weights downloaded"
fi

# ── Step 8: Apply patches ─────────────────────────────────────────────────────
info "Applying patches..."

$PYTHON - << 'PYEOF'
import os, re

# Patch 1: pre-import re to prevent sre_compile crash
for path in [
    f"{os.environ.get('PROJECT_DIR', '')}/demos/rexseek_grounding_dino_spacy.py",
    f"{os.environ.get('PROJECT_DIR', '')}/demos/rexseek_video.py",
]:
    if not os.path.exists(path):
        continue
    content = open(path).read()
    if not content.startswith("import re"):
        open(path, "w").write("import re\nimport sre_compile\n" + content)
        print(f"re-patch applied: {path}")

# Patch 2: person-anchor noun extraction
path = f"{os.environ.get('PROJECT_DIR', '')}/demos/rexseek_grounding_dino_spacy.py"
if os.path.exists(path):
    content = open(path).read()
    old = '''def spacy_noun_phrases(caption):
    """Extract noun phrases from a given text caption using spaCy.

    Args:
        caption (str): The input text caption to process.

    Returns:
        list[str]: A list of lowercase noun phrases extracted from the caption.
    """
    doc = nlp(caption)
    nouns = []
    for nounc in doc.noun_chunks:
        nouns.append(str(nounc).lower())
    return nouns'''
    new = '''def spacy_noun_phrases(caption):
    """For person queries, always returns ["person"] so GDINO only proposes
    person boxes. RexSeek handles the full description reasoning."""
    doc = nlp(caption)
    tokens = [t.text.lower() for t in doc]
    PERSON_WORDS = {"person", "man", "woman", "people", "human", "boy", "girl",
                    "child", "guy", "lady", "gentleman", "student", "worker"}
    for word in PERSON_WORDS:
        if word in tokens:
            return ["person"]
    nouns = [str(nounc).lower() for nounc in doc.noun_chunks]
    return nouns if nouns else ["person"]'''
    if old in content:
        open(path, "w").write(content.replace(old, new))
        print("person-anchor patch applied")
PYEOF

ok "Patches applied"

# ── Step 9: Add env vars to ~/.bashrc ─────────────────────────────────────────
info "Adding environment variables to ~/.bashrc..."

BASHRC_BLOCK="
# RexSeek environment (added by rexseek_fresh_install.sh)
export PIP_USER=false
export LD_LIBRARY_PATH=\$HOME/miniforge3/envs/rexseek/lib/python3.10/site-packages/torch/lib:\${LD_LIBRARY_PATH:-}
"

if ! grep -q "RexSeek environment" ~/.bashrc; then
    echo "${BASHRC_BLOCK}" >> ~/.bashrc
    ok "Added to ~/.bashrc"
else
    ok "~/.bashrc already has RexSeek vars"
fi

# ── Step 10: Final sanity check ───────────────────────────────────────────────
info "Running sanity check..."

$PYTHON -c "
import re, sre_compile
import torch, numpy as np, cv2, spacy, groundingdino
import groundingdino._C
assert int(np.__version__.split('.')[0]) < 2, 'numpy must be <2'
nlp = spacy.load('en_core_web_sm')
print('torch    :', torch.__version__)
print('numpy    :', np.__version__)
print('opencv   :', cv2.__version__)
print('CUDA     :', torch.cuda.is_available())
print('spacy    : OK')
print('gdino    :', groundingdino.__file__)
print('ALL CHECKS PASSED')
"

echo ""
echo -e "${GRN}============================================================${NC}"
echo -e "${GRN}  SETUP COMPLETE${NC}"
echo -e "${GRN}============================================================${NC}"
echo ""
echo "  Activate env : conda activate rexseek"
echo "  Static image : cd ${PROJECT_DIR}"
echo "                 CUDA_VISIBLE_DEVICES=0 python demos/rexseek_grounding_dino_spacy.py \\"
echo "                   --image demos/demo_images/demo1.jpg \\"
echo "                   --output /tmp/out.jpg \\"
echo "                   --referring \"person that is giving a proposal\""
echo ""
echo "  Video        : CUDA_VISIBLE_DEVICES=0 python demos/rexseek_video.py \\"
echo "                   --video /path/to/video.mp4 \\"
echo "                   --output /tmp/out.mp4 \\"
echo "                   --referring \"person wearing a red jacket\""
echo -e "${GRN}============================================================${NC}"
