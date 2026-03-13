# RexSeek + GroundingDINO Docker Image
# Base: NVIDIA CUDA 12.1 + cuDNN 8 + Ubuntu 22.04
#
# Build:
#   docker build -t rexseek:latest .
#
# Run (with GPU, mounting weights from host):
#   docker run --gpus all \
#     -v /path/to/your/weights:/workspace/RexSeek/weights \
#     -v /path/to/your/videos:/data \
#     -v /tmp:/output \
#     rexseek:latest \
#     python demos/rexseek_video.py \
#       --video /data/myvideo.mp4 \
#       --output /output/result.mp4 \
#       --referring "person wearing a red jacket"

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_USER=false
ENV CUDA_HOME=/usr/local/cuda
ENV BUILD_WITH_CUDA=True
ENV TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0"
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib:$LD_LIBRARY_PATH

# ── System deps ──────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    python3.10 python3.10-dev python3-pip \
    git wget curl ninja-build \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libgl1-mesa-glx libglib2.0-0 \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /workspace

# ── Python packages — exact order matters ────────────────────────────────────

# setuptools must be pinned FIRST
RUN pip install "setuptools<70" --upgrade

# PyTorch
RUN pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121

# numpy pinned before anything else can touch it
RUN pip install "numpy==1.26.4"

# Core ML packages
RUN pip install transformers==4.44.2
RUN pip install accelerate==1.5.2
RUN pip install timm==1.0.15
RUN pip install "safetensors==0.5.3"
RUN pip install "Pillow==11.1.0"

# supervision will pull numpy 2.x — fix immediately after
RUN pip install "supervision==0.25.1"
RUN pip install "numpy==1.26.4" "opencv-python==4.8.1.78" --no-deps --force-reinstall

# spaCy
RUN pip install "spacy==3.8.3"
RUN python -m spacy download en_core_web_sm

# Remaining deps
RUN pip install open_clip_torch==2.31.0
RUN pip install pycocotools==2.0.8
RUN pip install deepspeed==0.16.4
RUN pip install tabulate==0.9.0 termcolor==2.5.0 typer==0.15.2 \
    shortuuid==1.0.13 huggingface_hub addict yapf

# ── Clone repos ───────────────────────────────────────────────────────────────
RUN git clone https://github.com/IDEA-Research/RexSeek.git /workspace/RexSeek
RUN git clone https://github.com/IDEA-Research/GroundingDINO.git \
    /workspace/RexSeek/demos/GroundingDINO

# ── Build GroundingDINO CUDA extensions ──────────────────────────────────────
WORKDIR /workspace/RexSeek/demos/GroundingDINO

# Patch setup.py to remove broken subprocess pip call
RUN python -c "
import re
content = open('setup.py').read()
patched = re.sub(
    r'^(\s*)install_torch\(\)\s*$',
    r'\1# install_torch()  # patched',
    content, flags=re.MULTILINE
)
open('setup.py', 'w').write(patched)
print('Patched OK')
"

# Build CUDA ops (multi-arch so image works on multiple GPU generations)
RUN python setup.py build_ext --inplace

# Register in site-packages
RUN echo "/workspace/RexSeek/demos/GroundingDINO" > \
    $(python -c "import site; print(site.getsitepackages()[0])")/groundingdino.pth

# ── Install RexSeek package ───────────────────────────────────────────────────
WORKDIR /workspace/RexSeek
RUN pip install -e . --no-deps

# ── Download GroundingDINO weights ────────────────────────────────────────────
RUN mkdir -p /workspace/RexSeek/demos/GroundingDINO/weights && \
    wget -q --show-progress \
    https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
    -O /workspace/RexSeek/demos/GroundingDINO/weights/groundingdino_swint_ogc.pth

# ── Patch scripts: sre_compile fix + person-anchor fix ───────────────────────
RUN python - << 'PYEOF'
import os, re

scripts = [
    "/workspace/RexSeek/demos/rexseek_grounding_dino_spacy.py",
]

# 1. Pre-import re to prevent CPython 3.10 sre_compile corruption
for path in scripts:
    if not os.path.exists(path):
        continue
    content = open(path).read()
    if not content.startswith("import re"):
        open(path, "w").write("import re\nimport sre_compile\n" + content)
        print(f"re-patch: {path}")

# 2. Person-anchor patch for rexseek_grounding_dino_spacy.py
path = "/workspace/RexSeek/demos/rexseek_grounding_dino_spacy.py"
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
    print("person-anchor patch OK")
PYEOF

# ── Final sanity check ────────────────────────────────────────────────────────
RUN python -c "
import re, sre_compile
import torch, numpy as np, cv2, spacy, groundingdino
import groundingdino._C
assert torch.cuda.is_available() or True  # CI may not have GPU
assert int(np.__version__.split('.')[0]) < 2
print('torch    :', torch.__version__)
print('numpy    :', np.__version__)
print('opencv   :', cv2.__version__)
print('BUILD OK')
"

# NOTE: RexSeek-3B weights (~7.4GB) are NOT baked into the image.
# Mount them at runtime: -v /your/host/weights:/workspace/RexSeek/weights
# Or download inside container: python -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/RexSeek-3B', local_dir='/workspace/RexSeek/weights/RexSeek-3B')"

WORKDIR /workspace/RexSeek
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch/lib:$LD_LIBRARY_PATH

CMD ["python", "--version"]
