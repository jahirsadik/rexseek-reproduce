# RexSeek + GroundingDINO Setup Guide
## Complete Reproducible Installation for RTX 4080 SUPER / CUDA 12.x / Ubuntu

---

## System Requirements

- Ubuntu 20.04 or 22.04
- NVIDIA GPU with CUDA 12.x (tested: RTX 4080 SUPER, sm_89)
- ~20GB disk space (weights + env)
- Miniforge3 / Conda installed

---

## Part 1: Conda Environment

```bash
conda create -n rexseek python=3.10 -y
conda activate rexseek
```

---

## Part 2: Install Packages — EXACT ORDER MATTERS

### 2.1 PyTorch first (must come before everything else)
```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Verify:
```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
# Expected: 2.5.1+cu121  CUDA: True
```

### 2.2 Pin setuptools (critical — newer versions drop pkg_resources which PyTorch needs)
```bash
pip install "setuptools<70"
```

### 2.3 Pin numpy (must stay < 2 — many packages will try to pull 2.x)
```bash
pip install "numpy==1.26.4"
```

### 2.4 Core packages one by one
```bash
pip install transformers==4.44.2
pip install accelerate==1.5.2
pip install timm==1.0.15
pip install safetensors==0.5.3
pip install Pillow==11.1.0
```

### 2.5 supervision — will pull numpy 2.x and bad opencv, fix immediately after
```bash
pip install supervision==0.25.1
pip install "numpy==1.26.4" "opencv-python==4.8.1.78" --no-deps --force-reinstall
```

Verify:
```bash
python -c "import numpy; import cv2; print('numpy:', numpy.__version__); print('cv2:', cv2.__version__)"
# Expected: numpy: 1.26.4   cv2: 4.8.1
```

### 2.6 spaCy + English model
```bash
pip install spacy==3.8.3
python -m spacy download en_core_web_sm
```

### 2.7 Remaining packages
```bash
pip install open_clip_torch==2.31.0
pip install pycocotools==2.0.8
pip install deepspeed==0.16.4
pip install tabulate==0.9.0 termcolor==2.5.0 typer==0.15.2 shortuuid==1.0.13 huggingface_hub
pip install addict yapf
```

---

## Part 3: Clone Repos

```bash
mkdir -p ~/Documents/Projects
cd ~/Documents/Projects
git clone https://github.com/IDEA-Research/RexSeek.git
cd RexSeek/demos
git clone https://github.com/IDEA-Research/GroundingDINO.git
```

---

## Part 4: Build GroundingDINO CUDA Extensions

This is the most fragile step. Only this method works reliably.

### 4.1 Set environment variables
```bash
export CUDA_HOME=/usr/local/cuda
export BUILD_WITH_CUDA=True
export TORCH_CUDA_ARCH_LIST="8.9"   # RTX 4080 SUPER (Ada Lovelace sm_89)
export PIP_USER=false
export LD_LIBRARY_PATH=/home/$USER/miniforge3/envs/rexseek/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
```

> **For other GPUs change TORCH_CUDA_ARCH_LIST:**
> - RTX 30xx (Ampere): `"8.6"`
> - RTX 20xx (Turing): `"7.5"`
> - Tesla V100: `"7.0"`
> - Tesla T4: `"7.5"`

### 4.2 Patch setup.py (remove broken subprocess pip call)
```bash
cd ~/Documents/Projects/RexSeek/demos/GroundingDINO

python -c "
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
```

### 4.3 Build
```bash
python setup.py build_ext --inplace 2>&1 | tail -5
# Last line must be: copying build/.../groundingdino/_C.cpython-310-x86_64-linux-gnu.so -> groundingdino
```

### 4.4 Verify
```bash
python -c "import groundingdino._C; print('CUDA ops OK')"
```

### 4.5 Register in site-packages (.pth file)
```bash
SITE_PACKAGES=~/miniforge3/envs/rexseek/lib/python3.10/site-packages
echo "/home/$USER/Documents/Projects/RexSeek/demos/GroundingDINO" > $SITE_PACKAGES/groundingdino.pth

# Verify it loads from the RIGHT place (not Grounded-SAM-2 or anywhere else)
python -c "import groundingdino; print(groundingdino.__file__)"
# Must show: .../RexSeek/demos/GroundingDINO/groundingdino/__init__.py
```

---

## Part 5: Install RexSeek Package
```bash
cd ~/Documents/Projects/RexSeek
pip install -e . --no-deps
```

---

## Part 6: Download Weights

### 6.1 GroundingDINO weights (~170MB)
```bash
mkdir -p ~/Documents/Projects/RexSeek/demos/GroundingDINO/weights
cd ~/Documents/Projects/RexSeek/demos/GroundingDINO/weights
wget -q --show-progress https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

### 6.2 RexSeek-3B weights (~7.4GB)
```bash
cd ~/Documents/Projects/RexSeek
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='IDEA-Research/RexSeek-3B', local_dir='./weights/RexSeek-3B')
print('Done!')
"
```

---

## Part 7: Fix Import Order Bug (CPython 3.10)

Add `import re` before torch loads in all scripts to prevent random `sre_compile` crashes:

```bash
for path in \
  ~/Documents/Projects/RexSeek/demos/rexseek_grounding_dino_spacy.py \
  ~/Documents/Projects/RexSeek/demos/rexseek_video.py; do
    python - << PYEOF
content = open('$path').read()
if not content.startswith('import re'):
    open('$path', 'w').write('import re\nimport sre_compile\n' + content)
    print(f'Patched $path')
else:
    print(f'Already patched $path')
PYEOF
done
```

---

## Part 8: Patch spaCy Noun Extraction (Person-Following Fix)

Without this fix, "person playing the guitar" sends both `["person", "guitar"]`
to GroundingDINO. If the guitar is hidden, detection fails entirely.
This patch makes GDINO only look for `"person"` boxes — RexSeek handles
the full description reasoning.

```bash
python - << 'EOF'
path = "/home/$USER/Documents/Projects/RexSeek/demos/rexseek_grounding_dino_spacy.py"
content = open(path).read()
old = """def spacy_noun_phrases(caption):
    \"\"\"Extract noun phrases from a given text caption using spaCy.

    Args:
        caption (str): The input text caption to process.

    Returns:
        list[str]: A list of lowercase noun phrases extracted from the caption.
    \"\"\"
    doc = nlp(caption)
    nouns = []
    for nounc in doc.noun_chunks:
        nouns.append(str(nounc).lower())
    return nouns"""
new = """def spacy_noun_phrases(caption):
    doc = nlp(caption)
    tokens = [t.text.lower() for t in doc]
    PERSON_WORDS = {"person", "man", "woman", "people", "human", "boy", "girl",
                    "child", "guy", "lady", "gentleman", "student", "worker"}
    for word in PERSON_WORDS:
        if word in tokens:
            return ["person"]
    nouns = [str(nounc).lower() for nounc in doc.noun_chunks]
    return nouns if nouns else ["person"]"""
open(path, 'w').write(content.replace(old, new))
print("Patched OK")
EOF
```

---

## Part 9: Full Sanity Check

```bash
cd ~/Documents/Projects/RexSeek
python -c "
import re, sre_compile
import torch, numpy as np, cv2, spacy, groundingdino
import groundingdino._C
print('torch    :', torch.__version__)
print('numpy    :', np.__version__)
print('opencv   :', cv2.__version__)
print('CUDA     :', torch.cuda.is_available())
print('CUDA ops : OK')
assert int(np.__version__.split('.')[0]) < 2, 'numpy must be < 2!'
nlp = spacy.load('en_core_web_sm')
print('spacy    : OK')
print('ALL CHECKS PASSED')
"
```

---

## Part 10: Run

### Static image
```bash
cd ~/Documents/Projects/RexSeek
CUDA_VISIBLE_DEVICES=0 python demos/rexseek_grounding_dino_spacy.py \
  --image demos/demo_images/demo1.jpg \
  --output /tmp/test_out.jpg \
  --referring "person that is giving a proposal" \
  --text-threshold 0.25 \
  --box-threshold 0.25
```

### Video
```bash
CUDA_VISIBLE_DEVICES=0 python demos/rexseek_video.py \
  --video /path/to/video.mp4 \
  --output /tmp/output.mp4 \
  --referring "person wearing a yellow jacket" \
  --box-threshold 0.35 \
  --text-threshold 0.35 \
  --frame-skip 1
```

---

## Threshold Tuning Reference

| Situation | Recommendation |
|---|---|
| Too many false boxes | Raise `--box-threshold` to 0.40–0.50 |
| Missing the target person | Lower `--box-threshold` to 0.20–0.25 |
| Slow on long video | Use `--frame-skip 2` or `3` |
| Just testing thresholds | Add `--skip-rexseek` (10x faster) |
| Complex description failing | Lower thresholds, let more proposals through for RexSeek |

---

## Known Issues and Fixes

| Error | Cause | Fix |
|---|---|---|
| `sre_compile TypeError` | CPython 3.10 re module race condition on import | Re-run. Add `import re` at top of script |
| `numpy >= 2` after any pip install | supervision/matplotlib pull numpy 2.x | `pip install "numpy==1.26.4" --force-reinstall` |
| `groundingdino loads from Grounded-SAM-2` | Wrong .pth file | Rewrite groundingdino.pth (Part 4.5) |
| `libc10.so not found` | LD_LIBRARY_PATH not set | `export LD_LIBRARY_PATH=.../torch/lib:$LD_LIBRARY_PATH` |
| CLIP cache corrupted | Partial/failed download | `rm -rf ~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14-336` |
| `UnboundLocalError: b` in transformers | transformers >= 4.46 bug on Python 3.10 | Use `transformers==4.44.2` |
| `No module named rexseek` | Package not installed | `pip install -e . --no-deps` from RexSeek root |
