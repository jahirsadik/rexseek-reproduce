# Reproduction of RexSeek



Sharing the reproduction procedure for rexseek that worked for me:

### Steps for installation of python modules:

- conda create -n rexseek python=3.10.11 -c conda-forge -y

- conda activate rexseek
  
  - python --version # Must show: Python 3.10.11

- python -m pip install "pip<26"

- pip install uv

- uv pip install "setuptools<70"

- uv pip install "numpy==1.26.4"

- uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

- uv pip install transformers==4.44.2 accelerate==1.5.2 timm==1.0.15 "safetensors==0.5.3" "Pillow==11.1.0"

- uv pip install "supervision==0.25.1"

- uv pip install "numpy==1.26.4" "opencv-python==4.8.1.78" --no-deps --reinstall-package numpy --reinstall-package opencv-python

- uv pip install "spacy==3.8.3"

- python -m spacy download en_core_web_sm

- uv pip install open_clip_torch==2.31.0 pycocotools==2.0.8 deepspeed==0.16.4

- uv pip install tabulate==0.9.0 termcolor==2.5.0 typer==0.15.2 shortuuid==1.0.13 huggingface_hub addict yapf



Then we have to export some things:

```bash
export CUDA_HOME=/usr/local/cuda
export BUILD_WITH_CUDA=True
export TORCH_CUDA_ARCH_LIST="8.9"
export PIP_USER=false
export LD_LIBRARY_PATH=$HOME/miniforge3/envs/rexseek/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
```

- cd ~/Documents/Projects/RexSeek/demos/GroundingDINO

- rm -rf build/ dist/ groundingdino.egg-info/ 2>/dev/null || true

- find groundingdino/ -name "_C*.so" -delete 2>/dev/null || true

- python setup.py build_ext --inplace 2>&1 | tail -5

- python -c "import groundingdino._C; print('CUDA ops OK')"

- SITE_PACKAGES=$HOME/miniforge3/envs/rexseek/lib/python3.10/site-packages

- `echo "$HOME/Documents/Projects/RexSeek/demos/GroundingDINO" > $SITE_PACKAGES/groundingdino.pth`

- python -c "import groundingdino; print(groundingdino.__file__)"

- cd ~/Documents/Projects/RexSeek

- uv pip install -e . --no-deps



Then we have to apply some patches:

```bash
# Reset script to clean state with just re prewarm
python - << 'EOF'
import os, re
path = os.path.expanduser("~/Documents/Projects/RexSeek/demos/rexseek_grounding_dino_spacy.py")
content = open(path).read()
# Strip all previously injected headers
lines = content.split('\n')
start = 0
for i, line in enumerate(lines):
    stripped = line.strip()
    if stripped and not any(stripped.startswith(p) for p in (
        'import sys', 'import types', 'import re', 'import sre',
        'import collections', 'import configparser', 'import textwrap',
        'import enum', 'import importlib', '_ds', 'sys.modules', '#'
    )):
        start = i
        break
clean = '\n'.join(lines[start:])
header = 'import re\nimport sre_compile\n\n'
open(path, 'w').write(header + clean)
print("Script reset OK, starts with:", lines[start][:60])
EOF

# Person-anchor patch
python - << 'EOF'
import os
path = os.path.expanduser("~/Documents/Projects/RexSeek/demos/rexseek_grounding_dino_spacy.py")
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
    open(path, 'w').write(content.replace(old, new))
    print("Person-anchor patch: OK")
else:
    print("Pattern not found - may already be patched")
EOF
```

- cd ~/Documents/Projects/RexSeek

- Now we can run using command:
  `CUDA_VISIBLE_DEVICES=0 python demos/rexseek_grounding_dino_spacy.py \ --image demos/demo_images/demo1.jpg \ --output /home/jahirsadikmonon/Documents/Projects/RexSeek/outputs/test_out.jpg \ --referring "person that is giving a proposal" \ --box-threshold 0.25 \ --text-threshold 0.25`
