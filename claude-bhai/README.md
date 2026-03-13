# RexSeek Deployment Package

Three options depending on your situation:

---

## Option A — Fresh Ubuntu Machine (Recommended for lab/desktop)

Copy `rexseek_fresh_install.sh` to the machine and run:

```bash
chmod +x rexseek_fresh_install.sh
bash rexseek_fresh_install.sh
```

**Prerequisites:**
- NVIDIA driver installed (`nvidia-smi` works)
- Miniforge3 installed at `~/miniforge3`
- CUDA toolkit at `/usr/local/cuda`

The script auto-detects your GPU architecture, installs everything, downloads weights, and applies all patches.

---

## Option B — Docker (Recommended for reproducibility across machines)

### Build the image
```bash
docker build -t rexseek:latest .
```

The build bakes in all packages and GroundingDINO CUDA ops.
It does NOT bake in the 7.4GB RexSeek-3B weights (too large for an image).

### First time: download weights to host
```bash
mkdir -p weights
docker run --gpus all -v $(pwd)/weights:/workspace/RexSeek/weights rexseek:latest \
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('IDEA-Research/RexSeek-3B', local_dir='/workspace/RexSeek/weights/RexSeek-3B')
"
```

### Run on a video
```bash
mkdir -p data outputs

# Copy your video into data/
cp /path/to/your/video.mp4 data/

docker compose run --rm rexseek \
  python demos/rexseek_video.py \
    --video /data/video.mp4 \
    --output /output/result.mp4 \
    --referring "person wearing a red jacket" \
    --box-threshold 0.35 \
    --text-threshold 0.35
```

### Run on a static image
```bash
docker compose run --rm rexseek \
  python demos/rexseek_grounding_dino_spacy.py \
    --image /data/myimage.jpg \
    --output /output/result.jpg \
    --referring "person on the phone"
```

---

## Option C — Export conda env (lightweight, same machine family)

On your working machine:
```bash
conda activate rexseek
conda env export > rexseek_env.yml
```

On another machine with same GPU arch:
```bash
conda env create -f rexseek_env.yml
conda activate rexseek
# Then still need to: build GroundingDINO CUDA ops (Part 4 of the guide)
# and register .pth file (Part 4.5)
```

> **Note:** conda env export does NOT capture the GroundingDINO compiled `.so` file.
> You still need to rebuild it on each new machine (Part 4 of the guide).
> The `rexseek_fresh_install.sh` script handles this automatically.

---

## Transferring weights between machines

The weights are large (~7.5GB total) — use rsync:

```bash
# From working machine to new machine:
rsync -avz --progress \
  ~/Documents/Projects/RexSeek/weights/RexSeek-3B \
  user@newmachine:/home/user/Documents/Projects/RexSeek/weights/

rsync -avz --progress \
  ~/Documents/Projects/RexSeek/demos/GroundingDINO/weights/ \
  user@newmachine:/home/user/Documents/Projects/RexSeek/demos/GroundingDINO/weights/
```

Or with Docker, mount a shared NFS/network drive as the weights volume.

---

## File contents

| File | Purpose |
|---|---|
| `rexseek_guide.md` | Full manual step-by-step setup guide |
| `rexseek_fresh_install.sh` | Automated installer for fresh Ubuntu machines |
| `Dockerfile` | Docker image definition |
| `docker-compose.yml` | Docker compose for easy run commands |
| `README.md` | This file |
