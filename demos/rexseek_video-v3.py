"""
rexseek_video.py — RexSeek + GroundingDINO video pipeline with confidence scores

Usage:
  CUDA_VISIBLE_DEVICES=0 python demos/rexseek_video.py \
      --video /path/to/input.mp4 \
      --output /tmp/output.mp4 \
      --referring "person wearing a yellow jacket" \
      --box-threshold 0.35 \
      --text-threshold 0.35 \
      --frame-skip 1
"""

### Patch to fix random blob errors ###
import os
for path in [
    "/home/jahirsadikmonon/Documents/Projects/RexSeek/demos/rexseek_video.py",
    "/home/jahirsadikmonon/Documents/Projects/RexSeek/demos/rexseek_grounding_dino_spacy.py",
]:
    content = open(path).read()
    if content.startswith("import re  # pre-init"):
        print(f"Already patched: {path}")
        continue
    content = "import re  # pre-init before torch corrupts re state (CPython 3.10 bug)\nimport sre_compile\n" + content
    open(path, 'w').write(content)
    print(f"Patched: {path}")
### Patch to fix random blob errors ###


import argparse, sys, os, cv2, torch, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demos", "GroundingDINO"))

import groundingdino.datasets.transforms as T
import spacy
from groundingdino.util.inference import load_model as load_gdino, predict

from rexseek.builder import load_rexseek_model
from rexseek.utils.inference_utils import modify_processor_resolution, prepare_input_for_rexseek

TEMPLATE = dict(
    SYSTEM="<|im_start|>system\n{system}<|im_end|>\n",
    INSTRUCTION="<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
    SUFFIX="<|im_end|>",
    SUFFIX_AS_EOS=True,
    SEP="\n",
    STOP_WORDS=["<|im_end|>", "<|endoftext|>"],
)

def gdino_transform(pil_img):
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    t, _ = transform(pil_img, None)
    return t

def extract_nouns(nlp, text):
    # For person-following: always use "person" as the GDINO prompt.
    # GDINO is just a box proposer — let RexSeek handle the full description.
    # This prevents missed detections when accessories (guitar, phone, bag)
    # are briefly hidden or not detected by GDINO.
    doc = nlp(text)
    tokens = [t.text.lower() for t in doc]
    PERSON_WORDS = {"person", "man", "woman", "people", "human", "boy", "girl",
                    "child", "guy", "lady", "gentleman", "student", "worker"}
    for word in PERSON_WORDS:
        if word in tokens:
            return ["person"]
    # fallback: use all nouns (for non-person queries like "red car")
    nouns = [str(chunk).lower() for chunk in doc.noun_chunks]
    if not nouns:
        nouns = [t.text.lower() for t in doc if t.pos_ in ("NOUN", "PROPN")]
    return nouns if nouns else ["person"]

def run_gdino(pil_img, prompts, gdino_model, box_thr, text_thr):
    caption = ".".join(prompts)
    tensor = gdino_transform(pil_img)
    boxes, logits, _ = predict(
        model=gdino_model, image=tensor, caption=caption,
        box_threshold=box_thr, text_threshold=text_thr,
    )
    # convert cx,cy,w,h normalised -> x1,y1,x2,y2 pixels
    boxes = boxes * torch.tensor([pil_img.width, pil_img.height, pil_img.width, pil_img.height])
    boxes = torch.cat((boxes[:, :2] - boxes[:, 2:4] / 2,
                       boxes[:, :2] + boxes[:, 2:4] / 2), dim=1)
    return boxes, logits  # logits = per-box gdino confidence [0,1]

def run_rexseek(pil_img, image_processor, tokenizer, rexseek_model, crop_size_raw, boxes, referring):
    question = f"Which of these objects is a {referring}? If none of them match exactly, return an empty list []."
    data = prepare_input_for_rexseek(
        pil_img, image_processor, tokenizer, boxes, question, crop_size_raw, TEMPLATE
    )
    input_ids        = data["input_ids"].to("cuda", non_blocking=True)
    pixel_values     = data["pixel_values"].to("cuda", dtype=torch.float16, non_blocking=True)
    pixel_values_aux = data["pixel_values_aux"].to("cuda", dtype=torch.float16, non_blocking=True)
    gt_boxes         = data["gt_boxes"].to(dtype=torch.float16, device="cuda")
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        output_ids = rexseek_model.generate(
            input_ids,
            pixel_values=pixel_values,
            pixel_values_aux=pixel_values_aux,
            gt_boxes=gt_boxes,
            do_sample=False,
            max_new_tokens=512,
            temperature=0.0,
            top_p=None,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0].strip()

def parse_matched(answer, n_boxes):
    m = re.search(r'\[([0-9,\s]*)\]', answer)
    if m:
        try:
            import json
            return [int(x) for x in json.loads(f"[{m.group(1)}]") if int(x) < n_boxes]
        except Exception:
            pass
    return [int(x) for x in re.findall(r'\d+', answer) if int(x) < n_boxes]

def draw_boxes_cv2(frame, boxes, logits, matched_indices, referring):
    """Draw boxes directly with OpenCV, showing confidence scores."""
    out = frame.copy()
    h, w = out.shape[:2]

    for i, (box, conf) in enumerate(zip(boxes, logits)):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        # clamp to frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)

        is_match = i in matched_indices
        color = (0, 220, 60) if is_match else (80, 80, 80)
        thick = 3 if is_match else 1

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

        label = f"{'MATCH ' if is_match else ''}#{i}  gdino:{conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        # label background
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), font, scale, (0, 0, 0), 1, cv2.LINE_AA)

    # HUD bar
    cv2.rectangle(out, (0, 0), (w, 38), (15, 15, 15), -1)
    hud = (f"Referring: '{referring}'  |  "
           f"proposals: {len(boxes)}  |  matched: {len(matched_indices)}  |  "
           f"box_thr shown on each box")
    cv2.putText(out, hud, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 180), 1, cv2.LINE_AA)
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",         required=True)
    p.add_argument("--output",        required=True)
    p.add_argument("--referring",     required=True)
    p.add_argument("--gdino-config",  default="demos/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--gdino-weights", default="demos/GroundingDINO/weights/groundingdino_swint_ogc.pth")
    p.add_argument("--model-path",    default="./weights/RexSeek-3B")
    p.add_argument("--box-threshold", type=float, default=0.35,
                   help="GroundingDINO box confidence threshold. Higher = fewer but more confident proposals.")
    p.add_argument("--text-threshold",type=float, default=0.35,
                   help="GroundingDINO text similarity threshold.")
    p.add_argument("--frame-skip",    type=int,   default=1)
    p.add_argument("--skip-rexseek",  action="store_true",
                   help="Skip RexSeek, show all GroundingDINO proposals (fast, good for threshold tuning)")
    args = p.parse_args()

    print(f"\nThresholds: box={args.box_threshold}  text={args.text_threshold}")
    print("Tip: raise --box-threshold / --text-threshold (e.g. 0.40) to reduce false proposals\n")

    print("Loading spaCy...")
    nlp = spacy.load("en_core_web_sm")
    prompts = extract_nouns(nlp, args.referring)
    print(f"Referring    : '{args.referring}'")
    print(f"GDINO prompt : {prompts}")

    print("Loading GroundingDINO...")
    gdino = load_gdino(args.gdino_config, args.gdino_weights).to("cuda").eval()

    tokenizer = rexseek_model = image_processor = crop_size_raw = None
    if not args.skip_rexseek:
        print(f"Loading RexSeek from {args.model_path}...")
        tokenizer, rexseek_model, image_processor, _ = load_rexseek_model(args.model_path)
        image_processor, crop_size_raw = modify_processor_resolution(image_processor)
        rexseek_model.eval()
        print("RexSeek ready.\n")

    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"Cannot open: {args.video}"
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps:.1f}fps  total frames={total}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_fps = fps / max(args.frame_skip, 1)
    writer  = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))

    frame_idx = 0
    answer = ""
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % args.frame_skip != 0:
            continue

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes, logits = run_gdino(pil_img, prompts, gdino, args.box_threshold, args.text_threshold)
        logits_list = logits.cpu().numpy().tolist()

        matched = list(range(len(boxes)))  # default: show all

        if rexseek_model is not None and len(boxes) > 0:
            answer = run_rexseek(pil_img, image_processor, tokenizer,
                                 rexseek_model, crop_size_raw, boxes, args.referring)
            matched = parse_matched(answer, len(boxes))

        boxes_list = boxes.cpu().numpy().tolist()
        vis = draw_boxes_cv2(frame, boxes_list, logits_list, matched, args.referring)
        writer.write(vis)

        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total}  proposals={len(boxes)}  matched={len(matched)}"
                  + (f"  answer='{answer[:60]}'" if answer else ""))

    cap.release()
    writer.release()
    print(f"\nDone! Saved to: {args.output}")

if __name__ == "__main__":
    main()