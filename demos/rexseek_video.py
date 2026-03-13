import re  # pre-init before torch corrupts re state (CPython 3.10 bug)
import sre_compile
"""
rexseek_video.py — Run RexSeek + GroundingDINO on a video file

Usage:
  CUDA_VISIBLE_DEVICES=0 python demos/rexseek_video.py \
      --video /path/to/input.mp4 \
      --output /tmp/output.mp4 \
      --referring "person wearing a red jacket" \
      --frame-skip 1
"""
import argparse, sys, os, cv2, torch
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demos", "GroundingDINO"))

import groundingdino.datasets.transforms as T
import spacy
from groundingdino.util.inference import load_model as load_gdino, predict

from rexseek.builder import load_rexseek_model
from rexseek.tools import visualize_rexseek_output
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
    doc = nlp(text)
    nouns = [str(chunk).lower() for chunk in doc.noun_chunks]
    if not nouns:
        nouns = [t.text.lower() for t in doc if t.pos_ in ("NOUN", "PROPN")]
    return nouns if nouns else ["person"]

def run_gdino(pil_img, prompts, gdino_model, box_thr, text_thr):
    caption = ".".join(prompts)
    tensor = gdino_transform(pil_img)
    boxes, _, _ = predict(model=gdino_model, image=tensor, caption=caption,
                          box_threshold=box_thr, text_threshold=text_thr)
    boxes = boxes * torch.tensor([pil_img.width, pil_img.height, pil_img.width, pil_img.height])
    boxes = torch.cat((boxes[:, :2] - boxes[:, 2:4] / 2,
                       boxes[:, :2] + boxes[:, 2:4] / 2), dim=1)
    return boxes

def run_rexseek(pil_img, image_processor, tokenizer, rexseek_model, crop_size_raw, boxes, referring):
    question = f"Please detect {referring} in this image. Answer the question with object indexes."
    data = prepare_input_for_rexseek(pil_img, image_processor, tokenizer, boxes, question, crop_size_raw, TEMPLATE)
    input_ids      = data["input_ids"].to("cuda", non_blocking=True)
    pixel_values   = data["pixel_values"].to("cuda", dtype=torch.float16, non_blocking=True)
    pixel_values_aux = data["pixel_values_aux"].to("cuda", dtype=torch.float16, non_blocking=True)
    gt_boxes       = data["gt_boxes"].to(dtype=torch.float16, device="cuda")
    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        output_ids = rexseek_model.generate(
            input_ids, pixel_values=pixel_values,
            pixel_values_aux=pixel_values_aux, gt_boxes=gt_boxes,
            do_sample=False, max_new_tokens=512, temperature=0.0, top_p=None,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0].strip()

def parse_matched(answer, n_boxes):
    import re, json
    m = re.search(r'\[([0-9,\s]*)\]', answer)
    if m:
        try:
            return [int(x) for x in json.loads(f"[{m.group(1)}]")]
        except:
            pass
    nums = [int(x) for x in re.findall(r'\d+', answer) if int(x) < n_boxes]
    return nums

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--referring", required=True)
    p.add_argument("--gdino-config", default="demos/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
    p.add_argument("--gdino-weights", default="demos/GroundingDINO/weights/groundingdino_swint_ogc.pth")
    p.add_argument("--model-path", default="./weights/RexSeek-3B")
    p.add_argument("--box-threshold", type=float, default=0.25)
    p.add_argument("--text-threshold", type=float, default=0.25)
    p.add_argument("--frame-skip", type=int, default=1)
    p.add_argument("--skip-rexseek", action="store_true")
    args = p.parse_args()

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
        print("RexSeek ready.")

    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"Cannot open: {args.video}"
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps:.1f}fps  total={total}")

    out_fps = fps / max(args.frame_skip, 1)
    writer  = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % args.frame_skip != 0:
            continue

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes = run_gdino(pil_img, prompts, gdino, args.box_threshold, args.text_threshold)

        if rexseek_model is not None and len(boxes) > 0:
            answer = run_rexseek(pil_img, image_processor, tokenizer, rexseek_model,
                                 crop_size_raw, boxes, args.referring)
            matched = parse_matched(answer, len(boxes))
        else:
            matched = list(range(len(boxes)))

        # Draw
        vis_pil = visualize_rexseek_output(pil_img, input_boxes=boxes,
                                           prediction_text=answer if rexseek_model else str(list(range(len(boxes)))))
        vis = cv2.cvtColor(np.array(vis_pil), cv2.COLOR_RGB2BGR)

        # HUD
        cv2.rectangle(vis, (0,0), (vis.shape[1], 36), (20,20,20), -1)
        cv2.putText(vis, f"Referring: '{args.referring}'  boxes={len(boxes)}  matched={len(matched)}",
                    (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,255,200), 1)
        writer.write(vis)

        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total}  boxes={len(boxes)}  matched={len(matched)}")

    cap.release()
    writer.release()
    print(f"\nDone! Saved to: {args.output}")

if __name__ == "__main__":
    main()