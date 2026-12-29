"""Run Qwen2.5-VL on every (image, command, condition) and save the predicted boxes.

Run on the GPU machine:
    python run_pilot.py --model Qwen/Qwen2.5-VL-7B-Instruct
Inputs:  photos/, commands_variants.csv
Output:  predictions.csv (raw model output kept for every call; reruns skip finished rows)

Design: the instruction is always in English and only the command changes,
so differences come from the command's language, not from the instruction.
"""
import argparse
import csv
import json
import os
import re
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = ('A person gives this command to a robot: "{command}". '
          "Locate the single object the command refers to and output its "
          'bounding box in JSON as {{"bbox_2d": [x1, y1, x2, y2]}}. Output only the JSON.')


def parse_box(text):
    """Return [x1, y1, x2, y2] from the model output, or None if it does not parse."""
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
                  r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return [float(v) for v in m.groups()] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--photos", default="photos")
    ap.add_argument("--commands", default="commands_variants.csv")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {(r["id"], r["condition"], r["model"]) for r in csv.DictReader(f)}

    with open(args.commands, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = ["id", "image", "target", "condition", "command", "model",
              "raw_output", "x1", "y1", "x2", "y2", "seconds"]
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        for i, r in enumerate(rows):
            if (r["id"], r["condition"], args.model) in done:
                continue
            image = Image.open(os.path.join(args.photos, r["image"])).convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT.format(command=r["command"])}]}]
            text = processor.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            raw = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:],
                                         skip_special_tokens=True)[0]
            secs = round(time.time() - t0, 2)

            # Qwen2.5-VL returns pixels of the RESIZED image; rescale to the original.
            _, gh, gw = inputs["image_grid_thw"][0].tolist()
            sx, sy = image.width / (gw * 14), image.height / (gh * 14)
            box = parse_box(raw)
            if box:
                box = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            w.writerow({**{k: r[k] for k in ["id", "image", "target", "condition", "command"]},
                        "model": args.model, "raw_output": raw.strip(),
                        **dict(zip(["x1", "y1", "x2", "y2"], box or ["", "", "", ""])),
                        "seconds": secs})
            f.flush()
            print(f"[{i + 1}/{len(rows)}] {r['condition']:10s} {secs:5.1f}s {raw.strip()[:60]}")


if __name__ == "__main__":
    main()
