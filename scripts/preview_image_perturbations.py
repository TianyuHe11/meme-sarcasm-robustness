#!/usr/bin/env python3
"""Preview the proposed validation-image perturbations without loading model weights.

From the repository root, with MEMOTION_DATA_DIR set:
    python scripts/preview_image_perturbations.py

Writes outputs/image_robustness_previews/<timestamp>/preview.png (git-ignored).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]),
                    help='Repository checkout; default: this checkout')
    ap.add_argument('--data', default=None,
                    help='Dataset root with train/ validation/ test/; default: MEMOTION_DATA_DIR')
    ap.add_argument('--samples', type=int, default=6)
    ap.add_argument('--perturbation-seed', type=int, default=2026)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if not 1 <= args.samples <= 32:
        ap.error('--samples must be between 1 and 32')
    repo = Path(args.repo).expanduser().resolve()
    sys.path.insert(0, str(repo))
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from transformers import CLIPProcessor
    from src.common.data import get_data_dir, load_split, load_image
    from src.image.visual_perturbations import (CONDITIONS, PROTOCOL_VERSION, prepare_pixels, apply_condition)
    data = get_data_dir(str(Path(args.data).expanduser()) if args.data else None).resolve()
    cfg = json.loads((repo/'configs/image_baseline.json').read_text())
    frame = load_split('validation', str(data))
    if len(frame) != 699 or not frame.sample_id.is_unique:
        raise ValueError('Expected the complete 699-sample validation split')
    def rank(sample_id):
        return hashlib.sha256(f'preview|{args.perturbation_seed}|{sample_id}'.encode()).hexdigest()
    # Balanced visual inspection examples; this selection does not affect evaluation.
    choices = []
    for label, count in [(0, (args.samples+1)//2), (1, args.samples//2)]:
        group = frame[frame.sarcasm_binary == label]
        choices.extend(sorted(group.to_dict('records'), key=lambda r:rank(r['sample_id']))[:count])
    images = [load_image(r['image_abspath']) for r in choices]
    ids = [str(r['sample_id']) for r in choices]
    if any(sid in ('', '.', '..') or '/' in sid or '\\' in sid for sid in ids):
        raise ValueError('Sample IDs must be safe, single-component filenames')
    processor = CLIPProcessor.from_pretrained(cfg['clip_model_id'], revision=cfg['clip_revision'])
    clean, rgb, mean, std = prepare_pixels(processor, images)
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = Path(args.out).resolve() if args.out else repo/'outputs'/'image_robustness_previews'/stamp
    out.mkdir(parents=True, exist_ok=False)
    (out/'samples').mkdir()
    width, height, label_width, header_height = 224, 224, 180, 90
    sheet = Image.new('RGB', (label_width+width*len(CONDITIONS),header_height+(height+30)*len(choices)), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    draw.text((12,10), 'PROPOSED PROTOCOL - review with multimodal group before formal comparison', font=font, fill='black')
    draw.text((12,34), 'Official CLIP resize/center crop -> 224x224 RGB -> perturbation -> normalization', font=small, fill='black')
    records = []
    for column, condition in enumerate(CONDITIONS):
        pixels, details = apply_condition(rgb, ids, condition, args.perturbation_seed)
        draw.text((label_width+width*column+6,64), condition['name'], font=small, fill='black')
        for row, (sample, detail) in enumerate(zip(choices,details)):
            array = (pixels[row].clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).cpu().numpy()
            image = Image.fromarray(array, 'RGB')
            filename = f"{sample['sample_id']}__{condition['name']}.png"
            image.save(out/'samples'/filename)
            y=header_height+row*(height+30)
            sheet.paste(image, (label_width+column*width,y))
            detail=dict(detail, true_label=int(sample['sarcasm_binary']),
                        original_width=images[row].width, original_height=images[row].height,
                        preview_file='samples/'+filename)
            records.append(detail)
    for row,sample in enumerate(choices):
        y=header_height+row*(height+30)
        draw.text((8,y+12), str(sample['sample_id']),font=small,fill='black')
        draw.text((8,y+36), f"true class: {sample['sarcasm_binary']}",font=small,fill='black')
        draw.text((8,y+60), f'original: {images[row].width}x{images[row].height}',font=small,fill='black')
    sheet.save(out/'preview.png')
    (out/'sample_metadata.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    manifest=dict(protocol_version=PROTOCOL_VERSION, status='Proposed parameters; team confirmation pending',
                  split='validation', sample_ids=ids, perturbation_seed=args.perturbation_seed,
                  conditions=CONDITIONS, processor=processor.image_processor.to_dict(),
                  stage='After official CLIP resize/center crop to224, before normalization; clean uses official original tensor',
                  tensor_note='Float32 RGB in [0,1]; preview PNGs rounded to uint8 for inspection only',
                  source_sha256={r['sample_id']:hashlib.sha256(Path(r['image_abspath']).read_bytes()).hexdigest() for r in choices})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (out/'review_checklist.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['sample_id','RGB_and_crop_ok','blur_strength_increases','mask_area_and_location_ok','gray_is_uniform','embedded_text_affected','notes'])
        for sample in ids:
            writer.writerow([sample,'','','','','',''])
    print(f'Preview ready: {out/"preview.png"}')
    print('Review the samples and agree on the protocol with the multimodal group before comparing models.')
    print('No model training or validation predictions were run.')


if __name__ == '__main__':
    main()
