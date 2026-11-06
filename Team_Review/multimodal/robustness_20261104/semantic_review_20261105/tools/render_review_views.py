"""Render viewing aids for the semantic review (read-only on the dataset; for human/AI viewing only, never for metrics).

Per sample (file names use the anonymous review_key, no sample ID or label):
  <key>_full.png         the RGB-converted original (repo src/data/preprocess.py:to_rgb semantics), scaled to fit
                         1000x1000, with the CLIP center-crop region outlined in green
  <key>_model_views.png  left: the 224x224 CLIP resize+center-crop view (processor_config.json: shortest_edge=224,
                         bicubic, center crop 224); right: the same view with the occlusion_25 block copied from
                         assets/image_visual_handoff/condition_metadata/occlusion_25.jsonl (bbox, full rows, partial row).
                         Both shown at 2x with nearest-neighbour so the real 224-pixel resolution stays visible.
Geometry follows transformers' CLIP rules (new_long = int(224 * long / short); crop offsets (size - 224) // 2). Pixels are
resampled with PIL and may differ slightly from the processor tensor; the crop region and occlusion box are exact.
Usage: python -I -X utf8 render_review_views.py --review-set <manifest/review_set_private.csv> --data <dataset root>
       --out <semantic_review/views> (must not exist)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
GRAY = (128, 128, 128)


def to_rgb(im: Image.Image) -> Image.Image:
    if im.mode == 'P':
        im = im.convert('RGBA')
    return im.convert('RGB')


def clip_geometry(width: int, height: int):
    short, long = (width, height) if width <= height else (height, width)
    new_long = int(224 * long / short)
    new_w, new_h = (224, new_long) if width <= height else (new_long, 224)
    left, top = (new_w - 224) // 2, (new_h - 224) // 2
    return new_w, new_h, left, top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    geometry = {}
    for row in rows:
        with Image.open(args.data / row['image_relpath']) as raw:
            im = to_rgb(raw)
        w, h = im.size
        if (w, h) != (int(row['original_width']), int(row['original_height'])):
            raise ValueError(f"size mismatch for {row['review_key']}")
        new_w, new_h, left, top = clip_geometry(w, h)
        crop = im.resize((new_w, new_h), Image.BICUBIC).crop((left, top, left + 224, top + 224))
        occluded = crop.copy()
        bx, by, bw, bh = json.loads(row['occ25_bbox'])
        full_rows, partial = int(row['occ25_full_rows']), int(row['occ25_partial_row_pixels'])
        draw = ImageDraw.Draw(occluded)
        draw.rectangle([bx, by, bx + bw - 1, by + full_rows - 1], fill=GRAY)
        if partial:
            draw.rectangle([bx, by + full_rows, bx + partial - 1, by + full_rows], fill=GRAY)
        panel = Image.new('RGB', (448 * 2 + 16, 448 + 28), (255, 255, 255))
        ImageDraw.Draw(panel).text((8, 8), 'CLIP input view (224x224 center crop, shown 2x)', fill=(0, 0, 0))
        ImageDraw.Draw(panel).text((448 + 24, 8), 'occlusion_25 (gray block = masked pixels), shown 2x', fill=(0, 0, 0))
        panel.paste(crop.resize((448, 448), Image.NEAREST), (0, 28))
        panel.paste(occluded.resize((448, 448), Image.NEAREST), (448 + 16, 28))
        panel.save(out / f"{row['review_key']}_model_views.png")
        scale = min(1.0, 1000 / max(w, h))
        shown = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS) if scale < 1 else im.copy()
        sx, sy = shown.size[0] / new_w, shown.size[1] / new_h
        ImageDraw.Draw(shown).rectangle([round(left * sx), round(top * sy), round((left + 224) * sx) - 1,
                                         round((top + 224) * sy) - 1], outline=(0, 255, 0), width=3)
        shown.save(out / f"{row['review_key']}_full.png")
        kept = 224 * 224 / (new_w * new_h)
        geometry[row['review_key']] = {'original_size': [w, h], 'resized': [new_w, new_h], 'crop_left_top': [left, top],
                                       'crop_area_fraction_of_image': round(kept, 4), 'display_scale': round(scale, 4)}
    (out / 'geometry.json').write_text(json.dumps(geometry, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'rendered {len(rows)} samples -> {out}')


if __name__ == '__main__':
    main()
