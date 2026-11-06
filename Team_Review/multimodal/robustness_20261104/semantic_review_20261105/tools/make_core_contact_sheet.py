"""Contact sheets for the 13 core cases (review aid in the spirit of Team_Review/image/images/*_review.png).

Each tile: the original meme (RGB, scaled) with the CLIP center-crop region in green and the occlusion_25 block outlined
in red (mapped back from 224x224 crop coordinates to the original image), plus a caption with the sample ID and dataset
binary label. No model scores are drawn. Two sheets are written: visual core cases (8) and text core cases (5).
Usage: python -I -X utf8 make_core_contact_sheet.py --review-set <manifest/review_set_private.csv> --data <dataset root>
       --out <dir> (files must not exist)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
TILE = 420
CAPTION = 34


def to_rgb(im):
    if im.mode == 'P':
        im = im.convert('RGBA')
    return im.convert('RGB')


def tile_for(row, data: Path):
    with Image.open(data / row['image_relpath']) as raw:
        im = to_rgb(raw)
    w, h = im.size
    short, long = (w, h) if w <= h else (h, w)
    new_long = int(224 * long / short)
    new_w, new_h = (224, new_long) if w <= h else (new_long, 224)
    left, top = (new_w - 224) // 2, (new_h - 224) // 2
    scale = min(TILE / w, TILE / h)
    shown = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    sx, sy = shown.size[0] / new_w, shown.size[1] / new_h
    draw = ImageDraw.Draw(shown)
    draw.rectangle([round(left * sx), round(top * sy), round((left + 224) * sx) - 1, round((top + 224) * sy) - 1],
                   outline=(0, 255, 0), width=3)
    bx, by, bw, bh = json.loads(row['occ25_bbox'])
    draw.rectangle([round((left + bx) * sx), round((top + by) * sy), round((left + bx + bw) * sx) - 1,
                    round((top + by + bh) * sy) - 1], outline=(255, 0, 0), width=3)
    canvas = Image.new('RGB', (TILE, TILE + CAPTION), (255, 255, 255))
    canvas.paste(shown, ((TILE - shown.size[0]) // 2, (TILE - shown.size[1]) // 2))
    ImageDraw.Draw(canvas).text((6, TILE + 6), f"{row['sample_id']}  dataset label={row['sarcasm_binary']} ({row['sarcasm_4level']})",
                                fill=(0, 0, 0))
    ImageDraw.Draw(canvas).text((6, TILE + 19), 'green = CLIP 224 center crop; red = occlusion_25 block', fill=(90, 90, 90))
    return canvas


def sheet(tiles, cols):
    rows = -(-len(tiles) // cols)
    out = Image.new('RGB', (cols * (TILE + 8) + 8, rows * (TILE + CAPTION + 8) + 8), (230, 230, 230))
    for i, t in enumerate(tiles):
        out.paste(t, (8 + (i % cols) * (TILE + 8), 8 + (i // cols) * (TILE + CAPTION + 8)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if 'core_case' in r['strata']]
    visual = sorted((r for r in rows if r['core_case_roles'].startswith('visual')), key=lambda r: r['sample_id'])
    text = sorted((r for r in rows if not r['core_case_roles'].startswith('visual')), key=lambda r: r['sample_id'])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, group, cols in (('core_cases_visual_8.jpg', visual, 4), ('core_cases_text_5.jpg', text, 3)):
        path = args.out / name
        if path.exists():
            raise FileExistsError(path)
        sheet([tile_for(r, args.data) for r in group], cols).save(path, quality=85)
        print(path, len(group))


if __name__ == '__main__':
    main()
