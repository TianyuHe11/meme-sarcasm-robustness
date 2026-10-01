"""Evaluate a saved image-head checkpoint on one split with the shared metrics.

    python -m src.image.evaluate --run_id 20261005_clip_vitb32_seed42                  # validation
    python -m src.image.evaluate --run_id 20261005_clip_vitb32_seed42 --split test     # FINAL ONLY

Use this to check a teammate's checkpoint reproduces the reported numbers, or (once, at the very
end) to score the test split. Never use test results to choose settings (README 3.2).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.metrics import (compute_metrics, get_confusion_matrix, metrics_json,  # noqa: E402
                                predictions_frame, save_confusion_matrix_png, save_json)
from src.common.reproducibility import get_device  # noqa: E402
from src.image.model import ImageHead  # noqa: E402
from src.image.train import load_features, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--features_dir", default="features/clip_vitb32_pooler")
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/image/<run_id>/best.pt")
    ap.add_argument("--out_dir", default=None,
                    help="default: outputs/image/<run_id>/reeval (validation) or "
                         "outputs/image/<run_id> (test)")
    args = ap.parse_args()

    if args.split == "test":
        print("!! Scoring the TEST split. Do this once, at the end, never to pick settings.")

    run_dir = Path(f"outputs/image/{args.run_id}")
    ckpt_path = Path(args.checkpoint or f"checkpoints/image/{args.run_id}/best.pt")
    # validation re-evaluation goes to a subfolder so it never overwrites the training run's files
    out_dir = Path(args.out_dir or (run_dir / "reeval" if args.split == "validation" else run_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    device = get_device()

    ids, x, y = load_features(Path(args.features_dir), args.split)
    head = ImageHead(in_dim=x.shape[1], hidden_dim=cfg["head"]["hidden_dim"],
                     dropout=cfg["head"]["dropout"]).to(device)
    head.load_state_dict(ckpt["state_dict"])

    prob = predict(head, x, device)
    pred = (prob >= cfg["threshold"]).long()
    m = compute_metrics(y.numpy(), pred.numpy())
    cm = get_confusion_matrix(y.numpy(), pred.numpy())

    tag = args.split
    predictions_frame(ids, y.numpy(), pred.numpy(), prob.numpy(), cfg["model_name"], tag,
                      cfg["seed"]).to_csv(out_dir / f"predictions_{tag}.csv", index=False)
    save_json(metrics_json(cfg["model_name"], tag, cfg["seed"], cfg["threshold"], m, 0.0,
                           checkpoint_epoch=ckpt["epoch"]),
              out_dir / f"metrics_{tag}.json")
    save_confusion_matrix_png(cm, out_dir / f"confusion_matrix_{tag}.png",
                              f"{cfg['model_name']} | {tag} | epoch {ckpt['epoch']}")

    print(f"{tag}: Macro-F1 {m['macro_f1']:.4f}  Accuracy {m['accuracy']:.4f}  "
          f"F1_0 {m['f1_0']:.4f}  F1_1 {m['f1_1']:.4f}")
    print("confusion matrix [rows true 0/1, cols pred 0/1]:", cm.tolist())
    print("written to", out_dir)

    # reproduction check: compare with the numbers the training run reported
    reported = run_dir / f"metrics_{tag}.json"
    if out_dir != run_dir and reported.exists():
        import json
        ref = json.loads(reported.read_text(encoding="utf-8"))["macro_f1"]
        diff = abs(ref - m["macro_f1"])
        verdict = "MATCH" if diff <= 0.01 else "DIFFERENT (>0.01)"
        print(f"reported Macro-F1 {ref:.4f}  vs  now {m['macro_f1']:.4f}  ->  {verdict}")


if __name__ == "__main__":
    main()
