"""Train the DD-AI-style CNN on REAL labelled eye images.

    python -m src.cnn_model.train --data data/processed/eyes --epochs 30

Refuses to train when there is no usable data - it never creates fake weights.
Reported metrics are measured on the held-out TEST split (separate groups from training).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.cnn_model import dataset as ds
from src.cnn_model.model import ARCHITECTURE_ASSUMPTIONS, CLASS_NAMES, build_model
from src.evaluation.metrics import classification_metrics
from src.utils.config import CnnConfig, project_path

MIN_PER_CLASS = 50


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light augmentation: brightness jitter + horizontal flip (eye state is flip-invariant)."""
    x = x * rng.uniform(0.7, 1.3, size=(len(x), 1, 1, 1)).astype(np.float32)
    flip = rng.random(len(x)) < 0.5
    x[flip] = x[flip][:, :, ::-1, :]
    return np.clip(x, 0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/eyes")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-file", default="data/processed/eyes_split.json")
    ap.add_argument("--reuse-split", action="store_true", help="reuse an existing split file")
    args = ap.parse_args(argv)

    cfg = CnnConfig()
    root = project_path(args.data)
    samples = ds.scan_eye_dataset(root)
    summary = ds.summarize(samples)
    print("Dataset summary:", json.dumps(summary))
    per = summary["per_class"]
    if any(per.get(c, 0) < MIN_PER_CLASS for c in CLASS_NAMES):
        print(f"ERROR: need at least {MIN_PER_CLASS} images in BOTH classes under {root}/open and "
              f"{root}/closed. See data/README.md for how to prepare data. Nothing was trained.")
        return 1

    split_path = project_path(args.split_file)
    if args.reuse_split and split_path.exists():
        split = ds.load_split(split_path)
    else:
        try:
            split = ds.split_by_group(samples, seed=args.seed)
        except ValueError as exc:
            print("ERROR:", exc)
            return 1
        ds.save_split(split, split_path)
    assert ds.verify_no_leakage(split), "group leakage detected"
    print("Split summary:", json.dumps(ds.summarize_split(split)))

    x_tr, y_tr = ds.load_arrays(root, split["train"])
    x_va, y_va = ds.load_arrays(root, split["val"])
    x_te, y_te = ds.load_arrays(root, split["test"])
    if min(len(y_tr), len(y_va), len(y_te)) == 0:
        print("ERROR: one of the splits is empty (too few groups?). Nothing was trained.")
        return 1

    try:
        from tensorflow import keras
    except ImportError:
        print("ERROR: TensorFlow not installed. Run: pip install -r requirements-cnn.txt")
        return 1

    model = build_model()
    model.summary()
    n_closed, n_open = int((y_tr == 0).sum()), int((y_tr == 1).sum())
    cw = {0: len(y_tr) / (2 * max(n_closed, 1)), 1: len(y_tr) / (2 * max(n_open, 1))}
    rng = np.random.default_rng(args.seed)
    to_cat = lambda y: keras.utils.to_categorical(y, 2)
    out_path = project_path(cfg.model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [keras.callbacks.ModelCheckpoint(str(out_path), monitor="val_loss", save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
    hist = model.fit(augment(x_tr.copy(), rng), to_cat(y_tr), validation_data=(x_va, to_cat(y_va)),
                     epochs=args.epochs, batch_size=args.batch, class_weight=cw, callbacks=callbacks)
    model.save(str(out_path))

    pred = np.argmax(model.predict(x_te, verbose=0), axis=1)
    # positive class = "closed" (index 0) so precision/recall refer to detecting closed eyes
    test_metrics = classification_metrics((y_te == 0).astype(int), (pred == 0).astype(int))
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "class_names": CLASS_NAMES, "positive_class": "closed",
        "dataset_summary": summary, "split_summary": ds.summarize_split(split),
        "split_file": args.split_file, "epochs_run": len(hist.history["loss"]),
        "final_train_accuracy": float(hist.history["accuracy"][-1]),
        "final_val_accuracy": float(hist.history["val_accuracy"][-1]),
        "test_metrics": test_metrics,
        "assumptions": ARCHITECTURE_ASSUMPTIONS,
        "note": "test_metrics are measured on held-out groups only; train accuracy is NOT comparable.",
    }
    project_path(cfg.meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Test metrics (held-out groups):", json.dumps(test_metrics))
    print("Saved model to", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
