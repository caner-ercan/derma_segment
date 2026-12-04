#!/usr/bin/env python3
"""Segmentation fine-tuning on the exported skin tiles (background / epidermis /
dermis / adnexa), BEACON recipe: SegFormer mit-b0, 1024 px tiles at 0.5 um/px
resized to 512, Adam 1e-4, built-in cross-entropy, early stopping on val loss.

  # Arm A: BEACON weights, new decode head
  python src/train_seg.py --run-name armA_beacon --init beacon
  # Arm B: encoder from SPIDER pretraining
  python src/train_seg.py --run-name armB_spider --init $HPC_RUNS/spider_b0/spider_encoder_seg.h5
  # reference: ImageNet encoder
  python src/train_seg.py --run-name armC_imagenet --init imagenet

Train/val split is by slide (VAL_FRACTION, SPLIT_SEED from paths.env), stored
once in $HPC_TILES/split.csv so every run uses the same slides.
Outputs in $HPC_RUNS/<run-name>/: best.h5, history.csv, val_metrics.json,
val_examples/*.jpg.
"""

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_model as sm  # noqa: E402  (sets TF_USE_LEGACY_KERAS before TF import)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image  # noqa: E402

keras = tf.keras
N_CLASSES = len(sm.ID2LABEL)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- data
def load_tiles(tiles_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(tiles_dir, "*", "tiles.csv"))):
        d = pd.read_csv(f)
        base = os.path.dirname(f)
        d["img_path"] = base + "/" + d["img"]
        d["mask_path"] = base + "/" + d["mask"]
        frames.append(d)
    if not frames:
        sys.exit(f"no */tiles.csv under {tiles_dir}; run the tile export first")
    return pd.concat(frames, ignore_index=True)


def get_split(tiles_dir, slides, val_fraction, seed):
    path = os.path.join(tiles_dir, "split.csv")
    if os.path.exists(path):
        split = pd.read_csv(path)
        new = sorted(set(slides) - set(split.slide_id))
        if new:
            sys.exit(f"slides not in {path}: {new}; delete split.csv to re-split")
        return split
    rng = np.random.default_rng(seed)
    order = sorted(slides)
    rng.shuffle(order)
    n_val = max(1, round(val_fraction * len(order)))
    split = pd.DataFrame({"slide_id": order,
                          "split": ["val"] * n_val + ["train"] * (len(order) - n_val)})
    split = split.sort_values("slide_id")
    split.to_csv(path + ".partial", index=False)
    os.replace(path + ".partial", path)
    log(f"wrote {path}")
    return split


def decode_pair(img_path, mask_path, size):
    img = tf.io.decode_png(tf.io.read_file(img_path), channels=3)
    img = tf.image.resize(img, (size, size), method="bilinear", antialias=True) / 255.0
    m = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
    m = tf.image.resize(m, (size, size), method="nearest")
    return img, tf.cast(m, tf.int32)


def augment_pair(img, m):
    if tf.random.uniform(()) < 0.5:
        img, m = tf.image.flip_left_right(img), tf.image.flip_left_right(m)
    if tf.random.uniform(()) < 0.5:
        img, m = tf.image.flip_up_down(img), tf.image.flip_up_down(m)
    k = tf.random.uniform((), 0, 4, tf.int32)
    img, m = tf.image.rot90(img, k), tf.image.rot90(m, k)
    img = tf.image.random_brightness(img, 0.08)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    img = tf.image.random_hue(img, 0.04)
    return tf.clip_by_value(img, 0.0, 1.0), m


def finish(img, m):
    return tf.transpose(img, (2, 0, 1)), m[..., 0]          # (3, H, W), (H, W)


def make_dataset(df, size, batch, train, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((df.img_path.values, df.mask_path.values))
    if train:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True).repeat()
    ds = ds.map(lambda a, b: decode_pair(a, b, size), num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        ds = ds.map(augment_pair, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(finish, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch, drop_remainder=train).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- eval
PALETTE = np.array([[255, 255, 255], [230, 60, 60], [60, 160, 60], [60, 90, 230]], np.uint8)


def evaluate(model, df, size, batch, out_dir, n_examples=8, seed=0):
    cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    ex_idx = set(np.random.default_rng(seed).choice(len(df), min(n_examples, len(df)),
                                                    replace=False).tolist())
    os.makedirs(os.path.join(out_dir, "val_examples"), exist_ok=True)
    i = 0
    for x, y in make_dataset(df, size, batch, train=False):
        pred = tf.argmax(sm.upsampled_logits(model, x), axis=-1, output_type=tf.int32)
        cm += sm.confusion(y, pred, N_CLASSES).numpy()
        for b in range(x.shape[0]):
            if i in ex_idx:
                img = (np.transpose(x[b].numpy(), (1, 2, 0)) * 255).astype(np.uint8)
                row = np.concatenate([img, PALETTE[y[b].numpy()], PALETTE[pred[b].numpy()]], 1)
                name = os.path.splitext(os.path.basename(df.img_path.iloc[i]))[0]
                Image.fromarray(row).save(os.path.join(out_dir, "val_examples", f"{name}.jpg"),
                                          quality=85)
            i += 1
    iou, dice = sm.iou_dice(cm)
    names = [sm.ID2LABEL[k] for k in range(N_CLASSES)]
    return {"confusion_rows_true": cm.tolist(),
            "iou": dict(zip(names, np.round(iou, 4).tolist())),
            "dice": dict(zip(names, np.round(dice, 4).tolist())),
            "mean_iou": float(np.nanmean(iou)),
            "mean_iou_tissue": float(np.nanmean(iou[1:])),
            "mean_dice": float(np.nanmean(dice))}


class SaveBest(keras.callbacks.Callback):
    def __init__(self, path):
        super().__init__()
        self.path, self.best = path, np.inf

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get("val_loss", np.inf)
        if v < self.best:
            self.best = v
            self.model.save_weights(self.path)
            log(f"epoch {epoch + 1}: val_loss {v:.4f} -> saved best.h5")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init", default="beacon",
                    help="beacon | imagenet | scratch | path to a .h5 (e.g. SPIDER pretraining)")
    ap.add_argument("--reset-head", default="full", choices=["full", "classifier", "none"],
                    help="decode head after loading weights (BEACON used 'full')")
    ap.add_argument("--input-px", type=int, default=int(os.environ.get("MODEL_INPUT_PX", 512)))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    tiles_dir = os.environ["HPC_TILES"]
    run_dir = os.path.join(os.environ["HPC_RUNS"], args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log(f"run dir {run_dir}; GPUs: {tf.config.list_physical_devices('GPU')}")

    tiles = load_tiles(tiles_dir)
    split = get_split(tiles_dir, tiles.slide_id.unique(),
                      float(os.environ.get("VAL_FRACTION", 0.15)),
                      int(os.environ.get("SPLIT_SEED", 2026)))
    tiles = tiles.merge(split, on="slide_id")
    tr, va = tiles[tiles.split == "train"], tiles[tiles.split == "val"]
    if args.smoke:
        tr, va = tr.head(16), va.head(8)
        args.epochs, args.patience = 2, 2
    log(f"train {len(tr)} tiles / {tr.slide_id.nunique()} slides; "
        f"val {len(va)} tiles / {va.slide_id.nunique()} slides "
        f"({sorted(va.slide_id.unique())})")
    frac_cols = [c for c in tiles.columns if c.startswith("frac_")]
    log("train class fractions: " + ", ".join(f"{c[5:]} {tr[c].mean():.3f}" for c in frac_cols))

    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(vars(args) | {"backbone": sm.BACKBONE, "classes": sm.ID2LABEL,
                                "n_train": len(tr), "n_val": len(va),
                                "val_slides": sorted(va.slide_id.unique())}, fh, indent=2)

    model = sm.init_model(args.init, head=args.reset_head)
    model.compile(optimizer=keras.optimizers.Adam(args.lr))     # built-in HF loss
    steps = int(np.ceil(len(tr) / args.batch))
    best = os.path.join(run_dir, "best.h5")
    model.fit(make_dataset(tr, args.input_px, args.batch, train=True, seed=args.seed),
              steps_per_epoch=steps, epochs=args.epochs,
              validation_data=make_dataset(va, args.input_px, args.batch, train=False),
              callbacks=[SaveBest(best),
                         keras.callbacks.EarlyStopping(monitor="val_loss",
                                                       patience=args.patience,
                                                       restore_best_weights=True),
                         keras.callbacks.CSVLogger(os.path.join(run_dir, "history.csv"))],
              verbose=2)

    model.load_weights(best)
    metrics = evaluate(model, va, args.input_px, args.batch, run_dir, seed=args.seed)
    metrics["weights"] = best
    with open(os.path.join(run_dir, "val_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    log(json.dumps({k: v for k, v in metrics.items() if k != "confusion_rows_true"}, indent=2))


if __name__ == "__main__":
    main()
