#!/usr/bin/env python3
"""Arm B, step 1: SPIDER-skin encoder pretraining (tile classification).

BEACON SegFormer encoder -> average of the last-stage features over the
CENTRE third of the crop (the labelled 224 patch inside the 672 crop) ->
dropout -> dense(3: epidermis / dermis / adnexa). Training samples the three
classes equally. Validation uses SPIDER's own test split.

The best epoch (lowest val loss) is saved as a full segmentation model
(.h5, BEACON decode head untouched) so train_seg.py can start from it with
--init <run_dir>/spider_encoder_seg.h5.

  python src/pretrain_spider.py --run-name spider_b0 [--smoke]
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_model as sm  # noqa: E402  (sets TF_USE_LEGACY_KERAS before TF import)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from spider_classes import MAPPED_CLASSES  # noqa: E402

keras = tf.keras


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- data
def load_index(tiles_dir, stage_metadata):
    idx = os.path.join(tiles_dir, "index.csv")
    if not os.path.exists(idx):
        from build_spider_index import build_index
        log("index.csv missing, building it from metadata.json")
        build_index(tiles_dir, stage_metadata if os.path.exists(stage_metadata or "") else None)
    df = pd.read_csv(idx)
    df["abspath"] = tiles_dir.rstrip("/") + "/" + df["path"]
    df["label"] = df["mapped_class"].map({c: i for i, c in enumerate(MAPPED_CLASSES)})
    return df


def decode(path, size):
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, (size, size), method="bilinear", antialias=True)
    return img / 255.0


def augment(img):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, tf.random.uniform((), 0, 4, tf.int32))
    img = tf.image.random_brightness(img, 0.08)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    img = tf.image.random_hue(img, 0.04)
    return tf.clip_by_value(img, 0.0, 1.0)


def to_chw(img):
    return tf.transpose(img, (2, 0, 1))


def train_dataset(df, size, batch, seed):
    per_class = []
    for k in range(len(MAPPED_CLASSES)):
        sub = df[df.label == k]
        ds = tf.data.Dataset.from_tensor_slices((sub.abspath.values, sub.label.values))
        per_class.append(ds.shuffle(len(sub), seed=seed + k,
                                    reshuffle_each_iteration=True).repeat())
    ds = tf.data.Dataset.sample_from_datasets(per_class, seed=seed)      # balanced
    ds = ds.map(lambda p, y: (to_chw(augment(decode(p, size))), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def eval_dataset(df, size, batch):
    ds = tf.data.Dataset.from_tensor_slices((df.abspath.values, df.label.values))
    ds = ds.map(lambda p, y: (to_chw(decode(p, size)), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- model
class CentreClassifier(keras.Model):
    def __init__(self, encoder, n_classes, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        self.drop = keras.layers.Dropout(dropout)
        self.fc = keras.layers.Dense(n_classes)

    def call(self, x, training=False):
        h = self.encoder(x, training=training).last_hidden_state      # (B, C, h, w)
        hh, ww = tf.shape(h)[2], tf.shape(h)[3]
        y0, y1 = hh // 3, hh - hh // 3
        x0, x1 = ww // 3, ww - ww // 3
        centre = h[:, :, y0:y1, x0:x1]
        feat = tf.reduce_mean(centre, axis=(2, 3))
        return self.fc(self.drop(feat, training=training))


class SaveBestSeg(keras.callbacks.Callback):
    def __init__(self, seg, path):
        super().__init__()
        self.seg, self.path, self.best = seg, path, np.inf

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get("val_loss", np.inf)
        if v < self.best:
            self.best = v
            self.seg.save_weights(self.path)
            log(f"epoch {epoch + 1}: val_loss {v:.4f} -> saved {self.path}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init", default="beacon", help="beacon | imagenet | path.h5")
    ap.add_argument("--input-px", type=int, default=336,
                    help="672 crop resized to this (336 ~ the 1 um/px scale of the seg tiles)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps-per-epoch", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--val-max", type=int, default=6000, help="val subset size (stratified)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline")
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.steps_per_epoch, args.val_max, args.batch = 2, 5, 64, 8
    tf.keras.utils.set_random_seed(args.seed)
    run_dir = os.path.join(os.environ["HPC_RUNS"], args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(vars(args) | {"backbone": sm.BACKBONE, "classes": MAPPED_CLASSES}, fh, indent=2)
    log(f"run dir {run_dir}; GPUs: {tf.config.list_physical_devices('GPU')}")

    df = load_index(os.environ["HPC_SPIDER_TILES"],
                    os.path.join(os.environ.get("HPC_SCRATCH", ""), "spider_stage", "metadata.json"))
    tr = df[df.split == "train"]
    va = df[df.split == "test"]
    per = args.val_max // len(MAPPED_CLASSES)
    va = pd.concat([g.sample(min(len(g), per), random_state=args.seed)
                    for _, g in va.groupby("label")])
    log(f"train {len(tr):,} ({tr.mapped_class.value_counts().to_dict()}), val {len(va):,}")

    seg = sm.init_model(args.init, head="none")
    clf = CentreClassifier(seg.segformer, len(MAPPED_CLASSES))
    clf(tf.zeros((1, 3, args.input_px, args.input_px)))
    clf.compile(optimizer=keras.optimizers.Adam(args.lr),
                loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=["accuracy"])

    best_path = os.path.join(run_dir, "spider_encoder_seg.h5")
    hist = clf.fit(
        train_dataset(tr, args.input_px, args.batch, args.seed),
        steps_per_epoch=args.steps_per_epoch, epochs=args.epochs,
        validation_data=eval_dataset(va, args.input_px, args.batch),
        callbacks=[SaveBestSeg(seg, best_path),
                   keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                 restore_best_weights=True),
                   keras.callbacks.CSVLogger(os.path.join(run_dir, "history.csv"))],
        verbose=2)

    # final report on the val subset with the best weights (restored by EarlyStopping)
    logits = clf.predict(eval_dataset(va, args.input_px, args.batch), verbose=0)
    pred = logits.argmax(1)
    cm = np.zeros((3, 3), int)
    for t, p in zip(va.label.values, pred):
        cm[t, p] += 1
    recall = cm.diagonal() / cm.sum(1).clip(min=1)
    report = {"val_n": int(len(va)), "confusion_rows_true": cm.tolist(),
              "recall": dict(zip(MAPPED_CLASSES, recall.round(4).tolist())),
              "balanced_accuracy": float(recall[cm.sum(1) > 0].mean()),
              "epochs_run": len(hist.history["loss"]), "weights": best_path}
    with open(os.path.join(run_dir, "val_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    log(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
