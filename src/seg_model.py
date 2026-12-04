"""SegFormer (TF, Hugging Face) helpers shared by pretraining and fine-tuning.

Model input follows BEACON: RGB / 255, channels first (B, 3, H, W), no mean/std
normalisation. Labels are (B, H, W) class ids; the built-in HF loss
(cross-entropy, ignore index 255) is used when the model is compiled
without a loss.
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")      # HF TF models need Keras 2

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from transformers import SegformerConfig, TFSegformerForSemanticSegmentation  # noqa: E402

BACKBONE = os.environ.get("BEACON_BACKBONE", "nvidia/mit-b0")
ID2LABEL = {0: "background", 1: "epidermis", 2: "dermis", 3: "adnexa"}
BEACON_ID2LABEL = {0: "background", 1: "columnar", 2: "stroma", 3: "squamous"}


def _cache_dir():
    return os.environ.get("HF_HOME")


def _build(model, size=512):
    model(tf.zeros((1, 3, size, size), tf.float32), training=False)
    return model


def segformer_from_config(id2label=ID2LABEL):
    """Randomly initialised SegFormer with the backbone's architecture."""
    cfg = SegformerConfig.from_pretrained(
        BACKBONE, num_labels=len(id2label), id2label=id2label,
        label2id={v: k for k, v in id2label.items()}, cache_dir=_cache_dir())
    return _build(TFSegformerForSemanticSegmentation(cfg))


def segformer_imagenet(id2label=ID2LABEL):
    """ImageNet-pretrained encoder (nvidia/mit-bX), new decode head."""
    m = TFSegformerForSemanticSegmentation.from_pretrained(
        BACKBONE, num_labels=len(id2label), id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
        ignore_mismatched_sizes=True, cache_dir=_cache_dir())
    return _build(m)


def load_weights_h5(model, path):
    """Load a save_weights() .h5 (BEACON finetuned_model.h5 or our own) into model."""
    model.load_weights(path)
    return model


def reset_head(model, mode):
    """mode: 'full' = fresh decode head (BEACON style), 'classifier' = only the last
    1x1 conv, 'none' = keep."""
    if mode == "none":
        return model
    fresh = segformer_from_config({i: str(i) for i in range(model.config.num_labels)})
    if mode == "full":
        for dst, src in zip(model.decode_head.weights, fresh.decode_head.weights):
            dst.assign(src)
    elif mode == "classifier":
        for dst, src in zip(model.decode_head.classifier.weights,
                            fresh.decode_head.classifier.weights):
            dst.assign(src)
    else:
        raise ValueError(f"unknown head reset mode {mode!r}")
    return model


def init_model(init, head="full"):
    """init: 'beacon' (BEACON_WEIGHTS env / HPC_BEACON_WEIGHTS), 'imagenet',
    'scratch', or a path to a .h5 saved by this project (e.g. SPIDER pretraining)."""
    if init == "imagenet":
        return segformer_imagenet()
    model = segformer_from_config()
    if init == "scratch":
        return model
    path = os.environ["HPC_BEACON_WEIGHTS"] if init == "beacon" else init
    load_weights_h5(model, path)
    model.config.id2label = ID2LABEL
    model.config.label2id = {v: k for k, v in ID2LABEL.items()}
    return reset_head(model, head)


def upsampled_logits(model, x, training=False):
    logits = model(pixel_values=x, training=training).logits          # (B, C, H/4, W/4)
    logits = tf.transpose(logits, (0, 2, 3, 1))
    return tf.image.resize(logits, tf.shape(x)[2:4], method="bilinear")  # (B, H, W, C)


def confusion(y_true, y_pred, n):
    idx = tf.reshape(y_true, [-1]) * n + tf.reshape(y_pred, [-1])
    return tf.reshape(tf.math.bincount(tf.cast(idx, tf.int32), minlength=n * n,
                                       maxlength=n * n, dtype=tf.int64), (n, n))


def iou_dice(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        dice = 2 * tp / (2 * tp + fp + fn)
    return iou, dice
