"""Whole-slide inference: SegFormer (Arm A, 512 px) on MRXS slides -> QuPath GeoJSON.

Per slide:
  1. tissue mask from a low-resolution thumbnail (inside the OpenSlide bounds);
  2. 1024 px tiles at 0.5 um/px (same reading as export_tiles.py), resized to the
     model input, with overlap; softmax maps are blended with a tent window on a
     slide canvas at the model's output resolution (tile / 128 = ~4 um per cell);
  3. argmax -> class map -> polygons per class (epidermis, dermis, adnexa),
     small islands and holes removed, edges simplified;
  4. GeoJSON (QuPath annotations, one feature per polygon):
       <id>.geojson         OpenSlide level-0 pixels (full MRXS frame)
       <id>_bounds.geojson  shifted by -openslide.bounds-x/y (QuPath opening the
                            MRXS with OpenSlide, which crops to the bounds)
       <id>_ome.geojson     OME-TIFF pixels, only for slides with a trusted
                            alignment.json from export_tiles.py
     plus <id>_classmap.png (uint8 0..3 at the canvas resolution), <id>_qc.jpg
     and <id>.json (summary, canvas geometry).

  python src/infer_wsi.py --list
  python src/infer_wsi.py --slide-index 0          # SLURM_ARRAY_TASK_ID by default
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from shapely import affinity, union_all
from shapely.geometry import MultiPolygon, Polygon, box, mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_tiles import MrxsReader, env, log  # noqa: E402

CLASSES = ["background", "epidermis", "dermis", "adnexa"]
COLOURS = {"epidermis": [0, 128, 128], "dermis": [0, 128, 0], "adnexa": [255, 0, 255]}
OUT_CELLS = 128            # SegFormer logits per tile side for a 512 px input (stride 4)


# --------------------------------------------------------------------------- slides
def list_slides(slide_dir, pattern):
    return sorted(glob.glob(os.path.join(slide_dir, pattern)))


def slide_bounds(mrxs):
    p = mrxs.s.properties
    if "openslide.bounds-x" in p:
        return tuple(int(p[f"openslide.bounds-{k}"]) for k in ("x", "y", "width", "height"))
    return (0, 0) + tuple(mrxs.dims)


def tissue_mask(mrxs, ds_target=32):
    """Boolean tissue mask on a thumbnail, its downsample. Tissue = coloured, not black."""
    rgb, ds = mrxs.thumb(ds_target)
    a = rgb.astype(np.float32) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    m = (sat > 0.07) & (mx > 0.15) & (mn < 0.92)
    return m, ds


def tile_grid(bounds, tile0, stride0, tmask, tds, min_frac):
    """Top-left corners (level-0) of tiles over the bounds that contain tissue."""
    bx, by, bw, bh = bounds
    nx = max(1, math.ceil((bw - tile0) / stride0) + 1)
    ny = max(1, math.ceil((bh - tile0) / stride0) + 1)
    out = []
    for iy in range(ny):
        for ix in range(nx):
            x, y = bx + ix * stride0, by + iy * stride0
            x0, y0 = int(x / tds), int(y / tds)
            x1, y1 = int(math.ceil((x + tile0) / tds)), int(math.ceil((y + tile0) / tds))
            win = tmask[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
            if win.size and win.mean() >= min_frac:
                out.append((ix, iy, x, y))
    return out, nx, ny


# --------------------------------------------------------------------------- model
def load_model(weights):
    from seg_model import load_weights_h5, segformer_from_config
    model = segformer_from_config()
    load_weights_h5(model, weights)
    return model


def tent(n, floor=0.05):
    h = 1.0 - np.abs(np.arange(n) + 0.5 - n / 2) / (n / 2)
    h = np.maximum(h, floor)
    return np.outer(h, h).astype(np.float32)


# --------------------------------------------------------------------------- polygons
def mask_to_geom(mask):
    """Union of per-row runs -> (Multi)Polygon in canvas cell coordinates."""
    boxes = []
    pad = np.zeros((mask.shape[0], 1), bool)
    d = np.diff(np.concatenate([pad, mask, pad], 1).astype(np.int8), axis=1)
    for y in np.unique(np.nonzero(d)[0]):
        starts = np.nonzero(d[y] == 1)[0]
        ends = np.nonzero(d[y] == -1)[0]
        boxes.extend(box(s, y, e, y + 1) for s, e in zip(starts, ends))
    if not boxes:
        return Polygon()
    return union_all(boxes)


def clean_polys(geom, min_area, min_hole, tol):
    out = []
    for p in getattr(geom, "geoms", [geom]):
        if p.geom_type != "Polygon" or p.area < min_area:
            continue
        holes = [h for h in p.interiors if Polygon(h).area >= min_hole]
        q = Polygon(p.exterior, holes).simplify(tol, preserve_topology=True)
        if not q.is_valid:
            q = q.buffer(0)
        for r in getattr(q, "geoms", [q]):
            if r.geom_type == "Polygon" and r.area >= min_area:
                out.append(r)
    return out


def write_geojson(path, polys_by_class, shift=(0.0, 0.0), extra=None):
    feats = []
    for name, polys in polys_by_class.items():
        for p in polys:
            g = affinity.translate(p, shift[0], shift[1]) if any(shift) else p
            feats.append({"type": "Feature", "geometry": mapping(g),
                          "properties": {"objectType": "annotation",
                                         "classification": {"name": name,
                                                            "color": COLOURS[name]},
                                         **(extra or {})}})
    with open(path + ".partial", "w") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh)
    os.replace(path + ".partial", path)
    return len(feats)


def qc_image(mrxs, classmap, bounds, cell, path, ds=32):
    rgb, tds = mrxs.thumb(ds)
    bx, by, bw, bh = bounds
    x0, y0 = int(bx / tds), int(by / tds)
    w, h = int(round(classmap.shape[1] * cell / tds)), int(round(classmap.shape[0] * cell / tds))
    cm = np.asarray(Image.fromarray(classmap).resize((w, h), Image.NEAREST))
    crop = rgb[y0:y0 + h, x0:x0 + w].astype(np.float32)
    cm = cm[:crop.shape[0], :crop.shape[1]]
    lut = np.array([[0, 0, 0], COLOURS["epidermis"], COLOURS["dermis"], COLOURS["adnexa"]],
                   np.float32)
    over = np.where(cm[..., None] > 0, 0.55 * crop + 0.45 * lut[cm], crop)
    side = np.concatenate([crop, over], 1).astype(np.uint8)
    im = Image.fromarray(side)
    if max(im.size) > 3000:
        im.thumbnail((3000, 3000))
    im.save(path, quality=85)


# --------------------------------------------------------------------------- slide
def infer_slide(path, model, args):
    import tensorflow as tf
    sid = os.path.splitext(os.path.basename(path))[0]
    t0 = time.time()
    mrxs = MrxsReader(path)
    bounds = slide_bounds(mrxs)
    tile0 = args.tile_px * args.tile_mpp / mrxs.mpp              # tile side, level-0 px
    cell = tile0 / OUT_CELLS                                     # canvas cell, level-0 px
    stride_cells = OUT_CELLS - args.overlap_cells
    stride0 = stride_cells * cell
    level = mrxs.level_for(tile0 / args.tile_px)
    lds = mrxs.s.level_downsamples[level]
    read_px = math.ceil(tile0 / lds)

    tmask, tds = tissue_mask(mrxs)
    tiles, nx, ny = tile_grid(bounds, tile0, stride0, tmask, tds, args.min_tissue)
    H = (ny - 1) * stride_cells + OUT_CELLS
    W = (nx - 1) * stride_cells + OUT_CELLS
    log(f"{sid}: MRXS {mrxs.dims}, bounds {bounds}, mpp {mrxs.mpp:.4f}; tile {tile0:.1f} px "
        f"(level {level}, {read_px} px read); cell {cell * mrxs.mpp:.2f} um; canvas {W}x{H}; "
        f"{len(tiles)} of {nx * ny} grid tiles with tissue")

    acc = np.zeros((len(CLASSES), H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    win = tent(OUT_CELLS)

    def load(t):
        _, _, x, y = t
        im = Image.fromarray(mrxs.read(x, y, level, read_px, read_px))
        if im.size != (args.tile_px, args.tile_px):
            im = im.resize((args.tile_px, args.tile_px), Image.BILINEAR)   # as export_tiles
        return np.asarray(im)

    @tf.function(reduce_retracing=True)
    def predict(batch):
        x = tf.image.resize(tf.cast(batch, tf.float32), (args.input_px, args.input_px),
                            method="bilinear", antialias=True) / 255.0    # as train_seg
        x = tf.transpose(x, (0, 3, 1, 2))
        logits = model(pixel_values=x, training=False).logits             # (B, C, h, w)
        logits = tf.image.resize(tf.transpose(logits, (0, 2, 3, 1)), (OUT_CELLS, OUT_CELLS),
                                 method="bilinear")
        return tf.nn.softmax(logits, -1)

    done = 0
    with ThreadPoolExecutor(args.readers) as ex:
        for b0 in range(0, len(tiles), args.batch):
            chunk = tiles[b0:b0 + args.batch]
            imgs = np.stack(list(ex.map(load, chunk)))
            probs = predict(imgs).numpy()                                  # (B, 128, 128, C)
            for (ix, iy, _, _), p in zip(chunk, probs):
                ys, xs = iy * stride_cells, ix * stride_cells
                acc[:, ys:ys + OUT_CELLS, xs:xs + OUT_CELLS] += np.moveaxis(p, -1, 0) * win
                wsum[ys:ys + OUT_CELLS, xs:xs + OUT_CELLS] += win
            done += len(chunk)
            if done % (args.batch * 50) < args.batch:
                log(f"  {done}/{len(tiles)} tiles, {time.time() - t0:.0f} s")

    classmap = np.argmax(acc, 0).astype(np.uint8)
    classmap[wsum == 0] = 0
    del acc

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    Image.fromarray(classmap).save(os.path.join(out, f"{sid}_classmap.png"))

    # polygons in level-0 OpenSlide pixels
    a_cell = cell * cell
    min_area = args.min_area_um2 / mrxs.mpp ** 2
    min_hole = args.min_hole_um2 / mrxs.mpp ** 2
    polys, stats = {}, {}
    for c in (1, 2, 3):
        name = CLASSES[c]
        g = mask_to_geom(classmap == c)
        g = affinity.affine_transform(g, [cell, 0, 0, cell, bounds[0], bounds[1]])
        polys[name] = clean_polys(g, min_area, min_hole, tol=0.75 * cell)
        area = sum(p.area for p in polys[name]) * mrxs.mpp ** 2 / 1e6
        stats[name] = {"n_polygons": len(polys[name]), "area_mm2": round(area, 3),
                       "cells": int((classmap == c).sum())}

    extra = {"source": "derma_segment infer_wsi", "weights": os.path.basename(args.weights)}
    n = write_geojson(os.path.join(out, f"{sid}.geojson"), polys, extra=extra)
    write_geojson(os.path.join(out, f"{sid}_bounds.geojson"), polys,
                  shift=(-bounds[0], -bounds[1]), extra=extra)
    ome_file = None
    al_path = os.path.join(args.tiles_dir, sid, "alignment.json")
    if os.path.exists(al_path):
        with open(al_path) as fh:
            al = json.load(fh)
        if al.get("ok"):                     # OME + (dx, dy) = MRXS  ->  OME = MRXS - (dx, dy)
            ome_file = f"{sid}_ome.geojson"
            write_geojson(os.path.join(out, ome_file), polys, shift=(-al["dx"], -al["dy"]),
                          extra=extra)
    qc_image(mrxs, classmap, bounds, cell, os.path.join(out, f"{sid}_qc.jpg"))

    summary = {"slide_id": sid, "slide": path, "weights": args.weights,
               "mpp": mrxs.mpp, "bounds_xywh": bounds, "tile_level0_px": tile0,
               "canvas_cell_level0_px": cell, "canvas_origin_level0": bounds[:2],
               "canvas_wh": [W, H], "tiles": len(tiles), "grid_tiles": nx * ny,
               "classes": stats, "features": n, "ome_geojson": ome_file,
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, f"{sid}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    log(f"{sid}: {n} polygons {stats}; {summary['seconds']} s")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", default=env("HPC_SLIDES"))
    ap.add_argument("--glob", default=env("SLIDE_GLOB", "*.mrxs"))
    ap.add_argument("--slide-index", type=int,
                    default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    ap.add_argument("--slide", help="one slide path (overrides --slide-index)")
    ap.add_argument("--per-task", type=int, default=1, help="slides per array task")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--weights",
                    default=os.path.join(env("HPC_RUNS", "."), "armA_beacon", "best.h5"))
    ap.add_argument("--out-dir", default=os.path.join(env("HPC_PREDICTIONS", "predictions"),
                                                      "armA_beacon"))
    ap.add_argument("--tiles-dir", default=env("HPC_TILES", ""))
    ap.add_argument("--tile-mpp", type=float, default=float(env("TILE_MPP", 0.5)))
    ap.add_argument("--tile-px", type=int, default=int(env("TILE_PX", 1024)))
    ap.add_argument("--input-px", type=int, default=int(env("MODEL_INPUT_PX", 512)))
    ap.add_argument("--overlap-cells", type=int, default=32,
                    help="tile overlap in output cells (of 128); 32 = 25%%")
    ap.add_argument("--min-tissue", type=float, default=0.01,
                    help="min tissue fraction of a tile on the thumbnail")
    ap.add_argument("--min-area-um2", type=float, default=1000.0)
    ap.add_argument("--min-hole-um2", type=float, default=1000.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument("--skip-done", action="store_true", help="skip slides with a summary json")
    args = ap.parse_args()

    slides = list_slides(args.slides, args.glob)
    if args.list:
        for i, s in enumerate(slides):
            print(i, os.path.basename(s))
        return
    if args.slide:
        todo = [args.slide]
    else:
        if args.slide_index < 0:
            sys.exit("give --slide-index, --slide or run as an array task")
        i0 = args.slide_index * args.per_task
        todo = slides[i0:i0 + args.per_task]
        if not todo:
            sys.exit(f"index {args.slide_index} past the {len(slides)} slides")

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    log(f"{len(slides)} slides; this task: {[os.path.basename(s) for s in todo]}; "
        f"GPUs {tf.config.list_physical_devices('GPU')}; weights {args.weights}")
    model = load_model(args.weights)

    failed = []
    for s in todo:
        sid = os.path.splitext(os.path.basename(s))[0]
        if args.skip_done and os.path.exists(os.path.join(args.out_dir, f"{sid}.json")):
            log(f"{sid}: done, skipped")
            continue
        try:
            infer_slide(s, model, args)
        except Exception as e:                               # keep going with the next slide
            log(f"{sid}: FAILED {type(e).__name__}: {e}")
            failed.append(sid)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
