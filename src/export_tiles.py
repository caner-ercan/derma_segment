#!/usr/bin/env python3
"""Export training tiles + masks for one annotated slide (MRXS + QuPath geojson).

  python src/export_tiles.py --slide-index $SLURM_ARRAY_TASK_ID     # paths from env
  python src/export_tiles.py --list                                 # show slide order

Per slide:
  1. Alignment. The annotations were drawn on the OME-TIFF (Bio-Formats
     conversion of the MRXS); the tiles are read from the MRXS with OpenSlide.
     The OME-TIFF is a crop of the MRXS that starts 0-269 px before
     OpenSlide's tissue bounds; the offset starts at the bounds origin and is
     refined by phase correlation near the annotations (~16x, then ~4x).
     It is added to every annotation coordinate (see measure_offset).
  2. ROIs. Annotation polygons are grouped into connected regions (gaps up to
     --merge-gap-um are bridged). Each region gets the smallest rectangle made
     of whole tiles that contains it, centred on the region; overlapping
     rectangles are merged.
  3. Tiles. Every tile of every rectangle is read at TILE_MPP (TILE_PX x
     TILE_PX RGB) and its mask is rasterised: background=0, epidermis=1,
     dermis=2, adnexa=3. Unannotated pixels inside a rectangle are background.
     Where classes overlap: adnexa > epidermis > dermis.

Outputs in $HPC_TILES/<slide>/: img/*.png, mask/*.png, tiles.csv,
alignment.json, qc.jpg (thumbnail with polygons and rectangles).
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

CLASS_VALUES = {"epidermis": 1, "dermis": 2, "adnexa": 3}
PRIORITY = ["dermis", "epidermis", "adnexa"]          # later wins


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"environment variable {name} is not set (source paths.env)")
    return v


# --------------------------------------------------------------------------- inputs
def slide_id_from_geojson(fname):
    """'D2301591.1.ome.tiff - slide-....geojson' -> 'D2301591.1'"""
    m = re.match(r"^(.+?)\.ome\.tiff?\b", fname)
    if not m:
        raise ValueError(f"cannot parse slide id from {fname!r}")
    return m.group(1)


def list_annotated(ann_dir):
    """[(slide_id, geojson path)] for non-empty annotation files, sorted."""
    out = []
    for f in sorted(os.listdir(ann_dir)):
        if not f.endswith(".geojson"):
            continue
        p = os.path.join(ann_dir, f)
        with open(p) as fh:
            d = json.load(fh)
        feats = d["features"] if isinstance(d, dict) else d
        if any(x.get("geometry", {}).get("type") in ("Polygon", "MultiPolygon") for x in feats):
            out.append((slide_id_from_geojson(f), p))
    return out


def load_polygons(path):
    """{class: [shapely polygon/multipolygon]} in OME-TIFF level-0 pixels."""
    with open(path) as fh:
        d = json.load(fh)
    feats = d["features"] if isinstance(d, dict) else d
    out = {c: [] for c in CLASS_VALUES}
    for f in feats:
        g = f.get("geometry") or {}
        if g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        cl = (f.get("properties") or {}).get("classification")
        name = (cl.get("name") if isinstance(cl, dict) else cl) or ""
        name = name.strip().lower()
        if name not in CLASS_VALUES:
            raise ValueError(f"unknown class {name!r} in {path}")
        geom = shape(g)
        if not geom.is_valid:
            geom = make_valid(geom)
        geom = unary_union([p for p in getattr(geom, "geoms", [geom])
                            if p.geom_type in ("Polygon", "MultiPolygon")])
        if not geom.is_empty:
            out[name].append(geom)
    return out


# --------------------------------------------------------------------------- readers
class MrxsReader:
    def __init__(self, path):
        import openslide
        self.s = openslide.OpenSlide(path)
        self.dims = self.s.dimensions
        p = self.s.properties
        self.mpp = float(p.get("openslide.mpp-x") or env("SLIDE_MPP"))

    def level_for(self, ds):
        return self.s.get_best_level_for_downsample(ds)

    def read(self, x0, y0, level, w, h):
        """RGB uint8 array; (x0, y0) in level-0 px, (w, h) in level px."""
        im = self.s.read_region((int(round(x0)), int(round(y0))), level, (int(w), int(h)))
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])                # transparent -> white
        return np.asarray(bg)

    def thumb(self, ds):
        lvl = self.level_for(ds)
        d = self.s.level_downsamples[lvl]
        w, h = self.s.level_dimensions[lvl]
        return self.read(0, 0, lvl, w, h), d


class OmeReader:
    """Pyramid access to the OME-TIFF via tifffile + zarr (no full read)."""

    def __init__(self, path):
        import tifffile
        import zarr
        self.tif = tifffile.TiffFile(path)
        series = self.tif.series[0]
        self.levels = []
        for i, lvl in enumerate(series.levels):
            arr = zarr.open(series.aszarr(level=i), mode="r")
            if not hasattr(arr, "shape"):                  # multiscale group
                arr = arr[str(i)] if str(i) in arr else arr[sorted(arr.array_keys())[0]]
            self.levels.append((arr, lvl.axes))
        a0, ax0 = self.levels[0]
        self.dims = (a0.shape[ax0.index("X")], a0.shape[ax0.index("Y")])

    def _level_ds(self, i):
        a, ax = self.levels[i]
        return self.dims[0] / a.shape[ax.index("X")]

    def level_for(self, ds):
        best = 0
        for i in range(len(self.levels)):
            if self._level_ds(i) <= ds * 1.01:
                best = i
        return best

    def read(self, x0, y0, level, w, h):
        a, ax = self.levels[level]
        d = self._level_ds(level)
        X, Y = a.shape[ax.index("X")], a.shape[ax.index("Y")]
        xs, ys = int(round(x0 / d)), int(round(y0 / d))
        out = np.full((int(h), int(w), 3), 255, np.uint8)
        xa, ya = max(xs, 0), max(ys, 0)
        xb, yb = min(xs + int(w), X), min(ys + int(h), Y)
        if xb <= xa or yb <= ya:
            return out
        sl = []
        for c in ax:
            sl.append({"Y": slice(ya, yb), "X": slice(xa, xb)}.get(c, slice(None)))
        block = np.asarray(a[tuple(sl)])
        keep = [ax.index("Y"), ax.index("X")] + ([ax.index("S")] if "S" in ax else
                                                 [ax.index("C")] if "C" in ax else [])
        drop = tuple(i for i in range(block.ndim) if i not in keep)
        block = block.squeeze(axis=drop) if drop else block
        order = [sorted(keep).index(k) for k in keep]
        block = np.transpose(block, order)
        if block.ndim == 2:
            block = np.repeat(block[..., None], 3, axis=2)
        out[ya - ys:yb - ys, xa - xs:xb - xs] = block[..., :3]
        return out

    def thumb(self, ds):
        lvl = self.level_for(ds)
        d = self._level_ds(lvl)
        a, ax = self.levels[lvl]
        w, h = a.shape[ax.index("X")], a.shape[ax.index("Y")]
        return self.read(0, 0, lvl, w, h), d


# --------------------------------------------------------------------------- alignment
def _darkness(rgb):
    g = rgb.astype(np.float32).mean(axis=2)
    return 255.0 - g


def phase_shift(a, b):
    """(dy, dx, peak_ratio) such that b[y + dy, x + dx] ~ a[y, x].

    a and b are 2-D float images of the same scene; b is a shifted by (dy, dx).
    peak_ratio = correlation peak / highest value outside the peak (>~2: clear).
    """
    h = max(a.shape[0], b.shape[0])
    w = max(a.shape[1], b.shape[1])
    A = np.zeros((h, w), np.float32)
    B = np.zeros((h, w), np.float32)
    A[:a.shape[0], :a.shape[1]] = a - a.mean()
    B[:b.shape[0], :b.shape[1]] = b - b.mean()
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fft2(B * win) * np.conj(np.fft.fft2(A * win))
    F /= np.abs(F) + 1e-9
    r = np.fft.ifft2(F).real
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    rr = r.copy()
    rr[max(iy - 3, 0):iy + 4, max(ix - 3, 0):ix + 4] = -np.inf
    ratio = float(r[iy, ix] / max(rr.max(), 1e-9))
    dy = iy if iy <= h // 2 else iy - h
    dx = ix if ix <= w // 2 else ix - w
    return int(dy), int(dx), ratio


def _refine(mrxs, ome, centre_xy, est, ds, px):
    """Phase-correlate px x px windows at ~ds around centre_xy (OME coords),
    MRXS window placed at centre + est. Returns (correction dx, dy in level-0 px, peak)."""
    lo = ome.level_for(ds)
    lm = mrxs.level_for(ds)
    d_o = ome._level_ds(lo)
    d_m = mrxs.s.level_downsamples[lm]
    cx, cy = centre_xy
    half = px * d_o / 2
    a = ome.read(cx - half, cy - half, lo, px, px)
    n_m = round(px * d_o / d_m)
    b = mrxs.read(cx - half + est[0], cy - half + est[1], lm, n_m, n_m)
    if n_m != px:
        b = np.asarray(Image.fromarray(b).resize((px, px), Image.BILINEAR))
    fy, fx, r = phase_shift(_darkness(a), _darkness(b))
    return fx * d_o, fy * d_o, r, d_o


def measure_offset(mrxs, ome, centre_xy, min_peak, steps=((16, 1024), (4, 1024))):
    """Offset (dx, dy) in level-0 px to ADD to OME coordinates to get MRXS ones.

    Checked on all 33 slides: the Bio-Formats OME-TIFF is a crop of the MRXS
    starting 0-269 px before OpenSlide's tissue bounds (the OME is exactly 269
    px larger than the bounds in x and y). So the estimate starts at the
    bounds origin and is refined by phase correlation near the annotations,
    first at ~16x then at ~4x downsample; a refinement step is used only if
    its peak is clear and its correction is small. The final offset must lie
    within [-20, 300] px before the bounds origin, otherwise it is rejected.
    """
    p = mrxs.s.properties
    bx = float(p.get("openslide.bounds-x", 0))
    by = float(p.get("openslide.bounds-y", 0))
    est = [bx, by]
    out = {"bounds_xy": [bx, by], "steps": []}
    max_corr = 400.0                                    # level-0 px, first step
    for ds, px in steps:
        cx, cy, r, d = _refine(mrxs, ome, centre_xy, est, ds, px)
        used = r >= min_peak and abs(cx) <= max_corr and abs(cy) <= max_corr
        out["steps"].append({"ds": d, "dx": cx, "dy": cy, "peak_ratio": r, "used": used})
        if used:
            est[0] += cx
            est[1] += cy
            max_corr = 2 * d                            # next step: only small tweaks
    out["dx"], out["dy"] = est
    before = (bx - est[0], by - est[1])
    out["origin_before_bounds"] = list(before)
    out["ok"] = (bool(out["steps"]) and out["steps"][0]["used"]
                 and all(-20 <= v <= 300 for v in before))
    return out


# --------------------------------------------------------------------------- ROIs
def roi_rectangles(polys, tile0, gap0):
    """Smallest whole-tile rectangles around connected annotated regions."""
    allg = unary_union([g for gs in polys.values() for g in gs])
    merged = allg.buffer(gap0 / 2)
    regions = [g.buffer(-gap0 / 2).intersection(allg) for g in
               getattr(merged, "geoms", [merged])]
    rects = []
    for g in regions:
        if g.is_empty:
            continue
        x0, y0, x1, y1 = g.bounds
        nx = max(1, math.ceil((x1 - x0) / tile0))
        ny = max(1, math.ceil((y1 - y0) / tile0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rects.append(box(cx - nx * tile0 / 2, cy - ny * tile0 / 2,
                         cx + nx * tile0 / 2, cy + ny * tile0 / 2))
    changed = True
    while changed:                                     # merge overlapping rectangles
        changed = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if rects[i].intersection(rects[j]).area > 0:
                    u = rects[i].union(rects[j]).bounds
                    nx = math.ceil((u[2] - u[0]) / tile0 - 1e-6)
                    ny = math.ceil((u[3] - u[1]) / tile0 - 1e-6)
                    cx, cy = (u[0] + u[2]) / 2, (u[1] + u[3]) / 2
                    rects[i] = box(cx - nx * tile0 / 2, cy - ny * tile0 / 2,
                                   cx + nx * tile0 / 2, cy + ny * tile0 / 2)
                    del rects[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(rects, key=lambda r: (r.bounds[1], r.bounds[0]))


def _draw_poly(draw, poly, x0, y0, scale, fill):
    for p in getattr(poly, "geoms", [poly]):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        ext = [((x - x0) / scale, (y - y0) / scale) for x, y in p.exterior.coords]
        draw.polygon(ext, fill=fill)
        for ring in p.interiors:
            draw.polygon([((x - x0) / scale, (y - y0) / scale) for x, y in ring.coords],
                         fill=0)


def rasterise(polys, x0, y0, scale, size):
    """uint8 mask (size x size) for the tile whose top-left is (x0, y0) level-0."""
    tile = box(x0, y0, x0 + size * scale, y0 + size * scale)
    mask = np.zeros((size, size), np.uint8)
    for cls in PRIORITY:
        layer = Image.new("L", (size, size), 0)
        hit = False
        for g in polys[cls]:
            if not g.intersects(tile):
                continue
            one = Image.new("L", (size, size), 0)
            _draw_poly(ImageDraw.Draw(one), g, x0, y0, scale, 1)
            layer = Image.fromarray(np.maximum(np.asarray(layer), np.asarray(one)))
            hit = True
        if hit:
            mask[np.asarray(layer) > 0] = CLASS_VALUES[cls]
    return mask


def shift_polys(polys, dx, dy):
    from shapely.affinity import translate
    return {c: [translate(g, dx, dy) for g in gs] for c, gs in polys.items()}


# --------------------------------------------------------------------------- QC
QC_COLOURS = {"epidermis": (230, 60, 60), "dermis": (60, 160, 60), "adnexa": (60, 90, 230)}


def qc_image(mrxs, polys, rects, path, ds=32):
    thumb, d = mrxs.thumb(ds)
    im = Image.fromarray(thumb)
    dr = ImageDraw.Draw(im)
    for cls, gs in polys.items():
        for g in gs:
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon":
                    dr.line([(x / d, y / d) for x, y in p.exterior.coords],
                            fill=QC_COLOURS[cls], width=2)
    for r in rects:
        x0, y0, x1, y1 = r.bounds
        dr.rectangle([x0 / d, y0 / d, x1 / d, y1 / d], outline=(0, 0, 0), width=2)
    # crop to the rectangles with a margin
    xs = [v / d for r in rects for v in (r.bounds[0], r.bounds[2])]
    ys = [v / d for r in rects for v in (r.bounds[1], r.bounds[3])]
    m = 50
    im = im.crop((max(min(xs) - m, 0), max(min(ys) - m, 0),
                  min(max(xs) + m, im.width), min(max(ys) + m, im.height)))
    im.save(path, quality=85)


# --------------------------------------------------------------------------- main
def export_slide(slide_id, geojson, args):
    out = os.path.join(args.out_dir, slide_id)
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    os.makedirs(os.path.join(out, "mask"), exist_ok=True)

    mrxs = MrxsReader(os.path.join(args.slides, f"{slide_id}.mrxs"))
    polys = load_polygons(geojson)
    n_poly = {c: len(v) for c, v in polys.items()}
    log(f"{slide_id}: MRXS {mrxs.dims} mpp {mrxs.mpp:.5f}; polygons {n_poly}")

    allg = unary_union([g for gs in polys.values() for g in gs])
    if args.no_align:
        align = {"dx": 0.0, "dy": 0.0, "skipped": True}
    else:
        ome = OmeReader(os.path.join(args.slides_ome, f"{slide_id}.ome.tiff"))
        c = allg.representative_point()
        align = measure_offset(mrxs, ome, (c.x, c.y), args.min_peak_ratio)
        align["ome_dims"] = list(ome.dims)
    align["mrxs_dims"] = list(mrxs.dims)
    steps = "; ".join(f"ds{s['ds']:.0f}: ({s['dx']:.0f},{s['dy']:.0f}) peak {s['peak_ratio']:.1f}"
                      f"{'' if s['used'] else ' NOT USED'}" for s in align.get("steps", []))
    log(f"alignment OME->MRXS: dx={align['dx']:.1f} dy={align['dy']:.1f} px; "
        f"bounds {align.get('bounds_xy')}; origin before bounds "
        f"{[round(v) for v in align.get('origin_before_bounds', [])]}; {steps}")
    with open(os.path.join(out, "alignment.json"), "w") as fh:
        json.dump(align, fh, indent=2)
    if not args.no_align and not align["ok"]:
        sys.exit(f"{slide_id}: alignment not trusted; check {out}/alignment.json")

    for sub in ("img", "mask"):                       # drop tiles of an earlier export
        for f in os.listdir(os.path.join(out, sub)):
            if f.startswith(slide_id) and f.endswith(".png"):
                os.remove(os.path.join(out, sub, f))

    polys = shift_polys(polys, align["dx"], align["dy"])
    tile0 = args.tile_px * args.tile_mpp / mrxs.mpp            # tile size in level-0 px
    scale = tile0 / args.tile_px                                # level-0 px per output px
    rects = roi_rectangles(polys, tile0, args.merge_gap_um / mrxs.mpp)
    level = mrxs.level_for(scale)
    lds = mrxs.s.level_downsamples[level]
    read_px = math.ceil(tile0 / lds)
    log(f"tile = {tile0:.1f} level-0 px; read level {level} (ds {lds:.2f}, "
        f"{read_px} px -> {args.tile_px}); {len(rects)} ROI rectangle(s)")

    rows = []
    for ri, r in enumerate(rects):
        x0, y0, x1, y1 = r.bounds
        nx = round((x1 - x0) / tile0)
        ny = round((y1 - y0) / tile0)
        for iy in range(ny):
            for ix in range(nx):
                tx, ty = x0 + ix * tile0, y0 + iy * tile0
                rgb = mrxs.read(tx, ty, level, read_px, read_px)
                img = Image.fromarray(rgb)
                if img.size != (args.tile_px, args.tile_px):
                    img = img.resize((args.tile_px, args.tile_px), Image.BILINEAR)
                mask = rasterise(polys, tx, ty, scale, args.tile_px)
                name = f"{slide_id}_r{ri}_x{int(round(tx))}_y{int(round(ty))}.png"
                img.save(os.path.join(out, "img", name))
                Image.fromarray(mask).save(os.path.join(out, "mask", name))
                frac = np.bincount(mask.ravel(), minlength=4) / mask.size
                rows.append([slide_id, ri, ix, iy, int(round(tx)), int(round(ty)),
                             f"img/{name}", f"mask/{name}"] + [f"{v:.4f}" for v in frac])
        log(f"ROI {ri}: {nx}x{ny} tiles")

    with open(os.path.join(out, "tiles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "roi", "ix", "iy", "x0_mrxs", "y0_mrxs", "img", "mask",
                    "frac_background", "frac_epidermis", "frac_dermis", "frac_adnexa"])
        w.writerows(rows)
    qc_image(mrxs, polys, rects, os.path.join(out, "qc.jpg"))
    log(f"{slide_id}: {len(rows)} tiles written to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slide-index", type=int, help="index into the sorted annotated slides")
    ap.add_argument("--slide-id", help="alternatively, the slide id")
    ap.add_argument("--list", action="store_true", help="print the slide order and exit")
    ap.add_argument("--annotations", default=os.environ.get("HPC_ANNOTATIONS"))
    ap.add_argument("--slides", default=os.environ.get("HPC_SLIDES"))
    ap.add_argument("--slides-ome", default=os.environ.get("HPC_SLIDES_OME"))
    ap.add_argument("--out-dir", default=os.environ.get("HPC_TILES"))
    ap.add_argument("--tile-px", type=int, default=int(os.environ.get("TILE_PX", 1024)))
    ap.add_argument("--tile-mpp", type=float, default=float(os.environ.get("TILE_MPP", 0.5)))
    ap.add_argument("--merge-gap-um", type=float, default=200.0,
                    help="annotation gaps up to this size belong to one region")
    ap.add_argument("--min-peak-ratio", type=float, default=1.5,
                    help="minimum correlation peak / runner-up for a trusted alignment")
    ap.add_argument("--no-align", action="store_true", help="assume zero offset")
    args = ap.parse_args()

    slides = list_annotated(args.annotations)
    if args.list:
        for i, (s, p) in enumerate(slides):
            print(i, s, os.path.basename(p))
        return
    if args.slide_id:
        match = [x for x in slides if x[0] == args.slide_id]
    elif args.slide_index is not None:
        match = [slides[args.slide_index]]
    else:
        sys.exit("give --slide-index or --slide-id")
    if not match:
        sys.exit(f"slide {args.slide_id} has no non-empty annotation file")
    export_slide(*match[0], args)


if __name__ == "__main__":
    main()
