#!/usr/bin/env python3
"""Extract 672x672 SPIDER-skin crops (centre 224 patch + one ring of context)
from the split archive spider-skin.tar.00 ... .NN.

Archive layout (checked on the HPC copy): ~2.7M single 224x224 patches
SPIDER-skin/images/patch_XXXXXXX.png in random order, then
SPIDER-skin/metadata.json as the LAST member. Each metadata record is one
labelled centre patch with a 5x5 context grid ("i_j" keys, row i, col j).

Three modes, run in order (Slurm: stage -> stitch array -> finalize):

  stage     Read metadata.json from the archive tail, keep records whose class
            maps to epidermis/dermis/adnexa (src/spider_classes.py), then make
            ONE sequential pass (tarfile "r|") over all parts concatenated and
            copy only the patches of the kept records' central 3x3 grids to
            the stage dir. Writes <stage>/metadata.json and
            <stage>/stage_report.json. Patches already staged with the right
            size are not rewritten, so a re-run resumes.
  stitch    Build the crops of one shard of the kept records
            (--shard i --n-shards N) from the staged patches. Crops that
            already exist are skipped. Writes <stage>/shards/<i>.json.
  finalize  Check every kept record has a readable 672x672 crop, write
            index.csv, failed.csv and summary.json (counts per class vs
            metadata.json), and delete the stage dir if all is clean.

Missing context patches (key absent in metadata) are filled black, like the
SPIDER reference loader. Each mode exits non-zero if its checks fail.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import sys
import tarfile
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spider_classes import MAPPED_CLASSES, map_class  # noqa: E402

PATCH = 224
GRID = 3                      # 3x3 patches -> 672x672
FULL = 5                      # SPIDER grid is 5x5
LO = (FULL - GRID) // 2       # 1
CENTRE = FULL // 2            # 2
CROP = GRID * PATCH           # 672


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- archive reader
class MultiPartReader(io.RawIOBase):
    """Read-only, seekable view of parts concatenated in order."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = []
        s = 0
        for n in self.sizes:
            self.starts.append(s)
            s += n
        self.total = s
        self.pos = 0
        self._idx = None
        self._fh = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.total + offset
        return self.pos

    def _part(self, pos):
        for i in range(len(self.starts) - 1, -1, -1):
            if pos >= self.starts[i]:
                return i
        return 0

    def readinto(self, b):
        if self.pos >= self.total:
            return 0
        i = self._part(self.pos)
        if i != self._idx:
            if self._fh:
                self._fh.close()
            self._fh = open(self.paths[i], "rb", buffering=0)
            self._idx = i
        local = self.pos - self.starts[i]
        if self._fh.tell() != local:
            self._fh.seek(local)
        want = min(len(b), self.sizes[i] - local)
        n = self._fh.readinto(memoryview(b)[:want])
        if not n:
            raise IOError(f"short read in {self.paths[i]} at {local}")
        self.pos += n
        return n

    def close(self):
        if self._fh:
            self._fh.close()
        super().close()


def list_parts(spider_dir):
    pat = re.compile(r"^spider-skin\.tar\.(\d+)$")
    found = sorted(
        (int(m.group(1)), os.path.join(spider_dir, f))
        for f in os.listdir(spider_dir)
        if (m := pat.match(f))
    )
    if not found:
        sys.exit(f"no spider-skin.tar.NN parts in {spider_dir}")
    nums = [n for n, _ in found]
    if nums != list(range(len(nums))):
        sys.exit(f"parts are not contiguous from 00: {nums}")
    return [p for _, p in found]


def read_metadata_from_tail(reader, tail_bytes):
    """Find the metadata.json header near the end of the archive and read it."""
    needle = b"metadata.json\x00"
    while True:
        start = max(0, reader.total - tail_bytes)
        start -= start % tarfile.BLOCKSIZE
        reader.seek(start)
        buf = reader.read(reader.total - start)
        hit = buf.rfind(needle)
        while hit != -1:
            hdr_at = (hit // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
            try:
                ti = tarfile.TarInfo.frombuf(
                    buf[hdr_at:hdr_at + tarfile.BLOCKSIZE], "utf-8", "surrogateescape")
            except tarfile.HeaderError:
                ti = None
            if ti is not None and posixpath.basename(ti.name) == "metadata.json":
                data_at = start + hdr_at + tarfile.BLOCKSIZE
                reader.seek(data_at)
                data = reader.read(ti.size)
                if len(data) != ti.size:
                    sys.exit("metadata.json truncated in tail read")
                log(f"metadata.json found at archive offset {data_at:,} "
                    f"({ti.size / 1e6:.1f} MB)")
                return data
            hit = buf.rfind(needle, 0, hit)
        if start == 0:
            sys.exit("metadata.json not found in archive")
        tail_bytes *= 2
        log(f"metadata.json not in tail, retrying with {tail_bytes / 1e9:.1f} GB")


# --------------------------------------------------------------------------- plan
def crop_patch_names(rec):
    """[(row, col, patch_name or None)] for the central 3x3 grid."""
    out = []
    ctx = rec.get("context_info") or {}
    for i in range(LO, LO + GRID):
        for j in range(LO, LO + GRID):
            if i == CENTRE and j == CENTRE:
                name = rec["image_name"]
            else:
                name = ctx.get(f"{i}_{j}")
            out.append((i - LO, j - LO, posixpath.basename(name) if name else None))
    return out


def stage_path(stage_dir, name):
    digits = re.sub(r"\D", "", name)
    sub = digits[-2:] if len(digits) >= 2 else "xx"
    return os.path.join(stage_dir, sub, name)


class Plan:
    """Kept records in metadata order, with output paths and patch grids."""

    def __init__(self, records):
        self.records = records
        self.meta_counts = collections.Counter(r["class"] for r in records)
        self.kept = []                      # [(rec idx, mapped class, rel out path)]
        self.dropped = collections.Counter()
        seen = set()
        for idx, r in enumerate(records):
            m = map_class(r["class"])       # raises on an unknown class
            if m is None:
                self.dropped[r["class"]] += 1
                continue
            stem = os.path.splitext(posixpath.basename(r["image_name"]))[0]
            rel = posixpath.join("images", m, f"{stem}.png")
            if rel in seen:
                rel = posixpath.join("images", m, f"{stem}__rec{idx}.png")
            seen.add(rel)
            self.kept.append((idx, m, rel))

    def needed_patches(self):
        names = set()
        for idx, _, _ in self.kept:
            names.update(n for _, _, n in crop_patch_names(self.records[idx]) if n)
        return names


def load_stage_metadata(stage_dir):
    path = os.path.join(stage_dir, "metadata.json")
    with open(path, "rb") as fh:
        data = fh.read()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def crop_ok(path):
    try:
        if os.path.getsize(path) == 0:
            return False
        with Image.open(path) as im:
            return im.size == (CROP, CROP)
    except (OSError, ValueError):
        return False


# --------------------------------------------------------------------------- stage
def cmd_stage(args):
    t0 = time.time()
    parts = list_parts(args.spider_dir)
    reader = MultiPartReader(parts)
    log(f"{len(parts)} parts, {reader.total / 1e9:.1f} GB")

    meta_bytes = read_metadata_from_tail(reader, args.tail_bytes)
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    records = json.loads(meta_bytes)
    plan = Plan(records)
    needed = plan.needed_patches()
    log(f"{len(records):,} records; kept {len(plan.kept):,}, "
        f"dropped {sum(plan.dropped.values()):,}; {len(needed):,} distinct patches needed")

    os.makedirs(args.stage_dir, exist_ok=True)
    tmp = os.path.join(args.stage_dir, "metadata.json.partial")
    with open(tmp, "wb") as fh:
        fh.write(meta_bytes)
    os.replace(tmp, os.path.join(args.stage_dir, "metadata.json"))
    del meta_bytes

    members = written = reused = 0
    got = set()
    meta_stream_sha = None
    reader.seek(0)
    stream = io.BufferedReader(reader, buffer_size=16 << 20)
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        for m in tf:
            members += 1
            if members % args.log_every == 0:
                log(f"{members:,} members | {reader.tell() / 1e9:.1f}/{reader.total / 1e9:.1f} GB"
                    f" | staged {len(got):,}/{len(needed):,} (reused {reused:,})"
                    f" | {(time.time() - t0) / 60:.1f} min")
            if not m.isfile():
                continue
            base = posixpath.basename(m.name)
            if base == "metadata.json":
                meta_stream_sha = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                continue
            if base not in needed or base in got:
                continue
            sp = stage_path(args.stage_dir, base)
            if os.path.exists(sp) and os.path.getsize(sp) == m.size:
                reused += 1
            else:
                data = tf.extractfile(m).read()
                os.makedirs(os.path.dirname(sp), exist_ok=True)
                with open(sp + ".partial", "wb") as fh:
                    fh.write(data)
                os.replace(sp + ".partial", sp)
                written += 1
            got.add(base)

    missing = sorted(needed - got)
    report = {
        "parts": len(parts),
        "archive_bytes": reader.total,
        "members_streamed": members,
        "records_metadata": len(records),
        "records_kept": len(plan.kept),
        "patches_needed": len(needed),
        "patches_staged": len(got),
        "patches_written": written,
        "patches_reused": reused,
        "patches_missing": len(missing),
        "patches_missing_first": missing[:50],
        "metadata_sha256_tail": meta_sha,
        "metadata_sha256_stream": meta_stream_sha,
        "metadata_identical": meta_stream_sha == meta_sha,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.stage_dir, "stage_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    log(json.dumps(report, indent=2))
    if not report["metadata_identical"]:
        sys.exit("stage NOT CLEAN: metadata.json in stream differs from tail copy")
    # Missing patches are reported, not fatal here: finalize lists the affected records.
    log("stage done")


# --------------------------------------------------------------------------- stitch
def cmd_stitch(args):
    t0 = time.time()
    records, _ = load_stage_metadata(args.stage_dir)
    plan = Plan(records)
    shard = plan.kept[args.shard::args.n_shards]
    log(f"shard {args.shard}/{args.n_shards}: {len(shard):,} of {len(plan.kept):,} kept records")
    for c in MAPPED_CLASSES:
        os.makedirs(os.path.join(args.out_dir, "images", c), exist_ok=True)

    written = skipped = 0
    failed = []
    for k, (idx, _, rel) in enumerate(shard, 1):
        dst = os.path.join(args.out_dir, rel)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            skipped += 1
            continue
        canvas = Image.new("RGB", (CROP, CROP))
        missing = []
        for r, c, name in crop_patch_names(records[idx]):
            if name is None:
                continue
            sp = stage_path(args.stage_dir, name)
            try:
                with Image.open(sp) as im:
                    im = im.convert("RGB")
                    if im.size != (PATCH, PATCH):
                        im = im.resize((PATCH, PATCH))
                    canvas.paste(im, (c * PATCH, r * PATCH))
            except OSError:
                missing.append(name)
        if missing:
            failed.append({"image_name": records[idx]["image_name"], "missing": missing})
            continue
        canvas.save(dst + ".partial", format="PNG")
        os.replace(dst + ".partial", dst)
        written += 1
        if k % 1000 == 0:
            log(f"{k:,}/{len(shard):,} | {(time.time() - t0) / 60:.1f} min")

    rep = {"shard": args.shard, "n_shards": args.n_shards, "records": len(shard),
           "written": written, "skipped_existing": skipped, "failed": failed,
           "minutes": round((time.time() - t0) / 60, 1)}
    os.makedirs(os.path.join(args.stage_dir, "shards"), exist_ok=True)
    with open(os.path.join(args.stage_dir, "shards", f"{args.shard:04d}.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    log(f"written {written:,}, skipped {skipped:,}, failed {len(failed):,}, "
        f"{rep['minutes']} min")
    if failed:
        sys.exit(1)


# --------------------------------------------------------------------------- finalize
def cmd_finalize(args):
    t0 = time.time()
    records, meta_sha = load_stage_metadata(args.stage_dir)
    with open(os.path.join(args.stage_dir, "stage_report.json")) as fh:
        stage = json.load(fh)
    plan = Plan(records)
    log(f"checking {len(plan.kept):,} crops")

    ok, bad = [], []
    for k, (idx, m, rel) in enumerate(plan.kept, 1):
        (ok if crop_ok(os.path.join(args.out_dir, rel)) else bad).append((idx, m, rel))
        if k % 20000 == 0:
            log(f"checked {k:,}")

    written = collections.Counter()
    written_mapped = collections.Counter()
    split_counts = collections.Counter()
    idx_path = os.path.join(args.out_dir, "index.csv")
    with open(idx_path + ".partial", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "image_name", "spider_class", "mapped_class",
                    "slide_id", "split", "missing_context"])
        for idx, m, rel in ok:
            r = records[idx]
            n_miss = sum(1 for _, _, n in crop_patch_names(r) if n is None)
            w.writerow([rel, r["image_name"], r["class"], m,
                        r.get("slide_id", ""), r.get("split", ""), n_miss])
            written[r["class"]] += 1
            written_mapped[m] += 1
            split_counts[(m, r.get("split", ""))] += 1
    os.replace(idx_path + ".partial", idx_path)

    with open(os.path.join(args.out_dir, "failed.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "image_name", "spider_class"])
        for idx, m, rel in bad:
            w.writerow([rel, records[idx]["image_name"], records[idx]["class"]])

    per_class = {}
    for cls, n_meta in sorted(plan.meta_counts.items()):
        m = map_class(cls)
        per_class[cls] = {"mapped": m, "metadata": n_meta,
                          "written": written.get(cls, 0) if m else 0,
                          "match": (written.get(cls, 0) == n_meta) if m else None}
    counts_ok = all(v["match"] for v in per_class.values() if v["mapped"])
    partials = []
    for root, _, files in os.walk(os.path.join(args.out_dir, "images")):
        partials += [os.path.join(root, f) for f in files if f.endswith(".partial")]
    for p in partials:
        os.remove(p)

    summary = {
        "stage": {k: stage[k] for k in ("parts", "archive_bytes", "members_streamed",
                                        "patches_needed", "patches_staged",
                                        "patches_missing", "metadata_identical", "minutes")},
        "records_metadata": len(records),
        "records_kept": len(plan.kept),
        "records_dropped": sum(plan.dropped.values()),
        "crops_ok": len(ok),
        "crops_bad_or_missing": len(bad),
        "crops_with_missing_context": sum(
            1 for idx, _, _ in ok
            if any(n is None for _, _, n in crop_patch_names(records[idx]))),
        "partial_files_removed": len(partials),
        "per_spider_class": per_class,
        "per_mapped_class": dict(written_mapped),
        "per_mapped_class_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(split_counts.items())},
        "metadata_sha256": meta_sha,
        "metadata_identical": stage["metadata_identical"]
        and stage["metadata_sha256_tail"] == meta_sha,
        "counts_match_metadata": counts_ok,
        "crop_size": CROP,
        "finalize_minutes": round((time.time() - t0) / 60, 1),
    }
    clean = not bad and counts_ok and summary["metadata_identical"]
    summary["clean"] = clean
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    log(json.dumps({k: v for k, v in summary.items() if k != "per_spider_class"}, indent=2))

    if not clean:
        log(f"NOT CLEAN: bad={len(bad)} counts_match={counts_ok} "
            f"metadata_identical={summary['metadata_identical']}; stage dir kept")
        sys.exit(1)
    if not args.keep_stage:
        shutil.rmtree(args.stage_dir, ignore_errors=True)
        log(f"removed stage dir {args.stage_dir}")
    log("CLEAN: all kept records written, metadata identical, counts match")


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage")
    s.add_argument("--spider-dir", required=True, help="folder with spider-skin.tar.NN")
    s.add_argument("--stage-dir", required=True)
    s.add_argument("--tail-bytes", type=int, default=1 << 30)
    s.add_argument("--log-every", type=int, default=100_000)

    s = sub.add_parser("stitch")
    s.add_argument("--stage-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--n-shards", type=int, required=True)

    s = sub.add_parser("finalize")
    s.add_argument("--stage-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--keep-stage", action="store_true")

    args = ap.parse_args()
    {"stage": cmd_stage, "stitch": cmd_stitch, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
