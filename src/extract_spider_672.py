#!/usr/bin/env python3
"""Extract 672x672 SPIDER-skin crops (centre 224 patch + one ring of context)
from the split archive spider-skin.tar.00 ... .NN in one sequential pass.

Archive layout (checked on the HPC copy): ~2.7M single 224x224 patches
SPIDER-skin/images/patch_XXXXXXX.png in random order, then
SPIDER-skin/metadata.json as the LAST member. Each metadata record is one
labelled centre patch with a 5x5 context grid ("i_j" keys, row i, col j).

Steps
  1. Read metadata.json from the archive tail (seek into the last part; only
     that member is read, no images).
  2. Keep records whose class maps to epidermis/dermis/adnexa
     (src/spider_classes.py). Collect the 9 patch names of each record's
     central 3x3 grid.
  3. One sequential stream (tarfile "r|") over all parts concatenated. A
     needed patch is written to a staging dir on scratch; when all patches of
     a record have arrived, the 672 crop is stitched and saved, and patches no
     other pending record needs are deleted from staging.
  4. Write index.csv, failed.csv (records that could not be completed) and
     summary.json (counts per class vs metadata.json).

Missing context patches (key absent in metadata) are filled black, like the
SPIDER reference loader. Re-running skips crops that already exist.
Exit code 0 only if every kept record was written and the metadata.json met
in the stream is identical to the one read from the tail.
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


# --------------------------------------------------------------------------- planning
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


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spider-dir", required=True, help="folder with spider-skin.tar.NN")
    ap.add_argument("--out-dir", required=True, help="output root (images/, index.csv, ...)")
    ap.add_argument("--stage-dir", required=True, help="scratch dir for staged patches")
    ap.add_argument("--tail-bytes", type=int, default=1 << 30,
                    help="initial tail size searched for metadata.json")
    ap.add_argument("--keep-stage", action="store_true", help="do not delete stage dir")
    ap.add_argument("--log-every", type=int, default=100_000, help="members between logs")
    args = ap.parse_args()

    t0 = time.time()
    parts = list_parts(args.spider_dir)
    reader = MultiPartReader(parts)
    log(f"{len(parts)} parts, {reader.total / 1e9:.1f} GB")

    # 1. metadata from the tail
    meta_bytes = read_metadata_from_tail(reader, args.tail_bytes)
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    records = json.loads(meta_bytes)
    del meta_bytes
    log(f"{len(records):,} records in metadata.json")

    # 2. plan
    meta_counts = collections.Counter(r["class"] for r in records)
    kept, dropped = [], collections.Counter()
    for idx, r in enumerate(records):
        m = map_class(r["class"])          # raises on unknown class
        if m is None:
            dropped[r["class"]] += 1
        else:
            kept.append((idx, m))
    log(f"kept {len(kept):,} records, dropped {sum(dropped.values()):,}")

    img_dir = os.path.join(args.out_dir, "images")
    for c in MAPPED_CLASSES:
        os.makedirs(os.path.join(img_dir, c), exist_ok=True)
    os.makedirs(args.stage_dir, exist_ok=True)

    seen_out = set()
    out_rel = {}                                    # rec idx -> relative crop path
    pending = {}                                    # rec idx -> missing patch count
    grid = {}                                       # rec idx -> [(r, c, name)]
    users = collections.defaultdict(list)           # patch -> rec idxs still needing it
    n_skipped_existing = 0
    n_missing_ctx = collections.Counter()
    for idx, mapped in kept:
        rec = records[idx]
        stem = os.path.splitext(posixpath.basename(rec["image_name"]))[0]
        rel = posixpath.join("images", mapped, f"{stem}.png")
        if rel in seen_out:
            rel = posixpath.join("images", mapped, f"{stem}__rec{idx}.png")
        seen_out.add(rel)
        out_rel[idx] = rel
        g = crop_patch_names(rec)
        n_missing_ctx[idx] = sum(1 for _, _, n in g if n is None)
        dst = os.path.join(args.out_dir, rel)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            n_skipped_existing += 1
            continue
        grid[idx] = g
        names = {n for _, _, n in g if n is not None}
        pending[idx] = len(names)
        for n in names:
            users[n].append(idx)
    log(f"to write: {len(pending):,} crops (existing skipped: {n_skipped_existing:,}); "
        f"{len(users):,} distinct patches needed")

    # 3. stream
    def write_crop(idx):
        canvas = Image.new("RGB", (CROP, CROP))
        for r, c, name in grid[idx]:
            if name is None:
                continue
            with Image.open(stage_path(args.stage_dir, name)) as im:
                im = im.convert("RGB")
                if im.size != (PATCH, PATCH):
                    im = im.resize((PATCH, PATCH))
                canvas.paste(im, (c * PATCH, r * PATCH))
        dst = os.path.join(args.out_dir, out_rel[idx])
        tmp = dst + ".partial"
        canvas.save(tmp, format="PNG")
        os.replace(tmp, dst)

    remaining_users = {n: len(v) for n, v in users.items()}
    staged_now = staged_peak = staged_bytes = 0
    done = 0
    meta_stream_sha = None
    members = 0
    reader.seek(0)
    stream = io.BufferedReader(reader, buffer_size=16 << 20)
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        for m in tf:
            members += 1
            if members % args.log_every == 0:
                el = time.time() - t0
                log(f"{members:,} members | {reader.tell() / 1e9:.1f}/{reader.total / 1e9:.1f} GB"
                    f" | crops {done:,}/{len(pending) + done:,} | staged {staged_now:,}"
                    f" (peak {staged_peak:,}) | {el / 60:.1f} min")
            if not m.isfile():
                continue
            base = posixpath.basename(m.name)
            if base == "metadata.json":
                meta_stream_sha = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                continue
            if base not in users:
                continue
            data = tf.extractfile(m).read()
            sp = stage_path(args.stage_dir, base)
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            with open(sp, "wb") as fh:
                fh.write(data)
            staged_now += 1
            staged_bytes += len(data)
            staged_peak = max(staged_peak, staged_now)
            for idx in users.pop(base):
                pending[idx] -= 1
                if pending[idx] == 0:
                    write_crop(idx)
                    del pending[idx]
                    done += 1
                    for _, _, n in grid[idx]:
                        if n is None:
                            continue
                        remaining_users[n] -= 1
                        if remaining_users[n] == 0:
                            os.remove(stage_path(args.stage_dir, n))
                            staged_now -= 1
                    del grid[idx]
    log(f"stream finished: {members:,} members, {done:,} crops written")

    # 4. outputs
    failed = set(pending)
    idx_path = os.path.join(args.out_dir, "index.csv")
    written = collections.Counter()
    written_mapped = collections.Counter()
    split_counts = collections.Counter()
    with open(idx_path + ".partial", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "image_name", "spider_class", "mapped_class",
                    "slide_id", "split", "missing_context"])
        for idx, mapped in kept:
            if idx in failed:
                continue
            r = records[idx]
            w.writerow([out_rel[idx], r["image_name"], r["class"], mapped,
                        r.get("slide_id", ""), r.get("split", ""), n_missing_ctx[idx]])
            written[r["class"]] += 1
            written_mapped[mapped] += 1
            split_counts[(mapped, r.get("split", ""))] += 1
    os.replace(idx_path + ".partial", idx_path)

    with open(os.path.join(args.out_dir, "failed.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_name", "spider_class", "missing_patches"])
        for idx in sorted(failed):
            r = records[idx]
            miss = sorted({n for _, _, n in grid[idx] if n and n in users})
            w.writerow([r["image_name"], r["class"], ";".join(miss)])

    per_class = {}
    for cls, n_meta in sorted(meta_counts.items()):
        m = map_class(cls)
        per_class[cls] = {"mapped": m, "metadata": n_meta,
                          "written": written.get(cls, 0) if m else 0,
                          "match": (written.get(cls, 0) == n_meta) if m else None}
    ok_counts = all(v["match"] for v in per_class.values() if v["mapped"])
    meta_ok = meta_stream_sha == meta_sha
    summary = {
        "parts": len(parts),
        "archive_bytes": reader.total,
        "members_streamed": members,
        "records_metadata": len(records),
        "records_kept": len(kept),
        "records_dropped": sum(dropped.values()),
        "crops_written_this_run": done,
        "crops_existing_skipped": n_skipped_existing,
        "crops_failed": len(failed),
        "crops_with_missing_context": sum(1 for i, _ in kept if n_missing_ctx[i] > 0),
        "per_spider_class": per_class,
        "per_mapped_class": dict(written_mapped),
        "per_mapped_class_split": {f"{k[0]}/{k[1]}": v for k, v in sorted(split_counts.items())},
        "staged_patch_peak": staged_peak,
        "staged_bytes_total": staged_bytes,
        "metadata_sha256_tail": meta_sha,
        "metadata_sha256_stream": meta_stream_sha,
        "metadata_identical": meta_ok,
        "counts_match_metadata": ok_counts,
        "crop_size": CROP,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    log(json.dumps({k: v for k, v in summary.items() if k != "per_spider_class"}, indent=2))

    if not args.keep_stage:
        shutil.rmtree(args.stage_dir, ignore_errors=True)

    if failed or not meta_ok or not ok_counts:
        log(f"NOT CLEAN: failed={len(failed)} metadata_identical={meta_ok} "
            f"counts_match={ok_counts}")
        sys.exit(1)
    log("CLEAN: all kept records written, metadata identical, counts match")


if __name__ == "__main__":
    main()
