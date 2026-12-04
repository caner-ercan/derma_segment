#!/usr/bin/env python3
"""Write index.csv for the SPIDER 672 crops without opening any image.

Uses metadata.json (from the stage dir, or a copy already in the output dir)
and one directory listing per class to see which crops exist. Copies
metadata.json next to index.csv so the stage dir can be removed later.

  python src/build_spider_index.py --out-dir $HPC_SPIDER_TILES \
      [--metadata $HPC_SCRATCH/spider_stage/metadata.json]
"""

import argparse
import collections
import csv
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_spider_672 import Plan, crop_patch_names  # noqa: E402
from spider_classes import MAPPED_CLASSES  # noqa: E402

COLUMNS = ["path", "image_name", "spider_class", "mapped_class",
           "slide_id", "split", "missing_context"]


def build_index(out_dir, metadata=None):
    local_meta = os.path.join(out_dir, "metadata.json")
    if metadata and os.path.abspath(metadata) != os.path.abspath(local_meta):
        shutil.copyfile(metadata, local_meta + ".partial")
        os.replace(local_meta + ".partial", local_meta)
    if not os.path.exists(local_meta):
        sys.exit(f"no metadata.json in {out_dir}; pass --metadata")
    with open(local_meta) as fh:
        records = json.load(fh)
    plan = Plan(records)

    present = set()
    for c in MAPPED_CLASSES:
        d = os.path.join(out_dir, "images", c)
        if os.path.isdir(d):
            with os.scandir(d) as it:
                present.update(f"images/{c}/{e.name}" for e in it
                               if e.name.endswith(".png") and e.stat().st_size > 0)

    rows, missing = [], collections.Counter()
    for idx, m, rel in plan.kept:
        r = records[idx]
        if rel not in present:
            missing[m] += 1
            continue
        n_miss = sum(1 for _, _, n in crop_patch_names(r) if n is None)
        rows.append([rel, r["image_name"], r["class"], m,
                     r.get("slide_id", ""), r.get("split", ""), n_miss])

    path = os.path.join(out_dir, "index.csv")
    with open(path + ".partial", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)
    os.replace(path + ".partial", path)

    counts = collections.Counter((row[3], row[5]) for row in rows)
    print(f"index.csv: {len(rows):,} of {len(plan.kept):,} kept crops present")
    for (m, s), n in sorted(counts.items()):
        print(f"  {m:10s} {s:6s} {n:7,}")
    if missing:
        print(f"  missing crops per class: {dict(missing)}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--metadata", default=None)
    args = ap.parse_args()
    build_index(args.out_dir, args.metadata)


if __name__ == "__main__":
    main()
