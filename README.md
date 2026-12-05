# derma_segment

Skin compartment segmentation (background / epidermis / dermis / adnexa) on
whole-slide images. SegFormer mit-b0 (TF, Hugging Face), initialised from the
BEACON tissue-segmentation model, optionally with an encoder pretrained on
SPIDER-skin tile labels.

Paths and fixed settings: [paths.env](paths.env). Conda env: [environment.yml](environment.yml).
Annotations and slide lists are not in git; copy them with rsync (see paths.env).

## Run order (HPC, from the code checkout)

```bash
E=--export=ALL,CONDA_ENV=derma_segment

# 1. SPIDER-skin 672 crops (done once)
bash slurm/submit_spider_672.sh <env>          # stage -> stitch array -> finalize

# 2. Training tiles from MRXS + geojson (one array task per annotated slide)
python src/export_tiles.py --list              # slide order
sbatch $E --array=0 slurm/export_tiles.sbatch  # one slide first: check alignment.json, qc.jpg
sbatch $E slurm/export_tiles.sbatch            # all 33

# 3. Smoke test on GPU, then the runs
sbatch $E -J smoke_seg   slurm/train_gpu.sbatch src/train_seg.py --run-name smoke_seg --init beacon --smoke
sbatch $E -J spider_b0   slurm/train_gpu.sbatch src/pretrain_spider.py --run-name spider_b0
sbatch $E -J armA_beacon slurm/train_gpu.sbatch src/train_seg.py --run-name armA_beacon --init beacon
sbatch $E -J armB_spider slurm/train_gpu.sbatch src/train_seg.py --run-name armB_spider \
       --init $HPC_RUNS/spider_b0/spider_encoder_seg.h5

# 4. Whole-slide inference with Arm A -> QuPath GeoJSON (cpu array, one task per MRXS)
mkdir -p $HPC_PREDICTIONS/logs
sbatch $E --array=0 slurm/infer_wsi.sbatch     # one slide first: check <slide>_qc.jpg
sbatch $E slurm/infer_wsi.sbatch               # all 424 (finished slides skipped)
```

| Script | What it does |
|---|---|
| `src/extract_spider_672.py` | SPIDER archive -> 672x672 crops of the kept classes |
| `src/build_spider_index.py` | index.csv of the crops from metadata.json (no image reads) |
| `src/spider_classes.py` | SPIDER class -> epidermis / dermis / adnexa |
| `src/export_tiles.py` | alignment OME->MRXS, ROI rectangles, 1024 px tiles at 0.5 um/px + masks |
| `src/seg_model.py` | model building, BEACON weight loading, head reset, metrics |
| `src/pretrain_spider.py` | Arm B step 1: encoder tile classification on SPIDER |
| `src/train_seg.py` | segmentation fine-tuning, 85:15 slide split, val IoU/Dice |
| `src/infer_wsi.py` | whole-slide inference -> class map -> QuPath GeoJSON polygons |
