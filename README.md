# V2V Eval Phase 2 (1.3B) - Standalone Package

Self-contained evaluation pipeline for OmniAvatar 1.3B V2V phase 2 checkpoints.

## Structure

```
eval_phase2_1.3B/
├── scripts/
│   ├── run_v2v_eval_phase2_1.3B.sh   # Main eval script
│   ├── inference_v2v.py               # V2V inference
│   └── eval_aligned_crops.py          # GT-aligned crop metrics
├── configs/
│   └── inference_v2v_1.3B.yaml        # 1.3B inference config
└── OmniAvatar/                        # Core package (inference code)
```

## Prerequisites

### 1. Conda environments

- **omniavatar**: Main inference env (torch, transformers, peft, insightface, etc.)
- **latentsync-metrics**: Metrics env (FID, FVD, SSIM, CSIM, SyncNet, LMD)

### 2. Pretrained models

Referenced in `configs/inference_v2v_1.3B.yaml` (adjust paths as needed):
- `pretrained_models/Wan2.1-T2V-1.3B/` (DiT, T5, VAE)
- `pretrained_models/wav2vec2-base-960h/`
- `checkpoints/auxiliary/` (insightface models for face detection)

### 3. Trained checkpoints

1.3B phase 2 experiment output with `step-*.pt` files.

### 4. Validation data

- Input files: `/tmp/v2v_eval_inputs/{hdtf,hallo3}_latentsync.txt`
- GT videos: validation dirs with `sub_clip.mp4` per sample
- Face caches: precomputed face detection results

### 5. Metrics repo

Clone [latentsync-metrics](https://github.com/anthropics/latentsync-metrics) (or equivalent).

## Paths to update

Edit `scripts/run_v2v_eval_phase2_1.3B.sh` and update these variables:

| Variable | Description |
|---|---|
| `EXP_PATH` | Directory containing `step-*.pt` checkpoints |
| `INPUT_DIR` | Directory with `{hdtf,hallo3}_latentsync.txt` input files |
| `OUTPUT_BASE` | Where to write outputs |
| `TORCHRUN` | Path to torchrun binary in omniavatar env |
| `METRICS_PYTHON` | Path to python binary in latentsync-metrics env |
| `CONDA_METRICS` | Path to bin dir of latentsync-metrics env |
| `METRICS_REPO` | Path to latentsync-metrics repo |
| `FC_HDTF` / `FC_HALLO3` | Face cache directories |
| `GT_HDTF` / `GT_HALLO3` | Ground truth video directories |

Also update model paths in `configs/inference_v2v_1.3B.yaml`.

## Usage

```bash
cd eval_phase2_1.3B

# Run with default step (2500)
bash scripts/run_v2v_eval_phase2_1.3B.sh

# Run with specific step
bash scripts/run_v2v_eval_phase2_1.3B.sh 10000
```

Uses GPU 2 (hdtf) and GPU 3 (hallo3) in parallel. Edit the `run_pipeline` calls at the bottom of the script to change GPU assignments.
