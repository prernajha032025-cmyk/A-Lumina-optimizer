# A-Lumina

Agreement-Gated, RMS-Scaled Single-State Optimizer. This repository contains the
PyTorch implementation, integrity checks, CPU-verified benchmarks, statistical
analysis, and the manuscript sources.

Sign-agreement masking and cautious weight decay are prior art (Cautious
Optimizers; Cautious Weight Decay). A-Lumina studies a controlled single-state
composition of those mechanisms with on-the-fly RMS gating.

## Hardware profiles

- `--profile cpu-laptop` (default): CPU-only laptop runs. Results are labeled
  **CPU-Verified Local Benchmarks**. CUDA peak VRAM and GPU tokens/sec are not
  claimed from these runs.
- `--profile gpu-full`: larger Colab/Kaggle protocol. See the manuscript GPU
  scaling subsection.

## Reproduce

Run these commands from the repository root, the folder that contains
`requirements.txt` and `scripts/`. They fail if the current directory is
`paper/` or another subdirectory.

```bash
cd /path/to/A-Lumina-optimizer
python -m pip install -r requirements.txt
python -m src.utils.write_env_manifest --profile cpu-laptop
python -m src.integrity.verify_integrity
bash scripts/run_all.sh --smoke
bash scripts/run_all.sh --cpu-full
python -m src.analysis.stats_and_plots --profile cpu-laptop
cd paper && latexmk -pdf main.tex
```

The path-safe launcher works from any current directory:

```bash
python scripts/run_pipeline.py --install --cpu-full
```

On Windows, from the repository root:

```powershell
powershell -File scripts\run_pipeline.ps1 -Install -CpuFull
```

Git Bash can also run `scripts/run_all.sh`. Thread counts are pinned
through `ALUMINA_THREADS` (default 4).

## Merge Colab/Kaggle GPU outputs

Upload or clone the full repository, then run from the repository root
on the GPU runtime:

```bash
cd /path/to/A-Lumina-optimizer
python -m pip install -r requirements.txt
bash scripts/run_all.sh --gpu-full
```

The path-safe equivalent is:

```bash
python scripts/run_pipeline.py --install --gpu-full
```

Copy `results/gpu_summary/stats_summary.json` from that runtime into this
repository at `results/gpu_summary/stats_summary.json`, then merge without
overwriting the CPU provenance:

```bash
python scripts/merge_gpu_results.py
```

The merge writes `results/merged_summary.json`. CPU records remain in
`results/stats_summary.json`.

If a GPU runtime stops after some stages have written JSON files, keep that
`results/` folder and resume from the repository root:

```bash
cd /path/to/A-Lumina-optimizer
bash scripts/run_all.sh --gpu-full --resume
```

`--resume` skips a learning-rate search only when `results/lr_search/*.json`
records the same profile. It skips a benchmark record only when that JSON file
records the same profile, so CPU files left in the clone are recomputed. A new
Colab runtime wipes `/content` unless the partial `results/` folder was saved.

## Layout

- `src/optimizers/` optimizer implementations
- `src/integrity/` integrity gate
- `src/benchmarks/` synthetic, vision, and NLP runners
- `src/experiments/` ablations and sensitivity
- `src/analysis/` statistics, tables, and figures
- `results/` raw logs and summaries
- `paper/` manuscript, generated tables, and figures
