[![DOI](https://zenodo.org/badge/1443868552.svg)](https://doi.org/10.5281/zenodo.23908545)
# EdgeAcousticsDL — TinySoundMTL-Net

Reproducible research implementation of supervised joint acoustic anomaly detection and machine-type classification from *Lightweight Multitask Deep Learning for Joint Acoustic Anomaly Detection and Machine Type Classification on Embedded Linux Devices*.

## Implemented

- 16-kHz, first-channel WAV ingestion; 1-s/0.5-s log-Mel windows (128 × 32); deterministic train-only per-band normalization.
- Recording-level, machine-ID × class × condition stratification and leak checks; held-out machine ID (LOMO) and machine-type fault-family surrogate (LOFO).
- Depthwise-separable CNN → three dilated causal residual TCN blocks → additive temporal attention → separate binary/4-class heads.
- Supervised multitask training, patience-based stopping, five seeds, saved checkpoints, validation-only anomaly threshold.
- Recording-level classification metrics, visualizations at 600 dpi, checkpoint evaluation, repeated-run statistics.
- Classical comparators; CNN/CNN-LSTM/CNN-GRU/CNN-attention and mobile neural comparators; backbone/attention/TCN/task ablations.
- Magnitude-based weight pruning; portable ONNX and optional ONNX Runtime QDQ INT8 post-training quantisation.
- Streaming 5-window aggregation, alert logs, WAV replay, optional microphone, CPU timing and memory benchmarking.
- Synthetic end-to-end smoke test and automated tests.

## Installation

Python 3.10–3.12 recommended. Use a virtual environment and a compatible CPU or CUDA installation of PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-extra.txt # optional extras for comparators/ONNX/microphone
python -m pytest -q
```

## Dataset

Official MIMII: <https://zenodo.org/records/3384388>. Download the four 6 dB archives (fan, pump, slider, valve), extract beneath `data/mimii/` and retain the `id_00`, `id_02`, `id_04`, `id_06`, `normal`, and `abnormal` directories. Dataset is not included. The loader uses the first waveform channel (Python index zero); it excludes archive paths explicitly identified as 0 dB or -6 dB. Verify the scanned manifest distribution against the paper's Table 2A: 18,019 recordings, including 14,719 normal and 3,300 anomalous. If count differs, inspect the directory structure before running full experiments.

```bash
python -m edgeacoustics prepare --data data/mimii --output data/split.csv --seed 42
python -m edgeacoustics train --manifest data/split.csv --output results/primary --config configs/default.json --cache data/features
python -m edgeacoustics evaluate --checkpoint results/primary/best.pt --manifest data/split.csv --output results/evaluation
```

Splits are performed per recording, before windowing; training statistics are reused for val, test, replay and deployment. The 10-second input WAV must produce 19 windows; shorter or longer recordings are rejected by the dataset loader.

## Experiments

```bash
python -m edgeacoustics experiment --kind primary --manifest data/split.csv --output results/primary5 --cache data/features
python -m edgeacoustics experiment --kind classical --manifest data/split.csv --output results/classical
python -m edgeacoustics experiment --kind deep_baselines --manifest data/split.csv --output results/deep
python -m edgeacoustics experiment --kind ablation --manifest data/split.csv --output results/ablation
python -m edgeacoustics experiment --kind lomo --manifest data/split.csv --output results/lomo
python -m edgeacoustics experiment --kind lofo --manifest data/split.csv --output results/lofo
python -m edgeacoustics stats --summary results/ablation/summary.json --output results/ablation/stats.json
```

Training for the full matrix is computationally expensive. Each run records its own checkpoint, normalization, best epoch, per-recording probabilities, threshold, test metrics and plots. Independent runs use `42`, `123`, `2024`, `2025`, `3407` by default. `configs/smoke.json` is for testing the softwareff. Classical comparisons use one averaged 256-dimensional log-Mel summary per recording whereas neural methods use 19 overlapping spectrogram windows; this deliberate representation difference must be stated when comparing algorithms.

## Export and runtime

```bash
python -m edgeacoustics compress --checkpoint results/primary/best.pt --manifest data/split.csv --output results/export --sparsity 0.30
python -m edgeacoustics benchmark --checkpoint results/primary/best.pt --output results/benchmark.json
python -m edgeacoustics replay --checkpoint results/primary/best.pt --audio path/to/recording.wav --output results/replay.jsonl
python -m edgeacoustics live --checkpoint results/primary/best.pt --output results/live.jsonl
```

`compress` emits `pruned.pt`, `model.onnx` and (with ONNX Runtime extras) `model_int8.onnx`. Quantization calibration uses train-only windows. The `benchmark` command measures inference and preprocessing + inference separately for a synthetic one-second window and documents its hardware and software environment. `replay` produces timestamped JSON Lines with anomaly scores, machine probabilities, warmup and alert flags. During a five-window warmup, alerts remain disabled. 



```bash
python scripts/make_demo.py --output demo_mimii --per-group 6
python -m edgeacoustics prepare --data demo_mimii --output demo_split.csv
python -m edgeacoustics train --manifest demo_split.csv --output demo_run --config configs/smoke.json
python -m edgeacoustics replay --checkpoint demo_run/best.pt --audio demo_mimii/fan/id_00/normal/0000.wav --output demo_replay.jsonl
```





### Using the exported INT8/ONNX file directly on embedded Linux

Copy `results/export/model_int8.onnx` (or `model.onnx`), `results/export/config.json` and `results/primary/normalization.npz` to the Linux device. Install a compatible ONNX Runtime Python wheel, then use:

```bash
python -m edgeacoustics replay-onnx --model results/export/model_int8.onnx --normalization results/primary/normalization.npz --audio path/to/recording.wav --output results/onnx_replay.jsonl --threshold 0.5
```

