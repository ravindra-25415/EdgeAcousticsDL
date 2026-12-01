[![DOI](https://zenodo.org/badge/1443868552.svg)](https://doi.org/10.5281/zenodo.23908545)

# EdgeAcousticsDL — TinySoundMTL-Net

TinySoundMTL-Net is a lightweight multitask deep learning model for acoustic anomaly detection and machine-type classification on embedded Linux. It detects abnormal operating sounds and identifies four machine types from WAV recordings: fan, pump, slider, and valve.

## Features

- First-channel WAV processing at 16 kHz with 1-second log-Mel windows, a 0.5-second hop, and a 128 × 32 spectrogram per window.
- Deterministic per-band normalization fitted on the training split and reused for validation, testing, replay, and deployment.
- Recording-level splits stratified by machine ID, machine type, and operating condition, with data leakage checks.
- Leave-one-machine-ID-out (LOMO) and leave-one-fault-family-out (LOFO) evaluation. LOFO uses machine type as a proxy for fault family.
- A depthwise-separable CNN, three dilated causal residual temporal convolutional network (TCN) blocks, and additive temporal attention.
- Separate binary anomaly detection and four-class machine-type classification heads.
- Supervised multitask training with early stopping, checkpoint saving, and validation-based anomaly threshold selection.
- Recording-level metrics, 600 dpi plots, repeated-run statistics, baseline comparisons, and ablation studies.
- Magnitude-based weight pruning, ONNX export, and optional INT8 quantization with ONNX Runtime.
- Five-window streaming aggregation, WAV replay, optional microphone input, alert logs, and CPU timing and memory benchmarks.

## Installation

Run the commands from the repository root. Python 3.10–3.12 is recommended. Use a PyTorch installation compatible with your CPU or CUDA environment.

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and run the automated tests:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Install optional dependencies for additional baselines, ONNX, and microphone support:

```bash
python -m pip install -r requirements-extra.txt
```

## Dataset Setup

Download the four **6 dB** archives from the [official MIMII dataset](https://zenodo.org/records/3384388) and extract them under `data/mimii/`. Preserve the machine-type directories (`fan`, `pump`, `slider`, `valve`), machine-ID directories (`id_00`, `id_02`, `id_04`, `id_06`), and condition directories (`normal`, `abnormal`).

The loader reads the first waveform channel and skips paths explicitly marked as 0 dB or −6 dB. The expected dataset contains **18,019 recordings**, including **14,719 normal** and **3,300 anomalous** recordings. If the scanned counts differ, check the selected archives and extracted directory structure before training.

## Prepare, Train, and Evaluate

```bash
python -m edgeacoustics prepare --data data/mimii --output data/split.csv --seed 42
python -m edgeacoustics train --manifest data/split.csv --output results/primary --config configs/default.json --cache data/features
python -m edgeacoustics evaluate --checkpoint results/primary/best.pt --manifest data/split.csv --output results/evaluation
```

The dataset loader requires 10-second WAV recordings. Each recording yields 19 overlapping windows. Splitting happens before windowing, so all windows from a recording stay in the same partition.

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

The default seeds are `42`, `123`, `2024`, `2025`, and `3407`. Each neural training run saves its checkpoint, normalization statistics, best epoch, validation-selected anomaly threshold, per-recording probabilities, test metrics, and plots.

Deep baselines include CNN, CNN–LSTM, CNN–GRU, CNN–attention, and mobile architectures. Ablations cover the backbone, attention, TCN, and task configuration. Classical baselines use one averaged 256-dimensional log-Mel feature vector per recording. Neural models use 19 overlapping spectrogram windows per recording.

## Model Export and Audio Runtime

```bash
python -m edgeacoustics compress --checkpoint results/primary/best.pt --manifest data/split.csv --output results/export --sparsity 0.30
python -m edgeacoustics benchmark --checkpoint results/primary/best.pt --output results/benchmark.json
python -m edgeacoustics replay --checkpoint results/primary/best.pt --audio path/to/recording.wav --output results/replay.jsonl
python -m edgeacoustics live --checkpoint results/primary/best.pt --output results/live.jsonl
```

- `compress` saves `pruned.pt` and `model.onnx`. With ONNX Runtime dependencies installed, it also exports `model_int8.onnx` using training windows for QDQ calibration.
- `benchmark` measures inference time and combined preprocessing and inference time for a one-second input window. It also records memory usage and the hardware and software environment.
- `replay` writes timestamped JSON Lines with anomaly scores, machine-type probabilities, warmup status, and alert flags. Alerts stay disabled during the five-window warmup.
- `live` processes audio from a microphone and requires the optional microphone dependencies.

## ONNX Deployment on Embedded Linux

Make the `edgeacoustics` package available on the device and install a compatible ONNX Runtime Python wheel. Copy these files to the device:

- `results/export/model_int8.onnx` or `results/export/model.onnx`
- `results/export/config.json`
- `results/primary/normalization.npz`

Run WAV replay using the exported model. Replace the example threshold of `0.5` with the value selected on the validation split for your trained model.

```bash
python -m edgeacoustics replay-onnx --model results/export/model_int8.onnx --normalization results/primary/normalization.npz --audio path/to/recording.wav --output results/onnx_replay.jsonl --threshold 0.5
```

## End-to-End Smoke Test

Use the demo dataset and `configs/smoke.json` to check data preparation, training, and WAV replay before downloading MIMII.

```bash
python scripts/make_demo.py --output demo_mimii --per-group 6
python -m edgeacoustics prepare --data demo_mimii --output demo_split.csv
python -m edgeacoustics train --manifest demo_split.csv --output demo_run --config configs/smoke.json
python -m edgeacoustics replay --checkpoint demo_run/best.pt --audio demo_mimii/fan/id_00/normal/0000.wav --output demo_replay.jsonl
```
