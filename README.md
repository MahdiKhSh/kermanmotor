# ADAS-01: Early Collision Anticipation on DAD

Causal multi-agent collision anticipation from 2D object detections on the Dashcam Accident Dataset (DAD).

## Architecture Overview

- **Causal Kinematics & Interaction Encoding (`physics_features.py`)**: Multi-horizon geometry-matched velocity/acceleration (`0.1s–1.0s`), ego-motion flow subtraction, 2D Closest Point of Approach (`TTCA`, `DCPA`), aspect-ratio rotation rate, lateral cut-in risk, and blackout carry-forward state.
- **Cross-Modal Distillation (`gpu_models.py`, `train_gpu.py`, `train_student.py`)**: During training only, a visual-geometric teacher (`LATTEGraphFormer`) trained on DAD out-of-fold sequences transfers relational ranking and temporal risk curves to a lightweight numeric-only student ensemble.
- **Causal Numeric Ensemble (`student_models.py`)**: Combines `NumericGraphFormer` (edge-biased spatial transformer + causal dilated TCN/Transformer/GRU), `NumericDSTAGCN` (edge-gated GCN + causal GRU + dynamic temporal attention), and `NumericGatedTCN` (nested pair interaction graph + 5-layer dilated gated TCN).
- **Outputs**: Calibrated `probability`, ensemble/entropy `uncertainty`, `warning` status, and out-of-distribution / sensor-blackout `unknown` flag (`~0.79 ms/frame` median latency on CPU).

## Quick Start

```bash
pip install -r requirements.txt

# 1. Fetch numeric DAD batches and annotations
python prepare_dad.py

# 2. (Optional) Extract visual features & train teacher for distillation
python prepare_visual.py
python train_gpu.py --epochs 18 --batch-size 16 --archs latte

# 3. Train numeric ensemble and run S01-S10 CPU evaluation
python train_student.py --epochs 36 --batch-size 32 --lr 6.5e-4 --kd-weight 0.35 --repeats 2

# 4. Run 2D trajectory & risk replay viewer
python demo_poc.py --clip-index 1
python demo_poc.py --clip-index 1 --save results/demo_positive_replay.gif
```

## Key Results (Official Test Split, CPU Inference)

| Scenario | AP | AUROC | F1 | Accuracy |
|---|---:|---:|---:|---:|
| **S01** (Clean Test) | 55.58% | 71.46% | 58.99% | 61.30% (Opt: 68.48%) |
| **S02** (30% Object Drop) | 56.61% | 69.52% | 55.45% | 60.87% |
| **S03** (Box Coordinate Noise) | 55.62% | 70.84% | 57.75% | 60.87% |
| **S04** (Track ID Corruption) | 55.58% | 71.46% | 58.99% | 61.30% |
| **S05** (12-Frame Drop) | 55.27% | 70.75% | 56.65% | 61.74% |
| **S06** (50% Positives) | 55.25% | 69.87% | 56.75% | 58.91% |
| **S07** (50% Training Data) | 52.62% | 67.64% | 57.89% | 61.74% |
| **S09** (Combined Perturbations) | 53.29% | 67.98% | 54.55% | 60.87% |
