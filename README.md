# ADAS-01: Early Collision Anticipation on DAD

Causal collision anticipation from DAD detections, with optional aligned appearance features. Training, geometric and visual feature computation, and model inference use PyTorch on CUDA when available. Pass `--device cuda` to require GPU execution.

## GPU prediction and training

The saved models work with the Python environment in this workspace. The test batch included in the repository supports numeric prediction. Visual prediction accepts an original DAD batch containing `det` and `data`, a matching batch in the local `data/features.zip`, or an aligned appearance array supplied with `--visual-input` of shape `[T,20,4096]`.

```powershell
.\.venv\Scripts\python predict.py --input data/batches/testing/batch_001.npz --index 1 --device cuda
.\.venv\Scripts\python predict.py --input data/batches/testing/batch_001.npz --index 1 --mode visual --operating-point accuracy --device cuda
.\.venv\Scripts\python demo_poc.py --clip-index 1 --mode visual --device cuda
.\.venv\Scripts\python run_pipeline.py --mode both --device cuda
.\.venv\Scripts\python -m unittest discover -v
```

`predict.py` selects the visual checkpoint when the input includes appearance, and the numeric checkpoint for boxes alone. For online use, load `AnticipationDetector` from `anticipation.py`, obtain a stream with `detector.stream()`, and call `stream.step(boxes)` once per frame. A visual stream accepts `stream.step(boxes, appearance)`. Both return probability, uncertainty, warning, unknown state and time of first warning. The default warning threshold maximizes training-fold F1. The `accuracy` and `low-far` operating points select different recall and false-alarm tradeoffs.

`run_pipeline.py --mode numeric` fits the numeric model. For `visual` or `both`, supply the official feature archive or the prepared appearance cache. The visual model reuses five LATTEGraphFormer folds. Their deployment weights are stored in the `visual_folds_*.pt` file beside the visual checkpoint. The pipeline can train the source folds when the weights are absent. `--mode legacy` reproduces the earlier joblib pipeline.

## Measured results

The official DAD test partition contains 460 clips, including 159 positives. Training and threshold selection use 1,280 official training clips and five grouped validation folds. Models score the first 90 frames at 20 Hz. AP and AUROC rank clips by peak pre-impact probability. F1 and accuracy below use their respective training-selected thresholds.

| Model and input | AP | AUROC | F1 at F1 threshold | Accuracy at accuracy threshold |
|---|---:|---:|---:|---:|
| Previous numeric graph ensemble | 55.58% | 71.46% | 58.99% | 67.61% |
| GPU numeric model | 64.18% | 75.78% | 60.37% | 72.83% |
| Previous visual teacher | 69.47% | 79.56% | 57.04% | 73.26% |
| GPU visual model | 71.44% | 81.19% | 60.70% | 75.87% |

At the default F1 threshold the numeric model detected 131 of 159 accidents with 144 false alarms on 301 negative clips. The visual model detected 95 with 59 false alarms. At its accuracy threshold the visual model detected 69 with 21 false alarms. At a two-second deadline, AP was 49.53% for boxes and 46.53% with appearance. The JSON reports include each deadline, confusion counts, and bootstrap intervals. Numeric perturbation scores cover S02–S05 and S09. [Numeric results](results/anticipation_numeric.json) · [Visual results](results/anticipation_visual.json)

The numeric model pools class-specific object motion and spatial occupancy across causal time windows. A kernel classifier and a nonlinear prefix classifier learn complementary risk scores. During training, a later pre-impact observation weights positive targets, and detached future scores regularize earlier predictions. This adapts the collision-anchored supervision idea to DAD's pre-impact inputs. The visual model also measures changes in the full-frame and object embeddings at five lags, and combines these predictions with the existing visual-geometric transformer. All blend weights and calibration use held-out training predictions. [RiskProp, CVPR 2026](https://arxiv.org/abs/2603.27165) · [LATTE, 2025](https://arxiv.org/abs/2504.04103)

## Earlier graph student experiments

- **Causal Kinematics & Interaction Encoding (`physics_features.py`)**: Multi-horizon geometry-matched velocity/acceleration (`0.1s–1.0s`), ego-motion flow subtraction, 2D Closest Point of Approach (`TTCA`, `DCPA`), aspect-ratio rotation rate, lateral cut-in risk, and blackout carry-forward state.
- **Cross-Modal Distillation (`gpu_models.py`, `train_gpu.py`, `train_student.py`)**: During training only, a visual-geometric teacher (`LATTEGraphFormer`) trained on DAD out-of-fold sequences transfers relational ranking and temporal risk curves to a lightweight numeric-only student ensemble.
- **Causal Numeric Ensemble (`student_models.py`)**: Combines `NumericGraphFormer` (edge-biased spatial transformer + causal dilated TCN/Transformer/GRU), `NumericDSTAGCN` (edge-gated GCN + causal GRU + dynamic temporal attention), and `NumericGatedTCN` (nested pair interaction graph + 5-layer dilated gated TCN).
- **Outputs**: Calibrated `probability`, ensemble/entropy `uncertainty`, `warning` status, and out-of-distribution / sensor-blackout `unknown` flag (`~0.79 ms/frame` median latency on CPU).

### Reproduce the graph student

```bash
pip install -r requirements.txt

# 1. Fetch numeric DAD batches and annotations
python prepare_dad.py

# 2. (Optional) Extract visual features & train teacher for distillation
python prepare_visual.py
python train_gpu.py --epochs 18 --batch-size 16 --archs latte

# 3. Train the graph student and evaluate S01–S10 on the selected device
python train_student.py --epochs 36 --batch-size 32 --lr 6.5e-4 --kd-weight 0.35 --repeats 2

```

## Key Results (Official Test Split, CPU Inference)

| Scenario | AP | AUROC | F1 | Accuracy |
|---|---:|---:|---:|---:|
| **S01** (Clean Test) | 55.58% | 71.46% | 58.99% | 61.30% (accuracy threshold 67.61%) |
| **S02** (30% Object Drop) | 56.61% | 69.52% | 55.45% | 60.87% |
| **S03** (Box Coordinate Noise) | 55.62% | 70.84% | 57.75% | 60.87% |
| **S04** (Track ID Corruption) | 55.58% | 71.46% | 58.99% | 61.30% |
| **S05** (12-Frame Drop) | 55.27% | 70.75% | 56.65% | 61.74% |
| **S06** (50% Positives) | 55.25% | 69.87% | 56.75% | 58.91% |
| **S07** (50% Training Data) | 52.62% | 67.64% | 57.89% | 61.74% |
| **S09** (Combined Perturbations) | 53.29% | 67.98% | 54.55% | 60.87% |
