# Hierarchical Joint-Embedding Predictive Architecture (H-JEPA) — Reproducibility Project

<table>
  <tr>
    <th>Course</th>
    <td>IF5152 — Deep Learning for Computer Vision</td>
  </tr>
  <tr>
    <th>Track</th>
    <td>Stream 2: Generative Models (Instructor-Approved Custom Paper)</td>
  </tr>
  <tr>
    <th>Student</th>
    <td>Karol Yangqian Poetracahya (13523093)</td>
  </tr>
  <tr>
    <th>Target Paper</th>
    <td>H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning (Zhang et al., 2026)</td>
  </tr>
</table>

---

## 1. Project Overview

This repository contains the reproducibility study, latent cost-space ablations, and feasibility/failure analysis for **H-JEPA** (*Zhang et al., arXiv:2610.06805, 2026*), scoped strictly under the **Generative Models** stream (hierarchical latent world models for visual planning) using the paper's official `GradientSolver` (AdamW) planning protocol.

Specifically, this project targets:
- **Experiment 1 — Hierarchical Depth Replication (*Fig. 6 bottom & Table 9*):** Reproducing planning depth gains across flat `LeWM` ($L=1$), `H-JEPA` ($L=2$), and `H-JEPA` ($L=3$) on **OGBench Cube** (`swm/OGBCube-v0`, $N=50$ full evaluation set) and **Visual AntMaze** (`swm/OGBAntMaze-v0`, $N=10$) using official pretrained checkpoints (`jepa-world-models/h-jepa`, `seed42`).
- **Experiment 2 — Latent Cost-Space Ablation & Monotonicity (*Tables 1, 9, 10 & Fig. 7*):** Holding Level-1 rollout dynamics fixed on `L=3` checkpoints and varying only the goal cost space (`Native L1`, `L2 projection`, `L3 projection`, vs. `Full Hierarchical`), plus measuring offline $-\text{Spearman}\,\rho$ goal-cost monotonicity across hierarchy levels.
- **Experiment 3 — Root-Cause Feasibility & Environment Gap Audit:** Capturing Python 3.13 / `labmaze` dependency friction, `cube_l3.yaml` (`level3.horizon=1`) planning behavior, `GradientSolver` `.cpu().tolist()` sync latency/RTF profiling, and a multi-level training micro-probe (`B=128` fallback) documenting why full from-scratch H200 pretraining cannot be replicated under 16 GB Colab/Kaggle limits.

---

## 2. Repository Structure

```text
.
├── README.md                                          # Track details, setup, and reproduction commands
├── requirements.txt                                   # Pinned GPU/Colab runtime dependencies (CUDA + MuJoCo EGL)
├── requirements-local.txt                             # Lightweight CPU-only dependencies for local analysis/plotting
├── .gitignore                                         # Excludes datasets, large checkpoints (*.pt/*.ckpt), and .venv/
├── notebooks/
│   └── 01_hjepa_replication_and_cost_ablation.ipynb   # Self-contained Colab/Kaggle notebook (with Drive resume)
├── src/
│   ├── sync_and_validate_results.py                   # Syncs Drive artifacts into results/ & verifies schema/size limits
│   └── generate_report_figures.py                     # Regenerates report PNG figures and Markdown summary tables
├── results/                                           # Synced CSV/JSON metrics, logs, figures, and representative MP4s
│   └── report_tables.md                               # Compiled Markdown tables from synced Colab outputs
└── report.md                                          # 4–6 page Reproducibility & Failure-Analysis Report
```

> **Note on Checkpoints & Datasets:** Per assignment rules, raw datasets and model weights (`*.ckpt`, `*.pt`, `*.pth`) are excluded via `.gitignore`. Official pretrained checkpoints and evaluation task trajectories are automatically downloaded at runtime from Hugging Face: [`jepa-world-models/h-jepa`](https://huggingface.co/jepa-world-models/h-jepa).

---

## 3. Environment Setup

### Option A — Local CPU Environment (Validation, Figure Generation & Report Editing)

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/) (or standard `python3 -m venv`):

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements-local.txt
```

### Option B — GPU Runtime (Google Colab / Kaggle)

Closed-loop MuJoCo EGL rendering and H-JEPA gradient-based planning require an NVIDIA CUDA GPU.

1. Open [notebooks/01_hjepa_replication_and_cost_ablation.ipynb](notebooks/01_hjepa_replication_and_cost_ablation.ipynb) in Google Colab (`Runtime -> Change runtime type -> GPU`).
2. Cell 1 automatically sets `MUJOCO_GL=egl` / `PYOPENGL_PLATFORM=egl` before MuJoCo imports, mounts Google Drive at `/content/drive/MyDrive/if5152_hjepa_reproducibility/`, clones `kevinghst/H-JEPA`, and installs dependencies without overwriting Colab's CUDA PyTorch.
   > **Python 3.12/3.13 Dependency Note:** Upstream `kevinghst/H-JEPA` pins `requires-python = "<3.12"`, and `dm_control==1.0.47` pulls `labmaze` (whose sdist fails to compile on Python 3.13 without Bazel). Cell 1 logs this exact failure to `logs/dependency_gap.log` and installs `dm_control==1.0.47 ogbench==1.2.1` via `--no-deps` once all real runtime deps are installed.

---

## 4. Exact Reproduction Commands

1. **Run the Colab Notebook (GPU):**
   Execute all cells in [notebooks/01_hjepa_replication_and_cost_ablation.ipynb](notebooks/01_hjepa_replication_and_cost_ablation.ipynb) with `BASE_SEED=42`, `CKPT_SEED=42`, `CUBE_NUM_EPISODES=50`, and `ANTMAZE_NUM_EPISODES=10`. Progress is saved per episode to `MyDrive/if5152_hjepa_reproducibility/` (`SKIP_COMPLETED=True` resumes automatically on reconnect).
2. **Sync & Validate Artifacts Locally:**
   Download `MyDrive/if5152_hjepa_reproducibility/` to your local machine (e.g., `~/Downloads/if5152_hjepa_reproducibility`), then run:
   ```bash
   source .venv/bin/activate
   python src/sync_and_validate_results.py --source ~/Downloads/if5152_hjepa_reproducibility --dest results
   ```
3. **Regenerate Report Tables & High-DPI Figures:**
   ```bash
   source .venv/bin/activate
   python src/generate_report_figures.py --results-dir results
   ```

---

## 5. Headline Results (`NVIDIA L4 22.03 GB`, `seed=42`)

Full analysis, diagnostic plots, and failure-mode evidence are documented in [report.md](report.md) and [results/report_tables.md](results/report_tables.md).

### Experiment 1 — Hierarchical Depth Replication (*Fig. 6 bottom & Table 9*)

| Arm Key | Benchmark | Depth | $N$ | Replicated SR ± SE | Paper SR ± SE (50×3) | Mean Replan (s) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cube_lewm` | OGB Cube | 1 | 50 | 24.0 ± 6.0% (`12/50`) | 32.0 ± 6.1% | 2.86 | 669.7 |
| `cube_hjepa_l2` | OGB Cube | 2 | 50 | 66.0 ± 6.7% (`33/50`) | 47.3 ± 2.7% | 2.50 | 371.1 |
| `cube_hjepa_l3` | OGB Cube | 3* | 50 | 56.0 ± 7.0% (`28/50`) | 60.0 ± 5.0% | 2.42 | 783.5 |
| `ant_lewm` | AntMaze | 1 | 10 | 20.0 ± 12.7% (`2/10`) | 18.0 ± 3.5% | 12.33 | 886.0 |
| `ant_hjepa_l2` | AntMaze | 2 | 10 | 40.0 ± 15.5% (`4/10`) | 39.3 ± 3.7% | 5.76 | 790.3 |
| `ant_hjepa_l3` | AntMaze | 3 | 10 | 70.0 ± 14.5% (`7/10`) | 73.3 ± 3.5% | 6.53 | 877.2 |

### Experiment 2 — Latent Cost-Space Ladder (`L=3`, *Tables 1 & 9*)

| Benchmark | $N$ | Native L1 | L2 Projection | L3 Projection | Full Hierarchical |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AntMaze** | 10 | 30.0 ± 14.5% (Paper: 16.7%) | 40.0 ± 15.5% (Paper: 20.7%) | 60.0 ± 15.5% (Paper: 22.0%) | **70.0 ± 14.5%** (Paper: 73.3%) |
| **OGB Cube** | 50 | 30.0 ± 6.5% (Paper: 24.7%) | 16.0 ± 5.2% (Paper: 28.0%) | 10.0 ± 4.2% (Paper: 14.0%) | **56.0 ± 7.0%** (Paper: 60.0%) |

---

## 6. Reference

- Zhang, W., Terver, B., Rabbat, M., LeCun, Y., & Balestriero, R. (2026). *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning*. arXiv:2610.06805. [Paper](https://arxiv.org/abs/2610.06805) | [Official Code](https://github.com/kevinghst/H-JEPA) | [Pretrained Checkpoints](https://huggingface.co/jepa-world-models/h-jepa)
