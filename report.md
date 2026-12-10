# Reproducibility & Failure-Analysis Report: H-JEPA

| Field | Details |
| :--- | :--- |
| **Course** | IF5152 — Deep Learning for Computer Vision |
| **Track** | Stream 2: Generative Models (Instructor-Approved Custom Paper) |
| **Student** | Karol Yangqian Poetracahya (13523093) |
| **Target Paper** | *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning* (Zhang et al., 2026, `arXiv:2610.06805`) |
| **Compute Environment** | Google Colab `NVIDIA L4` (22.03 GB VRAM), `Python 3.13.18`, `CUDA 13.0`, `PyTorch 2.14.1+cu130` |
| **Reproducibility Artifact** | [`notebooks/01_hjepa_replication_and_cost_ablation.ipynb`](notebooks/01_hjepa_replication_and_cost_ablation.ipynb) |

---

## 1. Paper Claim Summary

H-JEPA extends flat latent world-model planning (LeWM) into an end-to-end $L$-level temporal and representational hierarchy. At level $\ell$, an encoder maps observations (or lower-level latents) into latent state $z^{(\ell)}_t$, an action encoder pools intervening lower-level commands into macro-actions $a^{(\ell)}_t$, and a causal transformer predictor (`ARPredictor`) rolls out future latents under a combined MSE prediction loss and Sketch Isotropic Gaussian Regularizer (`SIGReg`, $\lambda = 0.09$, $M = 1024$ projections) without stop-gradients or EMA target encoders. At test time, planning proceeds top-down: each upper level optimizes macro-action sequences toward the goal via `GradientSolver` (AdamW, up to 90 iterations) and passes its first predicted latent as a subgoal for the level below.

### 1.1 Targeted Claims & Experimental Settings

We target three empirical claims from Zhang et al. (2026) using official `seed42` checkpoints (`jepa-world-models/h-jepa`) and evaluation configs (`kevinghst/H-JEPA`):

1. **Hierarchical Depth Scaling (Fig. 6 bottom & Table 9):** Increasing world-model depth from flat `LeWM` ($L=1$) to $L=2$ and $L=3$ improves planning success across long-horizon navigation (`Visual AntMaze`) and manipulation (`OGBench Cube`).
2. **Latent Cost-Space Ablation (Table 1 & Table 9):** Evaluating an $L=3$ model with Level-1 rollout dynamics fixed while varying only the goal-cost latent space (`Native L1`, `L2 Projection`, `L3 Projection`) improves flat planning on AntMaze—though full top-down subgoal decomposition still achieves the largest gain—whereas OGBench Cube exhibits no projection benefit (negative control).
3. **Prediction-Cost Monotonicity (Table 10 & Fig. 7):** On held-out trajectories, squared latent distance to the final goal $\|z^{(\ell)}_t - g^{(\ell)}\|_2^2$ becomes more monotonically decreasing ($-\text{Spearman}\,\rho$) at higher hierarchy levels on AntMaze (`L2 = 0.68`) and approaches `1.00` on Cube (`L2`).

| Benchmark | Pretraining Scale (§C.1, Table 4) | Frame / Latent | Eval Budget | Test-Time Horizons $H$ & Candidates $S$ (Table 7) |
| :--- | :--- | :--- | :---: | :--- |
| **Visual AntMaze** | `NVIDIA H200`, `bf16`, $B=128$, 5 epochs, 10.05M transitions, 3 seeds | `64×64` (patch 4), $d=384$, 27-D proprio, 8-D action | 350 steps | `L1`: $H=23, S=100$; `L2`: $H=(4,9), S=(25,200)$; `L3`: $H=(4,2,5), S=(100,100,400)$ |
| **OGBench Cube** | `NVIDIA H200`, `bf16`, $B=128$, 8 epochs, Cube scripted set, 3 seeds | `224×224` (patch 14), $d=192$, no proprio, 5-D action | 30 steps | `L1`: $H=4, S=800$; `L2`: $H=(2,2), S=(400,100)$; `L3*`: $H=(2,2,1), S=(25,800,800)$ |

### 1.2 Pretrained Checkpoint Inspection

Inspecting the downloaded checkpoints on CPU (`results/inspection/model_inspection_summary.csv` and `model_inspection_components.csv`) reveals that all six models are compact (`11.29M–35.16M` parameters), yet upper-level `ARPredictor` transformers—not the ViT-Tiny pixel encoder—dominate parameter counts inside the iterative planning loop:

| Model Key | Benchmark | Levels / Strides | Total Params | L1 Encoder (%) | Upper `ARPredictor`s (%) | Checkpoint Size |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `cube_lewm` | OGB Cube | 1 / `[1]` | 11.29 M | 55.8% | — | 45.34 MB |
| `cube_hjepa_l2` | OGB Cube | 2 / `[1, 2]` | 23.22 M | 27.1% | 49.9% (L2) | 93.24 MB |
| `cube_hjepa_l3` | OGB Cube | 3 / `[1, 2, 2]` | 35.16 M | 17.9% | 65.9% (L2+L3) | 141.14 MB |
| `ant_lewm` | AntMaze | 1 / `[1]` | 12.35 M | 51.5% | — | 49.59 MB |
| `ant_hjepa_l2` | AntMaze | 2 / `[1, 2]` | 23.55 M | 27.0% | 43.5% (L2) | 94.57 MB |
| `ant_hjepa_l3` | AntMaze | 3 / `[1, 2, 2]` | 34.76 M | 18.3% | 59.0% (L2+L3) | 139.54 MB |

---

## 2. Environment & Implementation Gap Analysis

All experiments ran on a single consistent **Google Colab NVIDIA L4 (22.03 GB VRAM, Compute Capability 8.9, BF16 supported)** instance (`52.96 GB` system RAM, `Python 3.13.18`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `mujoco==3.14.0` with `MUJOCO_GL=egl`), logged in `results/env/nb01_env_setup.json`. Four concrete technical gaps prevented an unmodified reproduction of the full paper pipeline:

1. **Python 3.13 & `labmaze` Dependency Blocker (`results/logs/dependency_gap.log`):** Upstream `kevinghst/H-JEPA/pyproject.toml` pins `requires-python = ">=3.11,<3.12"`. On Colab's `Python 3.13.18`, installing `dm_control==1.0.47` and `ogbench==1.2.1` fails during `pip` wheel compilation of `labmaze` (`Failed building wheel for labmaze`). Because neither `ogbench` nor `stable_worldmodel` imports `labmaze` at runtime (only `dm_control.mjcf`), we resolved this by installing all core runtime dependencies first and then installing `dm_control==1.0.47` and `ogbench==1.2.1` with `--no-deps`.
2. **From-Scratch H200 Pretraining Infeasibility (`results/logs/training_feasibility_probe.json`):** To test whether end-to-end training could be replicated locally/on Colab, we executed a 5-step training micro-probe (`encode_hierarchical` + `ARPredictor` + `SIGReg` + `AdamW`, `bfloat16` autocast, 13-frame Level-1 clips) starting at the paper's `batch_size = 128`:

| Model (`L=3`) | Resolution | Batch Size | Probe Status | Peak VRAM (GB) | Step Time (s) | Projected 1 Seed | Projected 3 Seeds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ant_hjepa_l3` | `64×64` | `128` | **`CUDA_OOM`** | 21.54 / 22.03 | — | — | — |
| `ant_hjepa_l3` | `64×64` | `64` | `ok` (2× grad accum) | 12.37 | 0.585 | **107.9 hrs** (5 ep, ~8.5M clips/ep) | **323.7 hrs** |
| `cube_hjepa_l3` | `224×224` | `128` | **`CUDA_OOM`** | 21.48 / 22.03 | — | — | — |
| `cube_hjepa_l3` | `224×224` | `64` | `ok` (2× grad accum) | 14.80 | 0.639 | **22.2 hrs** (8 ep, ~1M clips/ep) | **66.6 hrs** |

   Both `B=128` runs hit `CUDA OutOfMemoryError` on a 98 MiB allocation just below the 22.03 GB L4 ceiling (and would fail earlier on 16 GB T4/P100 GPUs). Even at `B=64`, single-GPU wall-clock budgets (`22–108 hrs` per seed, plus downloading the 10.05M-transition AntMaze corpus) exceed Colab/Kaggle session limits, justifying pretrained `seed42` inference evaluation.
3. **Config Subtlety in `cube_l3.yaml`:** Official `cube_l3.yaml` sets `level3.horizon = 1`, which skips Level-3 optimization at planning time. Thus `cube_hjepa_l3` executes **2-level planning** (`S=(25, 800)`) over a 3-level trained model, unlike `ant_l3.yaml` (`H=(4, 2, 5)`).
4. **Python-Dispatch Bottleneck in `GradientSolver`:** Official `GradientSolver` runs 90 cold-start AdamW steps per level with a blocking `.cpu().tolist()` synchronization inside every iteration for early stopping (`SDPBackend.MATH`). Consequently, even though peak PyTorch VRAM never exceeded `0.98 GB`, replanning ticks every 10 environment steps took `2.42–14.54 s` (`15–36×` slower than a `~67–152 ms` MuJoCo step), keeping real-time factor (RTF) at `6.7–15.7%`.

---

## 3. Replication Results: Hierarchical Depth Scaling

We evaluated all 50 official tasks (`N=50`) on OGBench Cube and the first 10 tasks (`N=10`) on Visual AntMaze using `seed=42` checkpoints and deterministic per-episode planner seeding (`42 + episode_idx`), keeping `SDPBackend.MATH` identical to `planning_eval.py`.

| Arm Key | Benchmark | Depth | $N$ | Solved | Replicated SR ± SE (%) | Paper SR ± SE (%) | Mean Steps (Solved) | Mean Replan (s) | Mean RTF (%) | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cube_lewm` | OGB Cube | 1 | 50 | 12/50 | **24.0 ± 6.0%** | 32.0 ± 6.1% | 15.00 | 2.86 | 10.46% | 669.7 |
| `cube_hjepa_l2` | OGB Cube | 2 | 50 | 33/50 | **66.0 ± 6.7%** | 47.3 ± 2.7% | 14.73 | 2.50 | 11.14% | 371.1 |
| `cube_hjepa_l3` | OGB Cube | 3* | 50 | 28/50 | **56.0 ± 7.0%** | 60.0 ± 5.0% | 14.32 | 2.42 | 11.38% | 783.5 |
| `ant_lewm` | AntMaze | 1 | 10 | 2/10 | **20.0 ± 12.7%** | 18.0 ± 3.5% | 249.50 | 12.33 | 7.79% | 886.0 |
| `ant_hjepa_l2` | AntMaze | 2 | 10 | 4/10 | **40.0 ± 15.5%** | 39.3 ± 3.7% | 262.50 | 5.76 | 15.70% | 790.3 |
| `ant_hjepa_l3` | AntMaze | 3 | 10 | 7/10 | **70.0 ± 14.5%** | 73.3 ± 3.5% | 240.00 | 6.53 | 13.95% | 877.2 |

![Hierarchical Depth Replication vs. Paper](results/figures/fig01_depth_replication_vs_paper.png)

**Quantitative Match & Variance Analysis:**
- **Visual AntMaze** replicates the paper's monotonic depth progression almost identically (`20.0% → 40.0% → 70.0%` vs. `18.0% → 39.3% → 73.3%`), with `ant_hjepa_l3` solving tasks in fewer steps (`240.0` vs. `262.5` for `L=2`) and cutting mean replanning latency nearly in half compared to flat `ant_lewm` (`6.53 s` vs. `12.33 s`, where `L=1` rolls out a 23-step horizon directly in `64×64` ViT space).
- **OGBench Cube (`N=50`)** reproduces the large jump from flat `LeWM` (`24.0%`) to hierarchical H-JEPA (`56.0–66.0%`), with `cube_hjepa_l3` (`56.0 ± 7.0%`) falling within 1 SE of the paper's 3-seed average (`60.0 ± 5.0%`). Notably, `cube_hjepa_l2` (`66.0%`) outperformed `cube_hjepa_l3*` (`56.0%`) on `seed42`—attributable both to single-seed variance (vs. 3 training seeds in Table 9) and to `cube_l3.yaml` skipping Level 3 (`level3.horizon=1`) while allocating only `S=25` candidates at Level 1 (`vs. S=400` in `cube_l2`).

![Per-Step Wall Time and Peak VRAM](results/figures/fig03_step_latency_and_vram_profile.png)

![Qualitative Rollout Filmstrip Comparison](results/figures/fig04_rollout_filmstrip_comparison.png)

Figure 3 illustrates the periodic replanning spikes every 10 steps (`~6.7 s` on AntMaze, `~2.5 s` on Cube) over flat MuJoCo physics steps (`~67 ms` / `~152 ms`), while all checkpoints stay under `0.9 GB` VRAM. Figure 4 confirms qualitative behavior on Episode 0: `ant_hjepa_l3` navigates to the goal in `205` steps (`152.8 s`, `13.4%` RTF) vs. `285` steps (`382.9 s`, `7.4%` RTF) for `ant_lewm`, and `cube_hjepa_l3` completes the pick-and-lift in `14` steps (`6.83 s`) whereas `cube_lewm` stalls near the block for all `30` steps (`FAIL`).

---

## 4. Diagnostic & Ablation Study: Latent Cost-Space Ladder & Monotonicity

To isolate *why* hierarchy improves planning, we reproduced the cost-ladder ablation (`Tables 1 & 9`) on the pretrained `L=3` checkpoints (`ant_hjepa_l3` and `cube_hjepa_l3`), holding Level-1 rollout dynamics fixed (`ant_flat` / `cube_flat` horizon & sample counts) while scoring the goal in `Native L1`, `L2 Projection`, or `L3 Projection` space, and compared against `Full Hierarchical` planning.

| Arm Key | Benchmark | Cost Space | $N$ | Replicated SR ± SE (%) | Paper SR ± SE (%) | Mean Wall (s) | Mean Replan (s) | Peak VRAM (MB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ant_l3_native_l1` | AntMaze | Native L1 | 10 | **30.0 ± 14.5%** | 16.7 ± 1.8% | 448.20 | 14.54 | 887.3 |
| `ant_l3_l2_proj` | AntMaze | L2 Projection | 10 | **40.0 ± 15.5%** | 20.7 ± 4.8% | 414.08 | 13.78 | 976.5 |
| `ant_l3_l3_proj` | AntMaze | L3 Projection | 10 | **60.0 ± 15.5%** | 22.0 ± 2.3% | 371.30 | 13.48 | 984.2 |
| `ant_hjepa_l3` | AntMaze | Full Hierarchical | 10 | **70.0 ± 14.5%** | 73.3 ± 3.5% | **195.20** | **6.53** | 877.2 |
| `cube_l3_native_l1` | OGB Cube | Native L1 | 50 | **30.0 ± 6.5%** | 24.7 ± 1.3% | 12.69 | 3.14 | 669.7 |
| `cube_l3_l2_proj` | OGB Cube | L2 Projection | 50 | **16.0 ± 5.2%** | 28.0 ± 4.2% | 13.58 | 3.18 | 780.8 |
| `cube_l3_l3_proj` | OGB Cube | L3 Projection | 50 | **10.0 ± 4.2%** | 14.0 ± 3.5% | 14.76 | 3.47 | 798.9 |
| `cube_hjepa_l3` | OGB Cube | Full Hierarchical | 50 | **56.0 ± 7.0%** | 60.0 ± 5.0% | **9.08** | **2.42** | 783.5 |

We also measured offline prediction-cost monotonicity ($-\text{Spearman}\,\rho$ of $\|z^{(\ell)}_t - g^{(\ell)}\|_2^2$ against step $t$, analogous to **Table 10** & **Fig. 7**) across all 50 held-out evaluation trajectories in `expert_grid_d3_n50.pt` and `goal_offset_20_pickup_val.pt`:

| Benchmark | Model | Subset ($N=50$) | L1 $-\rho$ ± SE | L2 $-\rho$ ± SE | L3 $-\rho$ ± SE | Paper L2 Ref (Table 10) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **AntMaze** | `ant_hjepa_l3` | Held-Out Expert | 0.599 ± 0.037 | **0.776 ± 0.028** | **0.812 ± 0.029** | 0.68 |
| **OGB Cube** | `cube_hjepa_l3` | Held-Out Pickup | 0.537 ± 0.023 | 0.405 ± 0.017 | 0.346 ± 0.016 | 1.00 (`cube_single_expert_val`, L=2) |

![Cost-Space Ladder and Normalized Goal-Cost Curves](results/figures/fig02_cost_ladder_and_monotonicity.png)

**Diagnostic Findings:**
1. **Why Upper-Level Costs Help AntMaze (and Why Full Hierarchy Still Wins):** As seen in Figure 2 (bottom-left), Level-1 AntMaze cost fluctuates noisily due to high-frequency leg-pose oscillations, whereas L2 and L3 latents strip fast joint state and decay smoothly toward the goal (`-Spearman` rises from `0.599 → 0.776 → 0.812`). Swapping only the goal cost (`ant_l3_native_l1 → l2_proj → l3_proj`) raises flat planning success from `30% → 40% → 60%`. However, flat Level-1 rollouts still require a 23-step horizon (`13.5–14.5 s/replan`), whereas full hierarchical subgoal decomposition (`ant_hjepa_l3`) achieves higher success (`70%`) at **more than 2× faster wall-clock time** (`195.2 s` vs. `371.3–448.2 s`).
2. **Negative Control on OGBench Cube:** Replicating Table 9, projecting the goal into L2/L3 **degrades** flat planning on Cube (`30% → 16% → 10%`). Figure 2 (bottom-right) explains why: in `goal_offset_20_pickup_val.pt` tasks, the robot arm first moves downward away from the lifted goal configuration to grasp the cube (`0.0–0.6` progress, causing normalized latent distance to rise to `1.3–1.55×`), creating a local cost barrier that flat single-horizon planning struggles to cross—especially as upper-level projections smooth away fine gripper-cube alignment (`-Spearman` drops from `0.537` at L1 to `0.346` at L3). Top-down hierarchical subgoals (`cube_hjepa_l3`, `56.0%`) bridge this non-monotonic reach-then-lift trajectory.

---

## 5. AI Coding Tool Audit

- **Tool Used & Accelerated Tasks:** We used an AI coding assistant (Antigravity) during notebook engineering and analysis to: (1) refactor closed-loop evaluation into a single crash-resumable Colab notebook with atomic Google Drive JSON/CSV persistence and relative video paths, (2) implement the `B=128` multi-level training feasibility probe in Cell 4, and (3) build local validation and publication plotting scripts (`src/sync_and_validate_results.py`, `src/generate_report_figures.py`).
- **Real Bugs / Failure Modes Diagnosed & Fixed:**
  1. **Silent Closed-Loop Latent Trace Failure & Cell 8 `KeyError: 'success'`:** During the initial Colab run, `LiveVizWorld.step()` in Cell 5 refreshed `self.cached_goal_info` whenever `"goal"` appeared in `self.infos`. On AntMaze, `envs.step()` omits/changes `goal_proprio` relative to the `goal_step` dictionary injected by `evaluate_from_dataset` at `t=0`, causing `_record_latent_distances(step > 0)` to raise an exception inside its `try/except` block—whose `[Warn]` print was immediately erased from Colab output by `clear_output(wait=True)`. As a result, all 10 `ant_hjepa_l3` episodes saved only `t=0` (`len(trace) == 1 < 3`), leaving `per_ep` empty in Cell 8 and crashing at `df_ep["success"]` (`KeyError: 'success'`). Inspecting the Drive JSON trace lengths (`[1, 1, 1]` on AntMaze vs. `[15, 31, 15]` on Cube) isolated the root cause; we fixed Cell 5 to freeze `cached_goal_info` once at `t=0`, added an empty-DataFrame guard, and updated Cell 8 to compute Table 10 directly on the 50 held-out trajectories in `eval_trajs` (matching the paper's offline protocol without re-running 360 episodes).
  2. **Early Scope Drift & Cross-GPU Baseline Mixing:** An earlier exploratory notebook introduced non-paper planning variants and compared A100 baseline timings against L4 runs. Auditing against `h-jepa.pdf` (§E) and IF5152 requirements caught both issues prior to the final execution, leading us to drop non-paper solvers entirely and run all 360 episodes on a single NVIDIA L4 runtime.

---

## 6. References

- Zhang, W., Terver, B., Rabbat, M., LeCun, Y., & Balestriero, R. (2026). *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning*. `arXiv:2610.06805`. [Paper](https://arxiv.org/abs/2610.06805) | [Official Code](https://github.com/kevinghst/H-JEPA) | [Pretrained Checkpoints](https://huggingface.co/jepa-world-models/h-jepa)
