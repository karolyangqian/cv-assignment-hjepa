"""Generate publication figures (fig01-fig04) and Markdown tables from results/."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tabulate import tabulate


def _plot_fig01(df_exp1: pd.DataFrame, out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    specs = (
        (
            axes[0],
            "OGB Cube",
            ["cube_lewm", "cube_hjepa_l2", "cube_hjepa_l3"],
            ["L=1 (LeWM)", "L=2 (H-JEPA)", "L=3* (H-JEPA)"],
        ),
        (
            axes[1],
            "AntMaze",
            ["ant_lewm", "ant_hjepa_l2", "ant_hjepa_l3"],
            ["L=1 (LeWM)", "L=2 (H-JEPA)", "L=3 (H-JEPA)"],
        ),
    )
    for ax, bench, keys, labels in specs:
        sub = df_exp1.set_index("arm_key").reindex(keys)
        x = np.arange(len(keys))
        w = 0.36
        ax.bar(
            x - w / 2,
            sub["paper_sr_pct"].fillna(0),
            width=w,
            yerr=sub["paper_se_pct"].fillna(0),
            capsize=4,
            label="Paper (50x3 seeds)",
            color="#4c72b0",
            alpha=0.88,
        )
        n_ep = int(sub["episodes"].dropna().iloc[0]) if sub["episodes"].notna().any() else 0
        ax.bar(
            x + w / 2,
            sub["replicated_sr_pct"].fillna(0),
            width=w,
            yerr=sub["replicated_se_pct"].fillna(0),
            capsize=4,
            label=f"Replicated (N={n_ep})",
            color="#dd8452",
            alpha=0.92,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"{bench}: Depth vs. Success Rate")
        ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(0, 108)
        ax.legend(frameon=True)

    fig.suptitle("H-JEPA Hierarchical Depth Replication vs. Paper (Fig. 6 / Table 9)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_fig02(df_exp2: pd.DataFrame, results_dir: Path, out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for col, bench, keys in (
        (0, "AntMaze", ["ant_l3_native_l1", "ant_l3_l2_proj", "ant_l3_l3_proj", "ant_hjepa_l3"]),
        (1, "OGB Cube", ["cube_l3_native_l1", "cube_l3_l2_proj", "cube_l3_l3_proj", "cube_hjepa_l3"]),
    ):
        sub = df_exp2.set_index("arm_key").reindex(keys)
        x = np.arange(len(keys))
        w = 0.36
        axes[0, col].bar(
            x - w / 2,
            sub["paper_sr_pct"].fillna(0),
            width=w,
            yerr=sub["paper_se_pct"].fillna(0),
            capsize=4,
            label="Paper",
            color="#4c72b0",
            alpha=0.88,
        )
        axes[0, col].bar(
            x + w / 2,
            sub["replicated_sr_pct"].fillna(0),
            width=w,
            yerr=sub["replicated_se_pct"].fillna(0),
            capsize=4,
            label="Replicated",
            color="#55a868",
            alpha=0.92,
        )
        axes[0, col].set_xticks(x)
        axes[0, col].set_xticklabels(["Native L1", "L2 Proj", "L3 Proj", "Hierarchical"], rotation=15)
        axes[0, col].set_title(f"{bench} (L=3): Cost-Space Ablation")
        axes[0, col].set_ylabel("Success Rate (%)")
        axes[0, col].set_ylim(0, 108)
        axes[0, col].legend()

    offline_path = results_dir / "exp2_cost_ablation" / "offline_latent_traces.json"
    offline_traces = json.loads(offline_path.read_text(encoding="utf-8")) if offline_path.exists() else {}

    for col, arm_key, title in (
        (0, "ant_hjepa_l3", "AntMaze (L=3): Normalized Cost-to-Goal Curves"),
        (1, "cube_hjepa_l3", "OGB Cube (L=3): Normalized Cost-to-Goal Curves"),
    ):
        plotted = False
        tr_list = offline_traces.get(arm_key, [])
        if tr_list:
            tr0 = tr_list[0]
            t_norm = np.linspace(0.0, 1.0, len(tr0.get("steps", [])))
            for lvl, color in (("L1", "#c44e52"), ("L2", "#4c72b0"), ("L3", "#55a868")):
                vals = np.asarray(tr0.get(lvl, []), dtype=np.float64)
                if len(vals) == len(t_norm) and len(vals) > 0 and vals[0] > 0:
                    axes[1, col].plot(
                        t_norm,
                        vals / max(vals[0], 1e-8),
                        label=f"{lvl} (held-out ep {tr0['episode_idx']})",
                        color=color,
                        linewidth=2.0,
                    )
                    plotted = True
        if not plotted:
            ep_files = sorted((results_dir / "exp1_depth_replication" / "episodes" / arm_key).glob("ep_*.json"))
            for pf in ep_files:
                rec = json.loads(pf.read_text(encoding="utf-8"))
                tr = rec.get("latent_dist_trace", [])
                if rec.get("success") and len(tr) >= 3:
                    t_norm = np.linspace(0.0, 1.0, len(tr))
                    for lvl, color in (("L1", "#c44e52"), ("L2", "#4c72b0"), ("L3", "#55a868")):
                        vals = np.array([p.get(lvl, np.nan) for p in tr], dtype=np.float64)
                        if np.isfinite(vals).all() and vals[0] > 0:
                            axes[1, col].plot(
                                t_norm,
                                vals / max(vals[0], 1e-8),
                                label=f"{lvl} (ep {rec['episode_idx']})",
                                color=color,
                                linewidth=2.0,
                            )
                    plotted = True
                    break
        axes[1, col].set_title(title)
        axes[1, col].set_xlabel("Normalized Episode Progress")
        axes[1, col].set_ylabel("Normalized ||z^(l) - g^(l)||^2")
        if plotted:
            axes[1, col].legend()

    fig.suptitle("Latent Cost-Space Ladder (Tables 1 & 9) and Goal-Cost Geometry (Fig. 7 / Table 10)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_fig03(df_exp1: pd.DataFrame, results_dir: Path, out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    has_trace = False
    for arm_key, label, color in (
        ("ant_hjepa_l3", "AntMaze L=3 (Ep 0)", "#4c72b0"),
        ("cube_hjepa_l3", "OGB Cube L=3 (Ep 0)", "#dd8452"),
    ):
        ep0 = results_dir / "exp1_depth_replication" / "episodes" / arm_key / "ep_00.json"
        if ep0.exists():
            lats = json.loads(ep0.read_text(encoding="utf-8")).get("step_latencies_s", [])
            if lats:
                axes[0].plot(np.arange(len(lats)), lats, label=label, color=color, linewidth=1.6)
                has_trace = True
    if has_trace:
        axes[0].set_yscale("log")
        axes[0].legend()
    axes[0].set_title("Per-Step Wall Time (Log Scale: Replanning Spikes vs. Sim Step)")
    axes[0].set_xlabel("Environment Step")
    axes[0].set_ylabel("Step Latency (s)")

    x = np.arange(len(df_exp1))
    axes[1].bar(x, df_exp1["peak_vram_mb"].fillna(0), color="#4c72b0", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_exp1["arm_key"], rotation=25, ha="right")
    axes[1].set_ylabel("Peak PyTorch VRAM (MB)")
    axes[1].set_title("Peak GPU Memory Across Replicated Models (< 1 GB)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _extract_filmstrip_ffmpeg(mp4_path: Path, n_frames: int = 5) -> np.ndarray | None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not mp4_path.exists():
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        pattern = str(Path(tmpdir) / "frame_%04d.png")
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(mp4_path), "-vf", "fps=4", pattern],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None
        pngs = sorted(Path(tmpdir).glob("frame_*.png"))
        if not pngs:
            return None
        idxs = np.linspace(0, len(pngs) - 1, n_frames).astype(int)
        strips = [Image.open(pngs[i]).convert("RGB").resize((256, 168), Image.Resampling.BILINEAR) for i in idxs]
        canvas = Image.new("RGB", (256 * n_frames, 168))
        for k, im in enumerate(strips):
            canvas.paste(im, (k * 256, 0))
        return np.asarray(canvas)


def _plot_fig04(results_dir: Path, out_path: Path, dpi: int) -> None:
    if shutil.which("ffmpeg") is None:
        return
    film_rows = []
    for ak in ("ant_lewm", "ant_hjepa_l3", "cube_lewm", "cube_hjepa_l3"):
        vids = sorted((results_dir / "exp1_depth_replication" / "videos" / ak).glob("ep_00_*.mp4"))
        if vids:
            strip = _extract_filmstrip_ffmpeg(vids[0], n_frames=5)
            if strip is not None:
                film_rows.append((f"{ak} ({vids[0].name})", strip))
    if not film_rows:
        return
    fig, axes = plt.subplots(len(film_rows), 1, figsize=(14, 2.6 * len(film_rows)))
    if len(film_rows) == 1:
        axes = [axes]
    for ax, (lbl, strip) in zip(axes, film_rows):
        ax.imshow(strip)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_report_tables(results_dir: Path, out_tables: Path) -> None:
    sections: list[str] = ["# H-JEPA Reproducibility Results Tables\n"]

    env_path = results_dir / "env" / "nb01_env_setup.json"
    if env_path.exists():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        gpu = env.get("gpu", {})
        sections.append(
            f"**Runtime:** Python `{env.get('python_version')}`, "
            f"GPU `{gpu.get('gpu_name', 'CPU')}` ({gpu.get('vram_total_gb', 0)} GB), "
            f"CUDA `{gpu.get('cuda_version', 'N/A')}`, PyTorch `{env.get('packages', {}).get('torch', 'N/A')}`\n"
        )

    p1 = results_dir / "exp1_depth_replication" / "summary_vs_paper.csv"
    if p1.exists():
        df1 = pd.read_csv(p1)
        sections.append("## Table A: Hierarchical Depth Replication vs. Paper (Fig. 6 / Table 9)\n")
        sections.append(tabulate(df1, headers="keys", tablefmt="github", showindex=False) + "\n")

    p2 = results_dir / "exp2_cost_ablation" / "cost_ladder_vs_paper.csv"
    if p2.exists():
        df2 = pd.read_csv(p2)
        sections.append("## Table B: Latent Cost-Space Ladder vs. Paper (Tables 1 & 9)\n")
        sections.append(tabulate(df2, headers="keys", tablefmt="github", showindex=False) + "\n")

    pm = results_dir / "exp2_cost_ablation" / "monotonicity_table10.csv"
    if pm.exists():
        dfm = pd.read_csv(pm)
        sections.append("## Table C: Prediction-Cost Monotonicity (Table 10)\n")
        sections.append(tabulate(dfm, headers="keys", tablefmt="github", showindex=False) + "\n")

    pi = results_dir / "inspection" / "model_inspection_summary.csv"
    if pi.exists():
        dfi = pd.read_csv(pi)
        sections.append("## Table D: Pretrained Checkpoint Parameter Summary\n")
        sections.append(tabulate(dfi, headers="keys", tablefmt="github", showindex=False) + "\n")

    pp = results_dir / "logs" / "training_feasibility_probe.json"
    if pp.exists():
        probe = json.loads(pp.read_text(encoding="utf-8"))
        rows = []
        for pr in probe.get("probes", []):
            for att in pr.get("batch_attempts", []):
                rows.append({
                    "model_key": pr.get("model_key"),
                    "img_size": pr.get("img_size"),
                    "batch_size": att.get("batch_size"),
                    "status": att.get("status"),
                    "peak_vram_gb": att.get("peak_vram_gb"),
                    "step_time_s": att.get("step_time_s"),
                    "est_hours_1_seed": att.get("est_hours_1_seed"),
                    "est_hours_3_seeds": att.get("est_hours_3_seeds"),
                })
        if rows:
            sections.append("## Table E: From-Scratch H200 Pretraining Feasibility Probe\n")
            sections.append(tabulate(pd.DataFrame(rows), headers="keys", tablefmt="github", showindex=False) + "\n")

    out_tables.parent.mkdir(parents=True, exist_ok=True)
    out_tables.write_text("\n".join(sections), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate publication figures and Markdown tables from results/."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--out-tables", type=Path, default=Path("results/report_tables.md"))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sns.set_theme(style="whitegrid", context="notebook")
    args.out_figures.mkdir(parents=True, exist_ok=True)

    df_exp1 = pd.read_csv(args.results_dir / "exp1_depth_replication" / "summary_vs_paper.csv")
    df_exp2 = pd.read_csv(args.results_dir / "exp2_cost_ablation" / "cost_ladder_vs_paper.csv")

    _plot_fig01(df_exp1, args.out_figures / "fig01_depth_replication_vs_paper.png", args.dpi)
    _plot_fig02(df_exp2, args.results_dir, args.out_figures / "fig02_cost_ladder_and_monotonicity.png", args.dpi)
    _plot_fig03(df_exp1, args.results_dir, args.out_figures / "fig03_step_latency_and_vram_profile.png", args.dpi)
    _plot_fig04(args.results_dir, args.out_figures / "fig04_rollout_filmstrip_comparison.png", args.dpi)
    write_report_tables(args.results_dir, args.out_tables)

    print(f"Generated figures in {args.out_figures} and tables at {args.out_tables}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
