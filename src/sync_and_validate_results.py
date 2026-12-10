"""Sync Google Drive H-JEPA artifacts into results/ and validate completeness & GitHub limits."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

EXPECTED_SUBDIRS = (
    "env",
    "logs",
    "inspection",
    "exp1_depth_replication",
    "exp2_cost_ablation",
    "figures",
)

REQUIRED_FILES = (
    "env/nb01_env_setup.json",
    "logs/dependency_gap.log",
    "logs/training_feasibility_probe.json",
    "inspection/model_inspection_summary.csv",
    "exp1_depth_replication/all_episodes.csv",
    "exp1_depth_replication/summary_vs_paper.csv",
    "exp2_cost_ablation/all_episodes.csv",
    "exp2_cost_ablation/cost_ladder_vs_paper.csv",
    "exp2_cost_ablation/monotonicity_table10.csv",
)

SKIP_SUFFIXES = (".ckpt", ".pt", ".pth", ".safetensors", ".onnx")
SKIP_NAMES = {".DS_Store", "Thumbs.db"}
FORBIDDEN_PATTERN = re.compile(
    r"\b(reused_seed42|fpga|orin|jetauto|counterfactual|schmidhuber|cem|mppi|w8a8)\b",
    re.IGNORECASE,
)


def _should_skip(path: Path) -> bool:
    if path.name in SKIP_NAMES:
        return True
    if ".tmp." in path.name:
        return True
    return path.suffix.lower() in SKIP_SUFFIXES


def _normalize_video_path(val: object) -> object:
    if not isinstance(val, str) or not val:
        return val
    for anchor in ("exp1_depth_replication/", "exp2_cost_ablation/"):
        idx = val.find(anchor)
        if idx >= 0:
            return val[idx:]
    return val


def sync_directory(source: Path, dest: Path, *, dry_run: bool = False) -> int:
    """Copy non-ignored artifact subdirectories from source into dest."""
    copied = 0
    for sub in EXPECTED_SUBDIRS:
        src_sub = source / sub
        if not src_sub.exists():
            continue
        for src_file in src_sub.rglob("*"):
            if src_file.is_dir() or _should_skip(src_file):
                continue
            rel = src_file.relative_to(source)
            dst_file = dest / rel
            if not dry_run:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
            copied += 1
    return copied


def normalize_paths_in_dest(dest: Path, *, dry_run: bool = False) -> int:
    """Ensure video_path fields in CSVs and episode JSONs are relative to results/."""
    fixed = 0
    for csv_rel in (
        "exp1_depth_replication/all_episodes.csv",
        "exp2_cost_ablation/all_episodes.csv",
    ):
        csv_path = dest / csv_rel
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if "video_path" in df.columns:
            updated = df["video_path"].apply(_normalize_video_path)
            if not updated.equals(df["video_path"]):
                fixed += 1
                if not dry_run:
                    df["video_path"] = updated
                    df.to_csv(csv_path, index=False)

    for json_path in dest.glob("exp*/episodes/*/ep_*.json"):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        vp = data.get("video_path", "")
        norm_vp = _normalize_video_path(vp)
        if norm_vp != vp:
            fixed += 1
            if not dry_run:
                data["video_path"] = norm_vp
                json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return fixed


def validate_results(
    root: Path,
    *,
    cube_expected: int,
    antmaze_expected: int,
    max_file_mb: float,
) -> tuple[list[str], list[str]]:
    """Validate artifact presence, episode counts, scope hygiene, and file sizes."""
    errors: list[str] = []
    warnings: list[str] = []

    for rel in REQUIRED_FILES:
        if not (root / rel).exists():
            errors.append(f"Missing required file: {rel}")

    exp_expectations = {
        "exp1_depth_replication/all_episodes.csv": {
            "cube_lewm": cube_expected,
            "cube_hjepa_l2": cube_expected,
            "cube_hjepa_l3": cube_expected,
            "ant_lewm": antmaze_expected,
            "ant_hjepa_l2": antmaze_expected,
            "ant_hjepa_l3": antmaze_expected,
        },
        "exp2_cost_ablation/all_episodes.csv": {
            "cube_l3_native_l1": cube_expected,
            "cube_l3_l2_proj": cube_expected,
            "cube_l3_l3_proj": cube_expected,
            "ant_l3_native_l1": antmaze_expected,
            "ant_l3_l2_proj": antmaze_expected,
            "ant_l3_l3_proj": antmaze_expected,
        },
    }

    for csv_rel, arm_targets in exp_expectations.items():
        csv_path = root / csv_rel
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        counts = df["arm_key"].value_counts().to_dict() if "arm_key" in df.columns else {}
        for arm_key, expected_n in arm_targets.items():
            got = int(counts.get(arm_key, 0))
            if got == 0:
                errors.append(f"{csv_rel}: arm '{arm_key}' has 0 episodes (expected {expected_n})")
            elif got < expected_n:
                warnings.append(
                    f"{csv_rel}: arm '{arm_key}' has partial episodes ({got}/{expected_n})"
                )

        if "video_path" in df.columns:
            abs_paths = [
                v for v in df["video_path"].dropna().astype(str) if v.startswith("/content/drive/")
            ]
            if abs_paths:
                errors.append(f"{csv_rel}: found {len(abs_paths)} non-relative /content/drive paths")

    for csv_path in root.glob("exp*/*.csv"):
        text = csv_path.read_text(encoding="utf-8")
        hits = sorted(set(FORBIDDEN_PATTERN.findall(text)))
        if hits:
            errors.append(f"{csv_path.relative_to(root)}: forbidden scope terms {hits}")

    max_bytes = max_file_mb * 1024 * 1024
    for fpath in root.rglob("*"):
        if fpath.is_file() and fpath.stat().st_size > max_bytes:
            size_mb = fpath.stat().st_size / (1024 * 1024)
            errors.append(
                f"{fpath.relative_to(root)} is {size_mb:.2f} MB (> {max_file_mb:.1f} MB limit)"
            )

    return errors, warnings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync downloaded Google Drive H-JEPA artifacts into results/ and validate them."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to downloaded Google Drive folder (if5152_hjepa_reproducibility).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("results"),
        help="Destination results directory (default: results).",
    )
    parser.add_argument(
        "--cube-expected",
        type=int,
        default=50,
        help="Expected episode count per OGBench Cube arm (default: 50).",
    )
    parser.add_argument(
        "--antmaze-expected",
        type=int,
        default=10,
        help="Expected episode count per Visual AntMaze arm (default: 10).",
    )
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=50.0,
        help="Maximum allowed single-file size in MB for Git safety (default: 50.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and validate source without modifying destination files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.source.exists():
        print(f"[FAIL] Source folder does not exist: {args.source}", file=sys.stderr)
        return 1

    copied = sync_directory(args.source, args.dest, dry_run=args.dry_run)
    target_root = args.source if args.dry_run else args.dest
    fixed = normalize_paths_in_dest(target_root, dry_run=args.dry_run)
    errors, warnings = validate_results(
        target_root,
        cube_expected=args.cube_expected,
        antmaze_expected=args.antmaze_expected,
        max_file_mb=args.max_file_mb,
    )

    print(f"Synced files : {copied} ({'dry-run' if args.dry_run else args.dest})")
    print(f"Paths fixed  : {fixed}")
    for w in warnings:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)

    if errors:
        print(f"Validation FAILED with {len(errors)} error(s).")
        return 1
    print("Validation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
