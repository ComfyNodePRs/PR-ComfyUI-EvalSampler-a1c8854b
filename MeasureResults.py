#!/usr/bin/env python3
import os
import re
import csv
import glob
import argparse
import torch
import torch.nn.functional as F
from collections import defaultdict

try:
    from safetensors.torch import load_file
except ImportError:
    print("Error: safetensors must be installed. Please run `pip install safetensors`.")
    exit(1)


# ── filename parsing ──────────────────────────────────────────────────────────

FILENAME_RE = re.compile(r"^(\d+)_S(\d+)(?:_(uncond))?\.safetensors$")

def parse_filename(filename: str):
    """
    Returns (seed, step, is_uncond) or None if the filename doesn't match.
    Expected formats:
        <seed>_S<step>.safetensors          → cond
        <seed>_S<step>_uncond.safetensors   → uncond
    """
    m = FILENAME_RE.match(filename)
    if not m:
        return None
    seed = m.group(1)
    step = int(m.group(2))
    is_uncond = m.group(3) is not None
    return seed, step, is_uncond


# ── per-tensor metrics ────────────────────────────────────────────────────────

def compute_metrics(bl: torch.Tensor, qt: torch.Tensor) -> dict:
    """
    All metrics between a paired (baseline, quantized) latent tensor.
    Both tensors are float32, same shape.
    """
    diff = bl - qt                                      # signed error
    # ── basic error ──
    mse        = (diff ** 2).mean().item()
    mae        = diff.abs().mean().item()
    max_err    = diff.abs().max().item()

    # ── relative error (avoid div-by-zero) ──
    bl_norm    = (bl ** 2).mean().sqrt().item()
    rel_rmse   = (mse ** 0.5) / (bl_norm + 1e-8)

    # ── SNR in dB: signal power / noise power ──
    signal_pow = (bl ** 2).mean().item()
    noise_pow  = mse
    snr_db     = 10.0 * torch.log10(
        torch.tensor(signal_pow / (noise_pow + 1e-12))
    ).item()

    # ── cosine similarity (flatten spatial dims, keep channel dim) ──
    # shape: (C, H*W) → per-channel cosine, then average
    c = bl.shape[0] if bl.dim() >= 1 else 1
    bl_flat = bl.reshape(c, -1)
    qt_flat = qt.reshape(c, -1)
    cos_sim = F.cosine_similarity(bl_flat, qt_flat, dim=1).mean().item()

    # ── per-channel MSE stats ──
    per_ch_mse    = (diff.reshape(c, -1) ** 2).mean(dim=1)   # (C,)
    ch_mse_mean   = per_ch_mse.mean().item()
    ch_mse_std    = per_ch_mse.std().item() if per_ch_mse.numel() > 1 else 0.0 #per_ch_mse.std().item()
    ch_mse_max    = per_ch_mse.max().item()
    worst_channel = per_ch_mse.argmax().item()

    # ── structural: variance preservation ──
    # How well does the quantized model preserve the spatial variance?
    bl_var = bl.var().item()
    qt_var = qt.var().item()
    var_ratio = qt_var / (bl_var + 1e-12)               # 1.0 = perfect

    # ── outlier fraction: pixels where |error| > 2σ of baseline ──
    threshold   = 2.0 * bl.std().item()
    outlier_frac = (diff.abs() > threshold).float().mean().item()

    return {
        "mse":           mse,
        "mae":           mae,
        "max_err":       max_err,
        "rel_rmse":      rel_rmse,
        "snr_db":        snr_db,
        "cos_sim":       cos_sim,
        "ch_mse_mean":   ch_mse_mean,
        "ch_mse_std":    ch_mse_std,
        "ch_mse_max":    ch_mse_max,
        "worst_channel": worst_channel,
        "var_ratio":     var_ratio,
        "outlier_frac":  outlier_frac,
    }


# ── marginal (per-step) delta metrics ────────────────────────────────────────

def compute_marginal(cur_metrics: dict, prev_metrics: dict) -> dict:
    """
    Scalar delta between consecutive steps for the key accumulation metrics.
    Positive = error grew this step; negative = error shrank (rare but possible).
    """
    keys = ("mse", "mae", "snr_db", "cos_sim", "outlier_frac")
    return {f"delta_{k}": cur_metrics[k] - prev_metrics[k] for k in keys}


# ── helpers ───────────────────────────────────────────────────────────────────

def _nanstats(vals: list[float]) -> tuple[float, float, int]:
    """Return (mean, std, count) ignoring NaNs."""
    clean = [v for v in vals if v == v]  # NaN != NaN
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = sum(clean) / n
    var  = sum((v - mean) ** 2 for v in clean) / n if n > 1 else 0.0
    return mean, var ** 0.5, n


def _winner_indices(col_means: list[float], higher_is_better: bool) -> set[int]:
    """Return indices of methods that are strictly best for this metric."""
    clean = [(i, v) for i, v in enumerate(col_means) if v == v]
    if not clean:
        return set()
    best = max(clean, key=lambda x: x[1])[1] if higher_is_better \
           else min(clean, key=lambda x: x[1])[1]
    return {i for i, v in clean if v == best}


def _stratified_stats(rows: list[dict], col: str) -> tuple[float, float, int]:
    """
    Compute mean and SE where the SE is the average of per-(step, cond_type)
    standard errors (std / sqrt(n_seeds)) rather than raw stds.

    Stratifying by (step, cond_type) removes the huge timestep-to-timestep
    scale variance, leaving only seed-to-seed noise.  Dividing by sqrt(n_seeds)
    then converts that noise into a standard error — a much tighter and more
    meaningful uncertainty on the *mean* estimate.
    """
    by_step: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        v = r[col]
        if v == v:  # skip NaN
            by_step[(r["step"], r["cond_type"])].append(v)

    if not by_step:
        return float("nan"), float("nan"), 0

    step_means, step_ses, total_n = [], [], 0
    for vals in by_step.values():
        n = len(vals)
        if n == 0:
            continue
        m = sum(vals) / n
        std = (sum((v - m) ** 2 for v in vals) / n) ** 0.5 if n > 1 else 0.0
        se  = std / (n ** 0.5)          # SE per unique seed at this stratum
        step_means.append(m)
        step_ses.append(se)
        total_n += n

    if not step_means:
        return float("nan"), float("nan"), 0

    return sum(step_means) / len(step_means), sum(step_ses) / len(step_ses), total_n


def print_comparison_table(
    all_quant_data: dict[str, list[dict]],
    baseline_name: str,
    stratify_std: bool = False,
) -> None:
    """
    Print a single condensed table: rows = metrics, columns = quant methods.
    Shows mean ± std.  Best value per row is marked with ★.

    stratify_std=True  →  std is the avg of per-timestep seed stds.
                          Much tighter and more meaningful for scale-variant metrics.
    stratify_std=False →  std is pooled over all seeds × steps × cond_types.
    """
    TABLE_METRICS = [
        ("mse",          "MSE ↓",          False, ".5f"),
        ("mae",          "MAE ↓",          False, ".5f"),
        ("max_err",      "Max err ↓",      False, ".5f"),
        ("rel_rmse",     "Rel-RMSE ↓",     False, ".5f"),
        ("snr_db",       "SNR dB ↑",       True,  ".2f"),
        ("cos_sim",      "Cos-sim ↑",      True,  ".6f"),
        ("var_ratio",    "Var ratio →1",   None,  ".5f"),  # closest to 1 wins
        ("outlier_frac", "Outlier% ↓",     False, ".5f"),
        ("ch_mse_max",   "Ch-MSE max ↓",   False, ".5f"),
        ("ch_mse_std",   "Ch-MSE std ↓",   False, ".5f"),
        ("delta_mse",    "ΔMSE/step ↓",    False, ".6f"),
        ("delta_cos_sim","ΔCos/step ↑",    True,  ".7f"),
    ]

    methods = list(all_quant_data.keys())
    if not methods:
        return

    stats: dict[str, dict[str, tuple]] = {}
    for method, rows in all_quant_data.items():
        stats[method] = {}
        for col, *_ in TABLE_METRICS:
            if stratify_std:
                stats[method][col] = _stratified_stats(rows, col)
            else:
                stats[method][col] = _nanstats([r[col] for r in rows])

    METHOD_W = max(len(m) for m in methods)
    CELL_W   = max(METHOD_W, 18)
    LABEL_W  = max(len(lbl) for _, lbl, *_ in TABLE_METRICS)

    std_label = ("± = avg of per-timestep SE (std/√n_seeds)  [--stratify-std]"
                 if stratify_std else
                 "± = std pooled over all seeds × steps × cond_types")

    sep = "─" * (LABEL_W + 2 + len(methods) * (CELL_W + 3) + 1)
    hdr = f"  {'Metric':<{LABEL_W}}  " + "  ".join(f"{m:^{CELL_W}}" for m in methods)

    print("\n" + "═" * len(sep))
    print(f"  CONDENSED COMPARISON TABLE  (vs baseline: {baseline_name})")
    print("═" * len(sep))
    print(hdr)
    print(sep)

    for col, label, higher_is_better, fmt in TABLE_METRICS:
        means = [stats[m][col][0] for m in methods]

        if higher_is_better is None:
            clean   = [(i, v) for i, v in enumerate(means) if v == v]
            winners = {min(clean, key=lambda x: abs(x[1] - 1.0))[0]} if clean else set()
        else:
            winners = _winner_indices(means, higher_is_better)

        cells = []
        for i, method in enumerate(methods):
            mean, std, n = stats[method][col]
            if n == 0:
                cell = f"{'N/A':^{CELL_W}}"
            else:
                val_str = f"{mean:{fmt}} ±{std:{fmt}}"
                star    = " ★" if i in winners else "  "
                cell    = f"{val_str + star:^{CELL_W}}"
            cells.append(cell)

        print(f"  {label:<{LABEL_W}}  " + "  ".join(cells))

    print(sep)
    print(f"  ★ = best value for that metric   |   {std_label}")
    print()


# ── github markdown table ─────────────────────────────────────────────────────

def save_markdown_table(
    all_quant_data: dict[str, list[dict]],
    baseline_name: str,
    out_path: str,
    stratify_std: bool = False,
) -> None:
    """
    Write a GitHub-flavoured Markdown comparison table to *out_path*.
    Mirrors the logic of print_comparison_table but outputs pipe-table syntax.
    Best value per metric is marked with ★.
    """
    TABLE_METRICS = [
        ("mse",          "MSE ↓",          False, ".5f"),
        ("mae",          "MAE ↓",          False, ".5f"),
        ("max_err",      "Max err ↓",      False, ".5f"),
        ("rel_rmse",     "Rel-RMSE ↓",     False, ".5f"),
        ("snr_db",       "SNR dB ↑",       True,  ".2f"),
        ("cos_sim",      "Cos-sim ↑",      True,  ".6f"),
        ("var_ratio",    "Var ratio →1",   None,  ".5f"),
        ("outlier_frac", "Outlier% ↓",     False, ".5f"),
        ("ch_mse_max",   "Ch-MSE max ↓",   False, ".5f"),
        ("ch_mse_std",   "Ch-MSE std ↓",   False, ".5f"),
        ("delta_mse",    "ΔMSE/step ↓",    False, ".6f"),
        ("delta_cos_sim","ΔCos/step ↑",    True,  ".7f"),
    ]

    methods = list(all_quant_data.keys())
    if not methods:
        return

    # Compute stats (same as print_comparison_table)
    stats: dict[str, dict[str, tuple]] = {}
    for method, rows in all_quant_data.items():
        stats[method] = {}
        for col, *_ in TABLE_METRICS:
            if stratify_std:
                stats[method][col] = _stratified_stats(rows, col)
            else:
                stats[method][col] = _nanstats([r[col] for r in rows])

    std_note = (
        r"± = avg of per-timestep SE (std/√n\_seeds) `[--stratify-std]`"
        if stratify_std else
        r"± = std pooled over all seeds × steps × cond\_types"
    )

    lines: list[str] = []
    lines.append(f"## Condensed Comparison Table (vs baseline: {baseline_name})\n")

    # Header row
    header_cells = ["Metric"] + methods
    lines.append("| " + " | ".join(header_cells) + " |")

    # Alignment row: left for metric label, right-align numeric columns
    align_cells = [":---"] + ["---:" for _ in methods]
    lines.append("| " + " | ".join(align_cells) + " |")

    # Data rows
    for col, label, higher_is_better, fmt in TABLE_METRICS:
        means = [stats[m][col][0] for m in methods]

        if higher_is_better is None:
            clean   = [(i, v) for i, v in enumerate(means) if v == v]
            winners = {min(clean, key=lambda x: abs(x[1] - 1.0))[0]} if clean else set()
        else:
            winners = _winner_indices(means, higher_is_better)

        cells = [label]
        for i, method in enumerate(methods):
            mean, std, n = stats[method][col]
            if n == 0:
                cells.append("N/A")
            else:
                star = " ★" if i in winners else ""
                cells.append(f"`{mean:{fmt}} ±{std:{fmt}}`{star}")

        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(f"> ★ = best value for that metric &nbsp;|&nbsp; {std_note}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nMarkdown table written to: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyze quantization degradation across diffusion timesteps."
    )
    parser.add_argument("--eval-dir",  required=True, help="Master folder with one subfolder per precision.")
    parser.add_argument("--baseline",  default="BF16",                   help="Name of the baseline subfolder.")
    parser.add_argument("--out-csv",   default="analysis_results.csv",   help="Output CSV filename (inside --eval-dir).")
    parser.add_argument("--out-md",    default="comparison_table.md",    help="Output GitHub Markdown table filename (inside --eval-dir). Pass empty string to skip.")
    parser.add_argument("--stratify-std", action="store_true",
                        help="Report SE (std/√n_seeds) across seeds at each fixed timestep "
                             "(then average those SEs), rather than pooling all seeds × steps. "
                             "Much tighter bars for scale-variant metrics like MSE.")
    args = parser.parse_args()

    eval_dir     = args.eval_dir
    baseline_dir = os.path.join(eval_dir, args.baseline)

    for path, label in [(eval_dir, "Evaluation directory"), (baseline_dir, "Baseline directory")]:
        if not os.path.exists(path):
            print(f"Error: {label} '{path}' does not exist.")
            return

    subdirs = sorted(
        d for d in os.listdir(eval_dir)
        if os.path.isdir(os.path.join(eval_dir, d)) and d != args.baseline
    )

    if not subdirs:
        print(f"No quantization folders found to compare against '{args.baseline}'.")
        return

    # ── index baseline files ──────────────────────────────────────────────────
    # baseline_grouped[(seed, is_uncond)][step] = filepath

    baseline_grouped: dict[tuple, dict[int, str]] = defaultdict(dict)
    skipped = 0

    for filepath in glob.glob(os.path.join(baseline_dir, "*.safetensors")):
        parsed = parse_filename(os.path.basename(filepath))
        if parsed is None:
            print(f"  [Skip] Unrecognised filename: {os.path.basename(filepath)}")
            skipped += 1
            continue
        seed, step, is_uncond = parsed
        baseline_grouped[(seed, is_uncond)][step] = filepath

    print(f"Indexed {sum(len(v) for v in baseline_grouped.values())} baseline files "
          f"({skipped} skipped) across {len(baseline_grouped)} (seed, cond_type) chains.")
    print(f"Comparing: {', '.join(subdirs)}\n")

    # ── CSV header ───────────────────────────────────────────────────────────
    METRIC_COLS = [
        "mse", "mae", "max_err", "rel_rmse", "snr_db",
        "cos_sim",
        "ch_mse_mean", "ch_mse_std", "ch_mse_max", "worst_channel",
        "var_ratio", "outlier_frac",
        # marginal deltas
        "delta_mse", "delta_mae", "delta_snr_db", "delta_cos_sim", "delta_outlier_frac",
    ]
    csv_rows = [["quant_method", "seed", "step", "cond_type"] + METRIC_COLS]

    # ── process each quantization method ─────────────────────────────────────
    all_quant_data: dict[str, list[dict]] = {}

    for quant_name in subdirs:
        quant_dir  = os.path.join(eval_dir, quant_name)
        rows       = []
        matches    = 0
        misses     = 0

        print(f"--- Processing {quant_name} ---")

        for (seed, is_uncond), steps_dict in baseline_grouped.items():
            cond_type   = "uncond" if is_uncond else "cond"
            sorted_steps = sorted(steps_dict.keys())

            prev_metrics: dict | None = None
            prev_step_had_miss        = False

            for step in sorted_steps:
                bl_filepath = steps_dict[step]
                filename    = os.path.basename(bl_filepath)
                qt_filepath = os.path.join(quant_dir, filename)

                if not os.path.exists(qt_filepath):
                    misses += 1
                    prev_metrics       = None
                    prev_step_had_miss = True
                    continue

                try:
                    bl_latent = load_file(bl_filepath)["latent"].to(torch.float32).squeeze()
                    qt_latent = load_file(qt_filepath)["latent"].to(torch.float32).squeeze()

                    if bl_latent.shape != qt_latent.shape:
                        print(f"  [Warning] Shape mismatch for {filename}: "
                              f"{bl_latent.shape} vs {qt_latent.shape}")
                        misses += 1
                        prev_metrics       = None
                        prev_step_had_miss = True
                        continue

                    metrics = compute_metrics(bl_latent, qt_latent)

                    # marginal deltas: only valid when prev step was not missed
                    if prev_metrics is not None and not prev_step_had_miss:
                        marginal = compute_marginal(metrics, prev_metrics)
                    else:
                        # mark as NaN so aggregation can ignore them cleanly
                        marginal = {k: float("nan") for k in
                                    ("delta_mse", "delta_mae", "delta_snr_db",
                                     "delta_cos_sim", "delta_outlier_frac")}

                    prev_metrics       = metrics
                    prev_step_had_miss = False

                    row = {
                        "quant_method": quant_name,
                        "seed":         seed,
                        "step":         step,
                        "cond_type":    cond_type,
                        **metrics,
                        **marginal,
                    }
                    rows.append(row)
                    csv_rows.append([row[c] for c in ["quant_method", "seed", "step", "cond_type"] + METRIC_COLS])
                    matches += 1

                except Exception as e:
                    print(f"  [Error] Failed processing {filename}: {e}")
                    misses += 1
                    prev_metrics       = None
                    prev_step_had_miss = True

        print(f"  Matched {matches} files (Missed {misses}).")
        all_quant_data[quant_name] = rows

    # ── summary ──────────────────────────────────────────────────────────────
    print("\n" + "═" * 90)
    print("SUMMARY — averaged over all seeds, stratified by step and cond_type")
    print("═" * 90)

    SUMMARY_METRICS = [
        ("mse",          "MSE (accum)"),
        ("snr_db",       "SNR (dB)   "),
        ("cos_sim",      "Cos-sim    "),
        ("rel_rmse",     "Rel-RMSE   "),
        ("outlier_frac", "Outlier %  "),
        ("var_ratio",    "Var ratio  "),
        ("delta_mse",    "ΔMSE/step  "),
    ]

    for quant_name, rows in all_quant_data.items():
        print(f"\n  Method: {quant_name}")

        # group by (step, cond_type)
        by_step: dict[tuple, list[dict]] = defaultdict(list)
        for r in rows:
            by_step[(r["step"], r["cond_type"])].append(r)

        # per-cond_type global summary
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_cond[r["cond_type"]].append(r)

        for cond_type, cond_rows in sorted(by_cond.items()):
            print(f"\n    [{cond_type}]")
            header = f"    {'Metric':<14}" + "  Global Avg"
            print(header)
            print("    " + "-" * 30)
            for col, label in SUMMARY_METRICS:
                vals = [r[col] for r in cond_rows if r[col] == r[col]]  # skip NaN
                if vals:
                    avg = sum(vals) / len(vals)
                    print(f"    {label}  {avg:+.6f}")

        # worst timesteps by MSE
        step_avg_mse = {
            (step, ct): sum(r["mse"] for r in step_rows) / len(step_rows)
            for (step, ct), step_rows in by_step.items()
        }
        worst = sorted(step_avg_mse.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\n    Top-5 worst steps by MSE:")
        for (step, ct), val in worst:
            print(f"      step={step:>4d}  {ct:<6}  mse={val:.6f}")

    # ── condensed comparison table ────────────────────────────────────────────
    print_comparison_table(all_quant_data, args.baseline, stratify_std=args.stratify_std)

    # ── write markdown table ──────────────────────────────────────────────────
    if args.out_md:
        md_path = os.path.join(eval_dir, args.out_md)
        save_markdown_table(all_quant_data, args.baseline, md_path, stratify_std=args.stratify_std)

    # ── write CSV ─────────────────────────────────────────────────────────────
    if args.out_csv:
        csv_path = os.path.join(eval_dir, args.out_csv)
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(csv_rows)
        print(f"\nDetailed per-step data written to: {csv_path}")


if __name__ == "__main__":
    main()
