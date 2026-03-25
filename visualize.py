#!/usr/bin/env python3
"""
Visualize Möbius Transformation Benchmark Results
===================================================
Generates a multi-panel figure:
  1. Performance bar chart (GT/s) — real methods, by device
  2. Performance bar chart (GT/s) — complex methods, by device
  3. Accuracy chart (effective bits) — real, CPU + GPU
  4. Accuracy chart (effective bits) — complex, CPU + GPU
  5. Performance vs accuracy scatter — all methods

Usage:
    python visualize.py                    # uses latest results JSON + runs accuracy
    python visualize.py results_foo.json   # specific JSON file
"""

import json
import glob
import sys
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Load benchmark results
# ---------------------------------------------------------------------------
def find_latest_json():
    files = sorted(glob.glob("results_*.json"))
    if not files:
        print("No results_*.json found. Run mobius_benchmark.py first.")
        sys.exit(1)
    return files[-1]


def load_results(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Gather accuracy data by running mpmath
# ---------------------------------------------------------------------------
def gather_accuracy():
    """Run accuracy measurements and return a dict of {(domain, method): bits}."""
    import mpmath
    import mobius_benchmark as mb

    mpmath.mp.dps = 50
    N = 2000

    def mobius_mp_real(z_arr, a, b, c, d):
        results = np.empty(len(z_arr), dtype=np.float64)
        a_mp, b_mp = mpmath.mpf(str(a)), mpmath.mpf(str(b))
        c_mp, d_mp = mpmath.mpf(str(c)), mpmath.mpf(str(d))
        for i, z in enumerate(z_arr):
            z_mp = mpmath.mpf(float(z))
            den = c_mp * z_mp + d_mp
            results[i] = float("inf") if den == 0 else float((a_mp * z_mp + b_mp) / den)
        return results

    def mobius_mp_complex(z_arr, a, b, c, d):
        results = np.empty(len(z_arr), dtype=np.complex128)
        a_mp = mpmath.mpc(str(a.real), str(a.imag))
        b_mp = mpmath.mpc(str(b.real), str(b.imag))
        c_mp = mpmath.mpc(str(c.real), str(c.imag))
        d_mp = mpmath.mpc(str(d.real), str(d.imag))
        for i, z in enumerate(z_arr):
            z_mp = mpmath.mpc(str(complex(z).real), str(complex(z).imag))
            den = c_mp * z_mp + d_mp
            if den == 0:
                results[i] = complex(float("inf"), float("inf"))
            else:
                val = (a_mp * z_mp + b_mp) / den
                results[i] = complex(float(val.real), float(val.imag))
        return results

    def eff_bits(result, ref):
        result = np.asarray(result, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        mask = np.isfinite(result) & np.isfinite(ref) & (np.abs(ref) > 1e-300)
        if not np.any(mask):
            return 0.0
        rel_err = np.abs(result[mask] - ref[mask]) / np.abs(ref[mask])
        rel_err = rel_err[rel_err > 0]
        if len(rel_err) == 0:
            return 53.0
        p95 = float(np.percentile(rel_err, 95))
        return -math.log2(p95) if p95 > 0 else 53.0

    def eff_bits_complex(result, ref):
        result = np.asarray(result, dtype=np.complex128)
        ref = np.asarray(ref, dtype=np.complex128)
        mag_ref = np.abs(ref)
        mask = np.isfinite(np.abs(result)) & np.isfinite(mag_ref) & (mag_ref > 1e-300)
        if not np.any(mask):
            return 0.0
        rel_err = np.abs(result[mask] - ref[mask]) / mag_ref[mask]
        rel_err = rel_err[rel_err > 0]
        if len(rel_err) == 0:
            return 53.0
        p95 = float(np.percentile(rel_err, 95))
        return -math.log2(p95) if p95 > 0 else 53.0

    co_r = mb.COEFF_REAL
    co_c = mb.COEFF_COMPLEX
    acc = {}

    # --- Real ---
    for loc in mb.LOCATIONS:
        z32 = mb._make_z_real(loc, N, np.float32)
        z64 = mb._make_z_real(loc, N, np.float64)
        ref = mobius_mp_real(z64, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
        ref32 = mobius_mp_real(z32, co_r["a"], co_r["b"], co_r["c"], co_r["d"])

        r32 = mb.mobius_cpu_real(z32, np.float32(co_r["a"]), np.float32(co_r["b"]),
                                 np.float32(co_r["c"]), np.float32(co_r["d"]))
        acc[("real", "CPU FP32", loc)] = eff_bits(r32.astype(np.float64), ref32)

        r64 = mb.mobius_cpu_real(z64, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
        acc[("real", "CPU FP64", loc)] = eff_bits(r64, ref)

        for variant, label in [("full", "CPU DS-Full"), ("sloppy", "CPU DS-Sloppy"), ("kahan", "CPU DS-Kahan")]:
            hi, lo = mb.mobius_cpu_ds(z32, co_r["a"], co_r["b"], co_r["c"], co_r["d"], variant)
            acc[("real", label, loc)] = eff_bits(hi.astype(np.float64) + lo.astype(np.float64), ref32)

        hi_dd, lo_dd = mb.mobius_cpu_dd_real(z64, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
        acc[("real", "CPU DD", loc)] = eff_bits(hi_dd, ref)

        # GPU
        try:
            import mlx.core as mx
            z = mx.array(z32)
            a = mx.array(co_r["a"], dtype=mx.float32)
            b = mx.array(co_r["b"], dtype=mx.float32)
            c = mx.array(co_r["c"], dtype=mx.float32)
            d = mx.array(co_r["d"], dtype=mx.float32)
            hw = np.array((a * z + b) / (c * z + d))
            acc[("real", "GPU FP32 hw", loc)] = eff_bits(hw.astype(np.float64), ref32)

            params = mx.array([co_r["a"], co_r["b"], co_r["c"], co_r["d"]], dtype=mx.float32)
            kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
            r = kernel(inputs=[z, params], output_shapes=[(N,)], output_dtypes=[mx.float32],
                       grid=(N, 1, 1), threadgroup=(min(256, N), 1, 1))
            mx.eval(r)
            acc[("real", "GPU FP32 rcp", loc)] = eff_bits(np.array(r[0]).astype(np.float64), ref32)

            for vname, vlabel in [("mobius_ds_full", "GPU DS-Full"), ("mobius_ds_sloppy", "GPU DS-Sloppy"),
                                  ("mobius_ds_kahan", "GPU DS-Kahan")]:
                hi, lo = mb.run_mlx_ds_kernel(vname, z32, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
                acc[("real", vlabel, loc)] = eff_bits(hi.astype(np.float64) + lo.astype(np.float64), ref32)
        except Exception:
            pass

    # --- Complex ---
    for loc in mb.LOCATIONS:
        z64 = mb._make_z_complex(loc, N, np.complex64)
        ref = mobius_mp_complex(z64, co_c["a"], co_c["b"], co_c["c"], co_c["d"])

        r64 = mb.mobius_cpu_complex(z64, np.complex64(co_c["a"]), np.complex64(co_c["b"]),
                                     np.complex64(co_c["c"]), np.complex64(co_c["d"]))
        acc[("complex", "CPU C64", loc)] = eff_bits_complex(r64.astype(np.complex128), ref)

        z128 = mb._make_z_complex(loc, N, np.complex128)
        ref128 = mobius_mp_complex(z128, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
        r128 = mb.mobius_cpu_complex(z128, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
        acc[("complex", "CPU C128", loc)] = eff_bits_complex(r128, ref128)

        for variant, label in [("full", "CPU DS-Full"), ("sloppy", "CPU DS-Sloppy"), ("kahan", "CPU DS-Kahan")]:
            rh, rl, ih, il = mb.mobius_cpu_ds_complex(
                z64.real.copy(), z64.imag.copy(), co_c["a"], co_c["b"], co_c["c"], co_c["d"], variant)
            result = (rh.astype(np.float64) + rl.astype(np.float64)) + \
                     1j * (ih.astype(np.float64) + il.astype(np.float64))
            acc[("complex", label, loc)] = eff_bits_complex(result, ref)

        rh_dd, rl_dd, ih_dd, il_dd = mb.mobius_cpu_dd_complex(
            z128.real.copy(), z128.imag.copy(), co_c["a"], co_c["b"], co_c["c"], co_c["d"])
        acc[("complex", "CPU DD", loc)] = eff_bits_complex(rh_dd + 1j * ih_dd, ref128)

        try:
            for vname, vlabel in [("mobius_ds_complex_full", "GPU DS-Full"),
                                  ("mobius_ds_complex_sloppy", "GPU DS-Sloppy"),
                                  ("mobius_ds_complex_kahan", "GPU DS-Kahan")]:
                rh, rl, ih, il = mb.run_mlx_ds_complex_kernel(
                    vname, z64, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
                result = (rh.astype(np.float64) + rl.astype(np.float64)) + \
                         1j * (ih.astype(np.float64) + il.astype(np.float64))
                acc[("complex", vlabel, loc)] = eff_bits_complex(result, ref)
        except Exception:
            pass

    return acc


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
COLORS = {
    "FP32":       "#6baed6",
    "FP64":       "#2171b5",
    "C64":        "#6baed6",
    "C128":       "#2171b5",
    "DS-Full":    "#e6550d",
    "DS-Sloppy":  "#fd8d3c",
    "DS-Kahan":   "#fdae6b",
    "DD":         "#7b4173",
    "hw div":     "#6baed6",
    "rcp+Newton": "#3182bd",
}

def color_for(label):
    for key, c in COLORS.items():
        if key in label:
            return c
    return "#999999"


# ---------------------------------------------------------------------------
# Plot: performance bars (generic location only)
# ---------------------------------------------------------------------------
def plot_performance(data, ax_real, ax_complex):
    benchmarks = data["benchmarks"]

    # Group by format for generic location
    real_methods = {}
    complex_methods = {}
    for b in benchmarks:
        if b["location"] != "generic" or b["gtransforms"] is None:
            continue
        key = f"{b['device']} {b['format']}"
        val = b["gtransforms"]
        if "Real" in b["format"] or "FP32" in b["format"] or "FP64" in b["format"]:
            if "Complex" not in b["format"]:
                real_methods[key] = val
        if "Complex" in b["format"] or "DS-" in b["format"]:
            if "Real" not in b["format"]:
                complex_methods[key] = val

    # Separate out — real methods only
    real_items = [(k, v) for k, v in real_methods.items()]
    real_items.sort(key=lambda x: x[1], reverse=True)

    complex_items = [(k, v) for k, v in complex_methods.items()]
    complex_items.sort(key=lambda x: x[1], reverse=True)

    def draw_bars(ax, items, title):
        labels = [k for k, v in items]
        vals = [v for k, v in items]
        colors = [color_for(l) for l in labels]
        y = np.arange(len(labels))
        bars = ax.barh(y, vals, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("GT/s (higher is better)", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}", va="center", fontsize=7)

    draw_bars(ax_real, real_items, "Real Möbius Performance (generic)")
    draw_bars(ax_complex, complex_items, "Complex Möbius Performance (generic)")


# ---------------------------------------------------------------------------
# Plot: accuracy bars (generic location)
# ---------------------------------------------------------------------------
def plot_accuracy(acc, ax_real, ax_complex):
    loc = "generic"

    def draw(ax, domain, title):
        # Collect all methods for this domain at generic location
        items = {}
        for (dom, method, l), bits in acc.items():
            if dom == domain and l == loc:
                items[method] = bits
        items = sorted(items.items(), key=lambda x: x[1], reverse=True)

        labels = [k for k, v in items]
        vals = [v for k, v in items]
        colors = [color_for(l) for l in labels]
        y = np.arange(len(labels))
        bars = ax.barh(y, vals, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Effective bits of accuracy (P95, higher is better)", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        # Reference lines
        ax.axvline(x=23, color="#cccccc", linestyle="--", linewidth=0.8, label="FP32 mantissa (23)")
        ax.axvline(x=52, color="#aaaaaa", linestyle="--", linewidth=0.8, label="FP64 mantissa (52)")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}", va="center", fontsize=7)
        ax.legend(fontsize=7, loc="lower right")

    draw(ax_real, "real", "Real Möbius Accuracy (generic)")
    draw(ax_complex, "complex", "Complex Möbius Accuracy (generic)")


# ---------------------------------------------------------------------------
# Plot: accuracy across locations (heatmap-style)
# ---------------------------------------------------------------------------
def plot_accuracy_by_location(acc, ax_real, ax_complex):
    locations = ["generic", "near_pole", "unit_circle", "large", "small"]

    def draw_heatmap(ax, domain, title):
        methods = sorted(set(m for (d, m, l) in acc if d == domain))
        # Sort by generic accuracy descending
        methods.sort(key=lambda m: acc.get((domain, m, "generic"), 0), reverse=True)

        grid = np.zeros((len(methods), len(locations)))
        for i, m in enumerate(methods):
            for j, l in enumerate(locations):
                grid[i, j] = acc.get((domain, m, l), 0)

        im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=53)
        ax.set_xticks(range(len(locations)))
        ax.set_xticklabels(locations, fontsize=8, rotation=30, ha="right")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        # Annotate cells
        for i in range(len(methods)):
            for j in range(len(locations)):
                val = grid[i, j]
                color = "white" if val < 25 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6, color=color)
        return im

    im1 = draw_heatmap(ax_real, "real", "Real: Effective Bits by Location")
    im2 = draw_heatmap(ax_complex, "complex", "Complex: Effective Bits by Location")
    return im2  # for colorbar


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else find_latest_json()
    print(f"Loading results from {json_path}")
    data = load_results(json_path)

    print("Computing accuracy measurements...")
    acc = gather_accuracy()

    # Create figure with 3 rows x 2 cols
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(
        f"Möbius Transform Benchmark — {data['cpu']} / {data['gpu']}",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # Row 1: Performance
    plot_performance(data, axes[0, 0], axes[0, 1])

    # Row 2: Accuracy (generic)
    plot_accuracy(acc, axes[1, 0], axes[1, 1])

    # Row 3: Accuracy heatmaps across locations
    im = plot_accuracy_by_location(acc, axes[2, 0], axes[2, 1])
    cbar = fig.colorbar(im, ax=axes[2, :], shrink=0.6, label="Effective bits", pad=0.02)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = "mobius_benchmark_results.pdf"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_path}")

    # Also save PNG for quick viewing
    out_png = "mobius_benchmark_results.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_png}")


if __name__ == "__main__":
    main()
