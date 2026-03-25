#!/usr/bin/env python3
"""
Focused accuracy comparison near difficult regions
====================================================
Sweeps z values at varying distances from the pole and other hard
locations, plotting effective bits vs distance for every method.

This reveals the *rate* at which each method loses precision as
conditions worsen — much more informative than a single "near_pole"
bucket.

Panels:
  1. Real: distance from pole  (log scale, 1e-7 to 1e+2)
  2. Complex: distance from pole
  3. Real: magnitude of z  (tiny → huge, tests overflow/underflow)
  4. Complex: magnitude of z
  5. Real: distance from pole — zoomed to 1e-5..1e-1 with error bars
  6. Complex: same zoom
"""

import math
import sys

import mpmath
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import mobius_benchmark as mb

mpmath.mp.dps = 50
N_PER_BIN = 500  # points per distance bin

# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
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
        zc = complex(z)
        z_mp = mpmath.mpc(str(zc.real), str(zc.imag))
        den = c_mp * z_mp + d_mp
        if den == 0:
            results[i] = complex(float("inf"), float("inf"))
        else:
            val = (a_mp * z_mp + b_mp) / den
            results[i] = complex(float(val.real), float(val.imag))
    return results


# ---------------------------------------------------------------------------
# Effective bits (per-point, then binned)
# ---------------------------------------------------------------------------
def pointwise_bits_real(result, ref):
    """Return per-element effective bits (real)."""
    result = np.asarray(result, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_err = np.abs(result - ref) / np.abs(ref)
    bits = np.full(len(rel_err), np.nan)
    good = np.isfinite(rel_err) & (rel_err > 0) & np.isfinite(ref) & (np.abs(ref) > 1e-300)
    bits[good] = -np.log2(rel_err[good])
    return bits


def pointwise_bits_complex(result, ref):
    result = np.asarray(result, dtype=np.complex128)
    ref = np.asarray(ref, dtype=np.complex128)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_err = np.abs(result - ref) / np.abs(ref)
    bits = np.full(len(rel_err), np.nan)
    good = np.isfinite(rel_err) & (rel_err > 0) & np.isfinite(np.abs(ref)) & (np.abs(ref) > 1e-300)
    bits[good] = -np.log2(rel_err[good])
    return bits


# ---------------------------------------------------------------------------
# Generate z arrays at controlled distances from pole
# ---------------------------------------------------------------------------
def make_z_near_pole_real(distances, n_per, rng):
    """For each distance d, generate n_per random z values at distance d from the pole."""
    pole = -mb.COEFF_REAL["d"] / mb.COEFF_REAL["c"]  # -2.5
    all_z = []
    all_dist = []
    for d in distances:
        offsets = rng.standard_normal(n_per) * d
        # ensure actual distance is approximately d (not exactly, but clustered around d)
        z = pole + offsets
        all_z.append(z.astype(np.float32))
        all_dist.append(np.full(n_per, d))
    return np.concatenate(all_z), np.concatenate(all_dist)


def make_z_near_pole_complex(distances, n_per, rng):
    pole = -mb.COEFF_COMPLEX["d"] / mb.COEFF_COMPLEX["c"]
    all_z = []
    all_dist = []
    for d in distances:
        offsets = (rng.standard_normal(n_per) + 1j * rng.standard_normal(n_per)) * d
        z = pole + offsets
        all_z.append(z.astype(np.complex64))
        all_dist.append(np.full(n_per, d))
    return np.concatenate(all_z), np.concatenate(all_dist)


def make_z_at_magnitude_real(magnitudes, n_per, rng):
    """z values at controlled magnitudes (tests large/small behavior)."""
    all_z = []
    all_mag = []
    for m in magnitudes:
        z = rng.standard_normal(n_per).astype(np.float32) * m
        all_z.append(z)
        all_mag.append(np.full(n_per, m))
    return np.concatenate(all_z), np.concatenate(all_mag)


def make_z_at_magnitude_complex(magnitudes, n_per, rng):
    all_z = []
    all_mag = []
    for m in magnitudes:
        z = (rng.standard_normal(n_per) + 1j * rng.standard_normal(n_per)).astype(np.complex64) * m
        all_z.append(z)
        all_mag.append(np.full(n_per, m))
    return np.concatenate(all_z), np.concatenate(all_mag)


# ---------------------------------------------------------------------------
# Compute all methods for a given z array
# ---------------------------------------------------------------------------
def compute_all_real(z32, ref):
    """Return dict of {method_name: per-point bits array}."""
    co = mb.COEFF_REAL
    a, b, c, d = co["a"], co["b"], co["c"], co["d"]
    results = {}

    # CPU FP32
    r = mb.mobius_cpu_real(z32, np.float32(a), np.float32(b), np.float32(c), np.float32(d))
    results["CPU FP32"] = pointwise_bits_real(r.astype(np.float64), ref)

    # CPU FP64
    r64 = mb.mobius_cpu_real(z32.astype(np.float64), a, b, c, d)
    results["CPU FP64"] = pointwise_bits_real(r64, ref)

    # CPU DS variants
    for variant, label in [("full", "CPU DS-Full"), ("sloppy", "CPU DS-Sloppy"), ("kahan", "CPU DS-Kahan")]:
        hi, lo = mb.mobius_cpu_ds(z32, a, b, c, d, variant)
        results[label] = pointwise_bits_real(hi.astype(np.float64) + lo.astype(np.float64), ref)

    # CPU DD
    hi_dd, lo_dd = mb.mobius_cpu_dd_real(z32.astype(np.float64), a, b, c, d)
    results["CPU DD"] = pointwise_bits_real(hi_dd, ref)

    # GPU
    try:
        import mlx.core as mx
        z = mx.array(z32)
        am, bm = mx.array(a, dtype=mx.float32), mx.array(b, dtype=mx.float32)
        cm, dm = mx.array(c, dtype=mx.float32), mx.array(d, dtype=mx.float32)
        hw = np.array((am * z + bm) / (cm * z + dm))
        results["GPU FP32 hw"] = pointwise_bits_real(hw.astype(np.float64), ref)

        params = mx.array([a, b, c, d], dtype=mx.float32)
        kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
        r = kernel(inputs=[z, params], output_shapes=[(len(z32),)], output_dtypes=[mx.float32],
                   grid=(len(z32), 1, 1), threadgroup=(min(256, len(z32)), 1, 1))
        mx.eval(r)
        results["GPU FP32 rcp"] = pointwise_bits_real(np.array(r[0]).astype(np.float64), ref)

        for vname, vlabel in [("mobius_ds_full", "GPU DS-Full"), ("mobius_ds_sloppy", "GPU DS-Sloppy"),
                              ("mobius_ds_kahan", "GPU DS-Kahan")]:
            hi, lo = mb.run_mlx_ds_kernel(vname, z32, a, b, c, d)
            results[vlabel] = pointwise_bits_real(hi.astype(np.float64) + lo.astype(np.float64), ref)
    except Exception:
        pass

    return results


def compute_all_complex(z64, ref):
    co = mb.COEFF_COMPLEX
    a, b, c, d = co["a"], co["b"], co["c"], co["d"]
    results = {}

    # CPU C64
    r = mb.mobius_cpu_complex(z64, np.complex64(a), np.complex64(b), np.complex64(c), np.complex64(d))
    results["CPU C64"] = pointwise_bits_complex(r.astype(np.complex128), ref)

    # CPU C128
    z128 = z64.astype(np.complex128)
    r128 = mb.mobius_cpu_complex(z128, a, b, c, d)
    results["CPU C128"] = pointwise_bits_complex(r128, ref)

    # CPU DD
    z128 = z64.astype(np.complex128)
    rh_dd, rl_dd, ih_dd, il_dd = mb.mobius_cpu_dd_complex(
        z128.real.copy(), z128.imag.copy(), a, b, c, d)
    results["CPU DD"] = pointwise_bits_complex(rh_dd + 1j * ih_dd, ref)

    # CPU DS
    for variant, label in [("full", "CPU DS-Full"), ("sloppy", "CPU DS-Sloppy"), ("kahan", "CPU DS-Kahan")]:
        rh, rl, ih, il = mb.mobius_cpu_ds_complex(z64.real.copy(), z64.imag.copy(), a, b, c, d, variant)
        result = (rh.astype(np.float64) + rl.astype(np.float64)) + \
                 1j * (ih.astype(np.float64) + il.astype(np.float64))
        results[label] = pointwise_bits_complex(result, ref)

    # GPU DS
    try:
        for vname, vlabel in [("mobius_ds_complex_full", "GPU DS-Full"),
                              ("mobius_ds_complex_sloppy", "GPU DS-Sloppy"),
                              ("mobius_ds_complex_kahan", "GPU DS-Kahan")]:
            rh, rl, ih, il = mb.run_mlx_ds_complex_kernel(vname, z64, a, b, c, d)
            result = (rh.astype(np.float64) + rl.astype(np.float64)) + \
                     1j * (ih.astype(np.float64) + il.astype(np.float64))
            results[vlabel] = pointwise_bits_complex(result, ref)
    except Exception:
        pass

    return results


# ---------------------------------------------------------------------------
# Bin and aggregate: median + P25/P75 for error bands
# ---------------------------------------------------------------------------
def bin_bits(param_values, bits_array, bin_centers):
    """For each bin center, aggregate nearby points into median and IQR."""
    medians = np.full(len(bin_centers), np.nan)
    p25 = np.full(len(bin_centers), np.nan)
    p75 = np.full(len(bin_centers), np.nan)

    log_params = np.log10(param_values + 1e-30)
    log_centers = np.log10(np.array(bin_centers) + 1e-30)
    half_width = 0.25  # in log10 space

    for i, lc in enumerate(log_centers):
        mask = (np.abs(log_params - lc) < half_width) & np.isfinite(bits_array)
        if np.sum(mask) < 5:
            continue
        b = bits_array[mask]
        medians[i] = np.median(b)
        p25[i] = np.percentile(b, 25)
        p75[i] = np.percentile(b, 75)

    return medians, p25, p75


# ---------------------------------------------------------------------------
# Style config
# ---------------------------------------------------------------------------
STYLES = {
    # (color, linestyle, linewidth, marker)
    "CPU FP32":      ("#6baed6", "-",  1.5, "o"),
    "CPU FP64":      ("#08519c", "-",  2.0, "s"),
    "CPU C64":       ("#6baed6", "-",  1.5, "o"),
    "CPU C128":      ("#08519c", "-",  2.0, "s"),
    "CPU DS-Full":   ("#e6550d", "-",  2.0, "^"),
    "CPU DS-Sloppy": ("#fd8d3c", "--", 1.8, "v"),
    "CPU DS-Kahan":  ("#fdae6b", "-.", 1.8, "D"),
    "GPU FP32 hw":   ("#74c476", "-",  1.5, "o"),
    "GPU FP32 rcp":  ("#31a354", "--", 1.5, "x"),
    "GPU DS-Full":   ("#d62728", "-",  2.0, "^"),
    "GPU DS-Sloppy": ("#ff7f0e", "--", 1.8, "v"),
    "GPU DS-Kahan":  ("#ffbb78", "-.", 1.8, "D"),
    "CPU DD":        ("#7b4173", "-",  2.5, "P"),
}


def plot_sweep(ax, param_values, all_results, bin_centers, title, xlabel):
    for method, bits in all_results.items():
        color, ls, lw, marker = STYLES.get(method, ("#999999", "-", 1.0, "."))
        med, p25, p75 = bin_bits(param_values, bits, bin_centers)
        valid = np.isfinite(med)
        x = np.array(bin_centers)[valid]
        y = med[valid]
        y25 = p25[valid]
        y75 = p75[valid]
        ax.plot(x, y, color=color, linestyle=ls, linewidth=lw, marker=marker,
                markersize=4, label=method, zorder=3)
        ax.fill_between(x, y25, y75, color=color, alpha=0.12, zorder=1)

    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Effective bits (median, higher = better)", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axhline(y=23, color="#cccccc", linestyle=":", linewidth=0.8, zorder=0)
    ax.axhline(y=52, color="#aaaaaa", linestyle=":", linewidth=0.8, zorder=0)
    ax.text(bin_centers[0], 23.5, "FP32 mantissa", fontsize=6, color="#999999")
    ax.text(bin_centers[0], 52.5, "FP64 mantissa", fontsize=6, color="#999999")
    ax.set_ylim(-2, 58)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, loc="lower right", ncol=2, framealpha=0.9)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(42)
    co_r = mb.COEFF_REAL
    co_c = mb.COEFF_COMPLEX

    # Distance bins (log-spaced)
    pole_distances = np.logspace(-7, 2, 25)
    magnitudes = np.logspace(-7, 7, 25)

    print("Generating z arrays and computing ground truth...")

    # --- Real: near pole ---
    z_real_pole, dist_real = make_z_near_pole_real(pole_distances, N_PER_BIN, rng)
    ref_real_pole = mobius_mp_real(z_real_pole, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
    print("  Real near-pole ground truth done")
    results_real_pole = compute_all_real(z_real_pole, ref_real_pole)

    # --- Complex: near pole ---
    z_complex_pole, dist_complex = make_z_near_pole_complex(pole_distances, N_PER_BIN, rng)
    ref_complex_pole = mobius_mp_complex(z_complex_pole, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
    print("  Complex near-pole ground truth done")
    results_complex_pole = compute_all_complex(z_complex_pole, ref_complex_pole)

    # --- Real: magnitude sweep ---
    z_real_mag, mag_real = make_z_at_magnitude_real(magnitudes, N_PER_BIN, rng)
    ref_real_mag = mobius_mp_real(z_real_mag, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
    print("  Real magnitude sweep ground truth done")
    results_real_mag = compute_all_real(z_real_mag, ref_real_mag)

    # --- Complex: magnitude sweep ---
    z_complex_mag, mag_complex = make_z_at_magnitude_complex(magnitudes, N_PER_BIN, rng)
    ref_complex_mag = mobius_mp_complex(z_complex_mag, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
    print("  Complex magnitude sweep ground truth done")
    results_complex_mag = compute_all_complex(z_complex_mag, ref_complex_mag)

    print("Plotting...")

    fig, axes = plt.subplots(3, 2, figsize=(16, 20))
    fig.suptitle(
        "Möbius Transform — Accuracy in Difficult Regions\n"
        "(shaded bands = interquartile range across random samples)",
        fontsize=14, fontweight="bold", y=0.99,
    )

    # Row 1: Near pole
    plot_sweep(axes[0, 0], dist_real, results_real_pole, pole_distances,
               "Real: Accuracy vs Distance from Pole (z = -d/c)",
               "Distance from pole |z - z_pole|")
    plot_sweep(axes[0, 1], dist_complex, results_complex_pole, pole_distances,
               "Complex: Accuracy vs Distance from Pole",
               "Distance from pole |z - z_pole|")

    # Row 2: Magnitude sweep
    plot_sweep(axes[1, 0], mag_real, results_real_mag, magnitudes,
               "Real: Accuracy vs |z| (overflow/underflow stress)",
               "|z| magnitude")
    plot_sweep(axes[1, 1], mag_complex, results_complex_mag, magnitudes,
               "Complex: Accuracy vs |z|",
               "|z| magnitude")

    # Row 3: Zoomed near-pole (1e-5 to 1e-1) — the most interesting region
    zoom_distances = np.logspace(-5, -1, 20)
    z_real_zoom, dist_real_zoom = make_z_near_pole_real(zoom_distances, N_PER_BIN * 2, rng)
    ref_real_zoom = mobius_mp_real(z_real_zoom, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
    print("  Real zoom ground truth done")
    results_real_zoom = compute_all_real(z_real_zoom, ref_real_zoom)

    z_complex_zoom, dist_complex_zoom = make_z_near_pole_complex(zoom_distances, N_PER_BIN * 2, rng)
    ref_complex_zoom = mobius_mp_complex(z_complex_zoom, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
    print("  Complex zoom ground truth done")
    results_complex_zoom = compute_all_complex(z_complex_zoom, ref_complex_zoom)

    plot_sweep(axes[2, 0], dist_real_zoom, results_real_zoom, zoom_distances,
               "Real: Zoomed Near-Pole Region (1e-5 to 0.1)",
               "Distance from pole |z - z_pole|")
    plot_sweep(axes[2, 1], dist_complex_zoom, results_complex_zoom, zoom_distances,
               "Complex: Zoomed Near-Pole Region (1e-5 to 0.1)",
               "Distance from pole |z - z_pole|")

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_pdf = "accuracy_near_pole.pdf"
    out_png = "accuracy_near_pole.png"
    fig.savefig(out_pdf, dpi=150, bbox_inches="tight")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
