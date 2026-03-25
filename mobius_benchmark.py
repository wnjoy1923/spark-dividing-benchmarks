#!/usr/bin/env python3
"""
Möbius Transformation Benchmark
================================
Benchmarks f(z) = (az + b) / (cz + d) across precisions, platforms,
division methods, and input locations.

Performance metric: Gigatransforms/second (GT/s)

Platforms: Mac (Apple Silicon + Metal/MLX) and NVIDIA (CUDA/CuPy)

GPU division strategy: reciprocal + Newton-Raphson iteration
  y0 = rcp(x)              ~12-bit seed
  y1 = y0 * (2 - x * y0)  ~23-bit (FP32 full)
  result = numerator * y1

Double-single (DS) variants use two FP32 words per value (~46-bit mantissa):
  - Full DS:   exact two_product + full ds_add + ds_div  (~30+ effective bits)
  - Sloppy DS: exact two_product + sloppy ds_add + ds_div (~30 bits, faster)
  - Kahan DS:  FP32 ops with Kahan compensation tracking  (~25 bits, fastest)
"""

import ctypes
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
IS_MAC = platform.system() == "Darwin" and platform.machine() == "arm64"
IS_NVIDIA = not IS_MAC

if IS_NVIDIA:
    try:
        import cupy as cp
    except ImportError:
        cp = None
        print("WARNING: cupy not available, GPU benchmarks will be skipped")
elif IS_MAC:
    try:
        import mlx.core as mx
    except ImportError:
        mx = None
        print("WARNING: mlx not available, GPU benchmarks will be skipped")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
START_N = 1 << 16        # 65536 elements
MAX_N = 1 << 24          # ~16M elements
MAX_BENCH_SEC = 5.0      # time budget per benchmark
WARMUP_ITERS = 10
BENCH_ITERS = 100

# Möbius coefficients: f(z) = (az + b) / (cz + d)
# Chosen so ad - bc != 0 (non-degenerate)
COEFF_REAL = {"a": 3.0, "b": 1.0, "c": 2.0, "d": 5.0}  # ad-bc = 13
COEFF_COMPLEX = {
    "a": complex(3.0, 1.0),
    "b": complex(1.0, -2.0),
    "c": complex(2.0, 0.5),
    "d": complex(5.0, 1.0),
}

# ---------------------------------------------------------------------------
# Location generators — produce arrays of z values that stress different regions
# ---------------------------------------------------------------------------
def _make_z_real(location, n, dtype):
    rng = np.random.default_rng(42)
    d_over_c = COEFF_REAL["d"] / COEFF_REAL["c"]  # pole at z = -d/c = -2.5
    if location == "generic":
        z = rng.standard_normal(n)
    elif location == "near_pole":
        z = -d_over_c + rng.standard_normal(n) * 1e-4
    elif location == "unit_circle":
        theta = rng.uniform(0, 2 * np.pi, n)
        z = np.cos(theta)  # real part of unit circle
    elif location == "large":
        z = rng.standard_normal(n) * 1e6
    elif location == "small":
        z = rng.standard_normal(n) * 1e-6
    else:
        raise ValueError(f"Unknown location: {location}")
    return z.astype(dtype)


def _make_z_complex(location, n, dtype):
    rng = np.random.default_rng(42)
    c_, d_ = COEFF_COMPLEX["c"], COEFF_COMPLEX["d"]
    pole = -d_ / c_
    if location == "generic":
        z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    elif location == "near_pole":
        z = pole + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4
    elif location == "unit_circle":
        theta = rng.uniform(0, 2 * np.pi, n)
        z = np.exp(1j * theta)
    elif location == "large":
        z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e6
    elif location == "small":
        z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-6
    else:
        raise ValueError(f"Unknown location: {location}")
    return z.astype(dtype)


LOCATIONS = ["generic", "near_pole", "unit_circle", "large", "small"]

# ---------------------------------------------------------------------------
# Performance metric
# ---------------------------------------------------------------------------
def gtransforms(n, iters, elapsed):
    """Gigatransforms/second."""
    return (n * iters) / elapsed / 1e9

# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def _timed_cpu(fn, n, iters, warmup=WARMUP_ITERS):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = time.perf_counter() - t0
    return gtransforms(n, iters, elapsed), elapsed


def _timed_gpu_cuda(fn, n, iters, warmup=WARMUP_ITERS):
    for _ in range(warmup):
        fn()
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - t0
    return gtransforms(n, iters, elapsed), elapsed


def _timed_gpu_mlx(fn, n, iters, warmup=WARMUP_ITERS):
    for _ in range(warmup):
        r = fn()
        mx.eval(r)
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
        mx.eval(r)
    elapsed = time.perf_counter() - t0
    return gtransforms(n, iters, elapsed), elapsed

# ---------------------------------------------------------------------------
# CPU Benchmarks
# ---------------------------------------------------------------------------
def mobius_cpu_real(z, a, b, c, d):
    return (a * z + b) / (c * z + d)


def mobius_cpu_complex(z, a, b, c, d):
    return (a * z + b) / (c * z + d)


def bench_cpu_real(dtype=np.float32, n=START_N, iters=BENCH_ITERS, location="generic"):
    a, b, c, d = (dtype(v) for v in (COEFF_REAL["a"], COEFF_REAL["b"],
                                       COEFF_REAL["c"], COEFF_REAL["d"]))
    z = _make_z_real(location, n, dtype)
    gt, elapsed = _timed_cpu(lambda: mobius_cpu_real(z, a, b, c, d), n, iters)
    return gt


def bench_cpu_complex(dtype=np.complex64, n=START_N, iters=BENCH_ITERS, location="generic"):
    cdtype = dtype
    a, b, c, d = (cdtype(v) for v in (COEFF_COMPLEX["a"], COEFF_COMPLEX["b"],
                                        COEFF_COMPLEX["c"], COEFF_COMPLEX["d"]))
    z = _make_z_complex(location, n, cdtype)
    gt, elapsed = _timed_cpu(lambda: mobius_cpu_complex(z, a, b, c, d), n, iters)
    return gt


# ---------------------------------------------------------------------------
# CPU Double-Single Möbius (compiled C with FMA)
# ---------------------------------------------------------------------------
# Three variants of DS Möbius: full, sloppy, and Kahan (compensated).
# All use FP32 arithmetic with two words (hi, lo) per value.
# Compiled with -march=native -ffp-contract=off to get hardware FMA
# without implicit fusion inside two_sum (which would break error extraction).

_DS_CPU_SRC = r"""
#include <math.h>

/* ---------- DS primitives (FP32) ---------- */
static inline void two_sum(float a, float b, float *hi, float *lo) {
    *hi = a + b;
    float v = *hi - a;
    *lo = (a - (*hi - v)) + (b - v);
}

static inline void quick_two_sum(float a, float b, float *hi, float *lo) {
    *hi = a + b;
    *lo = b - (*hi - a);
}

static inline void two_product(float a, float b, float *hi, float *lo) {
    *hi = a * b;
    *lo = fmaf(a, b, -(*hi));
}

/* Full DS add: ~18 ops */
static inline void ds_add(float a_hi, float a_lo, float b_hi, float b_lo,
                           float *r_hi, float *r_lo) {
    float s_hi, s_lo, t_hi, t_lo;
    two_sum(a_hi, b_hi, &s_hi, &s_lo);
    two_sum(a_lo, b_lo, &t_hi, &t_lo);
    s_lo += t_hi;
    quick_two_sum(s_hi, s_lo, &s_hi, &s_lo);
    s_lo += t_lo;
    quick_two_sum(s_hi, s_lo, r_hi, r_lo);
}

/* Sloppy DS add: ~10 ops */
static inline void ds_add_sloppy(float a_hi, float a_lo, float b_hi, float b_lo,
                                  float *r_hi, float *r_lo) {
    float s_hi, s_lo;
    two_sum(a_hi, b_hi, &s_hi, &s_lo);
    s_lo += a_lo + b_lo;
    quick_two_sum(s_hi, s_lo, r_hi, r_lo);
}

/* DS division: q = a/b where a=(a_hi,a_lo), b=(b_hi,b_lo)
   Returns (q_hi, q_lo) */
static inline void ds_div(float a_hi, float a_lo, float b_hi, float b_lo,
                           float *q_hi, float *q_lo) {
    float q1 = a_hi / b_hi;
    /* residual r = a - q1*b, computed in DS */
    float p_hi, p_lo;
    two_product(q1, b_hi, &p_hi, &p_lo);
    float r_hi, r_lo;
    /* r = (a_hi - p_hi) + (a_lo - p_lo - q1*b_lo) */
    float s_hi, s_lo;
    two_sum(a_hi, -p_hi, &s_hi, &s_lo);
    s_lo += a_lo;
    s_lo -= p_lo;
    s_lo -= q1 * b_lo;
    float q2 = (s_hi + s_lo) / b_hi;
    quick_two_sum(q1, q2, q_hi, q_lo);
}

/* ========== Full DS Möbius ========== */
void mobius_ds_full(const float* z, float* out_hi, float* out_lo,
                    float a, float b, float c, float d, int n) {
    for (int i = 0; i < n; i++) {
        float zi = z[i];
        /* num = a*z + b in DS */
        float az_hi, az_lo;
        two_product(a, zi, &az_hi, &az_lo);
        float num_hi, num_lo;
        ds_add(az_hi, az_lo, b, 0.0f, &num_hi, &num_lo);

        /* den = c*z + d in DS */
        float cz_hi, cz_lo;
        two_product(c, zi, &cz_hi, &cz_lo);
        float den_hi, den_lo;
        ds_add(cz_hi, cz_lo, d, 0.0f, &den_hi, &den_lo);

        /* result = num / den in DS */
        ds_div(num_hi, num_lo, den_hi, den_lo, &out_hi[i], &out_lo[i]);
    }
}

/* ========== Sloppy DS Möbius ========== */
void mobius_ds_sloppy(const float* z, float* out_hi, float* out_lo,
                      float a, float b, float c, float d, int n) {
    for (int i = 0; i < n; i++) {
        float zi = z[i];
        float az_hi, az_lo;
        two_product(a, zi, &az_hi, &az_lo);
        float num_hi, num_lo;
        ds_add_sloppy(az_hi, az_lo, b, 0.0f, &num_hi, &num_lo);

        float cz_hi, cz_lo;
        two_product(c, zi, &cz_hi, &cz_lo);
        float den_hi, den_lo;
        ds_add_sloppy(cz_hi, cz_lo, d, 0.0f, &den_hi, &den_lo);

        ds_div(num_hi, num_lo, den_hi, den_lo, &out_hi[i], &out_lo[i]);
    }
}

/* ========== Kahan (compensated) Möbius ========== */
/* Uses FP32 ops with a single compensation term tracking error.
   Simpler than DS: tracks error in multiply and add, then corrects division. */
void mobius_ds_kahan(const float* z, float* out_hi, float* out_lo,
                     float a, float b, float c, float d, int n) {
    for (int i = 0; i < n; i++) {
        float zi = z[i];

        /* num = a*z + b with error tracking */
        float az_hi, az_lo;
        two_product(a, zi, &az_hi, &az_lo);
        float num_hi, num_lo;
        two_sum(az_hi, b, &num_hi, &num_lo);
        num_lo += az_lo;  /* compensated add — Kahan-style */

        /* den = c*z + d with error tracking */
        float cz_hi, cz_lo;
        two_product(c, zi, &cz_hi, &cz_lo);
        float den_hi, den_lo;
        two_sum(cz_hi, d, &den_hi, &den_lo);
        den_lo += cz_lo;

        /* Compensated division: q + correction */
        float q = num_hi / den_hi;
        float p_hi, p_lo;
        two_product(q, den_hi, &p_hi, &p_lo);
        float r = ((num_hi - p_hi) - p_lo + num_lo - q * den_lo) / den_hi;
        quick_two_sum(q, r, &out_hi[i], &out_lo[i]);
    }
}

/* ================================================================
   Complex DS Möbius:  f(z) = (a*z + b) / (c*z + d)
   where a,b,c,d,z are complex, stored as split re/im float arrays.
   Output is (hi, lo) pairs for real and imaginary parts.

   Complex multiply (a*z):
     re = a_re*z_re - a_im*z_im   (two products, one DS subtract)
     im = a_re*z_im + a_im*z_re   (two products, one DS add)

   Complex division num/den:
     |den|^2 = den_re^2 + den_im^2  (DS)
     out_re = (num_re*den_re + num_im*den_im) / |den|^2  (DS)
     out_im = (num_im*den_re - num_re*den_im) / |den|^2  (DS)
   ================================================================ */

/* Helper: DS multiply two DS values */
static inline void ds_mul(float a_hi, float a_lo, float b_hi, float b_lo,
                           float *r_hi, float *r_lo) {
    float p_hi, p_lo;
    two_product(a_hi, b_hi, &p_hi, &p_lo);
    p_lo += a_hi * b_lo + a_lo * b_hi;
    quick_two_sum(p_hi, p_lo, r_hi, r_lo);
}

/* Complex DS multiply: (a_re,a_im) * (z_re,z_im) → (re, im) as DS pairs */
static inline void ds_cmul(float are_hi, float are_lo, float aim_hi, float aim_lo,
                            float zre_hi, float zre_lo, float zim_hi, float zim_lo,
                            float *re_hi, float *re_lo, float *im_hi, float *im_lo) {
    /* re = a_re*z_re - a_im*z_im */
    float p1_hi, p1_lo, p2_hi, p2_lo;
    ds_mul(are_hi, are_lo, zre_hi, zre_lo, &p1_hi, &p1_lo);
    ds_mul(aim_hi, aim_lo, zim_hi, zim_lo, &p2_hi, &p2_lo);
    ds_add(p1_hi, p1_lo, -p2_hi, -p2_lo, re_hi, re_lo);

    /* im = a_re*z_im + a_im*z_re */
    float p3_hi, p3_lo, p4_hi, p4_lo;
    ds_mul(are_hi, are_lo, zim_hi, zim_lo, &p3_hi, &p3_lo);
    ds_mul(aim_hi, aim_lo, zre_hi, zre_lo, &p4_hi, &p4_lo);
    ds_add(p3_hi, p3_lo, p4_hi, p4_lo, im_hi, im_lo);
}

/* Full DS complex Möbius */
void mobius_ds_complex_full(const float* z_re, const float* z_im,
                            float* out_re_hi, float* out_re_lo,
                            float* out_im_hi, float* out_im_lo,
                            float are, float aim, float bre, float bim,
                            float cre, float cim, float dre, float dim,
                            int n) {
    for (int i = 0; i < n; i++) {
        float zr = z_re[i], zi = z_im[i];

        /* num = a*z + b  (complex DS) */
        float nr_hi, nr_lo, ni_hi, ni_lo;
        ds_cmul(are, 0.f, aim, 0.f, zr, 0.f, zi, 0.f,
                &nr_hi, &nr_lo, &ni_hi, &ni_lo);
        ds_add(nr_hi, nr_lo, bre, 0.f, &nr_hi, &nr_lo);
        ds_add(ni_hi, ni_lo, bim, 0.f, &ni_hi, &ni_lo);

        /* den = c*z + d  (complex DS) */
        float dr_hi, dr_lo, di_hi, di_lo;
        ds_cmul(cre, 0.f, cim, 0.f, zr, 0.f, zi, 0.f,
                &dr_hi, &dr_lo, &di_hi, &di_lo);
        ds_add(dr_hi, dr_lo, dre, 0.f, &dr_hi, &dr_lo);
        ds_add(di_hi, di_lo, dim, 0.f, &di_hi, &di_lo);

        /* |den|^2 = den_re^2 + den_im^2 */
        float m1_hi, m1_lo, m2_hi, m2_lo, mag2_hi, mag2_lo;
        ds_mul(dr_hi, dr_lo, dr_hi, dr_lo, &m1_hi, &m1_lo);
        ds_mul(di_hi, di_lo, di_hi, di_lo, &m2_hi, &m2_lo);
        ds_add(m1_hi, m1_lo, m2_hi, m2_lo, &mag2_hi, &mag2_lo);

        /* out_re = (num_re*den_re + num_im*den_im) / |den|^2 */
        float t1_hi, t1_lo, t2_hi, t2_lo, ore_hi, ore_lo;
        ds_mul(nr_hi, nr_lo, dr_hi, dr_lo, &t1_hi, &t1_lo);
        ds_mul(ni_hi, ni_lo, di_hi, di_lo, &t2_hi, &t2_lo);
        ds_add(t1_hi, t1_lo, t2_hi, t2_lo, &ore_hi, &ore_lo);
        ds_div(ore_hi, ore_lo, mag2_hi, mag2_lo,
               &out_re_hi[i], &out_re_lo[i]);

        /* out_im = (num_im*den_re - num_re*den_im) / |den|^2 */
        float t3_hi, t3_lo, t4_hi, t4_lo, oim_hi, oim_lo;
        ds_mul(ni_hi, ni_lo, dr_hi, dr_lo, &t3_hi, &t3_lo);
        ds_mul(nr_hi, nr_lo, di_hi, di_lo, &t4_hi, &t4_lo);
        ds_add(t3_hi, t3_lo, -t4_hi, -t4_lo, &oim_hi, &oim_lo);
        ds_div(oim_hi, oim_lo, mag2_hi, mag2_lo,
               &out_im_hi[i], &out_im_lo[i]);
    }
}

/* Sloppy DS complex Möbius — uses ds_add_sloppy for additions */
static inline void ds_cmul_sloppy(float are_hi, float are_lo, float aim_hi, float aim_lo,
                                   float zre_hi, float zre_lo, float zim_hi, float zim_lo,
                                   float *re_hi, float *re_lo, float *im_hi, float *im_lo) {
    float p1_hi, p1_lo, p2_hi, p2_lo;
    ds_mul(are_hi, are_lo, zre_hi, zre_lo, &p1_hi, &p1_lo);
    ds_mul(aim_hi, aim_lo, zim_hi, zim_lo, &p2_hi, &p2_lo);
    ds_add_sloppy(p1_hi, p1_lo, -p2_hi, -p2_lo, re_hi, re_lo);
    float p3_hi, p3_lo, p4_hi, p4_lo;
    ds_mul(are_hi, are_lo, zim_hi, zim_lo, &p3_hi, &p3_lo);
    ds_mul(aim_hi, aim_lo, zre_hi, zre_lo, &p4_hi, &p4_lo);
    ds_add_sloppy(p3_hi, p3_lo, p4_hi, p4_lo, im_hi, im_lo);
}

void mobius_ds_complex_sloppy(const float* z_re, const float* z_im,
                              float* out_re_hi, float* out_re_lo,
                              float* out_im_hi, float* out_im_lo,
                              float are, float aim, float bre, float bim,
                              float cre, float cim, float dre, float dim,
                              int n) {
    for (int i = 0; i < n; i++) {
        float zr = z_re[i], zi = z_im[i];
        float nr_hi, nr_lo, ni_hi, ni_lo;
        ds_cmul_sloppy(are, 0.f, aim, 0.f, zr, 0.f, zi, 0.f,
                       &nr_hi, &nr_lo, &ni_hi, &ni_lo);
        ds_add_sloppy(nr_hi, nr_lo, bre, 0.f, &nr_hi, &nr_lo);
        ds_add_sloppy(ni_hi, ni_lo, bim, 0.f, &ni_hi, &ni_lo);

        float dr_hi, dr_lo, di_hi, di_lo;
        ds_cmul_sloppy(cre, 0.f, cim, 0.f, zr, 0.f, zi, 0.f,
                       &dr_hi, &dr_lo, &di_hi, &di_lo);
        ds_add_sloppy(dr_hi, dr_lo, dre, 0.f, &dr_hi, &dr_lo);
        ds_add_sloppy(di_hi, di_lo, dim, 0.f, &di_hi, &di_lo);

        float m1_hi, m1_lo, m2_hi, m2_lo, mag2_hi, mag2_lo;
        ds_mul(dr_hi, dr_lo, dr_hi, dr_lo, &m1_hi, &m1_lo);
        ds_mul(di_hi, di_lo, di_hi, di_lo, &m2_hi, &m2_lo);
        ds_add_sloppy(m1_hi, m1_lo, m2_hi, m2_lo, &mag2_hi, &mag2_lo);

        float t1_hi, t1_lo, t2_hi, t2_lo, ore_hi, ore_lo;
        ds_mul(nr_hi, nr_lo, dr_hi, dr_lo, &t1_hi, &t1_lo);
        ds_mul(ni_hi, ni_lo, di_hi, di_lo, &t2_hi, &t2_lo);
        ds_add_sloppy(t1_hi, t1_lo, t2_hi, t2_lo, &ore_hi, &ore_lo);
        ds_div(ore_hi, ore_lo, mag2_hi, mag2_lo,
               &out_re_hi[i], &out_re_lo[i]);

        float t3_hi, t3_lo, t4_hi, t4_lo, oim_hi, oim_lo;
        ds_mul(ni_hi, ni_lo, dr_hi, dr_lo, &t3_hi, &t3_lo);
        ds_mul(nr_hi, nr_lo, di_hi, di_lo, &t4_hi, &t4_lo);
        ds_add_sloppy(t3_hi, t3_lo, -t4_hi, -t4_lo, &oim_hi, &oim_lo);
        ds_div(oim_hi, oim_lo, mag2_hi, mag2_lo,
               &out_im_hi[i], &out_im_lo[i]);
    }
}

/* Kahan (compensated) complex Möbius — tracks single compensation term */
void mobius_ds_complex_kahan(const float* z_re, const float* z_im,
                             float* out_re_hi, float* out_re_lo,
                             float* out_im_hi, float* out_im_lo,
                             float are, float aim, float bre, float bim,
                             float cre, float cim, float dre, float dim,
                             int n) {
    for (int i = 0; i < n; i++) {
        float zr = z_re[i], zi = z_im[i];

        /* num = a*z + b with Kahan compensation */
        /* re(a*z) = are*zr - aim*zi */
        float p1_hi, p1_lo; two_product(are, zr, &p1_hi, &p1_lo);
        float p2_hi, p2_lo; two_product(aim, zi, &p2_hi, &p2_lo);
        float nr_hi, nr_lo; two_sum(p1_hi, -p2_hi, &nr_hi, &nr_lo);
        nr_lo += p1_lo - p2_lo;
        float tmp_hi, tmp_lo; two_sum(nr_hi, bre, &tmp_hi, &tmp_lo);
        nr_hi = tmp_hi; nr_lo += tmp_lo;

        /* im(a*z) = are*zi + aim*zr */
        float p3_hi, p3_lo; two_product(are, zi, &p3_hi, &p3_lo);
        float p4_hi, p4_lo; two_product(aim, zr, &p4_hi, &p4_lo);
        float ni_hi, ni_lo; two_sum(p3_hi, p4_hi, &ni_hi, &ni_lo);
        ni_lo += p3_lo + p4_lo;
        two_sum(ni_hi, bim, &tmp_hi, &tmp_lo);
        ni_hi = tmp_hi; ni_lo += tmp_lo;

        /* den = c*z + d */
        float p5_hi, p5_lo; two_product(cre, zr, &p5_hi, &p5_lo);
        float p6_hi, p6_lo; two_product(cim, zi, &p6_hi, &p6_lo);
        float dr_hi, dr_lo; two_sum(p5_hi, -p6_hi, &dr_hi, &dr_lo);
        dr_lo += p5_lo - p6_lo;
        two_sum(dr_hi, dre, &tmp_hi, &tmp_lo);
        dr_hi = tmp_hi; dr_lo += tmp_lo;

        float p7_hi, p7_lo; two_product(cre, zi, &p7_hi, &p7_lo);
        float p8_hi, p8_lo; two_product(cim, zr, &p8_hi, &p8_lo);
        float di_hi, di_lo; two_sum(p7_hi, p8_hi, &di_hi, &di_lo);
        di_lo += p7_lo + p8_lo;
        two_sum(di_hi, dim, &tmp_hi, &tmp_lo);
        di_hi = tmp_hi; di_lo += tmp_lo;

        /* |den|^2 */
        float m1_hi, m1_lo; two_product(dr_hi, dr_hi, &m1_hi, &m1_lo);
        m1_lo += 2.f * dr_hi * dr_lo;
        float m2_hi, m2_lo; two_product(di_hi, di_hi, &m2_hi, &m2_lo);
        m2_lo += 2.f * di_hi * di_lo;
        float mag2_hi, mag2_lo; two_sum(m1_hi, m2_hi, &mag2_hi, &mag2_lo);
        mag2_lo += m1_lo + m2_lo;

        /* out_re = (nr*dr + ni*di) / mag2 */
        float u1_hi, u1_lo; two_product(nr_hi, dr_hi, &u1_hi, &u1_lo);
        u1_lo += nr_hi*dr_lo + nr_lo*dr_hi;
        float u2_hi, u2_lo; two_product(ni_hi, di_hi, &u2_hi, &u2_lo);
        u2_lo += ni_hi*di_lo + ni_lo*di_hi;
        float ore_hi, ore_lo; two_sum(u1_hi, u2_hi, &ore_hi, &ore_lo);
        ore_lo += u1_lo + u2_lo;

        float q_re = ore_hi / mag2_hi;
        float qr_hi, qr_lo; two_product(q_re, mag2_hi, &qr_hi, &qr_lo);
        float rr = ((ore_hi - qr_hi) - qr_lo + ore_lo - q_re*mag2_lo) / mag2_hi;
        quick_two_sum(q_re, rr, &out_re_hi[i], &out_re_lo[i]);

        /* out_im = (ni*dr - nr*di) / mag2 */
        float u3_hi, u3_lo; two_product(ni_hi, dr_hi, &u3_hi, &u3_lo);
        u3_lo += ni_hi*dr_lo + ni_lo*dr_hi;
        float u4_hi, u4_lo; two_product(nr_hi, di_hi, &u4_hi, &u4_lo);
        u4_lo += nr_hi*di_lo + nr_lo*di_hi;
        float oim_hi, oim_lo; two_sum(u3_hi, -u4_hi, &oim_hi, &oim_lo);
        oim_lo += u3_lo - u4_lo;

        float q_im = oim_hi / mag2_hi;
        float qi_hi, qi_lo; two_product(q_im, mag2_hi, &qi_hi, &qi_lo);
        float ri = ((oim_hi - qi_hi) - qi_lo + oim_lo - q_im*mag2_lo) / mag2_hi;
        quick_two_sum(q_im, ri, &out_im_hi[i], &out_im_lo[i]);
    }
}

/* ================================================================
   Double-Double (DD) Möbius — two FP64 words per value
   ~104-bit mantissa (~31 decimal digits)
   Same algorithms as DS but with double and fma instead of fmaf.
   ================================================================ */

static inline void two_sum_d(double a, double b, double *hi, double *lo) {
    *hi = a + b;
    double v = *hi - a;
    *lo = (a - (*hi - v)) + (b - v);
}

static inline void quick_two_sum_d(double a, double b, double *hi, double *lo) {
    *hi = a + b;
    *lo = b - (*hi - a);
}

static inline void two_product_d(double a, double b, double *hi, double *lo) {
    *hi = a * b;
    *lo = fma(a, b, -(*hi));
}

static inline void dd_add(double a_hi, double a_lo, double b_hi, double b_lo,
                           double *r_hi, double *r_lo) {
    double s_hi, s_lo, t_hi, t_lo;
    two_sum_d(a_hi, b_hi, &s_hi, &s_lo);
    two_sum_d(a_lo, b_lo, &t_hi, &t_lo);
    s_lo += t_hi;
    quick_two_sum_d(s_hi, s_lo, &s_hi, &s_lo);
    s_lo += t_lo;
    quick_two_sum_d(s_hi, s_lo, r_hi, r_lo);
}

static inline void dd_mul(double a_hi, double a_lo, double b_hi, double b_lo,
                           double *r_hi, double *r_lo) {
    double p_hi, p_lo;
    two_product_d(a_hi, b_hi, &p_hi, &p_lo);
    p_lo += a_hi * b_lo + a_lo * b_hi;
    quick_two_sum_d(p_hi, p_lo, r_hi, r_lo);
}

static inline void dd_div(double a_hi, double a_lo, double b_hi, double b_lo,
                           double *q_hi, double *q_lo) {
    double q1 = a_hi / b_hi;
    double p_hi, p_lo;
    two_product_d(q1, b_hi, &p_hi, &p_lo);
    double s_hi, s_lo;
    two_sum_d(a_hi, -p_hi, &s_hi, &s_lo);
    s_lo += a_lo;
    s_lo -= p_lo;
    s_lo -= q1 * b_lo;
    double q2 = (s_hi + s_lo) / b_hi;
    quick_two_sum_d(q1, q2, q_hi, q_lo);
}

/* Real DD Möbius */
void mobius_dd_real(const double* z, double* out_hi, double* out_lo,
                    double a, double b, double c, double d, int n) {
    for (int i = 0; i < n; i++) {
        double zi = z[i];
        double az_hi, az_lo;
        two_product_d(a, zi, &az_hi, &az_lo);
        double num_hi, num_lo;
        dd_add(az_hi, az_lo, b, 0.0, &num_hi, &num_lo);

        double cz_hi, cz_lo;
        two_product_d(c, zi, &cz_hi, &cz_lo);
        double den_hi, den_lo;
        dd_add(cz_hi, cz_lo, d, 0.0, &den_hi, &den_lo);

        dd_div(num_hi, num_lo, den_hi, den_lo, &out_hi[i], &out_lo[i]);
    }
}

/* Complex DD Möbius */
void mobius_dd_complex(const double* z_re, const double* z_im,
                       double* out_re_hi, double* out_re_lo,
                       double* out_im_hi, double* out_im_lo,
                       double are, double aim, double bre, double bim,
                       double cre, double cim, double dre, double dim,
                       int n) {
    for (int i = 0; i < n; i++) {
        double zr = z_re[i], zi = z_im[i];

        /* num = a*z + b */
        double p1_hi, p1_lo; two_product_d(are, zr, &p1_hi, &p1_lo);
        double p2_hi, p2_lo; two_product_d(aim, zi, &p2_hi, &p2_lo);
        double nr_hi, nr_lo;
        dd_add(p1_hi, p1_lo, -p2_hi, -p2_lo, &nr_hi, &nr_lo);
        dd_add(nr_hi, nr_lo, bre, 0.0, &nr_hi, &nr_lo);

        double p3_hi, p3_lo; two_product_d(are, zi, &p3_hi, &p3_lo);
        double p4_hi, p4_lo; two_product_d(aim, zr, &p4_hi, &p4_lo);
        double ni_hi, ni_lo;
        dd_add(p3_hi, p3_lo, p4_hi, p4_lo, &ni_hi, &ni_lo);
        dd_add(ni_hi, ni_lo, bim, 0.0, &ni_hi, &ni_lo);

        /* den = c*z + d */
        double p5_hi, p5_lo; two_product_d(cre, zr, &p5_hi, &p5_lo);
        double p6_hi, p6_lo; two_product_d(cim, zi, &p6_hi, &p6_lo);
        double dr_hi, dr_lo;
        dd_add(p5_hi, p5_lo, -p6_hi, -p6_lo, &dr_hi, &dr_lo);
        dd_add(dr_hi, dr_lo, dre, 0.0, &dr_hi, &dr_lo);

        double p7_hi, p7_lo; two_product_d(cre, zi, &p7_hi, &p7_lo);
        double p8_hi, p8_lo; two_product_d(cim, zr, &p8_hi, &p8_lo);
        double di_hi, di_lo;
        dd_add(p7_hi, p7_lo, p8_hi, p8_lo, &di_hi, &di_lo);
        dd_add(di_hi, di_lo, dim, 0.0, &di_hi, &di_lo);

        /* |den|^2 */
        double m1_hi, m1_lo; dd_mul(dr_hi, dr_lo, dr_hi, dr_lo, &m1_hi, &m1_lo);
        double m2_hi, m2_lo; dd_mul(di_hi, di_lo, di_hi, di_lo, &m2_hi, &m2_lo);
        double mag2_hi, mag2_lo;
        dd_add(m1_hi, m1_lo, m2_hi, m2_lo, &mag2_hi, &mag2_lo);

        /* out_re = (nr*dr + ni*di) / mag2 */
        double t1_hi, t1_lo; dd_mul(nr_hi, nr_lo, dr_hi, dr_lo, &t1_hi, &t1_lo);
        double t2_hi, t2_lo; dd_mul(ni_hi, ni_lo, di_hi, di_lo, &t2_hi, &t2_lo);
        double ore_hi, ore_lo;
        dd_add(t1_hi, t1_lo, t2_hi, t2_lo, &ore_hi, &ore_lo);
        dd_div(ore_hi, ore_lo, mag2_hi, mag2_lo, &out_re_hi[i], &out_re_lo[i]);

        /* out_im = (ni*dr - nr*di) / mag2 */
        double t3_hi, t3_lo; dd_mul(ni_hi, ni_lo, dr_hi, dr_lo, &t3_hi, &t3_lo);
        double t4_hi, t4_lo; dd_mul(nr_hi, nr_lo, di_hi, di_lo, &t4_hi, &t4_lo);
        double oim_hi, oim_lo;
        dd_add(t3_hi, t3_lo, -t4_hi, -t4_lo, &oim_hi, &oim_lo);
        dd_div(oim_hi, oim_lo, mag2_hi, mag2_lo, &out_im_hi[i], &out_im_lo[i]);
    }
}
"""

_ds_cpu_lib = None

def _get_ds_cpu_lib():
    global _ds_cpu_lib
    if _ds_cpu_lib is not None:
        return _ds_cpu_lib

    tmpdir = tempfile.mkdtemp(prefix="mobius_ds_")
    src_path = os.path.join(tmpdir, "ds_mobius.c")
    lib_path = os.path.join(tmpdir, "ds_mobius.so")

    with open(src_path, "w") as f:
        f.write(_DS_CPU_SRC)

    cc = os.environ.get("CC", "cc")
    cmd = [cc, "-shared", "-fPIC", "-O3", "-march=native",
           "-ffp-contract=off", "-o", lib_path, src_path]
    if sys.platform == "linux":
        cmd.insert(-2, "-lm")
    subprocess.check_call(cmd, stderr=subprocess.DEVNULL)

    _ds_cpu_lib = ctypes.CDLL(lib_path)

    for name in ("mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"):
        fn = getattr(_ds_cpu_lib, name)
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # z
            ctypes.POINTER(ctypes.c_float),  # out_hi
            ctypes.POINTER(ctypes.c_float),  # out_lo
            ctypes.c_float, ctypes.c_float,  # a, b
            ctypes.c_float, ctypes.c_float,  # c, d
            ctypes.c_int,                     # n
        ]

    FP = ctypes.POINTER(ctypes.c_float)
    for name in ("mobius_ds_complex_full", "mobius_ds_complex_sloppy", "mobius_ds_complex_kahan"):
        fn = getattr(_ds_cpu_lib, name)
        fn.restype = None
        fn.argtypes = [
            FP, FP,         # z_re, z_im
            FP, FP, FP, FP, # out_re_hi, out_re_lo, out_im_hi, out_im_lo
            ctypes.c_float, ctypes.c_float,  # a_re, a_im
            ctypes.c_float, ctypes.c_float,  # b_re, b_im
            ctypes.c_float, ctypes.c_float,  # c_re, c_im
            ctypes.c_float, ctypes.c_float,  # d_re, d_im
            ctypes.c_int,                     # n
        ]

    # DD real
    DP = ctypes.POINTER(ctypes.c_double)
    fn = getattr(_ds_cpu_lib, "mobius_dd_real")
    fn.restype = None
    fn.argtypes = [
        DP, DP, DP,  # z, out_hi, out_lo
        ctypes.c_double, ctypes.c_double,  # a, b
        ctypes.c_double, ctypes.c_double,  # c, d
        ctypes.c_int,
    ]

    # DD complex
    fn = getattr(_ds_cpu_lib, "mobius_dd_complex")
    fn.restype = None
    fn.argtypes = [
        DP, DP,         # z_re, z_im
        DP, DP, DP, DP, # out_re_hi, out_re_lo, out_im_hi, out_im_lo
        ctypes.c_double, ctypes.c_double,  # a_re, a_im
        ctypes.c_double, ctypes.c_double,  # b_re, b_im
        ctypes.c_double, ctypes.c_double,  # c_re, c_im
        ctypes.c_double, ctypes.c_double,  # d_re, d_im
        ctypes.c_int,
    ]
    return _ds_cpu_lib


def mobius_cpu_ds(z, a, b, c, d, variant="full"):
    """CPU double-single Möbius. Returns (out_hi, out_lo) as float32 arrays."""
    lib = _get_ds_cpu_lib()
    n = len(z)
    z32 = np.ascontiguousarray(z, dtype=np.float32)
    out_hi = np.empty(n, dtype=np.float32)
    out_lo = np.empty(n, dtype=np.float32)

    fn = getattr(lib, f"mobius_ds_{variant}")
    fn(z32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       out_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       out_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       ctypes.c_float(a), ctypes.c_float(b),
       ctypes.c_float(c), ctypes.c_float(d),
       ctypes.c_int(n))
    return out_hi, out_lo


def bench_cpu_ds_real(variant="full", n=START_N, iters=BENCH_ITERS, location="generic"):
    """Benchmark CPU double-single Möbius (real)."""
    a, b, c, d = (COEFF_REAL[k] for k in "abcd")
    z = _make_z_real(location, n, np.float32)
    gt, _ = _timed_cpu(lambda: mobius_cpu_ds(z, a, b, c, d, variant), n, iters)
    return gt


def mobius_cpu_ds_complex(z_re, z_im, a, b, c, d, variant="full"):
    """CPU double-single complex Möbius.
    Returns (re_hi, re_lo, im_hi, im_lo) as float32 arrays."""
    lib = _get_ds_cpu_lib()
    n = len(z_re)
    z_re32 = np.ascontiguousarray(z_re, dtype=np.float32)
    z_im32 = np.ascontiguousarray(z_im, dtype=np.float32)
    ore_hi = np.empty(n, dtype=np.float32)
    ore_lo = np.empty(n, dtype=np.float32)
    oim_hi = np.empty(n, dtype=np.float32)
    oim_lo = np.empty(n, dtype=np.float32)

    FP = ctypes.POINTER(ctypes.c_float)
    fn = getattr(lib, f"mobius_ds_complex_{variant}")
    fn(z_re32.ctypes.data_as(FP), z_im32.ctypes.data_as(FP),
       ore_hi.ctypes.data_as(FP), ore_lo.ctypes.data_as(FP),
       oim_hi.ctypes.data_as(FP), oim_lo.ctypes.data_as(FP),
       ctypes.c_float(a.real), ctypes.c_float(a.imag),
       ctypes.c_float(b.real), ctypes.c_float(b.imag),
       ctypes.c_float(c.real), ctypes.c_float(c.imag),
       ctypes.c_float(d.real), ctypes.c_float(d.imag),
       ctypes.c_int(n))
    return ore_hi, ore_lo, oim_hi, oim_lo


def bench_cpu_ds_complex(variant="full", n=START_N, iters=BENCH_ITERS, location="generic"):
    """Benchmark CPU double-single Möbius (complex)."""
    co = COEFF_COMPLEX
    z_np = _make_z_complex(location, n, np.complex64)
    z_re = z_np.real.copy()
    z_im = z_np.imag.copy()
    gt, _ = _timed_cpu(
        lambda: mobius_cpu_ds_complex(z_re, z_im, co["a"], co["b"], co["c"], co["d"], variant),
        n, iters)
    return gt


# ---------------------------------------------------------------------------
# CPU Double-Double Möbius (two FP64 words, ~104-bit mantissa)
# ---------------------------------------------------------------------------
def mobius_cpu_dd_real(z, a, b, c, d):
    """CPU double-double real Möbius. Returns (out_hi, out_lo) as float64 arrays."""
    lib = _get_ds_cpu_lib()
    n = len(z)
    z64 = np.ascontiguousarray(z, dtype=np.float64)
    out_hi = np.empty(n, dtype=np.float64)
    out_lo = np.empty(n, dtype=np.float64)

    DP = ctypes.POINTER(ctypes.c_double)
    lib.mobius_dd_real(
        z64.ctypes.data_as(DP), out_hi.ctypes.data_as(DP), out_lo.ctypes.data_as(DP),
        ctypes.c_double(a), ctypes.c_double(b),
        ctypes.c_double(c), ctypes.c_double(d),
        ctypes.c_int(n))
    return out_hi, out_lo


def mobius_cpu_dd_complex(z_re, z_im, a, b, c, d):
    """CPU double-double complex Möbius. Returns (re_hi, re_lo, im_hi, im_lo) as float64."""
    lib = _get_ds_cpu_lib()
    n = len(z_re)
    z_re64 = np.ascontiguousarray(z_re, dtype=np.float64)
    z_im64 = np.ascontiguousarray(z_im, dtype=np.float64)
    ore_hi = np.empty(n, dtype=np.float64)
    ore_lo = np.empty(n, dtype=np.float64)
    oim_hi = np.empty(n, dtype=np.float64)
    oim_lo = np.empty(n, dtype=np.float64)

    DP = ctypes.POINTER(ctypes.c_double)
    lib.mobius_dd_complex(
        z_re64.ctypes.data_as(DP), z_im64.ctypes.data_as(DP),
        ore_hi.ctypes.data_as(DP), ore_lo.ctypes.data_as(DP),
        oim_hi.ctypes.data_as(DP), oim_lo.ctypes.data_as(DP),
        ctypes.c_double(a.real), ctypes.c_double(a.imag),
        ctypes.c_double(b.real), ctypes.c_double(b.imag),
        ctypes.c_double(c.real), ctypes.c_double(c.imag),
        ctypes.c_double(d.real), ctypes.c_double(d.imag),
        ctypes.c_int(n))
    return ore_hi, ore_lo, oim_hi, oim_lo


DD_CPU_ITERS = 50  # DD is slower than DS

def bench_cpu_dd_real(n=START_N, iters=DD_CPU_ITERS, location="generic"):
    a, b, c, d = (COEFF_REAL[k] for k in "abcd")
    z = _make_z_real(location, n, np.float64)
    gt, _ = _timed_cpu(lambda: mobius_cpu_dd_real(z, a, b, c, d), n, iters)
    return gt


def bench_cpu_dd_complex(n=START_N, iters=DD_CPU_ITERS, location="generic"):
    co = COEFF_COMPLEX
    z_np = _make_z_complex(location, n, np.complex128)
    z_re = z_np.real.copy()
    z_im = z_np.imag.copy()
    gt, _ = _timed_cpu(
        lambda: mobius_cpu_dd_complex(z_re, z_im, co["a"], co["b"], co["c"], co["d"]),
        n, iters)
    return gt


# ---------------------------------------------------------------------------
# CUDA GPU Benchmarks (NVIDIA)
# ---------------------------------------------------------------------------
if IS_NVIDIA and cp is not None:

    # --- Hardware division via CuPy ---
    def bench_gpu_cupy_real(cp_dtype=cp.float32, n=START_N, iters=BENCH_ITERS, location="generic"):
        z_np = _make_z_real(location, n, cp_dtype)
        z = cp.asarray(z_np)
        a, b, c, d = (cp_dtype.type(v) for v in (COEFF_REAL["a"], COEFF_REAL["b"],
                                                    COEFF_REAL["c"], COEFF_REAL["d"]))
        gt, _ = _timed_gpu_cuda(lambda: (a * z + b) / (c * z + d), n, iters)
        return gt

    def bench_gpu_cupy_complex(cp_dtype=cp.complex64, n=START_N, iters=BENCH_ITERS, location="generic"):
        z_np = _make_z_complex(location, n, np.dtype(cp_dtype))
        z = cp.asarray(z_np)
        a = cp_dtype.type(COEFF_COMPLEX["a"])
        b = cp_dtype.type(COEFF_COMPLEX["b"])
        c = cp_dtype.type(COEFF_COMPLEX["c"])
        d = cp_dtype.type(COEFF_COMPLEX["d"])
        gt, _ = _timed_gpu_cuda(lambda: (a * z + b) / (c * z + d), n, iters)
        return gt

    # --- Custom CUDA kernels: reciprocal + Newton-Raphson ---
    _CUDA_MOBIUS_RCP_FP32 = r"""
    extern "C" __global__
    void mobius_rcp_fp32(const float* __restrict__ z,
                         float* __restrict__ out,
                         float a, float b, float c, float d,
                         int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float zi = z[i];
        float num = __fmaf_rn(a, zi, b);   // a*z + b
        float den = __fmaf_rn(c, zi, d);   // c*z + d
        // reciprocal + 1 Newton iteration
        float y0 = __frcp_rn(den);
        float y1 = y0 * __fmaf_rn(-den, y0, 2.0f);  // y0*(2 - den*y0)
        out[i] = num * y1;
    }
    """

    _CUDA_MOBIUS_RCP_FP64 = r"""
    extern "C" __global__
    void mobius_rcp_fp64(const double* __restrict__ z,
                         double* __restrict__ out,
                         double a, double b, double c, double d,
                         int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        double zi = z[i];
        double num = fma(a, zi, b);
        double den = fma(c, zi, d);
        // reciprocal + 2 Newton iterations for full FP64
        double y0 = __drcp_rn(den);
        double y1 = y0 * fma(-den, y0, 2.0);
        double y2 = y1 * fma(-den, y1, 2.0);
        out[i] = num * y2;
    }
    """

    _CUDA_MOBIUS_RCP_COMPLEX64 = r"""
    extern "C" __global__
    void mobius_rcp_complex64(const float* __restrict__ z_re,
                              const float* __restrict__ z_im,
                              float* __restrict__ out_re,
                              float* __restrict__ out_im,
                              float a_re, float a_im,
                              float b_re, float b_im,
                              float c_re, float c_im,
                              float d_re, float d_im,
                              int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float zr = z_re[i], zi = z_im[i];

        // numerator = a*z + b (complex multiply + add)
        float nr = (a_re*zr - a_im*zi) + b_re;
        float ni = (a_re*zi + a_im*zr) + b_im;

        // denominator = c*z + d
        float dr = (c_re*zr - c_im*zi) + d_re;
        float di = (c_re*zi + c_im*zr) + d_im;

        // |den|^2
        float mag2 = __fmaf_rn(dr, dr, di * di);

        // reciprocal of mag2 + 1 Newton iteration
        float y0 = __frcp_rn(mag2);
        float y1 = y0 * __fmaf_rn(-mag2, y0, 2.0f);

        // result = num * conj(den) / |den|^2
        // conj(den) = (dr, -di)
        out_re[i] = (nr * dr + ni * di) * y1;
        out_im[i] = (ni * dr - nr * di) * y1;
    }
    """

    _CUDA_KERNELS = {
        "mobius_rcp_fp32": (_CUDA_MOBIUS_RCP_FP32, ("--use_fast_math",), cp.float32),
        "mobius_rcp_fp64": (_CUDA_MOBIUS_RCP_FP64, (), cp.float64),
        "mobius_rcp_complex64": (_CUDA_MOBIUS_RCP_COMPLEX64, ("--use_fast_math",), cp.float32),
    }

    _cuda_module_cache = {}

    def _get_cuda_module(name):
        if name not in _cuda_module_cache:
            src, opts, _ = _CUDA_KERNELS[name]
            _cuda_module_cache[name] = cp.RawModule(code=src, options=opts)
        return _cuda_module_cache[name]

    def bench_gpu_rcp_real(name="mobius_rcp_fp32", n=START_N, iters=BENCH_ITERS, location="generic"):
        src, opts, dtype = _CUDA_KERNELS[name]
        np_dtype = np.float32 if dtype == cp.float32 else np.float64
        mod = _get_cuda_module(name)
        kernel = mod.get_function(name)

        z_np = _make_z_real(location, n, np_dtype)
        z = cp.asarray(z_np)
        out = cp.empty(n, dtype=dtype)
        a, b, c, d = COEFF_REAL["a"], COEFF_REAL["b"], COEFF_REAL["c"], COEFF_REAL["d"]

        block = 256
        grid = (n + block - 1) // block

        def run():
            kernel((grid,), (block,), (z, out, np_dtype(a), np_dtype(b),
                                        np_dtype(c), np_dtype(d), np.int32(n)))

        gt, _ = _timed_gpu_cuda(run, n, iters)
        return gt

    def bench_gpu_rcp_complex(n=START_N, iters=BENCH_ITERS, location="generic"):
        mod = _get_cuda_module("mobius_rcp_complex64")
        kernel = mod.get_function("mobius_rcp_complex64")

        z_np = _make_z_complex(location, n, np.complex64)
        z_re = cp.asarray(z_np.real.copy())
        z_im = cp.asarray(z_np.imag.copy())
        out_re = cp.empty(n, dtype=cp.float32)
        out_im = cp.empty(n, dtype=cp.float32)

        co = COEFF_COMPLEX
        block = 256
        grid = (n + block - 1) // block

        def run():
            kernel((grid,), (block,),
                   (z_re, z_im, out_re, out_im,
                    np.float32(co["a"].real), np.float32(co["a"].imag),
                    np.float32(co["b"].real), np.float32(co["b"].imag),
                    np.float32(co["c"].real), np.float32(co["c"].imag),
                    np.float32(co["d"].real), np.float32(co["d"].imag),
                    np.int32(n)))

        gt, _ = _timed_gpu_cuda(run, n, iters)
        return gt


# ---------------------------------------------------------------------------
# Metal GPU Benchmarks (Mac / MLX)
# ---------------------------------------------------------------------------
if IS_MAC and mx is not None:

    def bench_mlx_real(dtype=mx.float32, n=START_N, iters=BENCH_ITERS, location="generic"):
        np_dtype = np.float32 if dtype == mx.float32 else np.float64
        z_np = _make_z_real(location, n, np_dtype)
        z = mx.array(z_np)
        a = mx.array(COEFF_REAL["a"], dtype=dtype)
        b = mx.array(COEFF_REAL["b"], dtype=dtype)
        c = mx.array(COEFF_REAL["c"], dtype=dtype)
        d = mx.array(COEFF_REAL["d"], dtype=dtype)

        def run():
            return (a * z + b) / (c * z + d)

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    def bench_mlx_complex(n=START_N, iters=BENCH_ITERS, location="generic"):
        z_np = _make_z_complex(location, n, np.complex64)
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())

        co = COEFF_COMPLEX
        a_re, a_im = mx.array(co["a"].real, dtype=mx.float32), mx.array(co["a"].imag, dtype=mx.float32)
        b_re, b_im = mx.array(co["b"].real, dtype=mx.float32), mx.array(co["b"].imag, dtype=mx.float32)
        c_re, c_im = mx.array(co["c"].real, dtype=mx.float32), mx.array(co["c"].imag, dtype=mx.float32)
        d_re, d_im = mx.array(co["d"].real, dtype=mx.float32), mx.array(co["d"].imag, dtype=mx.float32)

        def run():
            nr = (a_re * z_re - a_im * z_im) + b_re
            ni = (a_re * z_im + a_im * z_re) + b_im
            dr = (c_re * z_re - c_im * z_im) + d_re
            di = (c_re * z_im + c_im * z_re) + d_im
            mag2 = dr * dr + di * di
            inv_mag2 = 1.0 / mag2
            out_re = (nr * dr + ni * di) * inv_mag2
            out_im = (ni * dr - nr * di) * inv_mag2
            return out_re, out_im

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    # --- Custom Metal kernel: reciprocal + Newton iteration ---
    # NOTE: MLX metal_kernel auto-injects output buffers after inputs.
    # Thread index: thread_position_in_grid.x
    _METAL_MOBIUS_RCP_FP32 = r"""
        uint i = thread_position_in_grid.x;
        float a = params[0], b = params[1], c = params[2], d = params[3];
        float zi = z[i];
        float num = fma(a, zi, b);
        float den = fma(c, zi, d);
        // reciprocal + 1 Newton iteration
        float y0 = 1.0f / den;
        float y1 = y0 * fma(-den, y0, 2.0f);
        out[i] = num * y1;
    """

    _METAL_MOBIUS_RCP_COMPLEX64 = r"""
        uint i = thread_position_in_grid.x;
        float a_re = params[0], a_im = params[1];
        float b_re = params[2], b_im = params[3];
        float c_re = params[4], c_im = params[5];
        float d_re = params[6], d_im = params[7];

        float zr = z_re[i], zi = z_im[i];

        float nr = (a_re*zr - a_im*zi) + b_re;
        float ni = (a_re*zi + a_im*zr) + b_im;
        float dr = (c_re*zr - c_im*zi) + d_re;
        float di = (c_re*zi + c_im*zr) + d_im;

        float mag2 = fma(dr, dr, di * di);
        float y0 = 1.0f / mag2;
        float y1 = y0 * fma(-mag2, y0, 2.0f);

        out_re[i] = (nr * dr + ni * di) * y1;
        out_im[i] = (ni * dr - nr * di) * y1;
    """

    # --- DS primitives header for Metal ---
    _METAL_DS_HEADER = """
inline void quick_two_sum(float a, float b, thread float &hi, thread float &lo) {
    hi = a + b; lo = b - (hi - a);
}
inline void two_sum(float a, float b, thread float &hi, thread float &lo) {
    hi = a + b; float v = hi - a; lo = (a - (hi - v)) + (b - v);
}
inline void two_product(float a, float b, thread float &hi, thread float &lo) {
    hi = a * b; lo = fma(a, b, -hi);
}
inline void ds_add(float a_hi, float a_lo, float b_hi, float b_lo,
                   thread float &r_hi, thread float &r_lo) {
    float s_hi, s_lo, t_hi, t_lo;
    two_sum(a_hi, b_hi, s_hi, s_lo);
    two_sum(a_lo, b_lo, t_hi, t_lo);
    s_lo += t_hi; quick_two_sum(s_hi, s_lo, s_hi, s_lo);
    s_lo += t_lo; quick_two_sum(s_hi, s_lo, r_hi, r_lo);
}
inline void ds_add_sloppy(float a_hi, float a_lo, float b_hi, float b_lo,
                          thread float &r_hi, thread float &r_lo) {
    float s_hi, s_lo; two_sum(a_hi, b_hi, s_hi, s_lo);
    s_lo += a_lo + b_lo; quick_two_sum(s_hi, s_lo, r_hi, r_lo);
}
inline void ds_div(float a_hi, float a_lo, float b_hi, float b_lo,
                   thread float &q_hi, thread float &q_lo) {
    float q1 = a_hi / b_hi;
    float p_hi, p_lo;
    two_product(q1, b_hi, p_hi, p_lo);
    float s_hi, s_lo;
    two_sum(a_hi, -p_hi, s_hi, s_lo);
    s_lo += a_lo;
    s_lo -= p_lo;
    s_lo -= q1 * b_lo;
    float q2 = (s_hi + s_lo) / b_hi;
    quick_two_sum(q1, q2, q_hi, q_lo);
}
inline void ds_div_rcp(float a_hi, float a_lo, float b_hi, float b_lo,
                       thread float &q_hi, thread float &q_lo) {
    // Same as ds_div but uses rcp+Newton instead of hardware division
    float y0 = 1.0f / b_hi;
    float y1 = y0 * fma(-b_hi, y0, 2.0f);
    float q1 = a_hi * y1;
    float p_hi, p_lo;
    two_product(q1, b_hi, p_hi, p_lo);
    float s_hi, s_lo;
    two_sum(a_hi, -p_hi, s_hi, s_lo);
    s_lo += a_lo;
    s_lo -= p_lo;
    s_lo -= q1 * b_lo;
    float q2 = (s_hi + s_lo) * y1;
    quick_two_sum(q1, q2, q_hi, q_lo);
}
"""

    # --- Full DS Möbius (Metal kernel) ---
    _METAL_MOBIUS_DS_FULL = r"""
        uint i = thread_position_in_grid.x;
        float a = params[0], b = params[1], c = params[2], d = params[3];
        float zi = z[i];

        // num = a*z + b in DS
        float az_hi, az_lo;
        two_product(a, zi, az_hi, az_lo);
        float num_hi, num_lo;
        ds_add(az_hi, az_lo, b, 0.0f, num_hi, num_lo);

        // den = c*z + d in DS
        float cz_hi, cz_lo;
        two_product(c, zi, cz_hi, cz_lo);
        float den_hi, den_lo;
        ds_add(cz_hi, cz_lo, d, 0.0f, den_hi, den_lo);

        // result = num / den in DS (using rcp+Newton for GPU)
        float q_hi, q_lo;
        ds_div_rcp(num_hi, num_lo, den_hi, den_lo, q_hi, q_lo);
        out_hi[i] = q_hi;
        out_lo[i] = q_lo;
    """

    # --- Sloppy DS Möbius (Metal kernel) ---
    _METAL_MOBIUS_DS_SLOPPY = r"""
        uint i = thread_position_in_grid.x;
        float a = params[0], b = params[1], c = params[2], d = params[3];
        float zi = z[i];

        float az_hi, az_lo;
        two_product(a, zi, az_hi, az_lo);
        float num_hi, num_lo;
        ds_add_sloppy(az_hi, az_lo, b, 0.0f, num_hi, num_lo);

        float cz_hi, cz_lo;
        two_product(c, zi, cz_hi, cz_lo);
        float den_hi, den_lo;
        ds_add_sloppy(cz_hi, cz_lo, d, 0.0f, den_hi, den_lo);

        float q_hi, q_lo;
        ds_div_rcp(num_hi, num_lo, den_hi, den_lo, q_hi, q_lo);
        out_hi[i] = q_hi;
        out_lo[i] = q_lo;
    """

    # --- Kahan (compensated) DS Möbius (Metal kernel) ---
    _METAL_MOBIUS_DS_KAHAN = r"""
        uint i = thread_position_in_grid.x;
        float a = params[0], b = params[1], c = params[2], d = params[3];
        float zi = z[i];

        // num = a*z + b with error tracking (Kahan-style)
        float az_hi, az_lo;
        two_product(a, zi, az_hi, az_lo);
        float num_hi, num_lo;
        two_sum(az_hi, b, num_hi, num_lo);
        num_lo += az_lo;

        // den = c*z + d with error tracking
        float cz_hi, cz_lo;
        two_product(c, zi, cz_hi, cz_lo);
        float den_hi, den_lo;
        two_sum(cz_hi, d, den_hi, den_lo);
        den_lo += cz_lo;

        // Compensated division with rcp+Newton
        float y0 = 1.0f / den_hi;
        float y1 = y0 * fma(-den_hi, y0, 2.0f);
        float q = num_hi * y1;
        float p_hi, p_lo;
        two_product(q, den_hi, p_hi, p_lo);
        float r = ((num_hi - p_hi) - p_lo + num_lo - q * den_lo) * y1;
        float q_hi, q_lo;
        quick_two_sum(q, r, q_hi, q_lo);
        out_hi[i] = q_hi;
        out_lo[i] = q_lo;
    """

    # --- Complex DS Metal kernels ---
    # Input: z_re, z_im (float arrays), params (8 floats: a_re,a_im,b_re,b_im,c_re,c_im,d_re,d_im)
    # Output: out_re_hi, out_re_lo, out_im_hi, out_im_lo

    # Helper Metal functions for complex DS (in header)
    _METAL_DS_COMPLEX_HEADER = _METAL_DS_HEADER + r"""
inline void ds_mul(float a_hi, float a_lo, float b_hi, float b_lo,
                   thread float &r_hi, thread float &r_lo) {
    float p_hi, p_lo;
    two_product(a_hi, b_hi, p_hi, p_lo);
    p_lo += a_hi * b_lo + a_lo * b_hi;
    quick_two_sum(p_hi, p_lo, r_hi, r_lo);
}
"""

    _METAL_MOBIUS_DS_COMPLEX_FULL = r"""
        uint i = thread_position_in_grid.x;
        float are = params[0], aim = params[1];
        float bre = params[2], bim = params[3];
        float cre = params[4], cim = params[5];
        float dre = params[6], dim = params[7];
        float zr = z_re[i], zi = z_im[i];

        // num = a*z + b (complex DS, full)
        // re(a*z) = are*zr - aim*zi
        float p1_hi, p1_lo;
        two_product(are, zr, p1_hi, p1_lo);
        float p2_hi, p2_lo;
        two_product(aim, zi, p2_hi, p2_lo);
        float nr_hi, nr_lo;
        ds_add(p1_hi, p1_lo, -p2_hi, -p2_lo, nr_hi, nr_lo);
        ds_add(nr_hi, nr_lo, bre, 0.f, nr_hi, nr_lo);

        // im(a*z) = are*zi + aim*zr
        float p3_hi, p3_lo;
        two_product(are, zi, p3_hi, p3_lo);
        float p4_hi, p4_lo;
        two_product(aim, zr, p4_hi, p4_lo);
        float ni_hi, ni_lo;
        ds_add(p3_hi, p3_lo, p4_hi, p4_lo, ni_hi, ni_lo);
        ds_add(ni_hi, ni_lo, bim, 0.f, ni_hi, ni_lo);

        // den = c*z + d
        float p5_hi, p5_lo;
        two_product(cre, zr, p5_hi, p5_lo);
        float p6_hi, p6_lo;
        two_product(cim, zi, p6_hi, p6_lo);
        float dr_hi, dr_lo;
        ds_add(p5_hi, p5_lo, -p6_hi, -p6_lo, dr_hi, dr_lo);
        ds_add(dr_hi, dr_lo, dre, 0.f, dr_hi, dr_lo);

        float p7_hi, p7_lo;
        two_product(cre, zi, p7_hi, p7_lo);
        float p8_hi, p8_lo;
        two_product(cim, zr, p8_hi, p8_lo);
        float di_hi, di_lo;
        ds_add(p7_hi, p7_lo, p8_hi, p8_lo, di_hi, di_lo);
        ds_add(di_hi, di_lo, dim, 0.f, di_hi, di_lo);

        // |den|^2
        float m1_hi, m1_lo;
        ds_mul(dr_hi, dr_lo, dr_hi, dr_lo, m1_hi, m1_lo);
        float m2_hi, m2_lo;
        ds_mul(di_hi, di_lo, di_hi, di_lo, m2_hi, m2_lo);
        float mag2_hi, mag2_lo;
        ds_add(m1_hi, m1_lo, m2_hi, m2_lo, mag2_hi, mag2_lo);

        // out_re = (nr*dr + ni*di) / mag2
        float t1_hi, t1_lo;
        ds_mul(nr_hi, nr_lo, dr_hi, dr_lo, t1_hi, t1_lo);
        float t2_hi, t2_lo;
        ds_mul(ni_hi, ni_lo, di_hi, di_lo, t2_hi, t2_lo);
        float ore_hi, ore_lo;
        ds_add(t1_hi, t1_lo, t2_hi, t2_lo, ore_hi, ore_lo);
        float qr_hi, qr_lo;
        ds_div_rcp(ore_hi, ore_lo, mag2_hi, mag2_lo, qr_hi, qr_lo);
        out_re_hi[i] = qr_hi;
        out_re_lo[i] = qr_lo;

        // out_im = (ni*dr - nr*di) / mag2
        float t3_hi, t3_lo;
        ds_mul(ni_hi, ni_lo, dr_hi, dr_lo, t3_hi, t3_lo);
        float t4_hi, t4_lo;
        ds_mul(nr_hi, nr_lo, di_hi, di_lo, t4_hi, t4_lo);
        float oim_hi, oim_lo;
        ds_add(t3_hi, t3_lo, -t4_hi, -t4_lo, oim_hi, oim_lo);
        float qi_hi, qi_lo;
        ds_div_rcp(oim_hi, oim_lo, mag2_hi, mag2_lo, qi_hi, qi_lo);
        out_im_hi[i] = qi_hi;
        out_im_lo[i] = qi_lo;
    """

    _METAL_MOBIUS_DS_COMPLEX_SLOPPY = r"""
        uint i = thread_position_in_grid.x;
        float are = params[0], aim = params[1];
        float bre = params[2], bim = params[3];
        float cre = params[4], cim = params[5];
        float dre = params[6], dim = params[7];
        float zr = z_re[i], zi = z_im[i];

        float p1_hi, p1_lo; two_product(are, zr, p1_hi, p1_lo);
        float p2_hi, p2_lo; two_product(aim, zi, p2_hi, p2_lo);
        float nr_hi, nr_lo;
        ds_add_sloppy(p1_hi, p1_lo, -p2_hi, -p2_lo, nr_hi, nr_lo);
        ds_add_sloppy(nr_hi, nr_lo, bre, 0.f, nr_hi, nr_lo);

        float p3_hi, p3_lo; two_product(are, zi, p3_hi, p3_lo);
        float p4_hi, p4_lo; two_product(aim, zr, p4_hi, p4_lo);
        float ni_hi, ni_lo;
        ds_add_sloppy(p3_hi, p3_lo, p4_hi, p4_lo, ni_hi, ni_lo);
        ds_add_sloppy(ni_hi, ni_lo, bim, 0.f, ni_hi, ni_lo);

        float p5_hi, p5_lo; two_product(cre, zr, p5_hi, p5_lo);
        float p6_hi, p6_lo; two_product(cim, zi, p6_hi, p6_lo);
        float dr_hi, dr_lo;
        ds_add_sloppy(p5_hi, p5_lo, -p6_hi, -p6_lo, dr_hi, dr_lo);
        ds_add_sloppy(dr_hi, dr_lo, dre, 0.f, dr_hi, dr_lo);

        float p7_hi, p7_lo; two_product(cre, zi, p7_hi, p7_lo);
        float p8_hi, p8_lo; two_product(cim, zr, p8_hi, p8_lo);
        float di_hi, di_lo;
        ds_add_sloppy(p7_hi, p7_lo, p8_hi, p8_lo, di_hi, di_lo);
        ds_add_sloppy(di_hi, di_lo, dim, 0.f, di_hi, di_lo);

        float m1_hi, m1_lo; ds_mul(dr_hi, dr_lo, dr_hi, dr_lo, m1_hi, m1_lo);
        float m2_hi, m2_lo; ds_mul(di_hi, di_lo, di_hi, di_lo, m2_hi, m2_lo);
        float mag2_hi, mag2_lo;
        ds_add_sloppy(m1_hi, m1_lo, m2_hi, m2_lo, mag2_hi, mag2_lo);

        float t1_hi, t1_lo; ds_mul(nr_hi, nr_lo, dr_hi, dr_lo, t1_hi, t1_lo);
        float t2_hi, t2_lo; ds_mul(ni_hi, ni_lo, di_hi, di_lo, t2_hi, t2_lo);
        float ore_hi, ore_lo;
        ds_add_sloppy(t1_hi, t1_lo, t2_hi, t2_lo, ore_hi, ore_lo);
        float qr_hi, qr_lo;
        ds_div_rcp(ore_hi, ore_lo, mag2_hi, mag2_lo, qr_hi, qr_lo);
        out_re_hi[i] = qr_hi;
        out_re_lo[i] = qr_lo;

        float t3_hi, t3_lo; ds_mul(ni_hi, ni_lo, dr_hi, dr_lo, t3_hi, t3_lo);
        float t4_hi, t4_lo; ds_mul(nr_hi, nr_lo, di_hi, di_lo, t4_hi, t4_lo);
        float oim_hi, oim_lo;
        ds_add_sloppy(t3_hi, t3_lo, -t4_hi, -t4_lo, oim_hi, oim_lo);
        float qi_hi, qi_lo;
        ds_div_rcp(oim_hi, oim_lo, mag2_hi, mag2_lo, qi_hi, qi_lo);
        out_im_hi[i] = qi_hi;
        out_im_lo[i] = qi_lo;
    """

    _METAL_MOBIUS_DS_COMPLEX_KAHAN = r"""
        uint i = thread_position_in_grid.x;
        float are = params[0], aim = params[1];
        float bre = params[2], bim = params[3];
        float cre = params[4], cim = params[5];
        float dre = params[6], dim = params[7];
        float zr = z_re[i], zi = z_im[i];

        // num (Kahan)
        float p1_hi, p1_lo; two_product(are, zr, p1_hi, p1_lo);
        float p2_hi, p2_lo; two_product(aim, zi, p2_hi, p2_lo);
        float nr_hi, nr_lo; two_sum(p1_hi, -p2_hi, nr_hi, nr_lo);
        nr_lo += p1_lo - p2_lo;
        float tmp_hi, tmp_lo; two_sum(nr_hi, bre, tmp_hi, tmp_lo);
        nr_hi = tmp_hi; nr_lo += tmp_lo;

        float p3_hi, p3_lo; two_product(are, zi, p3_hi, p3_lo);
        float p4_hi, p4_lo; two_product(aim, zr, p4_hi, p4_lo);
        float ni_hi, ni_lo; two_sum(p3_hi, p4_hi, ni_hi, ni_lo);
        ni_lo += p3_lo + p4_lo;
        two_sum(ni_hi, bim, tmp_hi, tmp_lo);
        ni_hi = tmp_hi; ni_lo += tmp_lo;

        // den
        float p5_hi, p5_lo; two_product(cre, zr, p5_hi, p5_lo);
        float p6_hi, p6_lo; two_product(cim, zi, p6_hi, p6_lo);
        float dr_hi, dr_lo; two_sum(p5_hi, -p6_hi, dr_hi, dr_lo);
        dr_lo += p5_lo - p6_lo;
        two_sum(dr_hi, dre, tmp_hi, tmp_lo);
        dr_hi = tmp_hi; dr_lo += tmp_lo;

        float p7_hi, p7_lo; two_product(cre, zi, p7_hi, p7_lo);
        float p8_hi, p8_lo; two_product(cim, zr, p8_hi, p8_lo);
        float di_hi, di_lo; two_sum(p7_hi, p8_hi, di_hi, di_lo);
        di_lo += p7_lo + p8_lo;
        two_sum(di_hi, dim, tmp_hi, tmp_lo);
        di_hi = tmp_hi; di_lo += tmp_lo;

        // |den|^2
        float m1_hi, m1_lo; two_product(dr_hi, dr_hi, m1_hi, m1_lo);
        m1_lo += 2.f * dr_hi * dr_lo;
        float m2_hi, m2_lo; two_product(di_hi, di_hi, m2_hi, m2_lo);
        m2_lo += 2.f * di_hi * di_lo;
        float mag2_hi, mag2_lo; two_sum(m1_hi, m2_hi, mag2_hi, mag2_lo);
        mag2_lo += m1_lo + m2_lo;

        // out_re = (nr*dr + ni*di) / mag2
        float u1_hi, u1_lo; two_product(nr_hi, dr_hi, u1_hi, u1_lo);
        u1_lo += nr_hi*dr_lo + nr_lo*dr_hi;
        float u2_hi, u2_lo; two_product(ni_hi, di_hi, u2_hi, u2_lo);
        u2_lo += ni_hi*di_lo + ni_lo*di_hi;
        float ore_hi, ore_lo; two_sum(u1_hi, u2_hi, ore_hi, ore_lo);
        ore_lo += u1_lo + u2_lo;

        float y0r = 1.0f / mag2_hi;
        float y1r = y0r * fma(-mag2_hi, y0r, 2.0f);
        float q_re = ore_hi * y1r;
        float qrp_hi, qrp_lo; two_product(q_re, mag2_hi, qrp_hi, qrp_lo);
        float rr = ((ore_hi - qrp_hi) - qrp_lo + ore_lo - q_re*mag2_lo) * y1r;
        float qr_hi, qr_lo;
        quick_two_sum(q_re, rr, qr_hi, qr_lo);
        out_re_hi[i] = qr_hi;
        out_re_lo[i] = qr_lo;

        // out_im = (ni*dr - nr*di) / mag2
        float u3_hi, u3_lo; two_product(ni_hi, dr_hi, u3_hi, u3_lo);
        u3_lo += ni_hi*dr_lo + ni_lo*dr_hi;
        float u4_hi, u4_lo; two_product(nr_hi, di_hi, u4_hi, u4_lo);
        u4_lo += nr_hi*di_lo + nr_lo*di_hi;
        float oim_hi, oim_lo; two_sum(u3_hi, -u4_hi, oim_hi, oim_lo);
        oim_lo += u3_lo - u4_lo;

        float q_im = oim_hi * y1r;
        float qip_hi, qip_lo; two_product(q_im, mag2_hi, qip_hi, qip_lo);
        float ri = ((oim_hi - qip_hi) - qip_lo + oim_lo - q_im*mag2_lo) * y1r;
        float qi_hi, qi_lo;
        quick_two_sum(q_im, ri, qi_hi, qi_lo);
        out_im_hi[i] = qi_hi;
        out_im_lo[i] = qi_lo;
    """

    _mlx_kernel_cache = {}

    def _get_mlx_kernel(name, source, header=""):
        if name not in _mlx_kernel_cache:
            if name.startswith("mobius_ds_complex_"):
                # Complex DS kernels: split re/im input, (hi,lo) pairs for re/im output
                _mlx_kernel_cache[name] = mx.fast.metal_kernel(
                    name=name,
                    input_names=["z_re", "z_im", "params"],
                    output_names=["out_re_hi", "out_re_lo", "out_im_hi", "out_im_lo"],
                    source=source,
                    header=header,
                )
            elif name.startswith("mobius_ds_"):
                # Real DS kernels output (hi, lo) pair
                _mlx_kernel_cache[name] = mx.fast.metal_kernel(
                    name=name,
                    input_names=["z", "params"],
                    output_names=["out_hi", "out_lo"],
                    source=source,
                    header=header,
                )
            elif "complex" not in name:
                _mlx_kernel_cache[name] = mx.fast.metal_kernel(
                    name=name,
                    input_names=["z", "params"],
                    output_names=["out"],
                    source=source,
                    header=header,
                )
            else:
                _mlx_kernel_cache[name] = mx.fast.metal_kernel(
                    name=name,
                    input_names=["z_re", "z_im", "params"],
                    output_names=["out_re", "out_im"],
                    source=source,
                    header=header,
                )
        return _mlx_kernel_cache[name]

    def bench_mlx_rcp_real(n=START_N, iters=BENCH_ITERS, location="generic"):
        z_np = _make_z_real(location, n, np.float32)
        z = mx.array(z_np)
        params = mx.array([COEFF_REAL["a"], COEFF_REAL["b"],
                           COEFF_REAL["c"], COEFF_REAL["d"]], dtype=mx.float32)

        kernel = _get_mlx_kernel("mobius_rcp_fp32", _METAL_MOBIUS_RCP_FP32)

        def run():
            return kernel(
                inputs=[z, params],
                output_shapes=[(n,)],
                output_dtypes=[mx.float32],
                grid=(n, 1, 1),
                threadgroup=(min(256, n), 1, 1),
            )

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    def bench_mlx_rcp_complex(n=START_N, iters=BENCH_ITERS, location="generic"):
        z_np = _make_z_complex(location, n, np.complex64)
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())

        co = COEFF_COMPLEX
        params = mx.array([
            co["a"].real, co["a"].imag, co["b"].real, co["b"].imag,
            co["c"].real, co["c"].imag, co["d"].real, co["d"].imag,
        ], dtype=mx.float32)

        kernel = _get_mlx_kernel("mobius_rcp_complex64", _METAL_MOBIUS_RCP_COMPLEX64)

        def run():
            return kernel(
                inputs=[z_re, z_im, params],
                output_shapes=[(n,), (n,)],
                output_dtypes=[mx.float32, mx.float32],
                grid=(n, 1, 1),
                threadgroup=(min(256, n), 1, 1),
            )

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    # --- DS benchmark functions (Metal) ---
    _MLX_DS_VARIANTS = {
        "mobius_ds_full":   (_METAL_MOBIUS_DS_FULL,   "Full DS (rcp+Newton)"),
        "mobius_ds_sloppy": (_METAL_MOBIUS_DS_SLOPPY, "Sloppy DS (rcp+Newton)"),
        "mobius_ds_kahan":  (_METAL_MOBIUS_DS_KAHAN,  "Kahan DS (rcp+Newton)"),
    }

    def bench_mlx_ds_real(variant="mobius_ds_full", n=START_N, iters=BENCH_ITERS, location="generic"):
        src, _ = _MLX_DS_VARIANTS[variant]
        z_np = _make_z_real(location, n, np.float32)
        z = mx.array(z_np)
        params = mx.array([COEFF_REAL["a"], COEFF_REAL["b"],
                           COEFF_REAL["c"], COEFF_REAL["d"]], dtype=mx.float32)

        kernel = _get_mlx_kernel(variant, src, header=_METAL_DS_HEADER)

        def run():
            return kernel(
                inputs=[z, params],
                output_shapes=[(n,), (n,)],
                output_dtypes=[mx.float32, mx.float32],
                grid=(n, 1, 1),
                threadgroup=(min(256, n), 1, 1),
            )

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    def run_mlx_ds_kernel(variant, z_np, a, b, c, d):
        """Run an MLX DS kernel once, return (hi, lo) as numpy arrays."""
        src, _ = _MLX_DS_VARIANTS[variant]
        n = len(z_np)
        z = mx.array(np.ascontiguousarray(z_np, dtype=np.float32))
        params = mx.array([a, b, c, d], dtype=mx.float32)
        kernel = _get_mlx_kernel(variant, src, header=_METAL_DS_HEADER)
        r = kernel(
            inputs=[z, params],
            output_shapes=[(n,), (n,)],
            output_dtypes=[mx.float32, mx.float32],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
        )
        mx.eval(r)
        return np.array(r[0]), np.array(r[1])

    # --- Complex DS GPU variants ---
    _MLX_DS_COMPLEX_VARIANTS = {
        "mobius_ds_complex_full":   (_METAL_MOBIUS_DS_COMPLEX_FULL,   "Full DS complex (rcp+Newton)"),
        "mobius_ds_complex_sloppy": (_METAL_MOBIUS_DS_COMPLEX_SLOPPY, "Sloppy DS complex (rcp+Newton)"),
        "mobius_ds_complex_kahan":  (_METAL_MOBIUS_DS_COMPLEX_KAHAN,  "Kahan DS complex (rcp+Newton)"),
    }

    def bench_mlx_ds_complex(variant="mobius_ds_complex_full", n=START_N, iters=BENCH_ITERS, location="generic"):
        src, _ = _MLX_DS_COMPLEX_VARIANTS[variant]
        z_np = _make_z_complex(location, n, np.complex64)
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())
        co = COEFF_COMPLEX
        params = mx.array([
            co["a"].real, co["a"].imag, co["b"].real, co["b"].imag,
            co["c"].real, co["c"].imag, co["d"].real, co["d"].imag,
        ], dtype=mx.float32)

        kernel = _get_mlx_kernel(variant, src, header=_METAL_DS_COMPLEX_HEADER)

        def run():
            return kernel(
                inputs=[z_re, z_im, params],
                output_shapes=[(n,), (n,), (n,), (n,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                grid=(n, 1, 1),
                threadgroup=(min(256, n), 1, 1),
            )

        gt, _ = _timed_gpu_mlx(run, n, iters)
        return gt

    def run_mlx_ds_complex_kernel(variant, z_np, a, b, c, d):
        """Run a complex DS kernel once, return (re_hi, re_lo, im_hi, im_lo) as numpy."""
        src, _ = _MLX_DS_COMPLEX_VARIANTS[variant]
        n = len(z_np)
        z_re = mx.array(np.ascontiguousarray(z_np.real, dtype=np.float32))
        z_im = mx.array(np.ascontiguousarray(z_np.imag, dtype=np.float32))
        params = mx.array([
            a.real, a.imag, b.real, b.imag,
            c.real, c.imag, d.real, d.imag,
        ], dtype=mx.float32)
        kernel = _get_mlx_kernel(variant, src, header=_METAL_DS_COMPLEX_HEADER)
        r = kernel(
            inputs=[z_re, z_im, params],
            output_shapes=[(n,), (n,), (n,), (n,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
        )
        mx.eval(r)
        return np.array(r[0]), np.array(r[1]), np.array(r[2]), np.array(r[3])

# ---------------------------------------------------------------------------
# System info
# ---------------------------------------------------------------------------
def cpu_info():
    if IS_MAC:
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            return chip
        except Exception:
            return platform.processor() or "Apple Silicon"
    else:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":")[1].strip()
        except Exception:
            pass
        return platform.processor() or "Unknown CPU"


def gpu_info():
    if IS_NVIDIA and cp is not None:
        dev = cp.cuda.Device(0)
        return f"NVIDIA {dev.attributes['DeviceName']} ({dev.compute_capability})"
    elif IS_MAC:
        return "Apple Silicon GPU (Metal)"
    return "N/A"

# ---------------------------------------------------------------------------
# Auto-scaling benchmark
# ---------------------------------------------------------------------------
def _pick_iters(n):
    if n <= (1 << 16):  return 100
    if n <= (1 << 18):  return 50
    if n <= (1 << 20):  return 20
    if n <= (1 << 22):  return 10
    return 5


def auto_bench(bench_fn, max_n=MAX_N, **kwargs):
    """Run bench_fn at increasing n, return peak GT/s and the n that achieved it."""
    n = START_N
    peak_gt, peak_n = 0.0, START_N
    t_start = time.perf_counter()

    while n <= max_n:
        iters = _pick_iters(n)
        try:
            gt = bench_fn(n=n, iters=iters, **kwargs)
        except Exception as e:
            print(f"    n={n}: FAILED ({e})")
            break
        if isinstance(gt, (int, float)) and not math.isnan(gt) and gt > peak_gt:
            peak_gt, peak_n = gt, n
        wall = time.perf_counter() - t_start
        if wall > MAX_BENCH_SEC:
            break
        n *= 2

    return peak_gt, peak_n

# ---------------------------------------------------------------------------
# Result collection & JSON output
# ---------------------------------------------------------------------------
_results = []


def _save(device, fmt, gt, notes, n, location="generic"):
    entry = {
        "device": device,
        "format": fmt,
        "location": location,
        "n": n,
        "gtransforms": round(gt, 3) if gt else None,
        "notes": notes,
    }
    _results.append(entry)
    gt_str = f"{gt:.3f}" if gt else "FAILED"
    print(f"  {device:<5} {fmt:<22} {location:<12} n={n:<10} {gt_str} GT/s  ({notes})")


def save_json():
    plat = "mac" if IS_MAC else "nvidia"
    host = socket.gethostname()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fname = f"results_{plat}_{host}_{ts}.json"

    data = {
        "platform": plat,
        "hostname": host,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_info(),
        "gpu": gpu_info(),
        "benchmarks": _results,
    }
    with open(fname, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to {fname}")
    return fname

# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------
def run_all():
    print("=" * 80)
    print("Möbius Transformation Benchmark")
    print(f"  CPU: {cpu_info()}")
    print(f"  GPU: {gpu_info()}")
    print(f"  Platform: {'Mac (Metal/MLX)' if IS_MAC else 'NVIDIA (CUDA/CuPy)'}")
    print("=" * 80)
    print()

    # --- CPU benchmarks ---
    print("--- CPU Benchmarks ---")
    for location in LOCATIONS:
        for dtype, label in [(np.float32, "FP32"), (np.float64, "FP64")]:
            gt, n = auto_bench(bench_cpu_real, dtype=dtype, location=location)
            _save("CPU", f"Real {label}", gt, "NumPy vectorized", n, location)

        for dtype, label in [(np.complex64, "Complex64"), (np.complex128, "Complex128")]:
            gt, n = auto_bench(bench_cpu_complex, dtype=dtype, location=location)
            _save("CPU", f"{label}", gt, "NumPy vectorized", n, location)

    print()

    # --- CPU DS benchmarks ---
    print("--- CPU Double-Single Benchmarks ---")
    for location in LOCATIONS:
        for variant, label in [("full", "DS-Full"), ("sloppy", "DS-Sloppy"), ("kahan", "DS-Kahan")]:
            gt, n = auto_bench(bench_cpu_ds_real, variant=variant, location=location)
            _save("CPU", f"Real {label}", gt, f"C compiled, {variant}", n, location)

        for variant, label in [("full", "DS-Full"), ("sloppy", "DS-Sloppy"), ("kahan", "DS-Kahan")]:
            gt, n = auto_bench(bench_cpu_ds_complex, variant=variant, location=location)
            _save("CPU", f"Complex {label}", gt, f"C compiled, {variant}", n, location)

    print()

    # --- CPU DD benchmarks ---
    print("--- CPU Double-Double Benchmarks ---")
    for location in LOCATIONS:
        gt, n = auto_bench(bench_cpu_dd_real, location=location)
        _save("CPU", "Real DD", gt, "C compiled, double-double", n, location)

        gt, n = auto_bench(bench_cpu_dd_complex, location=location)
        _save("CPU", "Complex DD", gt, "C compiled, double-double", n, location)

    print()

    # --- GPU benchmarks ---
    print("--- GPU Benchmarks ---")
    if IS_NVIDIA and cp is not None:
        for location in LOCATIONS:
            # Hardware division
            for cp_dtype, label in [(cp.float32, "Real FP32"), (cp.float64, "Real FP64")]:
                gt, n = auto_bench(bench_gpu_cupy_real, cp_dtype=cp_dtype, location=location)
                _save("GPU", f"{label} (hw div)", gt, "CuPy element-wise", n, location)

            gt, n = auto_bench(bench_gpu_cupy_complex, location=location)
            _save("GPU", "Complex64 (hw div)", gt, "CuPy element-wise", n, location)

            # Reciprocal + Newton
            gt, n = auto_bench(bench_gpu_rcp_real, name="mobius_rcp_fp32", location=location)
            _save("GPU", "Real FP32 (rcp+Newton)", gt, "CUDA rcp + 1 Newton", n, location)

            gt, n = auto_bench(bench_gpu_rcp_real, name="mobius_rcp_fp64", location=location)
            _save("GPU", "Real FP64 (rcp+Newton)", gt, "CUDA rcp + 2 Newton", n, location)

            gt, n = auto_bench(bench_gpu_rcp_complex, location=location)
            _save("GPU", "Complex64 (rcp+Newton)", gt, "CUDA rcp + 1 Newton", n, location)

    elif IS_MAC and mx is not None:
        for location in LOCATIONS:
            # Native MLX division
            gt, n = auto_bench(bench_mlx_real, dtype=mx.float32, location=location)
            _save("GPU", "Real FP32 (hw div)", gt, "MLX native", n, location)

            gt, n = auto_bench(bench_mlx_complex, location=location)
            _save("GPU", "Complex64 (hw div)", gt, "MLX decomposed", n, location)

            # Reciprocal + Newton (Metal kernel)
            gt, n = auto_bench(bench_mlx_rcp_real, location=location)
            _save("GPU", "Real FP32 (rcp+Newton)", gt, "Metal rcp + 1 Newton", n, location)

            gt, n = auto_bench(bench_mlx_rcp_complex, location=location)
            _save("GPU", "Complex64 (rcp+Newton)", gt, "Metal rcp + 1 Newton", n, location)

            # DS variants
            for vname, vlabel in [("mobius_ds_full", "DS-Full"),
                                  ("mobius_ds_sloppy", "DS-Sloppy"),
                                  ("mobius_ds_kahan", "DS-Kahan")]:
                gt, n = auto_bench(bench_mlx_ds_real, variant=vname, location=location)
                _, notes = _MLX_DS_VARIANTS[vname]
                _save("GPU", f"Real {vlabel}", gt, f"Metal {notes}", n, location)

            # Complex DS variants
            for vname, vlabel in [("mobius_ds_complex_full", "DS-Full"),
                                  ("mobius_ds_complex_sloppy", "DS-Sloppy"),
                                  ("mobius_ds_complex_kahan", "DS-Kahan")]:
                gt, n = auto_bench(bench_mlx_ds_complex, variant=vname, location=location)
                _, notes = _MLX_DS_COMPLEX_VARIANTS[vname]
                _save("GPU", f"Complex {vlabel}", gt, f"Metal {notes}", n, location)

    print()
    return save_json()


if __name__ == "__main__":
    run_all()
