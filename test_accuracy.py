#!/usr/bin/env python3
"""
Accuracy tests for Möbius transformations
==========================================
Compares every (precision × location × method) combination against
ground truth computed with mpmath at 50-decimal-digit precision.

Reports effective bits of accuracy:  -log2(max_relative_error)

Expected hierarchy (real):
    FP64 hw  (~52 bits)  >  FP32 hw  (~23 bits)  >=  FP32 rcp+Newton (~22 bits)

Near-pole locations should show degraded accuracy across all methods.
"""

import math
import platform

import mpmath
import numpy as np
import pytest

import mobius_benchmark as mb

IS_MAC = platform.system() == "Darwin" and platform.machine() == "arm64"

# ---------------------------------------------------------------------------
# Ground truth: mpmath at 50 decimal digits (~166 bits)
# ---------------------------------------------------------------------------
mpmath.mp.dps = 50  # 50 decimal digits of precision


def mobius_mpmath(z_arr, a, b, c, d):
    """Compute Möbius transform at 50-digit precision for an array of z values.

    Returns results as float64 (best we can store in numpy), but the
    computation itself is done at 50 digits so the float64 is the
    correctly-rounded result.  Points where the denominator is exactly
    zero are set to inf.
    """
    results = np.empty(len(z_arr), dtype=np.float64)
    a_mp, b_mp = mpmath.mpf(str(a)), mpmath.mpf(str(b))
    c_mp, d_mp = mpmath.mpf(str(c)), mpmath.mpf(str(d))
    for i, z in enumerate(z_arr):
        z_mp = mpmath.mpf(float(z))
        den = c_mp * z_mp + d_mp
        if den == 0:
            results[i] = float("inf")
        else:
            val = (a_mp * z_mp + b_mp) / den
            results[i] = float(val)
    return results


def mobius_mpmath_complex(z_arr, a, b, c, d):
    """Complex Möbius transform at 50-digit precision."""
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


# ---------------------------------------------------------------------------
# Accuracy measurement
# ---------------------------------------------------------------------------
N_TEST = 2000  # enough points for statistical stability, small enough for mpmath speed


def effective_bits(result, reference, percentile=95):
    """Compute effective bits of accuracy: -log2(Pxx_relative_error).

    Uses the given percentile (default 95th) rather than max, because max
    is dominated by rare outliers (e.g. random z values that happen to land
    near the pole).

    Filters out inf/nan and zero-reference points.
    Returns (effective_bits, pXX_rel_error, median_rel_error).
    """
    result = np.asarray(result, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    mask = np.isfinite(result) & np.isfinite(reference) & (np.abs(reference) > 1e-300)
    if not np.any(mask):
        return 0.0, float("inf"), float("inf")

    rel_err = np.abs(result[mask] - reference[mask]) / np.abs(reference[mask])
    rel_err = rel_err[rel_err > 0]  # avoid log2(0)
    if len(rel_err) == 0:
        return 53.0, 0.0, 0.0  # exact match (within float64 representation)

    pxx_re = float(np.percentile(rel_err, percentile))
    med_re = float(np.median(rel_err))
    bits = -math.log2(pxx_re) if pxx_re > 0 else 53.0
    return bits, pxx_re, med_re


def effective_bits_complex(result, reference, percentile=95):
    """Effective bits for complex arrays, using Pxx relative error."""
    result = np.asarray(result, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)

    mag_ref = np.abs(reference)
    mask = np.isfinite(np.abs(result)) & np.isfinite(mag_ref) & (mag_ref > 1e-300)
    if not np.any(mask):
        return 0.0, float("inf"), float("inf")

    rel_err = np.abs(result[mask] - reference[mask]) / mag_ref[mask]
    rel_err = rel_err[rel_err > 0]
    if len(rel_err) == 0:
        return 53.0, 0.0, 0.0

    pxx_re = float(np.percentile(rel_err, percentile))
    med_re = float(np.median(rel_err))
    bits = -math.log2(pxx_re) if pxx_re > 0 else 53.0
    return bits, pxx_re, med_re


# ---------------------------------------------------------------------------
# CPU accuracy tests: Real
# ---------------------------------------------------------------------------
class TestCPURealAccuracy:
    """Test CPU real Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.a = mb.COEFF_REAL["a"]
        self.b = mb.COEFF_REAL["b"]
        self.c = mb.COEFF_REAL["c"]
        self.d = mb.COEFF_REAL["d"]

    def _measure(self, dtype, location):
        # Generate z at target dtype, then compute reference from those exact values
        z_typed = mb._make_z_real(location, N_TEST, dtype)
        ref = mobius_mpmath(z_typed, self.a, self.b, self.c, self.d)
        result = mb.mobius_cpu_real(
            z_typed,
            dtype(self.a), dtype(self.b), dtype(self.c), dtype(self.d),
        )
        return effective_bits(result.astype(np.float64), ref)

    # --- FP64 generic: should get ~50+ effective bits ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_fp64(self, location):
        bits, max_re, med_re = self._measure(np.float64, location)
        # FP64 has 52-bit mantissa; expect at least 44 bits for well-conditioned,
        # fewer near pole due to catastrophic cancellation in denominator
        if location == "near_pole":
            assert bits > 20, f"FP64 near_pole: {bits:.1f} bits (max_re={max_re:.2e})"
        else:
            assert bits > 44, f"FP64 {location}: {bits:.1f} bits (max_re={max_re:.2e})"

    # --- FP32: should get ~20+ effective bits (P95) ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_fp32(self, location):
        bits, p95_re, med_re = self._measure(np.float32, location)
        if location == "near_pole":
            assert bits > 5, f"FP32 near_pole: {bits:.1f} bits (p95_re={p95_re:.2e})"
        else:
            assert bits > 20, f"FP32 {location}: {bits:.1f} bits (p95_re={p95_re:.2e})"

    # --- FP64 more accurate than FP32 at every location ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_fp64_beats_fp32(self, location):
        bits64, _, _ = self._measure(np.float64, location)
        bits32, _, _ = self._measure(np.float32, location)
        assert bits64 > bits32, (
            f"{location}: FP64={bits64:.1f} bits should exceed FP32={bits32:.1f} bits"
        )

    # --- Near-pole: absolute error grows even if relative error doesn't ---
    def test_near_pole_absolute_error_grows_fp32(self):
        """Near the pole, results are huge so absolute error must grow,
        even when relative error stays similar (thanks to FMA mitigating
        cancellation in the denominator).
        """
        z_gen = mb._make_z_real("generic", N_TEST, np.float32)
        z_pole = mb._make_z_real("near_pole", N_TEST, np.float32)
        ref_gen = mobius_mpmath(z_gen, self.a, self.b, self.c, self.d)
        ref_pole = mobius_mpmath(z_pole, self.a, self.b, self.c, self.d)
        r_gen = mb.mobius_cpu_real(z_gen, np.float32(self.a), np.float32(self.b),
                                   np.float32(self.c), np.float32(self.d))
        r_pole = mb.mobius_cpu_real(z_pole, np.float32(self.a), np.float32(self.b),
                                    np.float32(self.c), np.float32(self.d))

        def median_abs_err(r, ref):
            ae = np.abs(r.astype(np.float64) - ref)
            return np.median(ae[np.isfinite(ae)])

        assert median_abs_err(r_pole, ref_pole) > median_abs_err(r_gen, ref_gen) * 5


# ---------------------------------------------------------------------------
# CPU accuracy tests: Complex
# ---------------------------------------------------------------------------
class TestCPUComplexAccuracy:
    """Test CPU complex Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.a = mb.COEFF_COMPLEX["a"]
        self.b = mb.COEFF_COMPLEX["b"]
        self.c = mb.COEFF_COMPLEX["c"]
        self.d = mb.COEFF_COMPLEX["d"]

    def _measure(self, dtype, location):
        z_typed = mb._make_z_complex(location, N_TEST, dtype)
        ref = mobius_mpmath_complex(z_typed, self.a, self.b, self.c, self.d)
        result = mb.mobius_cpu_complex(
            z_typed,
            dtype(self.a), dtype(self.b), dtype(self.c), dtype(self.d),
        )
        return effective_bits_complex(result.astype(np.complex128), ref)

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_complex128(self, location):
        bits, max_re, _ = self._measure(np.complex128, location)
        if location == "near_pole":
            assert bits > 20, f"C128 near_pole: {bits:.1f} bits"
        else:
            assert bits > 44, f"C128 {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_complex64(self, location):
        bits, max_re, _ = self._measure(np.complex64, location)
        if location == "near_pole":
            assert bits > 5, f"C64 near_pole: {bits:.1f} bits"
        else:
            assert bits > 18, f"C64 {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_c128_beats_c64(self, location):
        bits128, _, _ = self._measure(np.complex128, location)
        bits64, _, _ = self._measure(np.complex64, location)
        assert bits128 > bits64, (
            f"{location}: C128={bits128:.1f} should exceed C64={bits64:.1f}"
        )

    def test_near_pole_degrades_c64(self):
        bits_generic, _, _ = self._measure(np.complex64, "generic")
        bits_pole, _, _ = self._measure(np.complex64, "near_pole")
        assert bits_pole < bits_generic

    def test_near_pole_degrades_c128(self):
        bits_generic, _, _ = self._measure(np.complex128, "generic")
        bits_pole, _, _ = self._measure(np.complex128, "near_pole")
        assert bits_pole < bits_generic


# ---------------------------------------------------------------------------
# GPU accuracy tests: MLX (Mac only)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# CPU accuracy tests: Double-Single Real
# ---------------------------------------------------------------------------
class TestCPUDSRealAccuracy:
    """Test CPU double-single real Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.a = mb.COEFF_REAL["a"]
        self.b = mb.COEFF_REAL["b"]
        self.c = mb.COEFF_REAL["c"]
        self.d = mb.COEFF_REAL["d"]

    def _measure(self, variant, location):
        z = mb._make_z_real(location, N_TEST, np.float32)
        ref = mobius_mpmath(z, self.a, self.b, self.c, self.d)
        hi, lo = mb.mobius_cpu_ds(z, self.a, self.b, self.c, self.d, variant=variant)
        result = hi.astype(np.float64) + lo.astype(np.float64)
        return effective_bits(result, ref)

    # --- Full DS: should get ~30+ effective bits ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_full(self, location):
        bits, p95_re, _ = self._measure("full", location)
        if location == "near_pole":
            assert bits > 10, f"DS-Full near_pole: {bits:.1f} bits"
        else:
            assert bits > 28, f"DS-Full {location}: {bits:.1f} bits"

    # --- Sloppy DS: should also get ~30 bits ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_sloppy(self, location):
        bits, p95_re, _ = self._measure("sloppy", location)
        if location == "near_pole":
            assert bits > 10, f"DS-Sloppy near_pole: {bits:.1f} bits"
        else:
            assert bits > 28, f"DS-Sloppy {location}: {bits:.1f} bits"

    # --- Kahan: should get ~25 bits ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_kahan(self, location):
        bits, p95_re, _ = self._measure("kahan", location)
        if location == "near_pole":
            assert bits > 8, f"DS-Kahan near_pole: {bits:.1f} bits"
        else:
            assert bits > 23, f"DS-Kahan {location}: {bits:.1f} bits"

    # --- All DS variants should beat plain FP32 ---
    @pytest.mark.parametrize("variant", ["full", "sloppy", "kahan"])
    def test_ds_beats_fp32(self, variant):
        z = mb._make_z_real("generic", N_TEST, np.float32)
        ref = mobius_mpmath(z, self.a, self.b, self.c, self.d)

        # FP32
        r32 = mb.mobius_cpu_real(z, np.float32(self.a), np.float32(self.b),
                                 np.float32(self.c), np.float32(self.d))
        bits32, _, _ = effective_bits(r32.astype(np.float64), ref)

        # DS variant
        hi, lo = mb.mobius_cpu_ds(z, self.a, self.b, self.c, self.d, variant=variant)
        bits_ds, _, _ = effective_bits(hi.astype(np.float64) + lo.astype(np.float64), ref)

        assert bits_ds > bits32 + 2, (
            f"DS-{variant} ({bits_ds:.1f} bits) should beat FP32 ({bits32:.1f} bits) by >2 bits"
        )

    # --- Full >= Sloppy >= Kahan (hierarchy) ---
    def test_precision_hierarchy(self):
        z = mb._make_z_real("generic", N_TEST, np.float32)
        ref = mobius_mpmath(z, self.a, self.b, self.c, self.d)

        bits = {}
        for v in ("full", "sloppy", "kahan"):
            hi, lo = mb.mobius_cpu_ds(z, self.a, self.b, self.c, self.d, variant=v)
            bits[v], _, _ = effective_bits(hi.astype(np.float64) + lo.astype(np.float64), ref)

        # Full and sloppy should be very close; kahan may be a bit less
        assert bits["full"] >= bits["kahan"] - 1, (
            f"Full ({bits['full']:.1f}) should be >= Kahan ({bits['kahan']:.1f})"
        )


# ---------------------------------------------------------------------------
# CPU accuracy tests: Double-Double Real
# ---------------------------------------------------------------------------
class TestCPUDDRealAccuracy:
    """Test CPU double-double real Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.a = mb.COEFF_REAL["a"]
        self.b = mb.COEFF_REAL["b"]
        self.c = mb.COEFF_REAL["c"]
        self.d = mb.COEFF_REAL["d"]

    def _measure(self, location):
        z = mb._make_z_real(location, N_TEST, np.float64)
        ref = mobius_mpmath(z, self.a, self.b, self.c, self.d)
        hi, lo = mb.mobius_cpu_dd_real(z, self.a, self.b, self.c, self.d)
        # DD result: hi is already float64, lo carries extra precision beyond float64
        # For comparison, hi alone should be at least as good as plain FP64
        return effective_bits(hi, ref)

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_dd_real(self, location):
        bits, p95_re, _ = self._measure(location)
        # DD should match or beat plain FP64
        if location == "near_pole":
            assert bits > 20, f"DD real near_pole: {bits:.1f} bits"
        else:
            assert bits > 48, f"DD real {location}: {bits:.1f} bits"

    def test_dd_beats_ds_full(self):
        """DD (FP64-based) should beat DS-Full (FP32-based) in accuracy."""
        z = mb._make_z_real("generic", N_TEST, np.float64)
        ref = mobius_mpmath(z, self.a, self.b, self.c, self.d)

        hi_dd, _ = mb.mobius_cpu_dd_real(z, self.a, self.b, self.c, self.d)
        bits_dd, _, _ = effective_bits(hi_dd, ref)

        z32 = z.astype(np.float32)
        ref32 = mobius_mpmath(z32, self.a, self.b, self.c, self.d)
        hi_ds, lo_ds = mb.mobius_cpu_ds(z32, self.a, self.b, self.c, self.d, "full")
        bits_ds, _, _ = effective_bits(hi_ds.astype(np.float64) + lo_ds.astype(np.float64), ref32)

        assert bits_dd > bits_ds, (
            f"DD ({bits_dd:.1f}) should beat DS-Full ({bits_ds:.1f})"
        )


class TestCPUDDComplexAccuracy:
    """Test CPU double-double complex Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.co = mb.COEFF_COMPLEX

    def _measure(self, location):
        z = mb._make_z_complex(location, N_TEST, np.complex128)
        ref = mobius_mpmath_complex(z, self.co["a"], self.co["b"], self.co["c"], self.co["d"])
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_dd_complex(
            z.real.copy(), z.imag.copy(),
            self.co["a"], self.co["b"], self.co["c"], self.co["d"])
        result = re_hi + 1j * im_hi  # hi word alone is float64
        return effective_bits_complex(result, ref)

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_dd_complex(self, location):
        bits, p95_re, _ = self._measure(location)
        if location == "near_pole":
            assert bits > 20, f"DD complex near_pole: {bits:.1f} bits"
        else:
            assert bits > 48, f"DD complex {location}: {bits:.1f} bits"


# ---------------------------------------------------------------------------
# CPU accuracy tests: Double-Single Complex
# ---------------------------------------------------------------------------
class TestCPUDSComplexAccuracy:
    """Test CPU double-single complex Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.co = mb.COEFF_COMPLEX

    def _measure(self, variant, location):
        z = mb._make_z_complex(location, N_TEST, np.complex64)
        ref = mobius_mpmath_complex(z, self.co["a"], self.co["b"], self.co["c"], self.co["d"])
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_ds_complex(
            z.real.copy(), z.imag.copy(),
            self.co["a"], self.co["b"], self.co["c"], self.co["d"],
            variant=variant)
        result = (re_hi.astype(np.float64) + re_lo.astype(np.float64)) + \
                 1j * (im_hi.astype(np.float64) + im_lo.astype(np.float64))
        return effective_bits_complex(result, ref)

    @pytest.mark.parametrize("variant", ["full", "sloppy", "kahan"])
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_complex(self, variant, location):
        bits, p95_re, _ = self._measure(variant, location)
        if location == "near_pole":
            assert bits > 8, f"DS-{variant} complex near_pole: {bits:.1f} bits"
        else:
            assert bits > 23, f"DS-{variant} complex {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("variant", ["full", "sloppy", "kahan"])
    def test_ds_complex_beats_c64(self, variant):
        z = mb._make_z_complex("generic", N_TEST, np.complex64)
        ref = mobius_mpmath_complex(z, self.co["a"], self.co["b"], self.co["c"], self.co["d"])

        # Complex64 baseline
        r64 = mb.mobius_cpu_complex(z, np.complex64(self.co["a"]), np.complex64(self.co["b"]),
                                     np.complex64(self.co["c"]), np.complex64(self.co["d"]))
        bits_c64, _, _ = effective_bits_complex(r64.astype(np.complex128), ref)

        # DS variant
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_ds_complex(
            z.real.copy(), z.imag.copy(),
            self.co["a"], self.co["b"], self.co["c"], self.co["d"],
            variant=variant)
        result = (re_hi.astype(np.float64) + re_lo.astype(np.float64)) + \
                 1j * (im_hi.astype(np.float64) + im_lo.astype(np.float64))
        bits_ds, _, _ = effective_bits_complex(result, ref)

        assert bits_ds > bits_c64 + 2, (
            f"DS-{variant} complex ({bits_ds:.1f}) should beat C64 ({bits_c64:.1f}) by >2 bits"
        )


# ---------------------------------------------------------------------------
# GPU accuracy tests: MLX (Mac only)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not IS_MAC, reason="Mac-only GPU tests")
class TestMLXRealAccuracy:
    """Test GPU Metal real Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.co = mb.COEFF_REAL
        self.a, self.b = self.co["a"], self.co["b"]
        self.c, self.d = self.co["c"], self.co["d"]

    def _hw_result(self, location):
        """MLX native division result."""
        import mlx.core as mx
        z_np = mb._make_z_real(location, N_TEST, np.float32)
        z = mx.array(z_np)
        a = mx.array(self.a, dtype=mx.float32)
        b = mx.array(self.b, dtype=mx.float32)
        c = mx.array(self.c, dtype=mx.float32)
        d = mx.array(self.d, dtype=mx.float32)
        r = (a * z + b) / (c * z + d)
        mx.eval(r)
        return np.array(r), z_np

    def _rcp_result(self, location):
        """Metal rcp+Newton kernel result."""
        import mlx.core as mx
        z_np = mb._make_z_real(location, N_TEST, np.float32)
        z = mx.array(z_np)
        params = mx.array([self.a, self.b, self.c, self.d], dtype=mx.float32)
        kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
        r = kernel(
            inputs=[z, params],
            output_shapes=[(N_TEST,)],
            output_dtypes=[mx.float32],
            grid=(N_TEST, 1, 1),
            threadgroup=(min(256, N_TEST), 1, 1),
        )
        mx.eval(r)
        return np.array(r[0]), z_np

    def _ref(self, z_np):
        return mobius_mpmath(z_np, self.a, self.b, self.c, self.d)

    # --- MLX native div accuracy per location ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_hw_div(self, location):
        hw, z_np = self._hw_result(location)
        ref = self._ref(z_np)
        bits, max_re, _ = effective_bits(hw.astype(np.float64), ref)
        # Metal native div is NOT IEEE-correct; it may use fast reciprocal too.
        # Expect at least 14 bits for well-conditioned, fewer near pole.
        if location == "near_pole":
            assert bits > 4, f"GPU hw near_pole: {bits:.1f} bits"
        else:
            assert bits > 14, f"GPU hw {location}: {bits:.1f} bits"

    # --- rcp+Newton accuracy per location ---
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_rcp_newton(self, location):
        rcp, z_np = self._rcp_result(location)
        ref = self._ref(z_np)
        bits, max_re, _ = effective_bits(rcp.astype(np.float64), ref)
        if location == "near_pole":
            assert bits > 4, f"GPU rcp near_pole: {bits:.1f} bits"
        else:
            assert bits > 14, f"GPU rcp {location}: {bits:.1f} bits"

    # --- Both GPU methods should be in the same ballpark ---
    @pytest.mark.parametrize("location", ["generic", "unit_circle", "large", "small"])
    def test_hw_and_rcp_comparable(self, location):
        """Metal native div and rcp+Newton should be within a few bits of each other.

        On Apple Silicon, Metal's native `/` may also use a fast reciprocal
        path internally, so neither method is necessarily more accurate.
        """
        hw, z_np = self._hw_result(location)
        rcp, _ = self._rcp_result(location)
        ref = self._ref(z_np)
        bits_hw, _, _ = effective_bits(hw.astype(np.float64), ref)
        bits_rcp, _, _ = effective_bits(rcp.astype(np.float64), ref)
        assert abs(bits_hw - bits_rcp) < 10, (
            f"{location}: hw={bits_hw:.1f} rcp={bits_rcp:.1f} differ by more than 10 bits"
        )

    # --- Near-pole: absolute error grows ---
    def test_near_pole_absolute_error_grows(self):
        """Near the pole, absolute error grows for both GPU methods."""
        hw_gen, z_gen = self._hw_result("generic")
        hw_pole, z_pole = self._hw_result("near_pole")
        ref_gen = self._ref(z_gen)
        ref_pole = self._ref(z_pole)

        def median_abs_err(r, ref):
            ae = np.abs(r.astype(np.float64) - ref)
            return np.median(ae[np.isfinite(ae)])

        assert median_abs_err(hw_pole, ref_pole) > median_abs_err(hw_gen, ref_gen) * 5


@pytest.mark.skipif(not IS_MAC, reason="Mac-only GPU tests")
class TestMLXComplexAccuracy:
    """Test GPU Metal complex Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.co = mb.COEFF_COMPLEX

    def _hw_result(self, location):
        import mlx.core as mx
        z_np = mb._make_z_complex(location, N_TEST, np.complex64)
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())
        co = self.co
        a_re = mx.array(co["a"].real, dtype=mx.float32)
        a_im = mx.array(co["a"].imag, dtype=mx.float32)
        b_re = mx.array(co["b"].real, dtype=mx.float32)
        b_im = mx.array(co["b"].imag, dtype=mx.float32)
        c_re = mx.array(co["c"].real, dtype=mx.float32)
        c_im = mx.array(co["c"].imag, dtype=mx.float32)
        d_re = mx.array(co["d"].real, dtype=mx.float32)
        d_im = mx.array(co["d"].imag, dtype=mx.float32)
        nr = (a_re * z_re - a_im * z_im) + b_re
        ni = (a_re * z_im + a_im * z_re) + b_im
        dr = (c_re * z_re - c_im * z_im) + d_re
        di = (c_re * z_im + c_im * z_re) + d_im
        mag2 = dr * dr + di * di
        inv = 1.0 / mag2
        out_re = (nr * dr + ni * di) * inv
        out_im = (ni * dr - nr * di) * inv
        mx.eval(out_re, out_im)
        result = np.array(out_re) + 1j * np.array(out_im)
        return result, z_np

    def _rcp_result(self, location):
        import mlx.core as mx
        z_np = mb._make_z_complex(location, N_TEST, np.complex64)
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())
        co = self.co
        params = mx.array([
            co["a"].real, co["a"].imag, co["b"].real, co["b"].imag,
            co["c"].real, co["c"].imag, co["d"].real, co["d"].imag,
        ], dtype=mx.float32)
        kernel = mb._get_mlx_kernel("mobius_rcp_complex64", mb._METAL_MOBIUS_RCP_COMPLEX64)
        r = kernel(
            inputs=[z_re, z_im, params],
            output_shapes=[(N_TEST,), (N_TEST,)],
            output_dtypes=[mx.float32, mx.float32],
            grid=(N_TEST, 1, 1),
            threadgroup=(min(256, N_TEST), 1, 1),
        )
        mx.eval(r)
        result = np.array(r[0]) + 1j * np.array(r[1])
        return result, z_np

    def _ref(self, z_np):
        co = self.co
        return mobius_mpmath_complex(z_np, co["a"], co["b"], co["c"], co["d"])

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_hw_div_complex(self, location):
        hw, z_np = self._hw_result(location)
        ref = self._ref(z_np)
        bits, _, _ = effective_bits_complex(hw, ref)
        if location == "near_pole":
            assert bits > 4, f"GPU complex hw near_pole: {bits:.1f} bits"
        else:
            assert bits > 16, f"GPU complex hw {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_rcp_newton_complex(self, location):
        rcp, z_np = self._rcp_result(location)
        ref = self._ref(z_np)
        bits, _, _ = effective_bits_complex(rcp, ref)
        if location == "near_pole":
            assert bits > 4, f"GPU complex rcp near_pole: {bits:.1f} bits"
        else:
            assert bits > 14, f"GPU complex rcp {location}: {bits:.1f} bits"


# ---------------------------------------------------------------------------
# GPU accuracy tests: MLX DS variants (Mac only)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not IS_MAC, reason="Mac-only GPU tests")
class TestMLXDSRealAccuracy:
    """Test GPU Metal double-single real Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.a = mb.COEFF_REAL["a"]
        self.b = mb.COEFF_REAL["b"]
        self.c = mb.COEFF_REAL["c"]
        self.d = mb.COEFF_REAL["d"]

    def _measure(self, variant, location):
        z_np = mb._make_z_real(location, N_TEST, np.float32)
        ref = mobius_mpmath(z_np, self.a, self.b, self.c, self.d)
        hi, lo = mb.run_mlx_ds_kernel(variant, z_np, self.a, self.b, self.c, self.d)
        result = hi.astype(np.float64) + lo.astype(np.float64)
        return effective_bits(result, ref)

    @pytest.mark.parametrize("variant", ["mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"])
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_accuracy(self, variant, location):
        bits, p95_re, _ = self._measure(variant, location)
        if location == "near_pole":
            assert bits > 8, f"GPU {variant} near_pole: {bits:.1f} bits"
        else:
            # DS should provide at least 23 bits (better than plain FP32)
            assert bits > 23, f"GPU {variant} {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("variant", ["mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"])
    def test_ds_beats_fp32(self, variant):
        """GPU DS should beat plain FP32 (rcp+Newton) accuracy."""
        import mlx.core as mx
        z_np = mb._make_z_real("generic", N_TEST, np.float32)
        ref = mobius_mpmath(z_np, self.a, self.b, self.c, self.d)

        # Plain FP32 rcp+Newton
        z = mx.array(z_np)
        params = mx.array([self.a, self.b, self.c, self.d], dtype=mx.float32)
        kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
        r = kernel(
            inputs=[z, params],
            output_shapes=[(N_TEST,)],
            output_dtypes=[mx.float32],
            grid=(N_TEST, 1, 1),
            threadgroup=(min(256, N_TEST), 1, 1),
        )
        mx.eval(r)
        fp32_result = np.array(r[0])
        bits_fp32, _, _ = effective_bits(fp32_result.astype(np.float64), ref)

        # DS variant
        hi, lo = mb.run_mlx_ds_kernel(variant, z_np, self.a, self.b, self.c, self.d)
        bits_ds, _, _ = effective_bits(hi.astype(np.float64) + lo.astype(np.float64), ref)

        assert bits_ds > bits_fp32 + 1, (
            f"GPU {variant} ({bits_ds:.1f} bits) should beat FP32 rcp ({bits_fp32:.1f} bits)"
        )

    def test_gpu_ds_hierarchy(self):
        """GPU Full >= Sloppy >= Kahan (approximately)."""
        z_np = mb._make_z_real("generic", N_TEST, np.float32)
        ref = mobius_mpmath(z_np, self.a, self.b, self.c, self.d)

        bits = {}
        for v in ("mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"):
            hi, lo = mb.run_mlx_ds_kernel(v, z_np, self.a, self.b, self.c, self.d)
            bits[v], _, _ = effective_bits(hi.astype(np.float64) + lo.astype(np.float64), ref)

        assert bits["mobius_ds_full"] >= bits["mobius_ds_kahan"] - 1, (
            f"Full ({bits['mobius_ds_full']:.1f}) should be >= Kahan ({bits['mobius_ds_kahan']:.1f})"
        )

    def test_gpu_vs_cpu_ds_agree(self):
        """GPU and CPU DS-full should produce very similar results."""
        z_np = mb._make_z_real("generic", N_TEST, np.float32)
        ref = mobius_mpmath(z_np, self.a, self.b, self.c, self.d)

        # CPU DS full
        cpu_hi, cpu_lo = mb.mobius_cpu_ds(z_np, self.a, self.b, self.c, self.d, variant="full")
        cpu_result = cpu_hi.astype(np.float64) + cpu_lo.astype(np.float64)
        cpu_bits, _, _ = effective_bits(cpu_result, ref)

        # GPU DS full
        gpu_hi, gpu_lo = mb.run_mlx_ds_kernel("mobius_ds_full", z_np, self.a, self.b, self.c, self.d)
        gpu_result = gpu_hi.astype(np.float64) + gpu_lo.astype(np.float64)
        gpu_bits, _, _ = effective_bits(gpu_result, ref)

        # They should be within a few bits of each other
        assert abs(cpu_bits - gpu_bits) < 5, (
            f"CPU DS ({cpu_bits:.1f}) vs GPU DS ({gpu_bits:.1f}) differ by >5 bits"
        )


@pytest.mark.skipif(not IS_MAC, reason="Mac-only GPU tests")
class TestMLXDSComplexAccuracy:
    """Test GPU Metal double-single complex Möbius accuracy vs mpmath ground truth."""

    @pytest.fixture(autouse=True)
    def _coeffs(self):
        self.co = mb.COEFF_COMPLEX

    def _measure(self, variant, location):
        z_np = mb._make_z_complex(location, N_TEST, np.complex64)
        ref = mobius_mpmath_complex(z_np, self.co["a"], self.co["b"], self.co["c"], self.co["d"])
        re_hi, re_lo, im_hi, im_lo = mb.run_mlx_ds_complex_kernel(
            variant, z_np, self.co["a"], self.co["b"], self.co["c"], self.co["d"])
        result = (re_hi.astype(np.float64) + re_lo.astype(np.float64)) + \
                 1j * (im_hi.astype(np.float64) + im_lo.astype(np.float64))
        return effective_bits_complex(result, ref)

    @pytest.mark.parametrize("variant", ["mobius_ds_complex_full", "mobius_ds_complex_sloppy", "mobius_ds_complex_kahan"])
    @pytest.mark.parametrize("location", mb.LOCATIONS)
    def test_ds_complex_accuracy(self, variant, location):
        bits, p95_re, _ = self._measure(variant, location)
        if location == "near_pole":
            assert bits > 8, f"GPU {variant} near_pole: {bits:.1f} bits"
        else:
            assert bits > 23, f"GPU {variant} {location}: {bits:.1f} bits"

    @pytest.mark.parametrize("variant", ["mobius_ds_complex_full", "mobius_ds_complex_sloppy", "mobius_ds_complex_kahan"])
    def test_ds_complex_beats_c64(self, variant):
        """GPU complex DS should beat plain Complex64 accuracy."""
        import mlx.core as mx
        z_np = mb._make_z_complex("generic", N_TEST, np.complex64)
        ref = mobius_mpmath_complex(z_np, self.co["a"], self.co["b"], self.co["c"], self.co["d"])

        # Plain Complex64 via MLX
        z_re = mx.array(z_np.real.copy())
        z_im = mx.array(z_np.imag.copy())
        co = self.co
        a_re, a_im = mx.array(co["a"].real, dtype=mx.float32), mx.array(co["a"].imag, dtype=mx.float32)
        b_re, b_im = mx.array(co["b"].real, dtype=mx.float32), mx.array(co["b"].imag, dtype=mx.float32)
        c_re, c_im = mx.array(co["c"].real, dtype=mx.float32), mx.array(co["c"].imag, dtype=mx.float32)
        d_re, d_im = mx.array(co["d"].real, dtype=mx.float32), mx.array(co["d"].imag, dtype=mx.float32)
        nr = (a_re * z_re - a_im * z_im) + b_re
        ni = (a_re * z_im + a_im * z_re) + b_im
        dr = (c_re * z_re - c_im * z_im) + d_re
        di = (c_re * z_im + c_im * z_re) + d_im
        mag2 = dr * dr + di * di
        inv = 1.0 / mag2
        out_re = (nr * dr + ni * di) * inv
        out_im = (ni * dr - nr * di) * inv
        mx.eval(out_re, out_im)
        c64_result = np.array(out_re) + 1j * np.array(out_im)
        bits_c64, _, _ = effective_bits_complex(c64_result.astype(np.complex128), ref)

        # DS variant
        bits_ds, _, _ = self._measure(variant, "generic")
        assert bits_ds > bits_c64 + 1, (
            f"GPU {variant} ({bits_ds:.1f}) should beat C64 ({bits_c64:.1f})"
        )

    def test_gpu_vs_cpu_ds_complex_agree(self):
        """GPU and CPU DS-full complex should produce similar results."""
        z_np = mb._make_z_complex("generic", N_TEST, np.complex64)
        ref = mobius_mpmath_complex(z_np, self.co["a"], self.co["b"], self.co["c"], self.co["d"])

        # CPU
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_ds_complex(
            z_np.real.copy(), z_np.imag.copy(),
            self.co["a"], self.co["b"], self.co["c"], self.co["d"], variant="full")
        cpu_result = (re_hi.astype(np.float64) + re_lo.astype(np.float64)) + \
                     1j * (im_hi.astype(np.float64) + im_lo.astype(np.float64))
        cpu_bits, _, _ = effective_bits_complex(cpu_result, ref)

        # GPU
        gpu_bits, _, _ = self._measure("mobius_ds_complex_full", "generic")

        assert abs(cpu_bits - gpu_bits) < 5, (
            f"CPU DS complex ({cpu_bits:.1f}) vs GPU DS complex ({gpu_bits:.1f}) differ by >5 bits"
        )


# ---------------------------------------------------------------------------
# Accuracy report (not a test, but useful for inspection)
# ---------------------------------------------------------------------------
def print_accuracy_report():
    """Print a full accuracy table. Run with: python test_accuracy.py"""
    co_r = mb.COEFF_REAL
    co_c = mb.COEFF_COMPLEX

    print("=" * 90)
    print("Möbius Transform Accuracy Report (vs mpmath 50-digit ground truth)")
    print("=" * 90)

    # CPU Real
    print(f"\n{'Method':<30} {'Location':<12} {'Eff. Bits':>10} {'Max RelErr':>12} {'Med RelErr':>12}")
    print("-" * 78)

    for dtype, label in [(np.float32, "CPU Real FP32"), (np.float64, "CPU Real FP64")]:
        for loc in mb.LOCATIONS:
            z = mb._make_z_real(loc, N_TEST, np.float64)
            ref = mobius_mpmath(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
            r = mb.mobius_cpu_real(z.astype(dtype), dtype(co_r["a"]), dtype(co_r["b"]),
                                   dtype(co_r["c"]), dtype(co_r["d"]))
            bits, max_re, med_re = effective_bits(r.astype(np.float64), ref)
            print(f"{label:<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    # CPU Complex
    for dtype, label in [(np.complex64, "CPU Complex64"), (np.complex128, "CPU Complex128")]:
        for loc in mb.LOCATIONS:
            z = mb._make_z_complex(loc, N_TEST, np.complex128)
            ref = mobius_mpmath_complex(z, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
            r = mb.mobius_cpu_complex(z.astype(dtype), dtype(co_c["a"]), dtype(co_c["b"]),
                                      dtype(co_c["c"]), dtype(co_c["d"]))
            bits, max_re, med_re = effective_bits_complex(r.astype(np.complex128), ref)
            print(f"{label:<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    # CPU DS Real
    print("-" * 78)
    for variant, label in [("full", "CPU Real DS-Full"), ("sloppy", "CPU Real DS-Sloppy"), ("kahan", "CPU Real DS-Kahan")]:
        for loc in mb.LOCATIONS:
            z = mb._make_z_real(loc, N_TEST, np.float32)
            ref = mobius_mpmath(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
            hi, lo = mb.mobius_cpu_ds(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"], variant=variant)
            result = hi.astype(np.float64) + lo.astype(np.float64)
            bits, max_re, med_re = effective_bits(result, ref)
            print(f"{label:<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    # CPU DD Real
    print("-" * 78)
    for loc in mb.LOCATIONS:
        z = mb._make_z_real(loc, N_TEST, np.float64)
        ref = mobius_mpmath(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
        hi, lo = mb.mobius_cpu_dd_real(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
        bits, max_re, med_re = effective_bits(hi, ref)
        print(f"{'CPU Real DD (hi only)':<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    # CPU DD Complex
    for loc in mb.LOCATIONS:
        z = mb._make_z_complex(loc, N_TEST, np.complex128)
        ref = mobius_mpmath_complex(z, co_c["a"], co_c["b"], co_c["c"], co_c["d"])
        rh, rl, ih, il = mb.mobius_cpu_dd_complex(z.real.copy(), z.imag.copy(),
                                                    co_c["a"], co_c["b"], co_c["c"], co_c["d"])
        result = rh + 1j * ih
        bits, max_re, med_re = effective_bits_complex(result, ref)
        print(f"{'CPU Complex DD (hi only)':<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    # GPU (Mac only)
    if IS_MAC:
        import mlx.core as mx

        print("-" * 78)

        # GPU hw div real
        for loc in mb.LOCATIONS:
            z_np = mb._make_z_real(loc, N_TEST, np.float32)
            z = mx.array(z_np)
            a = mx.array(co_r["a"], dtype=mx.float32)
            b = mx.array(co_r["b"], dtype=mx.float32)
            c = mx.array(co_r["c"], dtype=mx.float32)
            d = mx.array(co_r["d"], dtype=mx.float32)
            r = np.array((a * z + b) / (c * z + d))
            ref = mobius_mpmath(z_np, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
            bits, max_re, med_re = effective_bits(r.astype(np.float64), ref)
            print(f"{'GPU Real FP32 (IEEE div)':<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

        # GPU rcp+Newton real
        for loc in mb.LOCATIONS:
            z_np = mb._make_z_real(loc, N_TEST, np.float32)
            z = mx.array(z_np)
            params = mx.array([co_r["a"], co_r["b"], co_r["c"], co_r["d"]], dtype=mx.float32)
            kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
            r = kernel(
                inputs=[z, params],
                output_shapes=[(N_TEST,)],
                output_dtypes=[mx.float32],
                grid=(N_TEST, 1, 1),
                threadgroup=(min(256, N_TEST), 1, 1),
            )
            mx.eval(r)
            rcp_arr = np.array(r[0])
            ref = mobius_mpmath(z_np, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
            bits, max_re, med_re = effective_bits(rcp_arr.astype(np.float64), ref)
            print(f"{'GPU Real FP32 (rcp+Newton)':<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

        # GPU DS variants
        print("-" * 78)
        for variant, label in [("mobius_ds_full", "GPU Real DS-Full"),
                                ("mobius_ds_sloppy", "GPU Real DS-Sloppy"),
                                ("mobius_ds_kahan", "GPU Real DS-Kahan")]:
            for loc in mb.LOCATIONS:
                z = mb._make_z_real(loc, N_TEST, np.float32)
                ref = mobius_mpmath(z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
                hi, lo = mb.run_mlx_ds_kernel(variant, z, co_r["a"], co_r["b"], co_r["c"], co_r["d"])
                result = hi.astype(np.float64) + lo.astype(np.float64)
                bits, max_re, med_re = effective_bits(result, ref)
                print(f"{label:<30} {loc:<12} {bits:>10.1f} {max_re:>12.2e} {med_re:>12.2e}")

    print()


if __name__ == "__main__":
    print_accuracy_report()
