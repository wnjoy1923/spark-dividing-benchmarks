#!/usr/bin/env python3
"""
Tests for Möbius Transformation Benchmark
==========================================
- Unit tests for pure functions
- CPU correctness tests
- GPU correctness tests (precision hierarchy, rcp vs hardware)
- Performance sanity checks
"""

import math
import platform

import numpy as np
import pytest

import mobius_benchmark as mb

IS_MAC = platform.system() == "Darwin" and platform.machine() == "arm64"
IS_NVIDIA = not IS_MAC

# ---------------------------------------------------------------------------
# Unit tests: gtransforms formula
# ---------------------------------------------------------------------------
class TestGtransforms:
    def test_basic(self):
        # 1e9 transforms in 1 second = 1.0 GT/s
        assert mb.gtransforms(1_000_000_000, 1, 1.0) == pytest.approx(1.0)

    def test_scaling_n(self):
        g1 = mb.gtransforms(1000, 10, 1.0)
        g2 = mb.gtransforms(2000, 10, 1.0)
        assert g2 == pytest.approx(2 * g1)

    def test_scaling_iters(self):
        g1 = mb.gtransforms(1000, 10, 1.0)
        g2 = mb.gtransforms(1000, 20, 1.0)
        assert g2 == pytest.approx(2 * g1)

    def test_scaling_time(self):
        g1 = mb.gtransforms(1000, 10, 1.0)
        g2 = mb.gtransforms(1000, 10, 2.0)
        assert g1 == pytest.approx(2 * g2)

# ---------------------------------------------------------------------------
# Location generators
# ---------------------------------------------------------------------------
class TestLocationGenerators:
    def test_real_shapes(self):
        for loc in mb.LOCATIONS:
            z = mb._make_z_real(loc, 1000, np.float32)
            assert z.shape == (1000,)
            assert z.dtype == np.float32

    def test_complex_shapes(self):
        for loc in mb.LOCATIONS:
            z = mb._make_z_complex(loc, 1000, np.complex64)
            assert z.shape == (1000,)
            assert z.dtype == np.complex64

    def test_near_pole_real(self):
        z = mb._make_z_real("near_pole", 10000, np.float64)
        pole = -mb.COEFF_REAL["d"] / mb.COEFF_REAL["c"]
        # All values should be within ~0.001 of the pole
        assert np.all(np.abs(z - pole) < 0.01)

    def test_unit_circle_complex(self):
        z = mb._make_z_complex("unit_circle", 10000, np.complex128)
        mags = np.abs(z)
        assert np.allclose(mags, 1.0, atol=1e-10)

    def test_large_real(self):
        z = mb._make_z_real("large", 10000, np.float64)
        assert np.median(np.abs(z)) > 1e4

    def test_small_real(self):
        z = mb._make_z_real("small", 10000, np.float64)
        assert np.median(np.abs(z)) < 1e-4

    def test_unknown_location_raises(self):
        with pytest.raises(ValueError):
            mb._make_z_real("nonexistent", 100, np.float32)

# ---------------------------------------------------------------------------
# CPU correctness: Möbius transform
# ---------------------------------------------------------------------------
class TestCPUCorrectness:
    """Verify CPU Möbius matches direct computation."""

    def test_real_fp64_identity_transform(self):
        """f(z) = (1*z + 0) / (0*z + 1) = z (identity Möbius)."""
        z = np.linspace(-10, 10, 1000, dtype=np.float64)
        result = mb.mobius_cpu_real(z, 1.0, 0.0, 0.0, 1.0)
        np.testing.assert_allclose(result, z, rtol=1e-14)

    def test_real_fp64_known_values(self):
        """f(z) = (3z + 1) / (2z + 5) at known points."""
        z = np.array([0.0, 1.0, -1.0, 10.0], dtype=np.float64)
        expected = (3 * z + 1) / (2 * z + 5)
        result = mb.mobius_cpu_real(z, 3.0, 1.0, 2.0, 5.0)
        np.testing.assert_allclose(result, expected, rtol=1e-14)

    def test_complex_fp64_known_values(self):
        z = np.array([0.0 + 0j, 1.0 + 1j, -1.0 + 0.5j], dtype=np.complex128)
        a, b, c, d = 3+1j, 1-2j, 2+0.5j, 5+1j
        expected = (a * z + b) / (c * z + d)
        result = mb.mobius_cpu_complex(z, a, b, c, d)
        np.testing.assert_allclose(result, expected, rtol=1e-14)

    def test_fp32_less_precise_than_fp64(self):
        """FP32 should have more error than FP64 on same input."""
        z64 = np.linspace(-5, 5, 10000, dtype=np.float64)
        z32 = z64.astype(np.float32)
        a, b, c, d = 3.0, 1.0, 2.0, 5.0

        # FP64 reference
        ref = (np.float64(a) * z64 + np.float64(b)) / (np.float64(c) * z64 + np.float64(d))

        r32 = mb.mobius_cpu_real(z32, np.float32(a), np.float32(b),
                                 np.float32(c), np.float32(d)).astype(np.float64)
        r64 = mb.mobius_cpu_real(z64, np.float64(a), np.float64(b),
                                 np.float64(c), np.float64(d))

        err32 = np.max(np.abs(r32 - ref) / (np.abs(ref) + 1e-30))
        err64 = np.max(np.abs(r64 - ref) / (np.abs(ref) + 1e-30))
        assert err64 < err32

    def test_near_pole_fp32_loses_bits(self):
        """Near the pole, the FP32 result magnitude grows while precision stays
        fixed, so the absolute error grows dramatically.  We verify that
        absolute error near the pole exceeds absolute error far away."""
        a, b, c, d = 3.0, 1.0, 2.0, 5.0
        pole = -d / c  # -2.5

        rng = np.random.default_rng(123)
        z_far = rng.uniform(10, 100, 10000).astype(np.float32)
        z_near = (pole + rng.uniform(1e-5, 1e-4, 10000)).astype(np.float32)

        def median_abs_err(z32):
            ref = (np.float64(a) * z32.astype(np.float64) + b) / \
                  (np.float64(c) * z32.astype(np.float64) + d)
            r = mb.mobius_cpu_real(z32, np.float32(a), np.float32(b),
                                   np.float32(c), np.float32(d))
            ae = np.abs(r.astype(np.float64) - ref)
            finite = ae[np.isfinite(ae)]
            return np.median(finite)

        abs_err_far = median_abs_err(z_far)
        abs_err_near = median_abs_err(z_near)
        # Near pole: result ~ 1/(2*eps) ~ 50000, so absolute error should be much larger
        assert abs_err_near > abs_err_far * 10, \
            f"near={abs_err_near:.2e} far={abs_err_far:.2e}"

# ---------------------------------------------------------------------------
# CPU benchmark smoke tests
# ---------------------------------------------------------------------------
class TestCPUBenchmarks:
    def test_cpu_real_fp32_runs(self):
        gt = mb.bench_cpu_real(np.float32, n=1024, iters=10)
        assert gt > 0

    def test_cpu_real_fp64_runs(self):
        gt = mb.bench_cpu_real(np.float64, n=1024, iters=10)
        assert gt > 0

    def test_cpu_complex64_runs(self):
        gt = mb.bench_cpu_complex(np.complex64, n=1024, iters=10)
        assert gt > 0

    def test_cpu_complex128_runs(self):
        gt = mb.bench_cpu_complex(np.complex128, n=1024, iters=10)
        assert gt > 0

    def test_cpu_fp32_faster_than_fp64(self):
        g32 = mb.bench_cpu_real(np.float32, n=1 << 16, iters=50)
        g64 = mb.bench_cpu_real(np.float64, n=1 << 16, iters=50)
        # FP32 should generally be faster (or at least comparable)
        assert g32 > g64 * 0.5

    def test_all_locations_work(self):
        for loc in mb.LOCATIONS:
            gt = mb.bench_cpu_real(np.float32, n=1024, iters=5, location=loc)
            assert gt > 0


# ---------------------------------------------------------------------------
# CPU DS benchmark smoke tests
# ---------------------------------------------------------------------------
class TestCPUDSBenchmarks:
    @pytest.mark.parametrize("variant", ["full", "sloppy", "kahan"])
    def test_ds_runs(self, variant):
        gt = mb.bench_cpu_ds_real(variant=variant, n=1024, iters=10)
        assert gt > 0

    def test_ds_returns_hi_lo(self):
        """DS should return (hi, lo) pair."""
        z = np.linspace(-5, 5, 100, dtype=np.float32)
        hi, lo = mb.mobius_cpu_ds(z, 3.0, 1.0, 2.0, 5.0, variant="full")
        assert hi.shape == (100,)
        assert lo.shape == (100,)
        assert hi.dtype == np.float32
        assert lo.dtype == np.float32
        # hi should be close to the FP32 result
        ref = mb.mobius_cpu_real(z, np.float32(3.0), np.float32(1.0),
                                 np.float32(2.0), np.float32(5.0))
        np.testing.assert_allclose(hi, ref, rtol=1e-5)

    def test_all_locations_work(self):
        for loc in mb.LOCATIONS:
            gt = mb.bench_cpu_ds_real(variant="full", n=1024, iters=5, location=loc)
            assert gt > 0


class TestCPUDSComplexBenchmarks:
    @pytest.mark.parametrize("variant", ["full", "sloppy", "kahan"])
    def test_ds_complex_runs(self, variant):
        gt = mb.bench_cpu_ds_complex(variant=variant, n=1024, iters=10)
        assert gt > 0

    def test_ds_complex_returns_4_arrays(self):
        z = np.array([1.0+1j, 2.0-0.5j], dtype=np.complex64)
        co = mb.COEFF_COMPLEX
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_ds_complex(
            z.real.copy(), z.imag.copy(), co["a"], co["b"], co["c"], co["d"], "full")
        assert re_hi.shape == (2,)
        assert re_lo.shape == (2,)
        assert im_hi.shape == (2,)
        assert im_lo.shape == (2,)
        # hi parts should be close to complex64 result
        ref = mb.mobius_cpu_complex(z, np.complex64(co["a"]), np.complex64(co["b"]),
                                     np.complex64(co["c"]), np.complex64(co["d"]))
        np.testing.assert_allclose(re_hi + 1j * im_hi, ref, rtol=1e-5)


# ---------------------------------------------------------------------------
# CPU DD benchmark smoke tests
# ---------------------------------------------------------------------------
class TestCPUDDBenchmarks:
    def test_dd_real_runs(self):
        gt = mb.bench_cpu_dd_real(n=1024, iters=10)
        assert gt > 0

    def test_dd_complex_runs(self):
        gt = mb.bench_cpu_dd_complex(n=1024, iters=10)
        assert gt > 0

    def test_dd_real_returns_hi_lo(self):
        z = np.linspace(-5, 5, 100, dtype=np.float64)
        hi, lo = mb.mobius_cpu_dd_real(z, 3.0, 1.0, 2.0, 5.0)
        assert hi.shape == (100,)
        assert hi.dtype == np.float64
        ref = mb.mobius_cpu_real(z, 3.0, 1.0, 2.0, 5.0)
        np.testing.assert_allclose(hi, ref, rtol=1e-14)

    def test_dd_complex_returns_4_arrays(self):
        z = np.array([1.0+1j, 2.0-0.5j], dtype=np.complex128)
        co = mb.COEFF_COMPLEX
        re_hi, re_lo, im_hi, im_lo = mb.mobius_cpu_dd_complex(
            z.real.copy(), z.imag.copy(), co["a"], co["b"], co["c"], co["d"])
        assert re_hi.shape == (2,)
        assert re_hi.dtype == np.float64
        ref = mb.mobius_cpu_complex(z, co["a"], co["b"], co["c"], co["d"])
        np.testing.assert_allclose(re_hi + 1j * im_hi, ref, rtol=1e-14)


# ---------------------------------------------------------------------------
# GPU tests (Mac / Metal / MLX)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not IS_MAC, reason="Mac-only tests")
class TestMLXBenchmarks:
    def test_mlx_real_fp32_runs(self):
        gt = mb.bench_mlx_real(n=1024, iters=10)
        assert gt > 0

    def test_mlx_complex_runs(self):
        gt = mb.bench_mlx_complex(n=1024, iters=10)
        assert gt > 0

    def test_mlx_rcp_real_runs(self):
        gt = mb.bench_mlx_rcp_real(n=1024, iters=10)
        assert gt > 0

    def test_mlx_rcp_complex_runs(self):
        gt = mb.bench_mlx_rcp_complex(n=1024, iters=10)
        assert gt > 0


@pytest.mark.skipif(not IS_MAC, reason="Mac-only tests")
class TestMLXDSBenchmarks:
    @pytest.mark.parametrize("variant", ["mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"])
    def test_ds_runs(self, variant):
        gt = mb.bench_mlx_ds_real(variant=variant, n=1024, iters=10)
        assert gt > 0

    @pytest.mark.parametrize("variant", ["mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"])
    def test_ds_returns_hi_lo(self, variant):
        z_np = mb._make_z_real("generic", 100, np.float32)
        hi, lo = mb.run_mlx_ds_kernel(variant, z_np,
                                       mb.COEFF_REAL["a"], mb.COEFF_REAL["b"],
                                       mb.COEFF_REAL["c"], mb.COEFF_REAL["d"])
        assert hi.shape == (100,)
        assert lo.shape == (100,)
        assert hi.dtype == np.float32

    @pytest.mark.parametrize("variant", ["mobius_ds_full", "mobius_ds_sloppy", "mobius_ds_kahan"])
    def test_all_locations_work(self, variant):
        for loc in mb.LOCATIONS:
            gt = mb.bench_mlx_ds_real(variant=variant, n=1024, iters=5, location=loc)
            assert gt > 0


@pytest.mark.skipif(not IS_MAC, reason="Mac-only tests")
class TestMLXDSComplexBenchmarks:
    @pytest.mark.parametrize("variant", ["mobius_ds_complex_full", "mobius_ds_complex_sloppy", "mobius_ds_complex_kahan"])
    def test_ds_complex_runs(self, variant):
        gt = mb.bench_mlx_ds_complex(variant=variant, n=1024, iters=10)
        assert gt > 0

    @pytest.mark.parametrize("variant", ["mobius_ds_complex_full", "mobius_ds_complex_sloppy", "mobius_ds_complex_kahan"])
    def test_ds_complex_returns_4_arrays(self, variant):
        z_np = mb._make_z_complex("generic", 100, np.complex64)
        co = mb.COEFF_COMPLEX
        re_hi, re_lo, im_hi, im_lo = mb.run_mlx_ds_complex_kernel(
            variant, z_np, co["a"], co["b"], co["c"], co["d"])
        assert re_hi.shape == (100,)
        assert im_hi.shape == (100,)
        assert re_hi.dtype == np.float32


@pytest.mark.skipif(not IS_MAC, reason="Mac-only tests")
class TestMLXCorrectness:
    def _mlx_real_result(self, location="generic", n=10000):
        """Get MLX native division result as numpy."""
        import mlx.core as mx
        z_np = mb._make_z_real(location, n, np.float32)
        z = mx.array(z_np)
        a = mx.array(mb.COEFF_REAL["a"], dtype=mx.float32)
        b = mx.array(mb.COEFF_REAL["b"], dtype=mx.float32)
        c = mx.array(mb.COEFF_REAL["c"], dtype=mx.float32)
        d = mx.array(mb.COEFF_REAL["d"], dtype=mx.float32)
        result = (a * z + b) / (c * z + d)
        mx.eval(result)
        return np.array(result), z_np

    def test_mlx_real_matches_cpu(self):
        mlx_r, z_np = self._mlx_real_result("generic")
        cpu_r = mb.mobius_cpu_real(z_np, *[np.float32(v) for v in
                                           [mb.COEFF_REAL[k] for k in "abcd"]])
        np.testing.assert_allclose(mlx_r, cpu_r, rtol=1e-5)

    def test_rcp_real_close_to_hw(self):
        """rcp+Newton should be close to native division."""
        import mlx.core as mx
        n = 10000
        z_np = mb._make_z_real("generic", n, np.float32)

        # Reference: CPU FP64
        co = mb.COEFF_REAL
        ref = (co["a"] * z_np.astype(np.float64) + co["b"]) / \
              (co["c"] * z_np.astype(np.float64) + co["d"])

        # MLX native
        z = mx.array(z_np)
        a = mx.array(co["a"], dtype=mx.float32)
        b = mx.array(co["b"], dtype=mx.float32)
        c = mx.array(co["c"], dtype=mx.float32)
        d = mx.array(co["d"], dtype=mx.float32)
        hw = np.array((a * z + b) / (c * z + d))

        # MLX rcp+Newton kernel
        params = mx.array([co["a"], co["b"], co["c"], co["d"]], dtype=mx.float32)
        kernel = mb._get_mlx_kernel("mobius_rcp_fp32", mb._METAL_MOBIUS_RCP_FP32)
        rcp_result = kernel(
            inputs=[z, params],
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
        )
        mx.eval(rcp_result)
        rcp_arr = np.array(rcp_result[0])

        err_hw = np.max(np.abs(hw.astype(np.float64) - ref) / (np.abs(ref) + 1e-30))
        err_rcp = np.max(np.abs(rcp_arr.astype(np.float64) - ref) / (np.abs(ref) + 1e-30))

        # Both should be within FP32 tolerance (max rel error ~few ULPs)
        assert err_hw < 1e-4
        assert err_rcp < 1e-3  # rcp+Newton may be slightly less accurate

# ---------------------------------------------------------------------------
# GPU tests (NVIDIA / CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not IS_NVIDIA, reason="NVIDIA-only tests")
class TestCUDABenchmarks:
    def test_cupy_real_fp32_runs(self):
        import cupy as cp
        gt = mb.bench_gpu_cupy_real(cp.float32, n=1024, iters=10)
        assert gt > 0

    def test_cupy_complex64_runs(self):
        gt = mb.bench_gpu_cupy_complex(n=1024, iters=10)
        assert gt > 0

    def test_rcp_fp32_runs(self):
        gt = mb.bench_gpu_rcp_real("mobius_rcp_fp32", n=1024, iters=10)
        assert gt > 0

    def test_rcp_fp64_runs(self):
        gt = mb.bench_gpu_rcp_real("mobius_rcp_fp64", n=1024, iters=10)
        assert gt > 0

    def test_rcp_complex64_runs(self):
        gt = mb.bench_gpu_rcp_complex(n=1024, iters=10)
        assert gt > 0


@pytest.mark.skipif(not IS_NVIDIA, reason="NVIDIA-only tests")
class TestCUDACorrectness:
    def test_rcp_fp32_close_to_cpu(self):
        import cupy as cp
        n = 10000
        z_np = mb._make_z_real("generic", n, np.float32)
        co = mb.COEFF_REAL
        ref = (co["a"] * z_np.astype(np.float64) + co["b"]) / \
              (co["c"] * z_np.astype(np.float64) + co["d"])

        z = cp.asarray(z_np)
        out = cp.empty(n, dtype=cp.float32)
        mod = mb._get_cuda_module("mobius_rcp_fp32")
        kernel = mod.get_function("mobius_rcp_fp32")
        block, grid = 256, (n + 255) // 256
        kernel((grid,), (block,), (z, out, np.float32(co["a"]), np.float32(co["b"]),
                                    np.float32(co["c"]), np.float32(co["d"]), np.int32(n)))
        cp.cuda.Stream.null.synchronize()
        rcp_arr = cp.asnumpy(out)
        err = np.max(np.abs(rcp_arr.astype(np.float64) - ref) / (np.abs(ref) + 1e-30))
        assert err < 1e-5

# ---------------------------------------------------------------------------
# Auto-bench tests
# ---------------------------------------------------------------------------
class TestAutoBench:
    def test_auto_bench_returns_peak(self):
        gt, n = mb.auto_bench(mb.bench_cpu_real, max_n=1 << 18, dtype=np.float32)
        assert gt > 0
        assert n >= mb.START_N

# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------
class TestJSON:
    def test_save_result_structure(self):
        mb._results.clear()
        mb._save("CPU", "Real FP32", 1.234, "test", 65536, "generic")
        entry = mb._results[-1]
        assert entry["device"] == "CPU"
        assert entry["format"] == "Real FP32"
        assert entry["location"] == "generic"
        assert entry["gtransforms"] == 1.234
        assert entry["n"] == 65536
        mb._results.clear()
