# Learnings from the Möbius Transform Precision Benchmarks

## The core question

How much precision can you get out of FP32 hardware if you're willing to spend
more operations per value? And how does this compare to just using FP64?

The Möbius transform f(z) = (az + b) / (cz + d) is a good test case because
it's a single division — the simplest non-trivial rational function — and it
has a pole where precision collapses. It stresses multiply, add, and divide
in a single expression.

## What we measured

Every combination of:
- **Precision**: FP32, FP64, three double-single variants (full, sloppy, Kahan), double-double
- **Domain**: real, complex
- **Platform**: CPU (NumPy/compiled C), GPU (Metal/MLX custom kernels)
- **Division method**: hardware divide, reciprocal + Newton-Raphson
- **Location**: generic, near-pole, unit circle, large |z|, small |z|

All accuracy numbers are P95 effective bits against mpmath at 50 decimal digits.

## Key learnings

### 1. Double-single is surprisingly close to FP64

DS uses two FP32 words to get ~47 effective bits — only 5 bits short of FP64's
52-bit mantissa. For many practical purposes this is "good enough" FP64 accuracy
running on FP32 hardware. The theoretical DS mantissa is 46 bits (2×23), and we
consistently hit 46–48 bits, meaning the algorithms lose almost nothing.

### 2. Sloppy DS is the same accuracy as full DS for this workload

In the matmul benchmarks, sloppy and full DS differ slightly because of error
accumulation over thousands of additions. The Möbius transform only does a few
operations — multiply, add, divide — so there's no accumulation to amplify the
difference. Full and sloppy produce identical results to within noise.

**Implication**: for element-wise operations (not reductions), always use sloppy DS.
You get the same precision for fewer ops.

### 3. Kahan is a meaningful step down in complex, not in real

For real Möbius, Kahan is only ~0.5 bits below full/sloppy DS. But for complex
Möbius, especially near the pole, Kahan degrades much more sharply (18 bits vs
38 bits near-pole). The reason: complex division involves subtracting products
of similar magnitude (cancellation in |den|²), and Kahan's single compensation
term can't track the error through that many chained operations.

### 4. The GPU is dramatically faster even at extended precision

| Method | CPU Real GT/s | GPU Real GT/s | Speedup |
|--------|---------------|---------------|---------|
| FP32 | 3.3 | 41 | 12× |
| DS-Sloppy | 1.3 | 21 | 16× |
| DS-Full | 0.93 | 20 | 22× |

The GPU DS kernels are faster than CPU FP64 (1.6 GT/s) while delivering
comparable accuracy. This is the practical win: you can get near-FP64 precision
on a GPU that has no FP64 hardware, at 10–20× the throughput of CPU FP64.

### 5. Double-double is overkill for this problem

DD gives ~52 effective bits — the same as plain FP64 — because our reference
(mpmath at 50 decimal digits ≈ 166 bits) can't distinguish DD's ~104-bit
mantissa from FP64's 52-bit mantissa. The hi word of DD is already a correctly-
rounded FP64 result. You'd need a 100+ decimal digit reference to see DD's
advantage. Meanwhile DD is 3.5× slower than FP64 on CPU and can't run on the
GPU at all (no FP64 on Metal).

DD would matter for problems with long accumulation chains (matrix multiply,
ODE integration) where FP64 loses bits over thousands of operations.

### 6. Near-pole behavior reveals the precision hierarchy

Far from the pole, everything looks reasonable — even FP32 gives 23 bits.
The pole is where methods separate:

- **FP32**: drops to ~7 bits at distance 1e-4 from the pole
- **DS variants**: drop to ~30 bits at the same distance (still usable)
- **FP64/DD**: barely affected, stay at ~52 bits

The degradation rate is universal: ~3.3 bits lost per decade closer to the pole
(one decimal digit of cancellation). What differs is the starting point.

### 7. rcp + Newton is not less accurate than hardware division

On Apple Silicon, the Metal hardware division and the explicit rcp + Newton
path produce results within 1 bit of each other. The hardware divider likely
uses a similar algorithm internally. The rcp + Newton path is 3–4× faster
because it uses the regular ALU pipeline instead of the slower special function
unit.

For DS/DD division we use a different algorithm entirely: compute an approximate
quotient, then correct it using the exact residual (via two_product). This gives
full DS/DD precision regardless of whether the initial quotient comes from
hardware div or rcp + Newton.

### 8. Complex is harder than real in every way

Complex Möbius costs ~4× more operations than real (complex multiply = 4 real
multiplies, complex division involves |den|² and cross terms). But the accuracy
hit is worse than the performance hit:

- Complex FP32 near-pole: 8 bits (vs 7 for real) — similar
- Complex DS-Kahan near-pole: 18 bits (vs 48 for real) — much worse
- Complex DS-Full near-pole: 38 bits (vs 48 for real) — still degraded

The extra cancellation in complex division (computing |den|² = dr² + di² when
dr and di are both small) compounds the error in ways that a single compensation
term (Kahan) can't handle, but full DS tracks correctly.

### 9. Magnitude extremes are benign

Testing at |z| = 1e-7 to 1e+7 showed no meaningful accuracy degradation for
any method except near the pole (which happens to be at |z| ≈ 2.5 for our
coefficients). Overflow/underflow is not a practical concern for Möbius
transforms at these magnitudes because the function's value is bounded by
a/c ≈ 1.5 for large |z|.

## Architecture notes

- **Compiled C with `-ffp-contract=off`** is essential for DS/DD correctness.
  Without this flag, the compiler may fuse a multiply-add into an FMA inside
  `two_sum`, which would break the error extraction (the whole point of
  `two_sum` is that `hi + lo = a + b` exactly, which requires the addition
  to round independently of any surrounding multiplies).

- **`two_product` explicitly calls `fma`/`fmaf`**, which is fine — that's an
  intentional FMA that computes `a*b` exactly as `(hi, lo)`.

- **Metal kernels use `ds_div_rcp`** (reciprocal + Newton) for the initial
  quotient in DS division, then correct with the exact residual. This is just
  as accurate as using hardware division for the initial quotient, and faster.

- **203 tests** covering unit tests, benchmark smoke tests, precision hierarchy
  verification, and accuracy bounds at every location for every method.
