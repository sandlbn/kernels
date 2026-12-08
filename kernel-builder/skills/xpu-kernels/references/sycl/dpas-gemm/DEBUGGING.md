# Correctness Debugging Guide

The rules themselves (coordinate units, memory width/pitch, advance directions, the
operand flag, the 64-byte block limit, the device-only guard) live once in
[README.md](README.md#essential-rules) and [INTRINSICS.md](INTRINSICS.md). This file
only maps **symptoms to likely causes** and gives probes for localising a bug.

## Symptom → cause

| Symptom | Likely cause | Where the rule is |
|---|---|---|
| All values wrong, not localised | B load intrinsic does not match B's layout (Transform = row-major K×N, Transpose = col-major N×K), or the CPU reference indexes B the other way (`B[j + k*N]` vs `B[j*K + k]`) | README rules 5–6 |
| Diagonal bands / block-level misalignment | `block_coord` x/y swapped | README rule 3 |
| First K-slice right, later ones wrong | Wrong advance direction or unit (bytes vs elements; dwords for Transpose) | README rules 3–6 |
| Output scaled or garbage | `k_dim` passed to DPAS wrong (bf16/fp16: 16, int8: 32), or wrong `Operands` flag (bf16 `0x3000` vs fp16 `0xC00`) | INTRINSICS.md |
| Errors in a regular tiled pattern | Register array dims inconsistent with BlockWidth/Height/Count and SG_SIZE, or the DPAS call indexes `rB` in a different order than the B load wrote it | README template |
| Rows progressively shifted | `memoryWidth`/`memoryPitch` given in elements instead of bytes | README rule 8 |
| Wrong results or UB, no error, narrow matrix | `memoryWidth < 64` bytes — pad the allocation (the load's `BlockWidth` can stay at the real width) | README rule 9 |
| Link error `undefined reference to '__internal_intel_sub_group_2d_block_read_..._16x4c_...'` | `BlockWidth × BlockCount × ElementSize > 64`; the `16x4c` in the symbol is the width × count you asked for. Split into smaller `BlockCount` loads | README rule 9 |
| `static_assert` "Unexpected kernel lambda size" from `handler.hpp` (mentions constexpr capture) | `address_space_cast` placed inside `#ifdef __SYCL_DEVICE_ONLY__`; the host pass then captures nothing | README rule 1 |
| Crash/garbage on tiny inputs | Device code (intrinsics) compiled for the host — missing the device-only guard | README rule 1 |
| Compiler warning "kernel has both attribute 'reqd_sub_group_size' and kernel properties" | Sub-group size specified twice | README rule 2 |
| Correct but slow; build log `compiled SIMD16 allocated N regs and spilled around M` (or **two** `_simd16_*.asm` files for one kernel) | Register spill — see below | [TILING.md](TILING.md) |
| Plain GEMM right, chained/fused kernel structurally wrong (permuted rows/cols, one 16-wide block right) | Operand built by hand with the wrong register layout — see below | [REGISTER_LAYOUTS.md](REGISTER_LAYOUTS.md) |

### Register spills

In order of preference: (1) add `-ze-opt-large-register-file` to the backend options;
(2) shrink the tile — accumulators dominate; (3) restructure so short-lived operands
do not all coexist (build the B operand for one k-slice inside the DPAS loop rather
than pre-loading every slice). Do the arithmetic with TILING.md's formula, which
multiplies per-lane bytes by the sub-group width, before concluding a tile fits.

### Hand-built operands

The 2D block loads produce the right per-lane layout; code that *constructs* an
operand (from an accumulator, a reduction, SLM) must reproduce it. Common errors:

- Converting an accumulator to an A operand numerically instead of bit-casting:
  `rA[m] = (int16_t)rC[m]` truncates; use `sycl::bit_cast`.
- Reducing over the wrong axis. A fixed accumulator row lives at one vector index
  across all 16 lanes, so per-row reductions are `reduce_over_group` calls, one per
  row, not loops over the array.
- Assuming a chained accumulator needs shuffles or an SLM round-trip. When the
  second GEMM contracts over the first's N dimension, the transfer is elementwise.

---

## Quick diagnostic sequence

For a plain GEMM:

1. Test with a tiny problem (M=8, N=16, K=32) — all values in one DPAS tile.
2. Print `sg_startx`, `sg_starty` for one work-item to verify tiling.
3. Comment out prefetch; confirm correctness without it.
4. Re-enable prefetch; if now wrong, check prefetch coordinate initialization.
5. Set all B values to 1 and verify `C[i][j] == sum of A row i`.
6. Set all A values to 1 and verify `C[i][j] == sum of B col j` (row-major) or row j (col-major).

For a fused or chained kernel, the steps above will not localise the bug. Instead:

7. Set B to the 16×16 **identity** and store the accumulator. DPAS is now a copy,
   so the stored tile *is* your A operand — any layout error is directly visible.
8. Fill an operand with position-encoding values (`A[m][k] = m*100 + k`) and repeat
   step 7 to read off exactly which source element landed where.
9. Bypass one stage at a time: replace the softmax (or other epilogue) with the
   identity and check that the two GEMMs alone compose correctly, then reinstate it.
10. Verify with inputs that make the intermediate *non-uniform*. A softmax fed
    small logits is nearly uniform, and a nearly uniform intermediate hides
    permutation errors and missing max-subtraction almost perfectly — a broken
    kernel can agree with a reference to 1e-5. Amplify the inputs until the
    intermediate is strongly peaked, then compare.
