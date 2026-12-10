---
name: simd-review
description: >-
  Reviews libaom SIMD and Highway code across x86, ARM, PPC, and RISC-V
  (intrinsics, Highway templates, RTCD, CMake targets, and SIMD unit tests)
  for bit-exactness, memory safety, portability, codegen performance, C++
  idioms, and test coverage.
---

# libaom SIMD & Highway Code Review

Use this checklist when reviewing hand-written SIMD intrinsics/assembly or
Highway (`*_hwy*`) implementations, RTCD definitions, SIMD CMake wiring, and
their accompanying unit tests in `libaom`. Highway targets any supported ISA
(e.g., SSE4, AVX2, AVX-512, NEON), so apply ISA-specific checks only when the
CL targets that ISA.

## 1. Correctness & Edge Cases

- **Bit-exact equivalence with C reference:** Verify rounding, clamping,
  saturation, sign extension, and accumulator bit width match the C reference
  across all supported bit depths (8-, 10-, and 12-bit) and block dimensions.
- **Signed vs. unsigned shift traps (Highway):** `hn::ShiftRight<k>` emits an
  arithmetic shift on signed types (`int32_t`) and a logical shift on unsigned
  types (`uint32_t`). When porting untyped intrinsics (e.g., `_mm256_srli_epi32`)
  or shifting non-negative intermediate sums that can reach `[2^31, 2^32 - 1]`
  (such as 12-bit smooth/flat regions), `BitCast` to unsigned before shifting.
- **Extreme-value squaring overflow:** `hn::WidenMulPairwiseAdd` (`vpmaddwd`) on
  adjacent `INT16_MIN` (`-32768`) inputs produces `0x80000000`; signed widening
  to `int64_t` sign-extends this to a negative value. `BitCast` squared
  `int32_t` products to `uint32_t` before promoting to 64-bit.
- **Output layout parity:** Confirm element/coefficient ordering matches what
  downstream callers expect (e.g., Hadamard transforms that rely on specific
  in-block element permutations matching `av1_quantize_fp` scan tables).
- **Memory bounds & sanitizer safety (ASan/MSan/Valgrind):** Ensure loads and
  stores never read past valid input strides or uninitialized border pixels
  (especially narrow widths like 4-wide blocks, odd dimensions, and intra
  prediction `above_row`/`left_col` tails).

## 2. Build Configuration, Portability & Dispatch

- **`CONFIG_REALTIME_ONLY` exclusions:** Verify 4:1 and 1:4 rectangular block
  sizes (`4x16`, `16x4`, `8x32`, `32x8`, `16x64`, `64x16`) match the exact
  exclusions in `*_rtcd_defs.pl`:
  - **Encoder-only kernels** (e.g., SAD, variance) use
    `#if !CONFIG_REALTIME_ONLY` (noting per-function exceptions like
    `av1_fwd_txfm2d_16x4` which remains enabled).
  - **Common / decoder-used kernels** (e.g., intra prediction) must use
    `#if !CONFIG_REALTIME_ONLY || CONFIG_AV1_DECODER` (and
    `(aom_config("CONFIG_REALTIME_ONLY") ne "yes") ||
    (aom_config("CONFIG_AV1_DECODER") eq "yes")` in `*_rtcd_defs.pl`) so
    realtime builds with the decoder enabled still decode all compliant AV1
    block sizes.
  - Always `#include "config/aom_config.h"` (or the generated `*_rtcd.h`) before
    checking `#if !CONFIG_REALTIME_ONLY` so the macro is defined.
- **Feature & target gating:**
  - **CMake (`aom_dsp/aom_dsp.cmake`, `av1/av1.cmake`):** Append Highway source
    files inside `if(CONFIG_HIGHWAY)` (removing any replaced `.c` files when
    substituting an existing ISA), and gate Highway-only
    `add_intrinsics_object_library(...)` targets on `HAVE_<ISA> AND
    CONFIG_HIGHWAY`.
  - **RTCD (`*_rtcd_defs.pl`):** Gate Highway-only `specialize` entries on
    `if (aom_config("CONFIG_HIGHWAY") eq "yes")` (`cmake/rtcd.pl` already
    filters disabled ISAs via `--disable-<isa>`). Do not add `CONFIG_HIGHWAY`
    gating to specializations that replace an existing non-Highway ISA with a
    fallback when `CONFIG_HIGHWAY=0`.
  - **Unit tests (`test/*.cc`):** Gate Highway-only ISA instantiations (e.g.,
    `AVX512`) on `#if CONFIG_HIGHWAY && HAVE_<ISA>`. Keep dual-path ISAs that
    fall back to hand-written intrinsics when `CONFIG_HIGHWAY=0` (e.g.,
    `SSE4_1`, `AVX2`) gated on `#if HAVE_<ISA>` alone.
  - Gate high-bitdepth kernels and tests on `CONFIG_AV1_HIGHBITDEPTH`.
  - **When targeting AVX-512:** Keep runtime enablement in `aom_ports/x86.h`
    gated on `AVX512_DL_BITS` (Ice Lake / Zen 4+) and `*_hwy_avx512.cc` targets
    pinned to `HWY_AVX3_DL`; do not relax AVX-512 gating to older CPUs prone to
    frequency throttling.
- **Runtime CPU detection (`CONFIG_RUNTIME_CPU_DETECT=1`):**
  - Do not gate a fused higher-ISA RTCD path solely on compile-time
    `#if HAVE_AVX2` when an older ISA (e.g., SSE2/SSE4.1) already accelerates
    the multi-pass path—pre-AVX2 CPUs will silently fall back to scalar C.
  - Guard any runtime-dispatched ISA unit tests (`SSE4_1`, `AVX2`, `AVX512`,
    `NEON_DOTPROD`, `NEON_I8MM`, `SVE`, `SVE2`, etc.) using the matching
    `test/test_libaom.cc` suite prefix (`<ISA>` / `<ISA>_*`) or an explicit
    runtime check (`x86_simd_caps()` / `aom_arm_cpu_caps()`) so hosts lacking
    those extensions or running under `AOM_SIMD_CAPS_MASK` / Valgrind do not
    hit `SIGILL`.
- **Cross-compiler & ABI portability:**
  - **Win32 MSVC:** By-value SIMD vector parameters (`__m128i`, `__m256i`) are
    capped at 3 even on `AOM_FORCE_INLINE` helpers (error C2719); when more than
    3 vector inputs are needed, pass all vector parameters consistently by
    pointer (matching the existing x86 vector-pointer KB rule).
  - **No arrays of Highway vectors (SVE/RVV):** On scalable-vector targets
    (ARM SVE, RISC-V RVV), Highway vector types (`hn::Vec<D>`) are sizeless
    types without a compile-time `sizeof`, so arrays of vectors (`V arr[kN]`,
    `std::array<V, kN>`) fail to compile. Prefer individual vector variables or
    Highway tuple types (`hn::Vec2`/`hn::Vec3`/`hn::Vec4`) in portable code.
  - **Shared library visibility:** Do not add unconditional
    `#pragma GCC visibility push(hidden)` to internal headers or `cmake/rtcd.pl`
    (breaks `BUILD_SHARED_LIBS=1` and split-DSO builds). Any hidden-visibility
    pragma in an internal header must be opt-in behind
    `#if defined(AOM_INTERNAL_HIDDEN_VISIBILITY) && defined(__ELF__) &&
    (defined(__GNUC__) || defined(__clang__))` with a matching `pop`, or left to
    build-system flags.
  - **Struct layout stability:** Never guard struct member declarations in
    shared headers on compiler-target predefined macros (e.g., `__AVX2__`,
    `__ARM_NEON`, `__GCC_ATOMIC_INT_LOCK_FREE`); gate only on CMake-generated
    `config/aom_config.h` (`CONFIG_*`) macros to prevent C vs. C++ ABI layout
    mismatches.

## 3. Performance & Compiler Codegen

- **Avoid serial reduction chains:** On AVX2/Clang, folding multiple partial
  sums into a single accumulator (`acc = add(acc, add(a, b))`) can serialize
  into a long dependency chain; split into independent accumulators and combine
  after the loop.
- **Highway codegen pitfalls:**
  - **Vector array shifts:** Prefer individual vector variables over vector
    arrays (which also fail to compile on SVE/RVV). In fixed-width-only code
    that uses a fixed C array (`V p[kN]`), shifting with a runtime `for` loop
    can defeat Clang SROA and spill the array onto the stack; unroll shifts
    with `if constexpr`.
  - **Short zeroing loops:** Variable-bound `hn::StoreU(zero, ...)` loops inside
    small kernels can be lowered by Clang into `memset@PLT` calls; prefer fixed
    inline stores for known block sizes.
  - **Unrolled `hn::ReorderWidenMulAccumulate`:** On x86 AVX-512, the second
    accumulator parameter (`sum1`) is left unmodified by `vpdpwssd`; pass
    distinct `sum0` accumulators across unrolled lanes.
  - **Wide `hn::ReduceMax`:** For wide non-negative `int16_t` vectors (e.g.,
    512-bit), fold down (`512 -> 256 -> 128`) with `hn::LowerHalf` /
    `hn::UpperHalf` + `hn::Max` (following `BlockReduceMax` in
    `av1/encoder/av1_quantize_hwy.h`—or hoisting it to a shared `aom_dsp/`
    header alongside `BlockReduceSum` in `aom_dsp/reduce_sum_hwy.h` when
    reused) and `hn::BitCast` the 128-bit result to `uint16_t`
    (`hn::FixedTag<uint16_t, 8>`) before calling `hn::ReduceMax` so Highway
    uses shuffle-free `_mm_minpos_epu16` without constant-pool loads.

## 4. Code Quality & Highway C++ Idioms

- **Use C++ abstractions cleanly in Highway code:** Prefer templates,
  `constexpr` parameters, and type-safe Highway ops (`hn::BitCast`, typed tags)
  over `reinterpret_cast` and copy-pasted per-block-size or per-bitdepth code.
- **Explicit instantiation clarity:** For small or selective per-ISA
  instantiation sets in `*_hwy_*.cc` files, pass block dimensions explicitly as
  macro arguments so optimized sizes are visible at a glance; `FOR_EACH_*`
  header macros remain appropriate for full multi-size block tables.
- **CMake hygiene:** When inserting new SIMD/Highway files into an
  already-sorted source list in `aom_dsp/aom_dsp.cmake` (`AOM_DSP_*`) or
  `av1/av1.cmake` (`AOM_AV1_*`), maintain its alphabetical order (do not demand
  re-sorting pre-existing unsorted lists).

## 5. Unit Test Coverage

- Verify unit tests exercise boundary and extreme values (`INT16_MIN`, max pixel
  values at 10-/12-bit, flat/constant high-value regions, minimum/odd sizes, and
  unaligned strides) in addition to uniform random noise.
- Watch for test assertions that could mask SIMD bugs—for example, sorting
  outputs before comparison (hiding lane-order mismatches) or random generators
  whose range causes every lane to saturate to a clamp bound.
