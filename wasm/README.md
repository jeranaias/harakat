# Harakat WebAssembly (SIMD128) Forward Pass

A dependency-free Rust crate compiled to `wasm32-unknown-unknown` with 128-bit WebAssembly SIMD (`+simd128`) that runs the same forward pass (`Net.probs(X)`) as `engine/harakat.js` on the same `harakat.bin` model file. Nothing is retrained or requantized.

## Files

- `src/lib.rs`: Rust implementation of `HRKT` tensor unpacking (`f16`, `i8`, `q4`) and the forward pass (RMSNorm, width-7 depthwise convolution, QKV projection, QK RMSNorm, RoPE, masked multi-head attention, SwiGLU FFN, 15-way softmax). Zero external crates.
- `Cargo.toml`: Crate manifest (`cdylib`, no dependencies, release profile with LTO, `panic = "abort"`, symbol stripping).
- `package.json`: Marks this directory as ES modules (`"type": "module"`), matching `engine/package.json`.
- `build.cmd`: Builds `harakat.wasm` via `rustc` with `RUSTFLAGS="-C target-feature=+simd128"` by default (no `target/` directory or lockfile left behind).
- `harakat.wasm`: Prebuilt SIMD128 binary (68,897 bytes / 67.3 KB).
- `harakat-wasm.js`: ES module loader for Node and browsers. Exposes `loadWasmNet(modelBytes, wasmSource?)` (async) and `createWasmNet(modelBytes, wasmBytesOrModule)` (sync).
- `test_parity.mjs`: Parity check against `engine/harakat.js` with rules, guard, and Quran lookup enabled, skipping lines containing a Quran quotation.
- `bench.mjs`: Same-process throughput, 148-character sentence latency (median, p90, min), and model load time comparison against `engine/harakat.js`.

## Using with `engine/harakat.js`

The object returned by `loadWasmNet` / `createWasmNet` exposes the same `probs(X)` contract as `Net` (takes token IDs including the trailing `0`, returns a fresh `Float32Array(X.length * 15)`), so `Harakat.mark()` can use it directly without changing `engine/`:

```js
import { readFileSync } from 'node:fs';
import { Harakat } from '../engine/harakat.js';
import { loadWasmNet } from './harakat-wasm.js';

const modelBytes = readFileSync('engine/harakat.bin');
const wasmNet = await loadWasmNet(modelBytes);
const h = Object.assign(Object.create(Harakat.prototype), {
  net: wasmNet,
  cfg: wasmNet.cfg,
  quran: null,
});
h.useQuran(readFileSync('engine/quran-simple.txt', 'utf8'));
const marked = h.mark('ذهب الطالب إلى المدرسة');
```

In a browser, omit the second argument to `loadWasmNet(modelArrayBuffer)` to fetch `./harakat.wasm` relative to `harakat-wasm.js` (uses `WebAssembly.instantiateStreaming` with `arrayBuffer` fallback), or pass pre-fetched bytes / a compiled `WebAssembly.Module` to `createWasmNet`. Call `wasmNet.dispose()` when finished to release WASM linear memory explicitly.

## Building

On Windows:

```cmd
wasm\build.cmd
```

Equivalently with Cargo (no downloads required):

```cmd
set RUSTFLAGS=-C target-feature=+simd128
cargo build --release --offline --target wasm32-unknown-unknown --manifest-path wasm/Cargo.toml
```

## Verification

```sh
node wasm/test_parity.mjs
node wasm/bench.mjs
```

### Parity (`node wasm/test_parity.mjs`)

- Sources: `bench/fresh-2026/exam/fresh-2026.txt` (verified identical to `exam-v1.1/fresh-2026.txt` after stripping combining marks; `fresh-2026-any.txt` holds `form1/form2` answer alternatives so it is not fed as input) and all non-Quran sample texts extracted from `docs/index.html` (`religious-input` excluded). Lines where `mark(text, { details: true }).quran` is non-empty are skipped.
- Result on the released model (`engine/harakat.bin`, SHA-256 `f879fb92c0033e0b…`), Node v22.22.2: 338 lines compared (3 skipped for Quran quotations), 80,166 characters, **0 differing characters** (0.0000 per 10,000), max probability delta `2.027e-6`. **PASS**.

### Speed and Size (`node wasm/bench.mjs`)

- `harakat.wasm`: **68,897 bytes (67.3 KB)** (`simd128: true`, limit `< 150 KB`). **PASS**.
- Load time from in-memory bytes: JS 26.7 ms | WASM sync 13.7 ms | WASM async 18.1 ms.
- Throughput on 49 non-Quran lines (10,203 chars): JS 298.7 chars/s (34,160.3 ms) | WASM 3,139.6 chars/s (3,249.8 ms) — **10.51x speedup** (limit `>= 3.0x`). **PASS**.
- 148-character sentence latency (30 JS / 100 WASM runs):
  - JS: median 437.83 ms | p90 487.61 ms | min 318.80 ms
  - WASM: median 41.07 ms | p90 49.37 ms | min 25.95 ms (**10.66x** median latency speedup)
- Note: These numbers were measured in Node v25.1.0 on this machine under its current load; JS was slower than the 532 chars/s baseline noted in Node 22 on a Ryzen 9 9950X, so absolute latency will vary across machines and Node versions.

## Floating-Point Differences vs `engine/harakat.js`

All weights remain identical (`f16`, `i8`, and `q4` dequantization are single-rounded to `f32`, bit-identical to `unpack()`). Arithmetic stays in `f32` or `f64`. Where rounding or summation order differs from the JavaScript reference:

1. **RMSNorm (`rms_norm`)**: Variance sum `s` and reciprocal root `r` are computed in `f64` with the same `i = 0..d` order, then `r` is cast to `f32` and `(x[i] * r) * w[i]` runs in `f32` (JS keeps `f64` intermediates until storing to `Float32Array`).
2. **Depthwise convolution (`conv_add`)**: Weights are transposed `[d][k] -> [k][d]` at load time for contiguous `f32x4` loads. Per-channel summation order `j = 0..k` is unchanged, using `f32` intermediates instead of `f64`.
3. **Linear layers (`linear`)**: Weights are repacked into 8-row panels `[dout/8][din][8]` (with 4-row and 1-row tails). Each output lane accumulates sequentially over `i = 0..din` with no horizontal reduction, so summation order matches JS; intermediates are `f32` instead of `f64`.
4. **QK norm and RoPE (`qkv_rope`)**: `sq`, `sk`, `rq`, `rk`, and cached `cos`/`sin` tables are computed in `f64` and cast to `f32`; the normalization and rotation products run in `f32x4` instead of `f64`.
5. **Attention QK dot product (`attention`)**: Summation order differs. JS sums `e = 0..dh` sequentially in `f64`; WASM splits `e = 0..dh` across two `f32x4` accumulators (`e % 8` in `0..4` and `4..8`), adds them, and horizontally sums `(lane0 + lane2) + (lane1 + lane3)` in `f32`, then multiplies by `scale` in `f32`.
6. **Attention softmax (`attention`)**: Summation order and `exp` differ. JS calls `Math.exp` in `f64`, sums `u = 0..n` sequentially in `f64`, and divides `sc[u] / sum` in `f64`. WASM uses a Cody-Waite range-reduced degree-6 polynomial `exp_f32x4` (clamped to `[-87.3, 88.0]`, masked to `0.0` for `x <= -87.3`, scalar tail uses `f32::exp`), sums `sc[u]` across 4 strided `f32x4` lanes followed by a horizontal sum plus scalar tail in `f32`, and scales by `1.0_f32 / sum` in `f32`.
7. **Attention weighted sum over V (`attention`)**: Accumulates sequentially `u = 0..n` (same order as JS) in `f32` instead of `f64`.
8. **SwiGLU (`swiglu`)**: Uses `exp_f32x4(-x)` and `f32` division/multiplication instead of `f64` `Math.exp` (scalar tail uses `f32::exp`).
9. **Output softmax (`softmax_bias`)**: Uses `f64::exp`, sequential `f64` sum, and `f64` divide. Unlike JS (which writes `exp(y[j] - mx)` into the `Float32Array` before summing), Rust sums the unrounded `f64` exponentials.
