# Harakat WebAssembly (SIMD128) Forward Pass

A dependency-free Rust crate compiled to `wasm32-unknown-unknown` with 128-bit WebAssembly SIMD (`+simd128`) that runs the same forward pass (`Net.probs(X)`) as `engine/harakat.js` on the same model files, `harakat.bin` (Harakat) and `harakat-mini.bin` (Harakat mini). Nothing is retrained or requantized.

## Files

- `src/lib.rs`: Rust implementation of `HRKT` tensor unpacking (`f16`, `i8`, `q4`, `q4g`, `q7g`, and `ref`, a table that two layers share) and the forward pass (RMSNorm, width-7 depthwise convolution, QKV projection, QK RMSNorm, RoPE, masked multi-head attention, SwiGLU FFN, 15-way softmax). Zero external crates.
- `Cargo.toml`: Crate manifest (`cdylib`, no dependencies, release profile with LTO, `panic = "abort"`, symbol stripping).
- `package.json`: Marks this directory as ES modules (`"type": "module"`), matching `engine/package.json`.
- `build.cmd`: Builds `harakat.wasm` via `rustc` with `RUSTFLAGS="-C target-feature=+simd128"` by default (no `target/` directory or lockfile left behind).
- `harakat.wasm`: the program (71,508 bytes), built from `src/lib.rs`. The workflow "Check our claims" builds it again and compares the bytes.
- `harakat-wasm.js`: ES module loader for Node and browsers. Exposes `loadWasmNet(modelBytes, wasmSource?)` (async) and `createWasmNet(modelBytes, wasmBytesOrModule)` (sync).
- `test_parity.mjs`: Parity check against `engine/harakat.js` for both models, with rules, guard, and Quran lookup enabled, skipping lines containing a Quran quotation.
- `test_page.mjs`: The worker of the demo page (`docs/worker.js`) with both models: the same marks with WebAssembly and with JavaScript, a browser without SIMD, a model that does not come, and the switch.
- `bench.mjs`: Same-process throughput, 148-character sentence latency (median, p90, min), and model load time comparison against `engine/harakat.js`.

## Using with `engine/harakat.js`

The object returned by `loadWasmNet` / `createWasmNet` exposes the same `probs(X)` contract as `Net` (takes token IDs including the trailing `0`, returns a fresh `Float32Array(X.length * 15)`), so `Harakat.mark()` can use it directly without changing `engine/`:

```js
import { readFileSync } from 'node:fs';
import { Harakat } from '../engine/harakat.js';
import { loadWasmNet } from './harakat-wasm.js';

const modelBytes = readFileSync('engine/harakat.bin');   // or engine/harakat-mini.bin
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

Anywhere, with Rust 1.100.1 and its `wasm32-unknown-unknown` target, from this folder (relative paths, so that the bytes come out the same):

```sh
rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols \
  -C target-feature=+simd128 --target wasm32-unknown-unknown -o harakat.wasm src/lib.rs
```

## Verification

```sh
node wasm/test_parity.mjs
node wasm/test_page.mjs
node wasm/bench.mjs harakat.bin
node wasm/bench.mjs harakat-mini.bin
```

### Parity (`node wasm/test_parity.mjs`)

- Sources: `bench/fresh-2026/exam/fresh-2026.txt` (verified identical to `exam-v1.1/fresh-2026.txt` after stripping combining marks; `fresh-2026-any.txt` holds `form1/form2` answer alternatives so it is not fed as input) and all non-Quran sample texts extracted from `docs/index.html` (`religious-input` excluded). Lines where `mark(text, { details: true }).quran` is non-empty are skipped.
- Result with Harakat (SHA-256 `e3a298943a7c8300…`), Node v25.1.0: 338 lines compared (3 skipped for Quran quotations), 80,166 characters, **0 differing characters**, largest difference of a probability `2.325e-6`. **PASS**.
- Result with Harakat mini (SHA-256 `50943062b2d82357…`): the same lines, **0 differing characters**, largest difference `2.384e-6`. **PASS**.

### Speed and Size (`node wasm/bench.mjs`)

One core of an AMD Ryzen 9 9950X, Node v25.1.0, two runs each on a quiet machine, 49 lines (10,203 characters):

| | Harakat, JavaScript | Harakat, WebAssembly | Harakat mini, JavaScript | Harakat mini, WebAssembly |
|---|---|---|---|---|
| characters a second | 517 | 5,175 to 5,199 | 424 to 427 | 4,189 to 4,203 |
| a sentence of 148 characters (median) | 249 to 250 ms | 25.0 to 25.5 ms | 299 to 303 ms | 30.3 to 30.5 ms |
| unpacking the model | 20 to 26 ms | 11 to 13 ms | 22 to 25 ms | 17 to 18 ms |

WebAssembly is about ten times as fast. Harakat is the faster of the two although its file is larger; Harakat mini is for a small download. `harakat.wasm` has 71,508 bytes and serves both.

## Floating-Point Differences vs `engine/harakat.js`

All weights remain identical (every format is unpacked with a single rounding to `f32`, bit-identical to `unpack()`). Arithmetic stays in `f32` or `f64`. Where rounding or summation order differs from the JavaScript reference:

1. **RMSNorm (`rms_norm`)**: Variance sum `s` and reciprocal root `r` are computed in `f64` with the same `i = 0..d` order, then `r` is cast to `f32` and `(x[i] * r) * w[i]` runs in `f32` (JS keeps `f64` intermediates until storing to `Float32Array`).
2. **Depthwise convolution (`conv_add`)**: Weights are transposed `[d][k] -> [k][d]` at load time for contiguous `f32x4` loads. Per-channel summation order `j = 0..k` is unchanged, using `f32` intermediates instead of `f64`.
3. **Linear layers (`linear`)**: Weights are repacked into 8-row panels `[dout/8][din][8]` (with 4-row and 1-row tails). Each output lane accumulates sequentially over `i = 0..din` with no horizontal reduction, so summation order matches JS; intermediates are `f32` instead of `f64`.
4. **QK norm and RoPE (`qkv_rope`)**: `sq`, `sk`, `rq`, `rk`, and cached `cos`/`sin` tables are computed in `f64` and cast to `f32`; the normalization and rotation products run in `f32x4` instead of `f64`.
5. **Attention QK dot product (`attention`)**: Summation order differs. JS sums `e = 0..dh` sequentially in `f64`; WASM splits `e = 0..dh` across two `f32x4` accumulators (`e % 8` in `0..4` and `4..8`), adds them, and horizontally sums `(lane0 + lane2) + (lane1 + lane3)` in `f32`, then multiplies by `scale` in `f32`.
6. **Attention softmax (`attention`)**: Summation order and `exp` differ. JS calls `Math.exp` in `f64`, sums `u = 0..n` sequentially in `f64`, and divides `sc[u] / sum` in `f64`. WASM uses a Cody-Waite range-reduced degree-6 polynomial `exp_f32x4` (clamped to `[-87.3, 88.0]`, masked to `0.0` for `x <= -87.3`, scalar tail uses `f32::exp`), sums `sc[u]` across 4 strided `f32x4` lanes followed by a horizontal sum plus scalar tail in `f32`, and scales by `1.0_f32 / sum` in `f32`.
7. **Attention weighted sum over V (`attention`)**: Accumulates sequentially `u = 0..n` (same order as JS) in `f32` instead of `f64`.
8. **SwiGLU (`swiglu`)**: Uses `exp_f32x4(-x)` and `f32` division/multiplication instead of `f64` `Math.exp` (scalar tail uses `f32::exp`).
9. **Output softmax (`softmax_bias`)**: Uses `f64::exp`, sequential `f64` sum, and `f64` divide. Unlike JS (which writes `exp(y[j] - mx)` into the `Float32Array` before summing), Rust sums the unrounded `f64` exponentials.
