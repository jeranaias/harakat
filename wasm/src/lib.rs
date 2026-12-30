use std::alloc::{alloc, dealloc, Layout};
use std::slice;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

const KIND_F16: u32 = 0;
const KIND_I8: u32 = 1;
const KIND_Q4: u32 = 2;
const KIND_Q7G: u32 = 3;
const KIND_Q4G: u32 = 4;

const SLOT_X: u32 = 0;
const SLOT_G: u32 = 1;
const SLOT_N: u32 = 2;
const SLOT_Y_W: u32 = 3;
const SLOT_Y_B: u32 = 4;

const SLOT_L_N0: u32 = 10;
const SLOT_L_N1: u32 = 11;
const SLOT_L_N2: u32 = 12;
const SLOT_L_CONV: u32 = 13;
const SLOT_L_QKV: u32 = 14;
const SLOT_L_OUT: u32 = 15;
const SLOT_L_NQ: u32 = 16;
const SLOT_L_NK: u32 = 17;
const SLOT_L_UP: u32 = 18;
const SLOT_L_DOWN: u32 = 19;

const ERR_OK: u32 = 0;
const ERR_BAD_ARG: u32 = 1;
const ERR_BAD_LAYER: u32 = 2;
const ERR_BAD_SLOT: u32 = 3;
const ERR_BAD_KIND: u32 = 4;
const ERR_BAD_LEN: u32 = 5;
const ERR_BAD_SHAPE: u32 = 6;
const ERR_MISSING: u32 = 7;

const IO_ALIGN: usize = 16;

// Weights stored in [dout/8][din][8] panels, followed by optional [din][4] and [din] tails.
struct PackedMat {
    dout: usize,
    din: usize,
    data: Vec<f32>,
}

struct Layer {
    n0: Vec<f32>,
    n1: Vec<f32>,
    n2: Vec<f32>,
    conv_t: Vec<f32>, // transposed to [k][d] for contiguous channel loads
    qkv: PackedMat,
    out: PackedMat,
    nq: Vec<f32>,
    nk: Vec<f32>,
    up: PackedMat,
    down: PackedMat,
    mask: u16,
}

impl Layer {
    fn empty() -> Self {
        Self {
            n0: Vec::new(),
            n1: Vec::new(),
            n2: Vec::new(),
            conv_t: Vec::new(),
            qkv: PackedMat::empty(),
            out: PackedMat::empty(),
            nq: Vec::new(),
            nk: Vec::new(),
            up: PackedMat::empty(),
            down: PackedMat::empty(),
            mask: 0,
        }
    }
}

impl PackedMat {
    fn empty() -> Self {
        Self { dout: 0, din: 0, data: Vec::new() }
    }
}

struct Scratch {
    cap_n: usize,
    rope_n: usize,
    ids: Vec<u32>,
    h: Vec<f32>,
    a: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    up: Vec<f32>,
    z: Vec<f32>,
    sc: Vec<f32>,
    probs: Vec<f32>,
    freq: Vec<f64>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Scratch {
    fn new(dh: usize) -> Self {
        let half = dh / 2;
        let mut freq = Vec::with_capacity(half);
        for e in 0..half {
            freq.push(1.0 / 10000.0_f64.powf((2 * e) as f64 / dh as f64));
        }
        Self {
            cap_n: 0,
            rope_n: 0,
            ids: Vec::new(),
            h: Vec::new(),
            a: Vec::new(),
            qkv: Vec::new(),
            att: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            up: Vec::new(),
            z: Vec::new(),
            sc: Vec::new(),
            probs: Vec::new(),
            freq,
            cos: Vec::new(),
            sin: Vec::new(),
        }
    }

    fn ensure(&mut self, n: usize, d: usize, ff: usize, c: usize) {
        if n > self.cap_n {
            self.cap_n = n;
            self.ids.resize(n, 0);
            self.h.resize(n * d, 0.0);
            self.a.resize(n * d, 0.0);
            self.qkv.resize(n * 3 * d, 0.0);
            self.att.resize(n * d, 0.0);
            self.q.resize(n * d, 0.0);
            self.k.resize(n * d, 0.0);
            self.v.resize(n * d, 0.0);
            self.up.resize(n * 2 * ff, 0.0);
            self.z.resize(n * ff, 0.0);
            self.sc.resize((n + 3) & !3, 0.0);
            self.probs.resize(n * c, 0.0);
        }
        if n > self.rope_n {
            let half = self.freq.len();
            self.cos.resize(n * half, 0.0);
            self.sin.resize(n * half, 0.0);
            for t in self.rope_n..n {
                let row = t * half;
                for e in 0..half {
                    let ang = (t as f64) * self.freq[e];
                    self.cos[row + e] = ang.cos() as f32;
                    self.sin[row + e] = ang.sin() as f32;
                }
            }
            self.rope_n = n;
        }
    }
}

pub struct Model {
    d: usize,
    layers_count: usize,
    heads: usize,
    dh: usize,
    ff: usize,
    k: usize,
    loops: usize,
    vocab: usize,
    classes: usize,
    x_w: Vec<f32>,
    g0: Vec<f32>,
    n_w: Vec<f32>,
    y_w: PackedMat,
    y_b: Vec<f32>,
    layers: Vec<Layer>,
    global_mask: u8,
    scratch: Scratch,
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = (h & 0x8000) != 0;
    let exp = ((h >> 10) & 31) as i32;
    let frac = (h & 1023) as u32;
    let v = if exp == 0 {
        (frac as f32) * f32::from_bits(0x3380_0000) // 2^-24
    } else if exp == 31 {
        if frac != 0 { f32::NAN } else { f32::INFINITY }
    } else {
        f32::from_bits((((exp - 15 + 127) as u32) << 23) | (frac << 13))
    };
    if sign { -v } else { v }
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn expected_byte_len(kind: u32, rows: usize, size: usize, levels: u32) -> Result<usize, u32> {
    match kind {
        KIND_F16 => size.checked_mul(2).ok_or(ERR_BAD_SHAPE),
        KIND_I8 => rows.checked_mul(2).and_then(|s| s.checked_add(size)).ok_or(ERR_BAD_SHAPE),
        KIND_Q4 => rows
            .checked_mul(2)
            .and_then(|s| s.checked_add((size + 1) >> 1))
            .ok_or(ERR_BAD_SHAPE),
        KIND_Q7G => {
            let ng = (levels as usize).max(1);
            let sc_bytes = rows.checked_mul(ng).and_then(|x| x.checked_mul(2)).ok_or(ERR_BAD_SHAPE)?;
            let blk_bytes = ((size + 13) / 14).checked_mul(5).ok_or(ERR_BAD_SHAPE)?;
            sc_bytes.checked_add(blk_bytes).ok_or(ERR_BAD_SHAPE)
        }
        KIND_Q4G => {
            let ng = ((levels >> 8) as usize).max(1);
            let sc_bytes = rows.checked_mul(ng).and_then(|x| x.checked_mul(2)).ok_or(ERR_BAD_SHAPE)?;
            sc_bytes.checked_add((size + 1) >> 1).ok_or(ERR_BAD_SHAPE)
        }
        _ => Err(ERR_BAD_KIND),
    }
}

fn decode_base7_codes(payload: &[u8], size: usize) -> Vec<i8> {
    let mut codes = vec![0_i8; size];
    let blocks = (size + 13) / 14;
    let mut i = 0;
    for blk in 0..blocks {
        let p = blk * 5;
        let b0 = payload[p] as u32;
        let b1 = payload[p + 1] as u32;
        let b2 = payload[p + 2] as u32;
        let b3 = payload[p + 3] as u32;
        let b4 = payload[p + 4] as u32;
        let mut u0 = b0 | (b1 << 8) | ((b2 & 0x0f) << 16);
        let mut u1 = (b2 >> 4) | (b3 << 4) | (b4 << 12);
        for _ in 0..7 {
            if i < size {
                codes[i] = ((u0 % 7) as i32 - 3) as i8;
                i += 1;
            }
            u0 /= 7;
        }
        for _ in 0..7 {
            if i < size {
                codes[i] = ((u1 % 7) as i32 - 3) as i8;
                i += 1;
            }
            u1 /= 7;
        }
    }
    codes
}

fn unpack_flat(kind: u32, rows: usize, per: usize, levels: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), u32> {
    let size = rows.checked_mul(per).ok_or(ERR_BAD_SHAPE)?;
    if bytes.len() != expected_byte_len(kind, rows, size, levels)? {
        return Err(ERR_BAD_LEN);
    }
    if out.len() != size {
        return Err(ERR_BAD_SHAPE);
    }
    match kind {
        KIND_F16 => {
            for i in 0..size {
                out[i] = f16_to_f32(read_u16_le(bytes, i * 2));
            }
        }
        KIND_I8 => {
            let data = &bytes[rows * 2..];
            for r in 0..rows {
                let s = f16_to_f32(read_u16_le(bytes, r * 2));
                let base = r * per;
                for c in 0..per {
                    out[base + c] = (data[base + c] as i8 as f32) * s;
                }
            }
        }
        KIND_Q4 => {
            let half = (levels >> 1) as i32;
            let data = &bytes[rows * 2..];
            for r in 0..rows {
                let s = f16_to_f32(read_u16_le(bytes, r * 2));
                let base = r * per;
                for c in 0..per {
                    let i = base + c;
                    let b = data[i >> 1];
                    let q = if (i & 1) != 0 { (b >> 4) as i32 } else { (b & 15) as i32 };
                    out[i] = ((q - half) as f32) * s;
                }
            }
        }
        _ => return Err(ERR_BAD_KIND),
    }
    Ok(())
}

fn unpack_row0(kind: u32, rows: usize, per: usize, levels: u32, bytes: &[u8]) -> Result<Vec<f32>, u32> {
    let size = rows.checked_mul(per).ok_or(ERR_BAD_SHAPE)?;
    if bytes.len() != expected_byte_len(kind, rows, size, levels)? {
        return Err(ERR_BAD_LEN);
    }
    let mut out = vec![0.0_f32; per];
    match kind {
        KIND_F16 => {
            for c in 0..per {
                out[c] = f16_to_f32(read_u16_le(bytes, c * 2));
            }
        }
        KIND_I8 => {
            let s = f16_to_f32(read_u16_le(bytes, 0));
            let data = &bytes[rows * 2..];
            for c in 0..per {
                out[c] = (data[c] as i8 as f32) * s;
            }
        }
        KIND_Q4 => {
            let half = (levels >> 1) as i32;
            let s = f16_to_f32(read_u16_le(bytes, 0));
            let data = &bytes[rows * 2..];
            for c in 0..per {
                let b = data[c >> 1];
                let q = if (c & 1) != 0 { (b >> 4) as i32 } else { (b & 15) as i32 };
                out[c] = ((q - half) as f32) * s;
            }
        }
        _ => return Err(ERR_BAD_KIND),
    }
    Ok(out)
}

fn unpack_packed_mat(kind: u32, dout: usize, din: usize, levels: u32, bytes: &[u8]) -> Result<PackedMat, u32> {
    let size = dout.checked_mul(din).ok_or(ERR_BAD_SHAPE)?;
    if bytes.len() != expected_byte_len(kind, dout, size, levels)? {
        return Err(ERR_BAD_LEN);
    }
    let mut data = vec![0.0_f32; size];
    let ng = match kind {
        KIND_Q7G => (levels as usize).max(1),
        KIND_Q4G => ((levels >> 8) as usize).max(1),
        _ => 1,
    };
    if din % ng != 0 {
        return Err(ERR_BAD_SHAPE);
    }
    let gsz = din / ng;
    let n_scales = dout * ng;
    let mut scales = Vec::new();
    let payload = if kind == KIND_F16 {
        bytes
    } else {
        scales.reserve(n_scales);
        for r in 0..n_scales {
            scales.push(f16_to_f32(read_u16_le(bytes, r * 2)));
        }
        &bytes[n_scales * 2..]
    };
    let half = ((levels & 0xff) >> 1) as i32;
    let q7_codes = if kind == KIND_Q7G { decode_base7_codes(payload, size) } else { Vec::new() };

    let mut write_row = |r: usize, panel_base: usize, lane: usize, stride: usize| {
        let base = r * din;
        match kind {
            KIND_F16 => {
                for c in 0..din {
                    data[panel_base + c * stride + lane] = f16_to_f32(read_u16_le(payload, (base + c) * 2));
                }
            }
            KIND_I8 => {
                let s = scales[r];
                for c in 0..din {
                    data[panel_base + c * stride + lane] = (payload[base + c] as i8 as f32) * s;
                }
            }
            KIND_Q4 => {
                let s = scales[r];
                for c in 0..din {
                    let i = base + c;
                    let b = payload[i >> 1];
                    let q = if (i & 1) != 0 { (b >> 4) as i32 } else { (b & 15) as i32 };
                    data[panel_base + c * stride + lane] = ((q - half) as f32) * s;
                }
            }
            KIND_Q7G => {
                let sc_row = r * ng;
                for c in 0..din {
                    let s = scales[sc_row + c / gsz];
                    data[panel_base + c * stride + lane] = (q7_codes[base + c] as f32) * s;
                }
            }
            KIND_Q4G => {
                let sc_row = r * ng;
                for c in 0..din {
                    let i = base + c;
                    let b = payload[i >> 1];
                    let q = if (i & 1) != 0 { (b >> 4) as i32 } else { (b & 15) as i32 };
                    let s = scales[sc_row + c / gsz];
                    data[panel_base + c * stride + lane] = ((q - half) as f32) * s;
                }
            }
            _ => {}
        }
    };

    let mut r = 0;
    while r + 8 <= dout {
        let panel_base = r * din;
        for lane in 0..8 {
            write_row(r + lane, panel_base, lane, 8);
        }
        r += 8;
    }
    if r + 4 <= dout {
        let panel_base = r * din;
        for lane in 0..4 {
            write_row(r + lane, panel_base, lane, 4);
        }
        r += 4;
    }
    while r < dout {
        write_row(r, r * din, 0, 1);
        r += 1;
    }
    Ok(PackedMat { dout, din, data })
}

// ---- Forward-pass kernels -----------------------------------------------------------------------

fn rms_norm(x: &[f32], n: usize, d: usize, w: &[f32], out: &mut [f32]) {
    let inv_d = 1.0_f64 / (d as f64);
    for t in 0..n {
        let o = t * d;
        let xr = &x[o..o + d];
        let mut s = 0.0_f64;
        for i in 0..d {
            let v = xr[i] as f64;
            s += v * v;
        }
        let r = (1.0_f64 / (s * inv_d + 1e-6_f64).sqrt()) as f32;
        let or = &mut out[o..o + d];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let rv = f32x4_splat(r);
            let mut i = 0;
            unsafe {
                let xp = xr.as_ptr();
                let wp = w.as_ptr();
                let op = or.as_mut_ptr();
                while i + 4 <= d {
                    let xv = v128_load(xp.add(i) as *const v128);
                    let wv = v128_load(wp.add(i) as *const v128);
                    v128_store(op.add(i) as *mut v128, f32x4_mul(f32x4_mul(xv, rv), wv));
                    i += 4;
                }
            }
            while i < d {
                or[i] = xr[i] * r * w[i];
                i += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for i in 0..d {
                or[i] = xr[i] * r * w[i];
            }
        }
    }
}

fn conv_add(a: &[f32], n: usize, d: usize, cw_t: &[f32], k: usize, h: &mut [f32]) {
    let kh = (k >> 1) as isize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for t in 0..n {
            let t_off = t * d;
            let mut c = 0;
            while c + 4 <= d {
                let mut acc = f32x4_splat(0.0);
                for j in 0..k {
                    let u = t as isize + j as isize - kh;
                    if u >= 0 && (u as usize) < n {
                        unsafe {
                            let wv = v128_load(cw_t.as_ptr().add(j * d + c) as *const v128);
                            let av = v128_load(a.as_ptr().add((u as usize) * d + c) as *const v128);
                            acc = f32x4_add(acc, f32x4_mul(wv, av));
                        }
                    }
                }
                unsafe {
                    let hp = h.as_mut_ptr().add(t_off + c) as *mut v128;
                    v128_store(hp, f32x4_add(v128_load(hp), acc));
                }
                c += 4;
            }
            while c < d {
                let mut s = 0.0_f32;
                for j in 0..k {
                    let u = t as isize + j as isize - kh;
                    if u >= 0 && (u as usize) < n {
                        s += cw_t[j * d + c] * a[(u as usize) * d + c];
                    }
                }
                h[t_off + c] += s;
                c += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for t in 0..n {
            let t_off = t * d;
            for c in 0..d {
                let mut s = 0.0_f32;
                for j in 0..k {
                    let u = t as isize + j as isize - kh;
                    if u >= 0 && (u as usize) < n {
                        s += cw_t[j * d + c] * a[(u as usize) * d + c];
                    }
                }
                h[t_off + c] += s;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn store_acc(dst: *mut f32, acc: v128, add: bool) {
    let p = dst as *mut v128;
    if add {
        v128_store(p, f32x4_add(v128_load(p), acc));
    } else {
        v128_store(p, acc);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn linear(x: &[f32], n: usize, w: &PackedMat, out: &mut [f32], add: bool) {
    let din = w.din;
    let dout = w.dout;
    let w_ptr = w.data.as_ptr();
    let x_ptr = x.as_ptr();
    let o_ptr = out.as_mut_ptr();

    let mut j = 0;
    // Outer loop over 8-row weight panels so each panel (8 * din * 4 B) stays in L1 and is read once.
    while j + 8 <= dout {
        let wp = unsafe { w_ptr.add(j * din) };
        let mut t = 0;
        while t + 4 <= n {
            unsafe {
                let x0 = x_ptr.add(t * din);
                let x1 = x0.add(din);
                let x2 = x1.add(din);
                let x3 = x2.add(din);
                let mut c00 = f32x4_splat(0.0);
                let mut c01 = f32x4_splat(0.0);
                let mut c10 = f32x4_splat(0.0);
                let mut c11 = f32x4_splat(0.0);
                let mut c20 = f32x4_splat(0.0);
                let mut c21 = f32x4_splat(0.0);
                let mut c30 = f32x4_splat(0.0);
                let mut c31 = f32x4_splat(0.0);
                let mut wi = wp;
                for i in 0..din {
                    let w0 = v128_load(wi as *const v128);
                    let w1 = v128_load(wi.add(4) as *const v128);
                    wi = wi.add(8);
                    let v0 = v128_load32_splat(x0.add(i) as *const u32);
                    c00 = f32x4_add(c00, f32x4_mul(v0, w0));
                    c01 = f32x4_add(c01, f32x4_mul(v0, w1));
                    let v1 = v128_load32_splat(x1.add(i) as *const u32);
                    c10 = f32x4_add(c10, f32x4_mul(v1, w0));
                    c11 = f32x4_add(c11, f32x4_mul(v1, w1));
                    let v2 = v128_load32_splat(x2.add(i) as *const u32);
                    c20 = f32x4_add(c20, f32x4_mul(v2, w0));
                    c21 = f32x4_add(c21, f32x4_mul(v2, w1));
                    let v3 = v128_load32_splat(x3.add(i) as *const u32);
                    c30 = f32x4_add(c30, f32x4_mul(v3, w0));
                    c31 = f32x4_add(c31, f32x4_mul(v3, w1));
                }
                let o0 = o_ptr.add(t * dout + j);
                store_acc(o0, c00, add);
                store_acc(o0.add(4), c01, add);
                let o1 = o0.add(dout);
                store_acc(o1, c10, add);
                store_acc(o1.add(4), c11, add);
                let o2 = o1.add(dout);
                store_acc(o2, c20, add);
                store_acc(o2.add(4), c21, add);
                let o3 = o2.add(dout);
                store_acc(o3, c30, add);
                store_acc(o3.add(4), c31, add);
            }
            t += 4;
        }
        while t + 2 <= n {
            unsafe {
                let x0 = x_ptr.add(t * din);
                let x1 = x0.add(din);
                let mut c00 = f32x4_splat(0.0);
                let mut c01 = f32x4_splat(0.0);
                let mut c10 = f32x4_splat(0.0);
                let mut c11 = f32x4_splat(0.0);
                let mut wi = wp;
                for i in 0..din {
                    let w0 = v128_load(wi as *const v128);
                    let w1 = v128_load(wi.add(4) as *const v128);
                    wi = wi.add(8);
                    let v0 = v128_load32_splat(x0.add(i) as *const u32);
                    c00 = f32x4_add(c00, f32x4_mul(v0, w0));
                    c01 = f32x4_add(c01, f32x4_mul(v0, w1));
                    let v1 = v128_load32_splat(x1.add(i) as *const u32);
                    c10 = f32x4_add(c10, f32x4_mul(v1, w0));
                    c11 = f32x4_add(c11, f32x4_mul(v1, w1));
                }
                let o0 = o_ptr.add(t * dout + j);
                store_acc(o0, c00, add);
                store_acc(o0.add(4), c01, add);
                let o1 = o0.add(dout);
                store_acc(o1, c10, add);
                store_acc(o1.add(4), c11, add);
            }
            t += 2;
        }
        if t < n {
            unsafe {
                let x0 = x_ptr.add(t * din);
                let mut c00 = f32x4_splat(0.0);
                let mut c01 = f32x4_splat(0.0);
                let mut wi = wp;
                for i in 0..din {
                    let w0 = v128_load(wi as *const v128);
                    let w1 = v128_load(wi.add(4) as *const v128);
                    wi = wi.add(8);
                    let v0 = v128_load32_splat(x0.add(i) as *const u32);
                    c00 = f32x4_add(c00, f32x4_mul(v0, w0));
                    c01 = f32x4_add(c01, f32x4_mul(v0, w1));
                }
                let o0 = o_ptr.add(t * dout + j);
                store_acc(o0, c00, add);
                store_acc(o0.add(4), c01, add);
            }
        }
        j += 8;
    }

    if j + 4 <= dout {
        let wp = unsafe { w_ptr.add(j * din) };
        let mut t = 0;
        while t + 4 <= n {
            unsafe {
                let x0 = x_ptr.add(t * din);
                let x1 = x0.add(din);
                let x2 = x1.add(din);
                let x3 = x2.add(din);
                let mut c0 = f32x4_splat(0.0);
                let mut c1 = f32x4_splat(0.0);
                let mut c2 = f32x4_splat(0.0);
                let mut c3 = f32x4_splat(0.0);
                let mut wi = wp;
                for i in 0..din {
                    let w0 = v128_load(wi as *const v128);
                    wi = wi.add(4);
                    c0 = f32x4_add(c0, f32x4_mul(v128_load32_splat(x0.add(i) as *const u32), w0));
                    c1 = f32x4_add(c1, f32x4_mul(v128_load32_splat(x1.add(i) as *const u32), w0));
                    c2 = f32x4_add(c2, f32x4_mul(v128_load32_splat(x2.add(i) as *const u32), w0));
                    c3 = f32x4_add(c3, f32x4_mul(v128_load32_splat(x3.add(i) as *const u32), w0));
                }
                let o0 = o_ptr.add(t * dout + j);
                store_acc(o0, c0, add);
                store_acc(o0.add(dout), c1, add);
                store_acc(o0.add(2 * dout), c2, add);
                store_acc(o0.add(3 * dout), c3, add);
            }
            t += 4;
        }
        while t < n {
            unsafe {
                let x0 = x_ptr.add(t * din);
                let mut c0 = f32x4_splat(0.0);
                let mut wi = wp;
                for i in 0..din {
                    let w0 = v128_load(wi as *const v128);
                    wi = wi.add(4);
                    c0 = f32x4_add(c0, f32x4_mul(v128_load32_splat(x0.add(i) as *const u32), w0));
                }
                store_acc(o_ptr.add(t * dout + j), c0, add);
            }
            t += 1;
        }
        j += 4;
    }

    while j < dout {
        let wp = &w.data[j * din..(j + 1) * din];
        for t in 0..n {
            let xr = &x[t * din..(t + 1) * din];
            let mut s = 0.0_f32;
            for i in 0..din {
                s += xr[i] * wp[i];
            }
            let o = t * dout + j;
            if add {
                out[o] += s;
            } else {
                out[o] = s;
            }
        }
        j += 1;
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn linear(x: &[f32], n: usize, w: &PackedMat, out: &mut [f32], add: bool) {
    let din = w.din;
    let dout = w.dout;
    let mut j = 0;
    while j + 8 <= dout {
        let wp = &w.data[j * din..(j + 8) * din];
        for t in 0..n {
            let xr = &x[t * din..(t + 1) * din];
            let mut acc = [0.0_f32; 8];
            for i in 0..din {
                let xv = xr[i];
                let wi = i * 8;
                for lane in 0..8 {
                    acc[lane] += xv * wp[wi + lane];
                }
            }
            let oo = t * dout + j;
            for lane in 0..8 {
                if add { out[oo + lane] += acc[lane]; } else { out[oo + lane] = acc[lane]; }
            }
        }
        j += 8;
    }
    if j + 4 <= dout {
        let wp = &w.data[j * din..(j + 4) * din];
        for t in 0..n {
            let xr = &x[t * din..(t + 1) * din];
            let mut acc = [0.0_f32; 4];
            for i in 0..din {
                let xv = xr[i];
                let wi = i * 4;
                for lane in 0..4 {
                    acc[lane] += xv * wp[wi + lane];
                }
            }
            let oo = t * dout + j;
            for lane in 0..4 {
                if add { out[oo + lane] += acc[lane]; } else { out[oo + lane] = acc[lane]; }
            }
        }
        j += 4;
    }
    while j < dout {
        let wp = &w.data[j * din..(j + 1) * din];
        for t in 0..n {
            let xr = &x[t * din..(t + 1) * din];
            let mut s = 0.0_f32;
            for i in 0..din {
                s += xr[i] * wp[i];
            }
            let oo = t * dout + j;
            if add { out[oo] += s; } else { out[oo] = s; }
        }
        j += 1;
    }
}

// Cody-Waite range reduction with degree-6 Taylor polynomial; max relative error ~2e-7 in f32.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn exp_f32x4(x: v128) -> v128 {
    let min_x = f32x4_splat(-87.3);
    let max_x = f32x4_splat(88.0);
    let valid = f32x4_gt(x, min_x);
    let xc = f32x4_min(f32x4_max(x, min_x), max_x);
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(1.4426950408889634)));
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693145751953125))),
        f32x4_mul(kf, f32x4_splat(1.428606765330187e-6)),
    );
    let mut p = f32x4_splat(1.0 / 720.0);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 120.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 24.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 6.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    let ki = i32x4_add(i32x4_trunc_sat_f32x4(kf), i32x4_splat(127));
    let pow2k = i32x4_shl(ki, 23);
    v128_and(f32x4_mul(p, pow2k), valid)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum_f32x4(v: v128) -> f32 {
    let shuf = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
    let sum = f32x4_add(shuf, i32x4_shuffle::<1, 0, 3, 2>(shuf, shuf));
    f32x4_extract_lane::<0>(sum)
}

fn qkv_rope(
    qkv: &[f32],
    n: usize,
    d: usize,
    heads: usize,
    dh: usize,
    nq: &[f32],
    nk: &[f32],
    cos: &[f32],
    sin: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
) {
    let half = dh / 2;
    let inv_dh = 1.0_f64 / (dh as f64);
    let stride = 3 * d;
    for t in 0..n {
        let cs_row = t * half;
        for hh in 0..heads {
            let qo = t * stride + hh * dh;
            let ko = qo + d;
            let vo = qo + 2 * d;
            let dst = (hh * n + t) * dh;
            let mut sq = 0.0_f64;
            let mut sk = 0.0_f64;
            for e in 0..dh {
                let qv = qkv[qo + e] as f64;
                let kv = qkv[ko + e] as f64;
                sq += qv * qv;
                sk += kv * kv;
            }
            let rq = (1.0_f64 / (sq * inv_dh + 1e-6_f64).sqrt()) as f32;
            let rk = (1.0_f64 / (sk * inv_dh + 1e-6_f64).sqrt()) as f32;

            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let rqv = f32x4_splat(rq);
                let rkv = f32x4_splat(rk);
                let mut e = 0;
                unsafe {
                    while e + 4 <= half {
                        let c = v128_load(cos.as_ptr().add(cs_row + e) as *const v128);
                        let s = v128_load(sin.as_ptr().add(cs_row + e) as *const v128);
                        let q1 = f32x4_mul(
                            f32x4_mul(v128_load(qkv.as_ptr().add(qo + e) as *const v128), rqv),
                            v128_load(nq.as_ptr().add(e) as *const v128),
                        );
                        let q2 = f32x4_mul(
                            f32x4_mul(v128_load(qkv.as_ptr().add(qo + e + half) as *const v128), rqv),
                            v128_load(nq.as_ptr().add(e + half) as *const v128),
                        );
                        let k1 = f32x4_mul(
                            f32x4_mul(v128_load(qkv.as_ptr().add(ko + e) as *const v128), rkv),
                            v128_load(nk.as_ptr().add(e) as *const v128),
                        );
                        let k2 = f32x4_mul(
                            f32x4_mul(v128_load(qkv.as_ptr().add(ko + e + half) as *const v128), rkv),
                            v128_load(nk.as_ptr().add(e + half) as *const v128),
                        );
                        v128_store(q_out.as_mut_ptr().add(dst + e) as *mut v128, f32x4_sub(f32x4_mul(q1, c), f32x4_mul(q2, s)));
                        v128_store(q_out.as_mut_ptr().add(dst + e + half) as *mut v128, f32x4_add(f32x4_mul(q2, c), f32x4_mul(q1, s)));
                        v128_store(k_out.as_mut_ptr().add(dst + e) as *mut v128, f32x4_sub(f32x4_mul(k1, c), f32x4_mul(k2, s)));
                        v128_store(k_out.as_mut_ptr().add(dst + e + half) as *mut v128, f32x4_add(f32x4_mul(k2, c), f32x4_mul(k1, s)));
                        e += 4;
                    }
                }
                while e < half {
                    let c = cos[cs_row + e];
                    let s = sin[cs_row + e];
                    let q1 = qkv[qo + e] * rq * nq[e];
                    let q2 = qkv[qo + e + half] * rq * nq[e + half];
                    let k1 = qkv[ko + e] * rk * nk[e];
                    let k2 = qkv[ko + e + half] * rk * nk[e + half];
                    q_out[dst + e] = q1 * c - q2 * s;
                    q_out[dst + e + half] = q2 * c + q1 * s;
                    k_out[dst + e] = k1 * c - k2 * s;
                    k_out[dst + e + half] = k2 * c + k1 * s;
                    e += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                for e in 0..half {
                    let c = cos[cs_row + e];
                    let s = sin[cs_row + e];
                    let q1 = qkv[qo + e] * rq * nq[e];
                    let q2 = qkv[qo + e + half] * rq * nq[e + half];
                    let k1 = qkv[ko + e] * rk * nk[e];
                    let k2 = qkv[ko + e + half] * rk * nk[e + half];
                    q_out[dst + e] = q1 * c - q2 * s;
                    q_out[dst + e + half] = q2 * c + q1 * s;
                    k_out[dst + e] = k1 * c - k2 * s;
                    k_out[dst + e + half] = k2 * c + k1 * s;
                }
            }
            v_out[dst..dst + dh].copy_from_slice(&qkv[vo..vo + dh]);
        }
    }
}

fn attention(
    ids: &[u32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    d: usize,
    heads: usize,
    dh: usize,
    sc: &mut [f32],
    att: &mut [f32],
) {
    let scale = (1.0_f64 / (dh as f64).sqrt()) as f32;
    for hh in 0..heads {
        let base_h = hh * n * dh;
        for t in 0..n {
            let qo = base_h + t * dh;
            let mut mx = f32::NEG_INFINITY;
            for u in 0..n {
                if ids[u] == 0 {
                    sc[u] = f32::NEG_INFINITY;
                    continue;
                }
                let ko = base_h + u * dh;
                let s = dot_f32(&q[qo..qo + dh], &k[ko..ko + dh]) * scale;
                sc[u] = s;
                if s > mx {
                    mx = s;
                }
            }

            let mut sum;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let mxv = f32x4_splat(mx);
                let mut u = 0;
                unsafe {
                    let sp = sc.as_mut_ptr();
                    while u + 4 <= n {
                        let sv = v128_load(sp.add(u) as *const v128);
                        let ev = exp_f32x4(f32x4_sub(sv, mxv));
                        v128_store(sp.add(u) as *mut v128, ev);
                        u += 4;
                    }
                }
                while u < n {
                    sc[u] = if sc[u] == f32::NEG_INFINITY { 0.0 } else { (sc[u] - mx).exp() };
                    u += 1;
                }
                let mut acc = f32x4_splat(0.0);
                let mut u = 0;
                unsafe {
                    let sp = sc.as_ptr();
                    while u + 4 <= n {
                        acc = f32x4_add(acc, v128_load(sp.add(u) as *const v128));
                        u += 4;
                    }
                }
                sum = hsum_f32x4(acc);
                while u < n {
                    sum += sc[u];
                    u += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                sum = 0.0_f32;
                for u in 0..n {
                    let e = if sc[u] == f32::NEG_INFINITY { 0.0 } else { (sc[u] - mx).exp() };
                    sc[u] = e;
                    sum += e;
                }
            }

            let inv_sum = if sum > 0.0 { 1.0_f32 / sum } else { 0.0_f32 };
            let oo = t * d + hh * dh;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                if dh == 64 {
                    unsafe {
                        let mut a0 = f32x4_splat(0.0);
                        let mut a1 = f32x4_splat(0.0);
                        let mut a2 = f32x4_splat(0.0);
                        let mut a3 = f32x4_splat(0.0);
                        let mut a4 = f32x4_splat(0.0);
                        let mut a5 = f32x4_splat(0.0);
                        let mut a6 = f32x4_splat(0.0);
                        let mut a7 = f32x4_splat(0.0);
                        let mut a8 = f32x4_splat(0.0);
                        let mut a9 = f32x4_splat(0.0);
                        let mut a10 = f32x4_splat(0.0);
                        let mut a11 = f32x4_splat(0.0);
                        let mut a12 = f32x4_splat(0.0);
                        let mut a13 = f32x4_splat(0.0);
                        let mut a14 = f32x4_splat(0.0);
                        let mut a15 = f32x4_splat(0.0);
                        let v_base = v.as_ptr().add(base_h);
                        for u in 0..n {
                            let e = sc[u];
                            if e == 0.0 {
                                continue;
                            }
                            let p = f32x4_splat(e * inv_sum);
                            let vp = v_base.add(u * 64);
                            a0 = f32x4_add(a0, f32x4_mul(p, v128_load(vp as *const v128)));
                            a1 = f32x4_add(a1, f32x4_mul(p, v128_load(vp.add(4) as *const v128)));
                            a2 = f32x4_add(a2, f32x4_mul(p, v128_load(vp.add(8) as *const v128)));
                            a3 = f32x4_add(a3, f32x4_mul(p, v128_load(vp.add(12) as *const v128)));
                            a4 = f32x4_add(a4, f32x4_mul(p, v128_load(vp.add(16) as *const v128)));
                            a5 = f32x4_add(a5, f32x4_mul(p, v128_load(vp.add(20) as *const v128)));
                            a6 = f32x4_add(a6, f32x4_mul(p, v128_load(vp.add(24) as *const v128)));
                            a7 = f32x4_add(a7, f32x4_mul(p, v128_load(vp.add(28) as *const v128)));
                            a8 = f32x4_add(a8, f32x4_mul(p, v128_load(vp.add(32) as *const v128)));
                            a9 = f32x4_add(a9, f32x4_mul(p, v128_load(vp.add(36) as *const v128)));
                            a10 = f32x4_add(a10, f32x4_mul(p, v128_load(vp.add(40) as *const v128)));
                            a11 = f32x4_add(a11, f32x4_mul(p, v128_load(vp.add(44) as *const v128)));
                            a12 = f32x4_add(a12, f32x4_mul(p, v128_load(vp.add(48) as *const v128)));
                            a13 = f32x4_add(a13, f32x4_mul(p, v128_load(vp.add(52) as *const v128)));
                            a14 = f32x4_add(a14, f32x4_mul(p, v128_load(vp.add(56) as *const v128)));
                            a15 = f32x4_add(a15, f32x4_mul(p, v128_load(vp.add(60) as *const v128)));
                        }
                        let op = att.as_mut_ptr().add(oo);
                        v128_store(op as *mut v128, a0);
                        v128_store(op.add(4) as *mut v128, a1);
                        v128_store(op.add(8) as *mut v128, a2);
                        v128_store(op.add(12) as *mut v128, a3);
                        v128_store(op.add(16) as *mut v128, a4);
                        v128_store(op.add(20) as *mut v128, a5);
                        v128_store(op.add(24) as *mut v128, a6);
                        v128_store(op.add(28) as *mut v128, a7);
                        v128_store(op.add(32) as *mut v128, a8);
                        v128_store(op.add(36) as *mut v128, a9);
                        v128_store(op.add(40) as *mut v128, a10);
                        v128_store(op.add(44) as *mut v128, a11);
                        v128_store(op.add(48) as *mut v128, a12);
                        v128_store(op.add(52) as *mut v128, a13);
                        v128_store(op.add(56) as *mut v128, a14);
                        v128_store(op.add(60) as *mut v128, a15);
                    }
                    continue;
                }
            }

            let out_slice = &mut att[oo..oo + dh];
            out_slice.fill(0.0);
            for u in 0..n {
                let e = sc[u];
                if e == 0.0 {
                    continue;
                }
                let p = e * inv_sum;
                let vo = base_h + u * dh;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    let pv = f32x4_splat(p);
                    let mut el = 0;
                    unsafe {
                        let op = out_slice.as_mut_ptr();
                        let vp = v.as_ptr().add(vo);
                        while el + 4 <= dh {
                            let ov = v128_load(op.add(el) as *const v128);
                            let vv = v128_load(vp.add(el) as *const v128);
                            v128_store(op.add(el) as *mut v128, f32x4_add(ov, f32x4_mul(pv, vv)));
                            el += 4;
                        }
                    }
                    while el < dh {
                        out_slice[el] += p * v[vo + el];
                        el += 1;
                    }
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    for el in 0..dh {
                        out_slice[el] += p * v[vo + el];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0;
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 8 <= len {
                s0 = f32x4_add(s0, f32x4_mul(v128_load(ap.add(i) as *const v128), v128_load(bp.add(i) as *const v128)));
                s1 = f32x4_add(s1, f32x4_mul(v128_load(ap.add(i + 4) as *const v128), v128_load(bp.add(i + 4) as *const v128)));
                i += 8;
            }
            while i + 4 <= len {
                s0 = f32x4_add(s0, f32x4_mul(v128_load(ap.add(i) as *const v128), v128_load(bp.add(i) as *const v128)));
                i += 4;
            }
        }
        let mut s = hsum_f32x4(f32x4_add(s0, s1));
        while i < len {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = 0.0_f32;
        for i in 0..len {
            s += a[i] * b[i];
        }
        s
    }
}

fn swiglu(up: &[f32], n: usize, ff: usize, z: &mut [f32]) {
    let stride = 2 * ff;
    for t in 0..n {
        let up_x = &up[t * stride..t * stride + ff];
        let up_y = &up[t * stride + ff..t * stride + stride];
        let zt = &mut z[t * ff..t * ff + ff];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let one = f32x4_splat(1.0);
            let mut e = 0;
            unsafe {
                let xp = up_x.as_ptr();
                let yp = up_y.as_ptr();
                let zp = zt.as_mut_ptr();
                while e + 4 <= ff {
                    let xv = v128_load(xp.add(e) as *const v128);
                    let yv = v128_load(yp.add(e) as *const v128);
                    let denom = f32x4_add(one, exp_f32x4(f32x4_neg(xv)));
                    let silu = f32x4_div(xv, denom);
                    v128_store(zp.add(e) as *mut v128, f32x4_mul(silu, yv));
                    e += 4;
                }
            }
            while e < ff {
                let x = up_x[e];
                zt[e] = (x / (1.0 + (-x).exp())) * up_y[e];
                e += 1;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for e in 0..ff {
                let x = up_x[e];
                zt[e] = (x / (1.0 + (-x).exp())) * up_y[e];
            }
        }
    }
}

fn softmax_bias(y: &mut [f32], n: usize, classes: usize, bias: &[f32]) {
    for t in 0..n {
        let row = &mut y[t * classes..(t + 1) * classes];
        let mut mx = f64::NEG_INFINITY;
        for j in 0..classes {
            let v = row[j] + bias[j];
            row[j] = v;
            if (v as f64) > mx {
                mx = v as f64;
            }
        }
        let mut s = 0.0_f64;
        for j in 0..classes {
            let e = ((row[j] as f64) - mx).exp();
            row[j] = e as f32;
            s += e;
        }
        for j in 0..classes {
            row[j] = ((row[j] as f64) / s) as f32;
        }
    }
}

impl Model {
    fn forward(&mut self, n: usize) -> Result<*const f32, u32> {
        let d = self.d;
        let ff = self.ff;
        let heads = self.heads;
        let dh = self.dh;
        let k = self.k;
        let classes = self.classes;

        let sc = &mut self.scratch;
        let ids = &sc.ids[..n];
        for &id in ids {
            if (id as usize) >= self.vocab {
                return Err(ERR_BAD_ARG);
            }
        }

        let h_buf = &mut sc.h[..n * d];
        for t in 0..n {
            let emb = &self.x_w[ids[t] as usize * d..(ids[t] as usize + 1) * d];
            let ho = &mut h_buf[t * d..(t + 1) * d];
            for i in 0..d {
                ho[i] = emb[i] + self.g0[i];
            }
        }

        let a_buf = &mut sc.a[..n * d];
        let qkv_buf = &mut sc.qkv[..n * 3 * d];
        let att_buf = &mut sc.att[..n * d];
        let q_buf = &mut sc.q[..n * d];
        let k_buf = &mut sc.k[..n * d];
        let v_buf = &mut sc.v[..n * d];
        let up_buf = &mut sc.up[..n * 2 * ff];
        let z_buf = &mut sc.z[..n * ff];
        let sc_buf = &mut sc.sc[..n];
        let cos_buf = &sc.cos[..n * (dh / 2)];
        let sin_buf = &sc.sin[..n * (dh / 2)];

        for _ in 0..self.loops {
            for layer in &self.layers {
                rms_norm(h_buf, n, d, &layer.n0, a_buf);
                conv_add(a_buf, n, d, &layer.conv_t, k, h_buf);

                rms_norm(h_buf, n, d, &layer.n1, a_buf);
                linear(a_buf, n, &layer.qkv, qkv_buf, false);
                qkv_rope(qkv_buf, n, d, heads, dh, &layer.nq, &layer.nk, cos_buf, sin_buf, q_buf, k_buf, v_buf);
                attention(ids, q_buf, k_buf, v_buf, n, d, heads, dh, sc_buf, att_buf);
                linear(att_buf, n, &layer.out, h_buf, true);

                rms_norm(h_buf, n, d, &layer.n2, a_buf);
                linear(a_buf, n, &layer.up, up_buf, false);
                swiglu(up_buf, n, ff, z_buf);
                linear(z_buf, n, &layer.down, h_buf, true);
            }
        }

        rms_norm(h_buf, n, d, &self.n_w, a_buf);
        let y_buf = &mut sc.probs[..n * classes];
        linear(a_buf, n, &self.y_w, y_buf, false);
        softmax_bias(y_buf, n, classes, &self.y_b);
        Ok(y_buf.as_ptr())
    }
}

// ---- Exported C ABI -----------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn has_simd() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    { 1 }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    { 0 }
}

#[no_mangle]
pub extern "C" fn alloc_bytes(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, IO_ALIGN) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn free_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, IO_ALIGN) {
        unsafe { dealloc(ptr, layout) };
    }
}

#[no_mangle]
pub extern "C" fn model_new(
    d: u32,
    layers: u32,
    heads: u32,
    ff: u32,
    k: u32,
    loops: u32,
    vocab: u32,
    classes: u32,
) -> *mut Model {
    let (d, layers_count, heads, ff, k, loops, vocab, classes) = (
        d as usize,
        layers as usize,
        heads as usize,
        ff as usize,
        k as usize,
        loops as usize,
        vocab as usize,
        classes as usize,
    );
    if d == 0 || layers_count == 0 || heads == 0 || d % heads != 0 || (d / heads) % 2 != 0 || ff == 0 || k == 0 || loops == 0 || vocab == 0 || classes == 0 {
        return std::ptr::null_mut();
    }
    let dh = d / heads;
    let mut layer_vec = Vec::with_capacity(layers_count);
    for _ in 0..layers_count {
        layer_vec.push(Layer::empty());
    }
    Box::into_raw(Box::new(Model {
        d,
        layers_count,
        heads,
        dh,
        ff,
        k,
        loops,
        vocab,
        classes,
        x_w: Vec::new(),
        g0: Vec::new(),
        n_w: Vec::new(),
        y_w: PackedMat::empty(),
        y_b: Vec::new(),
        layers: layer_vec,
        global_mask: 0,
        scratch: Scratch::new(dh),
    }))
}

#[no_mangle]
pub extern "C" fn model_free(m: *mut Model) {
    if !m.is_null() {
        unsafe { drop(Box::from_raw(m)) };
    }
}

#[no_mangle]
pub extern "C" fn model_set_tensor(
    m: *mut Model,
    slot: u32,
    layer_idx: u32,
    kind: u32,
    rows: u32,
    per: u32,
    levels: u32,
    data_ptr: *const u8,
    data_len: u32,
) -> u32 {
    if m.is_null() || (data_len > 0 && data_ptr.is_null()) {
        return ERR_BAD_ARG;
    }
    let model = unsafe { &mut *m };
    let bytes = if data_len == 0 { &[] } else { unsafe { slice::from_raw_parts(data_ptr, data_len as usize) } };
    let (rows, per) = (rows as usize, per as usize);
    let d = model.d;
    let ff = model.ff;
    let dh = model.dh;
    let k = model.k;

    let res: Result<(), u32> = (|| {
        match slot {
            SLOT_X => {
                if rows != model.vocab || per != d {
                    return Err(ERR_BAD_SHAPE);
                }
                let mut buf = vec![0.0_f32; rows * per];
                unpack_flat(kind, rows, per, levels, bytes, &mut buf)?;
                model.x_w = buf;
                model.global_mask |= 1 << 0;
            }
            SLOT_G => {
                if rows < 1 || per != d {
                    return Err(ERR_BAD_SHAPE);
                }
                model.g0 = unpack_row0(kind, rows, per, levels, bytes)?;
                model.global_mask |= 1 << 1;
            }
            SLOT_N => {
                if rows != d || per != 1 {
                    return Err(ERR_BAD_SHAPE);
                }
                let mut buf = vec![0.0_f32; d];
                unpack_flat(kind, rows, per, levels, bytes, &mut buf)?;
                model.n_w = buf;
                model.global_mask |= 1 << 2;
            }
            SLOT_Y_W => {
                if rows != model.classes || per != d {
                    return Err(ERR_BAD_SHAPE);
                }
                model.y_w = unpack_packed_mat(kind, rows, per, levels, bytes)?;
                model.global_mask |= 1 << 3;
            }
            SLOT_Y_B => {
                if rows != model.classes || per != 1 {
                    return Err(ERR_BAD_SHAPE);
                }
                let mut buf = vec![0.0_f32; rows];
                unpack_flat(kind, rows, per, levels, bytes, &mut buf)?;
                model.y_b = buf;
                model.global_mask |= 1 << 4;
            }
            SLOT_L_N0..=SLOT_L_DOWN => {
                let li = layer_idx as usize;
                if li >= model.layers_count {
                    return Err(ERR_BAD_LAYER);
                }
                let layer = &mut model.layers[li];
                match slot {
                    SLOT_L_N0 | SLOT_L_N1 | SLOT_L_N2 => {
                        if rows != d || per != 1 {
                            return Err(ERR_BAD_SHAPE);
                        }
                        let mut buf = vec![0.0_f32; d];
                        unpack_flat(kind, rows, per, levels, bytes, &mut buf)?;
                        if slot == SLOT_L_N0 {
                            layer.n0 = buf;
                            layer.mask |= 1 << 0;
                        } else if slot == SLOT_L_N1 {
                            layer.n1 = buf;
                            layer.mask |= 1 << 1;
                        } else {
                            layer.n2 = buf;
                            layer.mask |= 1 << 2;
                        }
                    }
                    SLOT_L_CONV => {
                        if rows != d || per != k {
                            return Err(ERR_BAD_SHAPE);
                        }
                        let mut raw = vec![0.0_f32; d * k];
                        unpack_flat(kind, rows, per, levels, bytes, &mut raw)?;
                        let mut conv_t = vec![0.0_f32; k * d];
                        for c in 0..d {
                            for j in 0..k {
                                conv_t[j * d + c] = raw[c * k + j];
                            }
                        }
                        layer.conv_t = conv_t;
                        layer.mask |= 1 << 3;
                    }
                    SLOT_L_QKV => {
                        if rows != 3 * d || per != d {
                            return Err(ERR_BAD_SHAPE);
                        }
                        layer.qkv = unpack_packed_mat(kind, rows, per, levels, bytes)?;
                        layer.mask |= 1 << 4;
                    }
                    SLOT_L_OUT => {
                        if rows != d || per != d {
                            return Err(ERR_BAD_SHAPE);
                        }
                        layer.out = unpack_packed_mat(kind, rows, per, levels, bytes)?;
                        layer.mask |= 1 << 5;
                    }
                    SLOT_L_NQ | SLOT_L_NK => {
                        if rows != dh || per != 1 {
                            return Err(ERR_BAD_SHAPE);
                        }
                        let mut buf = vec![0.0_f32; dh];
                        unpack_flat(kind, rows, per, levels, bytes, &mut buf)?;
                        if slot == SLOT_L_NQ {
                            layer.nq = buf;
                            layer.mask |= 1 << 6;
                        } else {
                            layer.nk = buf;
                            layer.mask |= 1 << 7;
                        }
                    }
                    SLOT_L_UP => {
                        if rows != 2 * ff || per != d {
                            return Err(ERR_BAD_SHAPE);
                        }
                        layer.up = unpack_packed_mat(kind, rows, per, levels, bytes)?;
                        layer.mask |= 1 << 8;
                    }
                    SLOT_L_DOWN => {
                        if rows != d || per != ff {
                            return Err(ERR_BAD_SHAPE);
                        }
                        layer.down = unpack_packed_mat(kind, rows, per, levels, bytes)?;
                        layer.mask |= 1 << 9;
                    }
                    _ => return Err(ERR_BAD_SLOT),
                }
            }
            _ => return Err(ERR_BAD_SLOT),
        }
        Ok(())
    })();

    match res {
        Ok(()) => ERR_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub extern "C" fn model_finalize(m: *mut Model) -> u32 {
    if m.is_null() {
        return ERR_BAD_ARG;
    }
    let model = unsafe { &*m };
    if model.global_mask != 0x1f {
        return ERR_MISSING;
    }
    for layer in &model.layers {
        if layer.mask != 0x3ff {
            return ERR_MISSING;
        }
    }
    ERR_OK
}

#[no_mangle]
pub extern "C" fn model_ids_buf(m: *mut Model, n: u32) -> *mut u32 {
    if m.is_null() || n == 0 {
        return std::ptr::null_mut();
    }
    let model = unsafe { &mut *m };
    model.scratch.ensure(n as usize, model.d, model.ff, model.classes);
    model.scratch.ids.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn model_run(m: *mut Model, n: u32) -> *const f32 {
    if m.is_null() || n == 0 {
        return std::ptr::null();
    }
    let model = unsafe { &mut *m };
    if (n as usize) > model.scratch.cap_n {
        return std::ptr::null();
    }
    match model.forward(n as usize) {
        Ok(ptr) => ptr,
        Err(_) => std::ptr::null(),
    }
}
