// ddpm.zig - Denoising Diffusion Probabilistic Models (Ho et al., 2020)
// Pure bare-metal Zig 0.13.0. Zero external dependencies.
//
// Hand-written from dust and sand:
//   - Cache-tiled 4xVEC register-blocked SIMD GEMM (im2col/col2im)
//   - Lock-free multi-threaded mini-batch training via std.Thread.Pool
//   - Branchless IEEE-754 SIMD fast-exp polynomial for SiLU
//   - Exact Ho et al. (2020) U-Net (GroupNorm, SiLU, 2D Self-Attention, EMA)
//   - Native zero-dep loaders for MNIST, Fashion-MNIST (IDX3), & CIFAR-10 (.bin)
//   - Exact Variational Lower Bound Bits/Dim (Eq. 5-7), PSNR, & NN Memorization Audit
//   - Zero-dep .PPM grids, denoising filmstrip, ANSI truecolor, & animated GIF89a
//
// If you are reading this at 3 AM wondering why we didn't just `import torch`:
// because the compiler doesn't need 4 GB of CUDA wheels to multiply floats.
//
// Build & Run (Zig 0.13.0):
//   zig test ddpm.zig
//   zig build-exe ddpm.zig -O ReleaseFast -mcpu=native
//   ./ddpm.exe train --mnist train-images-idx3-ubyte --steps 800 --batch 8
//   ./ddpm.exe train --cifar data_batch_1.bin --class 6 --steps 1000 --batch 8
//   ./ddpm.exe eval  --mnist train-images-idx3-ubyte
//   ./ddpm.exe sample --mnist train-images-idx3-ubyte

const std = @import("std");
const math = std.math;

// Hardware SIMD lane width. AVX2 -> 8, AVX-512 -> 16, NEON -> 4.
const VEC: comptime_int = std.simd.suggestVectorLength(f32) orelse 8;
const Vec = @Vector(VEC, f32);
const IVec = @Vector(VEC, i32);
const UVec = @Vector(VEC, u32);
const ShiftVec = @Vector(VEC, u5);

// ============================================================================
//  1. DETERMINISTIC PRNG (xoshiro256** - libc rand() is a war crime)
// ============================================================================

const Rng = struct {
    s: [4]u64,

    fn seed(val: u64) Rng {
        var x = val;
        var out: [4]u64 = undefined;
        for (&out) |*slot| {
            x +%= 0x9e3779b97f4a7c15;
            var z = x;
            z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
            slot.* = z ^ (z >> 31);
        }
        return .{ .s = out };
    }

    inline fn nextU64(self: *Rng) u64 {
        const res = math.rotl(u64, self.s[1] *% 5, 7) *% 9;
        const t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = math.rotl(u64, self.s[3], 45);
        return res;
    }

    inline fn uniform(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }

    // Box-Muller. Throws away the second sample because RAM is cheap and life is short.
    inline fn randn(self: *Rng) f32 {
        const a = @max(self.uniform(), 1e-7);
        const b = self.uniform();
        return @sqrt(-2.0 * @log(a)) * @cos(6.283185307179586 * b);
    }

    inline fn below(self: *Rng, n: usize) usize {
        return @intCast(self.nextU64() % @as(u64, @intCast(n)));
    }
};

// ============================================================================
//  2. EVIL FAST MATH & REGISTER-BLOCKED SIMD GEMM
// ============================================================================

// Branchless SIMD exp(x) via e^x = 2^k * e^r, degree-5 Taylor on |r| <= ln(2)/2.
// Max relative error ~4.2e-6 on [-20, 20]. What the float?
inline fn evilFastExpVec(x: Vec) Vec {
    const lo: Vec = @splat(-80.0);
    const hi: Vec = @splat(80.0);
    const xc = @min(@max(x, lo), hi);

    const k_f = @round(xc * @as(Vec, @splat(1.4426950408889634)));
    const k: IVec = @intFromFloat(k_f);
    const r = @mulAdd(Vec, k_f, @as(Vec, @splat(-0.6931471805599453)), xc);

    var p: Vec = @splat(0.0083333334);
    p = @mulAdd(Vec, p, r, @as(Vec, @splat(0.041666668)));
    p = @mulAdd(Vec, p, r, @as(Vec, @splat(0.16666667)));
    p = @mulAdd(Vec, p, r, @as(Vec, @splat(0.5)));
    p = @mulAdd(Vec, p, r, @as(Vec, @splat(1.0)));
    p = @mulAdd(Vec, p, r, @as(Vec, @splat(1.0)));

    const shifted = (k + @as(IVec, @splat(127))) << @as(ShiftVec, @splat(23));
    const pow2k: Vec = @bitCast(@as(UVec, @bitCast(shifted)));
    return p * pow2k;
}

inline fn evilFastExpScalar(x: f32) f32 {
    const xc = @min(@max(x, -80.0), 80.0);
    const k_f = @round(xc * 1.4426950408889634);
    const k: i32 = @intFromFloat(k_f);
    const r = @mulAdd(f32, k_f, -0.6931471805599453, xc);
    var p: f32 = 0.0083333334;
    p = @mulAdd(f32, p, r, 0.041666668);
    p = @mulAdd(f32, p, r, 0.16666667);
    p = @mulAdd(f32, p, r, 0.5);
    p = @mulAdd(f32, p, r, 1.0);
    p = @mulAdd(f32, p, r, 1.0);
    const pow2k: f32 = @bitCast(@as(u32, @bitCast((k + 127) << 23)));
    return p * pow2k;
}

// Abramowitz & Stegun 7.1.26 erf(x) approximation (max error 1.5e-7) for exact BPD.
fn erfApprox(x: f64) f64 {
    const sign: f64 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sign * y;
}

inline fn stdNormalCdf(z: f64) f64 {
    return 0.5 * (1.0 + erfApprox(z * 0.7071067811865475));
}

// The workhorse. Cache-tiled, register-blocked SIMD GEMM:
//   C[M x N] = op(A) * op(B) + beta * C
// 4xVEC register micro-kernel for NN; contiguous SIMD dot/axpy for NT and TN.
fn yoloGemm(
    comptime trans_a: bool,
    comptime trans_b: bool,
    M: usize,
    N: usize,
    K: usize,
    A: []const f32,
    B: []const f32,
    C: []f32,
    beta: f32,
) void {
    if (beta == 0.0) {
        @memset(C[0 .. M * N], 0.0);
    } else if (beta != 1.0) {
        for (C[0 .. M * N]) |*v| v.* *= beta;
    }

    if (!trans_a and !trans_b) {
        const KC: usize = 64;
        const NC: usize = 128;
        var k0: usize = 0;
        while (k0 < K) : (k0 += KC) {
            const kend = @min(k0 + KC, K);
            var n0: usize = 0;
            while (n0 < N) : (n0 += NC) {
                const nend = @min(n0 + NC, N);
                var m: usize = 0;
                while (m + 4 <= M) : (m += 4) {
                    var n = n0;
                    while (n + VEC <= nend) : (n += VEC) {
                        var c0: Vec = C[(m + 0) * N + n ..][0..VEC].*;
                        var c1: Vec = C[(m + 1) * N + n ..][0..VEC].*;
                        var c2: Vec = C[(m + 2) * N + n ..][0..VEC].*;
                        var c3: Vec = C[(m + 3) * N + n ..][0..VEC].*;
                        for (k0..kend) |k| {
                            const bv: Vec = B[k * N + n ..][0..VEC].*;
                            c0 = @mulAdd(Vec, @as(Vec, @splat(A[(m + 0) * K + k])), bv, c0);
                            c1 = @mulAdd(Vec, @as(Vec, @splat(A[(m + 1) * K + k])), bv, c1);
                            c2 = @mulAdd(Vec, @as(Vec, @splat(A[(m + 2) * K + k])), bv, c2);
                            c3 = @mulAdd(Vec, @as(Vec, @splat(A[(m + 3) * K + k])), bv, c3);
                        }
                        C[(m + 0) * N + n ..][0..VEC].* = c0;
                        C[(m + 1) * N + n ..][0..VEC].* = c1;
                        C[(m + 2) * N + n ..][0..VEC].* = c2;
                        C[(m + 3) * N + n ..][0..VEC].* = c3;
                    }
                    while (n < nend) : (n += 1) {
                        var s0 = C[(m + 0) * N + n];
                        var s1 = C[(m + 1) * N + n];
                        var s2 = C[(m + 2) * N + n];
                        var s3 = C[(m + 3) * N + n];
                        for (k0..kend) |k| {
                            const bkn = B[k * N + n];
                            s0 = @mulAdd(f32, A[(m + 0) * K + k], bkn, s0);
                            s1 = @mulAdd(f32, A[(m + 1) * K + k], bkn, s1);
                            s2 = @mulAdd(f32, A[(m + 2) * K + k], bkn, s2);
                            s3 = @mulAdd(f32, A[(m + 3) * K + k], bkn, s3);
                        }
                        C[(m + 0) * N + n] = s0;
                        C[(m + 1) * N + n] = s1;
                        C[(m + 2) * N + n] = s2;
                        C[(m + 3) * N + n] = s3;
                    }
                }
                while (m < M) : (m += 1) {
                    var n = n0;
                    while (n + VEC <= nend) : (n += VEC) {
                        var c0: Vec = C[m * N + n ..][0..VEC].*;
                        for (k0..kend) |k| {
                            const bv: Vec = B[k * N + n ..][0..VEC].*;
                            c0 = @mulAdd(Vec, @as(Vec, @splat(A[m * K + k])), bv, c0);
                        }
                        C[m * N + n ..][0..VEC].* = c0;
                    }
                    while (n < nend) : (n += 1) {
                        var s0 = C[m * N + n];
                        for (k0..kend) |k| s0 = @mulAdd(f32, A[m * K + k], B[k * N + n], s0);
                        C[m * N + n] = s0;
                    }
                }
            }
        }
    } else if (!trans_a and trans_b) {
        for (0..M) |m| {
            const a_row = A[m * K ..][0..K];
            for (0..N) |n| {
                const b_row = B[n * K ..][0..K];
                var acc: Vec = @splat(0.0);
                var k: usize = 0;
                while (k + VEC <= K) : (k += VEC) {
                    const av: Vec = a_row[k..][0..VEC].*;
                    const bv: Vec = b_row[k..][0..VEC].*;
                    acc = @mulAdd(Vec, av, bv, acc);
                }
                var sum = @reduce(.Add, acc);
                while (k < K) : (k += 1) sum = @mulAdd(f32, a_row[k], b_row[k], sum);
                C[m * N + n] += sum;
            }
        }
    } else if (trans_a and !trans_b) {
        for (0..K) |k| {
            const a_row = A[k * M ..][0..M];
            const b_row = B[k * N ..][0..N];
            for (0..M) |m| {
                const akm: Vec = @splat(a_row[m]);
                const c_row = C[m * N ..][0..N];
                var n: usize = 0;
                while (n + VEC <= N) : (n += VEC) {
                    const bv: Vec = b_row[n..][0..VEC].*;
                    const cv: Vec = c_row[n..][0..VEC].*;
                    c_row[n..][0..VEC].* = @mulAdd(Vec, akm, bv, cv);
                }
                while (n < N) : (n += 1) c_row[n] = @mulAdd(f32, a_row[m], b_row[n], c_row[n]);
            }
        }
    } else {
        @compileError("trans_a and trans_b together: nobody asked for this");
    }
}

// ============================================================================
//  3. DIFFERENTIABLE PRIMITIVES (EXACT FORWARD + EXACT BACKWARD)
// ============================================================================

fn siluFwd(x: []const f32, y: []f32) void {
    const n = x.len;
    const one: Vec = @splat(1.0);
    var i: usize = 0;
    while (i + VEC <= n) : (i += VEC) {
        const xv: Vec = x[i..][0..VEC].*;
        const sig = one / (one + evilFastExpVec(-xv));
        y[i..][0..VEC].* = xv * sig;
    }
    while (i < n) : (i += 1) {
        const sig = 1.0 / (1.0 + evilFastExpScalar(-x[i]));
        y[i] = x[i] * sig;
    }
}

fn siluBwdAcc(x: []const f32, dy: []const f32, dx: []f32) void {
    const n = x.len;
    const one: Vec = @splat(1.0);
    var i: usize = 0;
    while (i + VEC <= n) : (i += VEC) {
        const xv: Vec = x[i..][0..VEC].*;
        const dyv: Vec = dy[i..][0..VEC].*;
        const dxv: Vec = dx[i..][0..VEC].*;
        const sig = one / (one + evilFastExpVec(-xv));
        const d = sig * (one + xv * (one - sig));
        dx[i..][0..VEC].* = @mulAdd(Vec, dyv, d, dxv);
    }
    while (i < n) : (i += 1) {
        const sig = 1.0 / (1.0 + evilFastExpScalar(-x[i]));
        dx[i] += dy[i] * sig * (1.0 + x[i] * (1.0 - sig));
    }
}

fn groupNormFwd(
    x: []const f32,
    gamma: []const f32,
    beta: []const f32,
    y: []f32,
    C: usize,
    HW: usize,
    G: usize,
) void {
    const cpg = C / G;
    const gs: f32 = @floatFromInt(cpg * HW);
    for (0..G) |g| {
        const c0 = g * cpg;
        const g_slice = x[c0 * HW .. (c0 + cpg) * HW];

        var sum_v: Vec = @splat(0.0);
        var idx: usize = 0;
        while (idx + VEC <= g_slice.len) : (idx += VEC) sum_v += g_slice[idx..][0..VEC].*;
        var mean = @reduce(.Add, sum_v);
        while (idx < g_slice.len) : (idx += 1) mean += g_slice[idx];
        mean /= gs;

        const mean_v: Vec = @splat(mean);
        var var_v: Vec = @splat(0.0);
        idx = 0;
        while (idx + VEC <= g_slice.len) : (idx += VEC) {
            const dv = g_slice[idx..][0..VEC].* - mean_v;
            var_v = @mulAdd(Vec, dv, dv, var_v);
        }
        var variance = @reduce(.Add, var_v);
        while (idx < g_slice.len) : (idx += 1) {
            const d = g_slice[idx] - mean;
            variance += d * d;
        }
        const rstd = 1.0 / @sqrt(variance / gs + 1e-5);

        for (c0..c0 + cpg) |c| {
            const scale = gamma[c] * rstd;
            const shift = beta[c] - mean * scale;
            const sc_v: Vec = @splat(scale);
            const sh_v: Vec = @splat(shift);
            const src = x[c * HW ..][0..HW];
            const dst = y[c * HW ..][0..HW];
            var p: usize = 0;
            while (p + VEC <= HW) : (p += VEC) {
                dst[p..][0..VEC].* = @mulAdd(Vec, src[p..][0..VEC].*, sc_v, sh_v);
            }
            while (p < HW) : (p += 1) dst[p] = @mulAdd(f32, src[p], scale, shift);
        }
    }
}

fn groupNormBwdAcc(
    x: []const f32,
    gamma: []const f32,
    dy: []const f32,
    dx: []f32,
    dgamma: []f32,
    dbeta: []f32,
    C: usize,
    HW: usize,
    G: usize,
) void {
    const cpg = C / G;
    const gs: f32 = @floatFromInt(cpg * HW);
    const inv_gs = 1.0 / gs;

    for (0..G) |g| {
        const c0 = g * cpg;
        const g_slice = x[c0 * HW .. (c0 + cpg) * HW];

        var mean: f32 = 0.0;
        for (g_slice) |v| mean += v;
        mean *= inv_gs;

        var variance: f32 = 0.0;
        for (g_slice) |v| {
            const d = v - mean;
            variance += d * d;
        }
        const rstd = 1.0 / @sqrt(variance * inv_gs + 1e-5);

        var s1: f32 = 0.0;
        var s2: f32 = 0.0;
        for (c0..c0 + cpg) |c| {
            const gc = gamma[c];
            var dg: f32 = 0.0;
            var db: f32 = 0.0;
            const xr = x[c * HW ..][0..HW];
            const dyr = dy[c * HW ..][0..HW];
            for (0..HW) |p| {
                const xhat = (xr[p] - mean) * rstd;
                const dyg = dyr[p] * gc;
                dg += dyr[p] * xhat;
                db += dyr[p];
                s1 += dyg;
                s2 += dyg * xhat;
            }
            dgamma[c] += dg;
            dbeta[c] += db;
        }

        const m1 = s1 * inv_gs;
        const m2 = s2 * inv_gs;
        for (c0..c0 + cpg) |c| {
            const gc = gamma[c];
            const xr = x[c * HW ..][0..HW];
            const dyr = dy[c * HW ..][0..HW];
            const dxr = dx[c * HW ..][0..HW];
            for (0..HW) |p| {
                const xhat = (xr[p] - mean) * rstd;
                dxr[p] += rstd * (dyr[p] * gc - m1 - xhat * m2);
            }
        }
    }
}

fn im2col(
    x: []const f32,
    col: []f32,
    C_in: usize,
    H: usize,
    W: usize,
    k: usize,
    stride: usize,
    pad: usize,
) void {
    const H_out = (H + 2 * pad - k) / stride + 1;
    const W_out = (W + 2 * pad - k) / stride + 1;
    const HW_out = H_out * W_out;

    for (0..C_in) |c| {
        for (0..k) |kh| {
            for (0..k) |kw| {
                const col_row = (c * k * k + kh * k + kw) * HW_out;
                for (0..H_out) |oh| {
                    const ih_i: isize = @as(isize, @intCast(oh * stride + kh)) - @as(isize, @intCast(pad));
                    if (ih_i < 0 or ih_i >= @as(isize, @intCast(H))) {
                        @memset(col[col_row + oh * W_out ..][0..W_out], 0.0);
                        continue;
                    }
                    const ih: usize = @intCast(ih_i);
                    const src_row = x[(c * H + ih) * W ..][0..W];
                    for (0..W_out) |ow| {
                        const iw_i: isize = @as(isize, @intCast(ow * stride + kw)) - @as(isize, @intCast(pad));
                        col[col_row + oh * W_out + ow] = if (iw_i >= 0 and iw_i < @as(isize, @intCast(W)))
                            src_row[@intCast(iw_i)]
                        else
                            0.0;
                    }
                }
            }
        }
    }
}

fn col2imAcc(
    col: []const f32,
    dx: []f32,
    C_in: usize,
    H: usize,
    W: usize,
    k: usize,
    stride: usize,
    pad: usize,
) void {
    const H_out = (H + 2 * pad - k) / stride + 1;
    const W_out = (W + 2 * pad - k) / stride + 1;
    const HW_out = H_out * W_out;

    for (0..C_in) |c| {
        for (0..k) |kh| {
            for (0..k) |kw| {
                const col_row = (c * k * k + kh * k + kw) * HW_out;
                for (0..H_out) |oh| {
                    const ih_i: isize = @as(isize, @intCast(oh * stride + kh)) - @as(isize, @intCast(pad));
                    if (ih_i < 0 or ih_i >= @as(isize, @intCast(H))) continue;
                    const ih: usize = @intCast(ih_i);
                    const dst_row = dx[(c * H + ih) * W ..][0..W];
                    for (0..W_out) |ow| {
                        const iw_i: isize = @as(isize, @intCast(ow * stride + kw)) - @as(isize, @intCast(pad));
                        if (iw_i < 0 or iw_i >= @as(isize, @intCast(W))) continue;
                        dst_row[@intCast(iw_i)] += col[col_row + oh * W_out + ow];
                    }
                }
            }
        }
    }
}

fn conv2dFwd(
    x: []const f32,
    w: []const f32,
    b: []const f32,
    y: []f32,
    col: []f32,
    C_in: usize,
    C_out: usize,
    H: usize,
    W: usize,
    k: usize,
    stride: usize,
    pad: usize,
) void {
    const H_out = (H + 2 * pad - k) / stride + 1;
    const W_out = (W + 2 * pad - k) / stride + 1;
    const HW_out = H_out * W_out;
    const K_dim = C_in * k * k;

    if (k == 1 and stride == 1 and pad == 0) {
        yoloGemm(false, false, C_out, HW_out, C_in, w, x, y, 0.0);
    } else {
        im2col(x, col, C_in, H, W, k, stride, pad);
        yoloGemm(false, false, C_out, HW_out, K_dim, w, col, y, 0.0);
    }
    for (0..C_out) |co| {
        const bv: Vec = @splat(b[co]);
        const row = y[co * HW_out ..][0..HW_out];
        var p: usize = 0;
        while (p + VEC <= HW_out) : (p += VEC) {
            const rv: Vec = row[p..][0..VEC].*;
            row[p..][0..VEC].* = rv + bv;
        }
        while (p < HW_out) : (p += 1) row[p] += b[co];
    }
}

fn conv2dBwdAcc(
    x: []const f32,
    w: []const f32,
    dy: []const f32,
    dx: []f32,
    dw: []f32,
    db: []f32,
    col: []f32,
    dcol: []f32,
    C_in: usize,
    C_out: usize,
    H: usize,
    W: usize,
    k: usize,
    stride: usize,
    pad: usize,
) void {
    const H_out = (H + 2 * pad - k) / stride + 1;
    const W_out = (W + 2 * pad - k) / stride + 1;
    const HW_out = H_out * W_out;
    const K_dim = C_in * k * k;

    for (0..C_out) |co| {
        var s: f32 = 0.0;
        for (dy[co * HW_out ..][0..HW_out]) |v| s += v;
        db[co] += s;
    }

    if (k == 1 and stride == 1 and pad == 0) {
        yoloGemm(false, true, C_out, C_in, HW_out, dy, x, dw, 1.0);
        yoloGemm(true, false, C_in, HW_out, C_out, w, dy, dx, 1.0);
    } else {
        im2col(x, col, C_in, H, W, k, stride, pad);
        yoloGemm(false, true, C_out, K_dim, HW_out, dy, col, dw, 1.0);
        yoloGemm(true, false, K_dim, HW_out, C_out, w, dy, dcol, 0.0);
        col2imAcc(dcol, dx, C_in, H, W, k, stride, pad);
    }
}

fn linearFwd(x: []const f32, w: []const f32, b: []const f32, y: []f32, in_d: usize, out_d: usize) void {
    yoloGemm(false, false, out_d, 1, in_d, w, x, y, 0.0);
    for (0..out_d) |i| y[i] += b[i];
}

fn linearBwdAcc(
    x: []const f32,
    w: []const f32,
    dy: []const f32,
    dx: []f32,
    dw: []f32,
    db: []f32,
    in_d: usize,
    out_d: usize,
) void {
    for (0..out_d) |i| db[i] += dy[i];
    yoloGemm(false, true, out_d, in_d, 1, dy, x, dw, 1.0);
    yoloGemm(true, false, in_d, 1, out_d, w, dy, dx, 1.0);
}

fn upsample2xFwd(x: []const f32, y: []f32, C: usize, H: usize, W: usize) void {
    const H2 = H * 2;
    const W2 = W * 2;
    for (0..C) |c| {
        for (0..H) |h| {
            for (0..W) |w| {
                const v = x[(c * H + h) * W + w];
                const oh = h * 2;
                const ow = w * 2;
                y[(c * H2 + oh) * W2 + ow] = v;
                y[(c * H2 + oh) * W2 + ow + 1] = v;
                y[(c * H2 + oh + 1) * W2 + ow] = v;
                y[(c * H2 + oh + 1) * W2 + ow + 1] = v;
            }
        }
    }
}

fn upsample2xBwdAcc(dy: []const f32, dx: []f32, C: usize, H: usize, W: usize) void {
    const H2 = H * 2;
    const W2 = W * 2;
    for (0..C) |c| {
        for (0..H) |h| {
            for (0..W) |w| {
                const oh = h * 2;
                const ow = w * 2;
                dx[(c * H + h) * W + w] +=
                    dy[(c * H2 + oh) * W2 + ow] +
                    dy[(c * H2 + oh) * W2 + ow + 1] +
                    dy[(c * H2 + oh + 1) * W2 + ow] +
                    dy[(c * H2 + oh + 1) * W2 + ow + 1];
            }
        }
    }
}

fn softmaxRow(row: []f32) void {
    var mx = row[0];
    for (row[1..]) |v| if (v > mx) {
        mx = v;
    };
    var sum: f32 = 0.0;
    for (row) |*v| {
        v.* = @exp(v.* - mx);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (row) |*v| v.* *= inv;
}

// ============================================================================
//  4. HO ET AL. (2020) NOISE SCHEDULE & TIMESTEP EMBEDDING
// ============================================================================

const Schedule = struct {
    T: usize,
    beta: []f32,
    alpha: []f32,
    alpha_bar: []f32,
    sqrt_alpha_bar: []f32,
    sqrt_one_minus_alpha_bar: []f32,
    recip_sqrt_alpha: []f32,
    posterior_var: []f32,
    posterior_std: []f32,
    post_mean_c1: []f32,
    post_mean_c2: []f32,

    fn init(alloc: std.mem.Allocator, T: usize) !Schedule {
        const beta = try alloc.alloc(f32, T);
        const alpha = try alloc.alloc(f32, T);
        const alpha_bar = try alloc.alloc(f32, T);
        const sab = try alloc.alloc(f32, T);
        const somab = try alloc.alloc(f32, T);
        const rsa = try alloc.alloc(f32, T);
        const pvar = try alloc.alloc(f32, T);
        const pstd = try alloc.alloc(f32, T);
        const pmc1 = try alloc.alloc(f32, T);
        const pmc2 = try alloc.alloc(f32, T);

        // Ho et al. Section 4: linear beta schedule from 1e-4 to 0.02
        const b_start: f64 = 1e-4;
        const b_end: f64 = 0.02;
        var ab_prod: f64 = 1.0;

        for (0..T) |t| {
            const frac: f64 = if (T > 1) @as(f64, @floatFromInt(t)) / @as(f64, @floatFromInt(T - 1)) else 0.0;
            const bt = b_start + frac * (b_end - b_start);
            const at = 1.0 - bt;
            const ab_prev = ab_prod;
            ab_prod *= at;

            beta[t] = @floatCast(bt);
            alpha[t] = @floatCast(at);
            alpha_bar[t] = @floatCast(ab_prod);
            sab[t] = @floatCast(@sqrt(ab_prod));
            somab[t] = @floatCast(@sqrt(1.0 - ab_prod));
            rsa[t] = @floatCast(1.0 / @sqrt(at));

            // Eq. 7 posterior q(x_{t-1} | x_t, x_0)
            const bt_tilde = if (t == 0) 0.0 else bt * (1.0 - ab_prev) / (1.0 - ab_prod);
            pvar[t] = @floatCast(bt_tilde);
            pstd[t] = @floatCast(@sqrt(bt_tilde));
            pmc1[t] = @floatCast(if (t == 0) 1.0 else bt * @sqrt(ab_prev) / (1.0 - ab_prod));
            pmc2[t] = @floatCast(if (t == 0) 0.0 else (1.0 - ab_prev) * @sqrt(at) / (1.0 - ab_prod));
        }

        return .{
            .T = T,
            .beta = beta,
            .alpha = alpha,
            .alpha_bar = alpha_bar,
            .sqrt_alpha_bar = sab,
            .sqrt_one_minus_alpha_bar = somab,
            .recip_sqrt_alpha = rsa,
            .posterior_var = pvar,
            .posterior_std = pstd,
            .post_mean_c1 = pmc1,
            .post_mean_c2 = pmc2,
        };
    }

    fn deinit(self: *Schedule, alloc: std.mem.Allocator) void {
        alloc.free(self.beta);
        alloc.free(self.alpha);
        alloc.free(self.alpha_bar);
        alloc.free(self.sqrt_alpha_bar);
        alloc.free(self.sqrt_one_minus_alpha_bar);
        alloc.free(self.recip_sqrt_alpha);
        alloc.free(self.posterior_var);
        alloc.free(self.posterior_std);
        alloc.free(self.post_mean_c1);
        alloc.free(self.post_mean_c2);
    }
};

fn sinusoidalTimeEmb(t: usize, out: []f32) void {
    const half = out.len / 2;
    const tf: f32 = @floatFromInt(t);
    const log_10000: f32 = @log(@as(f32, 10000.0));
    const denom: f32 = @floatFromInt(@max(half - 1, 1));
    for (0..half) |i| {
        const freq = @exp(-log_10000 * @as(f32, @floatFromInt(i)) / denom);
        const angle = tf * freq;
        out[i] = @sin(angle);
        out[half + i] = @cos(angle);
    }
}

// Eq. 4: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
fn slapNoiseOnIt(x0: []const f32, eps: []const f32, xt: []f32, sched: *const Schedule, t: usize) void {
    const a: Vec = @splat(sched.sqrt_alpha_bar[t]);
    const b: Vec = @splat(sched.sqrt_one_minus_alpha_bar[t]);
    var i: usize = 0;
    while (i + VEC <= x0.len) : (i += VEC) {
        const x0v: Vec = x0[i..][0..VEC].*;
        const ev: Vec = eps[i..][0..VEC].*;
        xt[i..][0..VEC].* = @mulAdd(Vec, a, x0v, b * ev);
    }
    while (i < x0.len) : (i += 1) {
        xt[i] = sched.sqrt_alpha_bar[t] * x0[i] + sched.sqrt_one_minus_alpha_bar[t] * eps[i];
    }
}

// ============================================================================
//  5. U-NET ARCHITECTURE: SHARED WEIGHTS (Model) + PER-THREAD WORKER (Worker)
// ============================================================================

const Cfg = struct {
    H: usize = 28,
    W: usize = 28,
    C_in: usize = 1,
    C_base: usize = 24,
    groups: usize = 4,
    T: usize = 1000,

    fn validate(self: Cfg) void {
        std.debug.assert(self.H % 4 == 0 and self.W % 4 == 0);
        std.debug.assert(self.C_base % self.groups == 0);
        std.debug.assert(self.C_base >= 4);
    }
    fn tDim(self: Cfg) usize {
        return self.C_base * 4;
    }
    fn imgLen(self: Cfg) usize {
        return self.C_in * self.H * self.W;
    }
};

const ConvP = struct { w: []f32 = &.{}, b: []f32 = &.{} };
const GnP = struct { g: []f32 = &.{}, b: []f32 = &.{} };
const LinP = struct { w: []f32 = &.{}, b: []f32 = &.{} };

const ResP = struct {
    gn1: GnP = .{},
    c1: ConvP = .{},
    tproj: LinP = .{},
    gn2: GnP = .{},
    c2: ConvP = .{},
    skip: ConvP = .{},
    has_skip: bool = false,
};

const AttnP = struct {
    gn: GnP = .{},
    qkv: ConvP = .{},
    out: ConvP = .{},
};

const Params = struct {
    t_fc1: LinP = .{},
    t_fc2: LinP = .{},
    stem: ConvP = .{},
    enc1: ResP = .{},
    down1: ConvP = .{},
    enc2: ResP = .{},
    down2: ConvP = .{},
    mid1: ResP = .{},
    mid_attn: AttnP = .{},
    mid2: ResP = .{},
    up2: ConvP = .{},
    dec2: ResP = .{},
    up1: ConvP = .{},
    dec1: ResP = .{},
    head_gn: GnP = .{},
    head_c: ConvP = .{},
};

fn carveTheSlab(c: Cfg, base: ?[]f32, p: ?*Params) usize {
    var off: usize = 0;
    const S = struct {
        fn take(o: *usize, b: ?[]f32, n: usize) []f32 {
            const start = o.*;
            o.* += n;
            return if (b) |buf| buf[start .. start + n] else &.{};
        }
        fn conv(o: *usize, b: ?[]f32, cp: ?*ConvP, ci: usize, co: usize, k: usize) void {
            const w = take(o, b, co * ci * k * k);
            const bias = take(o, b, co);
            if (cp) |dst| dst.* = .{ .w = w, .b = bias };
        }
        fn gn(o: *usize, b: ?[]f32, gp: ?*GnP, ch: usize) void {
            const g = take(o, b, ch);
            const beta = take(o, b, ch);
            if (gp) |dst| dst.* = .{ .g = g, .b = beta };
        }
        fn lin(o: *usize, b: ?[]f32, lp: ?*LinP, ci: usize, co: usize) void {
            const w = take(o, b, co * ci);
            const bias = take(o, b, co);
            if (lp) |dst| dst.* = .{ .w = w, .b = bias };
        }
        fn res(o: *usize, b: ?[]f32, rp: ?*ResP, ci: usize, co: usize, td: usize) void {
            gn(o, b, if (rp) |r| &r.gn1 else null, ci);
            conv(o, b, if (rp) |r| &r.c1 else null, ci, co, 3);
            lin(o, b, if (rp) |r| &r.tproj else null, td, co);
            gn(o, b, if (rp) |r| &r.gn2 else null, co);
            conv(o, b, if (rp) |r| &r.c2 else null, co, co, 3);
            if (ci != co) {
                conv(o, b, if (rp) |r| &r.skip else null, ci, co, 1);
                if (rp) |r| r.has_skip = true;
            } else {
                if (rp) |r| r.has_skip = false;
            }
        }
        fn attn(o: *usize, b: ?[]f32, ap: ?*AttnP, ch: usize) void {
            gn(o, b, if (ap) |a| &a.gn else null, ch);
            conv(o, b, if (ap) |a| &a.qkv else null, ch, 3 * ch, 1);
            conv(o, b, if (ap) |a| &a.out else null, ch, ch, 1);
        }
    };

    const C = c.C_base;
    const C2 = C * 2;
    const td = c.tDim();

    S.lin(&off, base, if (p) |x| &x.t_fc1 else null, C, td);
    S.lin(&off, base, if (p) |x| &x.t_fc2 else null, td, td);
    S.conv(&off, base, if (p) |x| &x.stem else null, c.C_in, C, 3);
    S.res(&off, base, if (p) |x| &x.enc1 else null, C, C, td);
    S.conv(&off, base, if (p) |x| &x.down1 else null, C, C, 3);
    S.res(&off, base, if (p) |x| &x.enc2 else null, C, C2, td);
    S.conv(&off, base, if (p) |x| &x.down2 else null, C2, C2, 3);
    S.res(&off, base, if (p) |x| &x.mid1 else null, C2, C2, td);
    S.attn(&off, base, if (p) |x| &x.mid_attn else null, C2);
    S.res(&off, base, if (p) |x| &x.mid2 else null, C2, C2, td);
    S.conv(&off, base, if (p) |x| &x.up2 else null, C2, C2, 3);
    S.res(&off, base, if (p) |x| &x.dec2 else null, C2 * 2, C2, td);
    S.conv(&off, base, if (p) |x| &x.up1 else null, C2, C, 3);
    S.res(&off, base, if (p) |x| &x.dec1 else null, C * 2, C, td);
    S.gn(&off, base, if (p) |x| &x.head_gn else null, C);
    S.conv(&off, base, if (p) |x| &x.head_c else null, C, c.C_in, 3);

    return off;
}

const ResAct = struct {
    gn1: []f32 = &.{},
    s1: []f32 = &.{},
    c1: []f32 = &.{},
    t_silu: []f32 = &.{},
    t_proj: []f32 = &.{},
    h2t: []f32 = &.{},
    gn2: []f32 = &.{},
    s2: []f32 = &.{},
    c2: []f32 = &.{},
    out: []f32 = &.{},
};

const AttnAct = struct {
    gn: []f32 = &.{},
    qkv: []f32 = &.{},
    probs: []f32 = &.{},
    att: []f32 = &.{},
    proj: []f32 = &.{},
    out: []f32 = &.{},
};

// Per-thread scratch + gradient accumulator. Zero lock contention, zero false sharing.
const Worker = struct {
    cfg: Cfg,
    act_slab: []align(64) f32,
    grad_slab: []align(64) f32,
    g: Params,
    rng: Rng,
    loss_acc: f32 = 0.0,

    // Forward activations
    t_sin: []f32 = &.{},
    t_h1: []f32 = &.{},
    t_s1: []f32 = &.{},
    t_emb: []f32 = &.{},
    stem_out: []f32 = &.{},
    enc1_a: ResAct = .{},
    down1_out: []f32 = &.{},
    enc2_a: ResAct = .{},
    down2_out: []f32 = &.{},
    mid1_a: ResAct = .{},
    attn_a: AttnAct = .{},
    mid2_a: ResAct = .{},
    up2_nn: []f32 = &.{},
    up2_out: []f32 = &.{},
    cat2: []f32 = &.{},
    dec2_a: ResAct = .{},
    up1_nn: []f32 = &.{},
    up1_out: []f32 = &.{},
    cat1: []f32 = &.{},
    dec1_a: ResAct = .{},
    head_gn_out: []f32 = &.{},
    head_s_out: []f32 = &.{},
    pred_eps: []f32 = &.{},

    // Reusable scratch buffers
    col_buf: []f32 = &.{},
    dcol_buf: []f32 = &.{},
    d_buf_a: []f32 = &.{},
    d_buf_b: []f32 = &.{},
    d_skip1: []f32 = &.{},
    d_skip2: []f32 = &.{},
    d_t_emb: []f32 = &.{},
    d_t_tmp: []f32 = &.{},
    d_res_tmp1: []f32 = &.{},
    d_res_tmp2: []f32 = &.{},
    d_attn_qkv: []f32 = &.{},
    d_attn_att: []f32 = &.{},
    d_attn_row: []f32 = &.{},
    eps_buf: []f32 = &.{},
    xt_buf: []f32 = &.{},

    fn init(alloc: std.mem.Allocator, cfg: Cfg, n_params: usize, seed_val: u64) !Worker {
        var w = Worker{
            .cfg = cfg,
            .act_slab = undefined,
            .grad_slab = try alloc.alignedAlloc(f32, 64, n_params),
            .g = .{},
            .rng = Rng.seed(seed_val),
        };
        @memset(w.grad_slab, 0.0);
        _ = carveTheSlab(cfg, w.grad_slab, &w.g);

        const n_act = w.carveActs(null);
        w.act_slab = try alloc.alignedAlloc(f32, 64, n_act);
        @memset(w.act_slab, 0.0);
        _ = w.carveActs(w.act_slab);
        return w;
    }

    fn deinit(self: *Worker, alloc: std.mem.Allocator) void {
        alloc.free(self.act_slab);
        alloc.free(self.grad_slab);
    }

    fn carveActs(self: *Worker, base: ?[]f32) usize {
        const c = self.cfg;
        const C = c.C_base;
        const C2 = C * 2;
        const td = c.tDim();
        const HW0 = c.H * c.W;
        const HW1 = (c.H / 2) * (c.W / 2);
        const HW2 = (c.H / 4) * (c.W / 4);
        var off: usize = 0;

        const A = struct {
            fn take(o: *usize, b: ?[]f32, n: usize) []f32 {
                const start = o.*;
                o.* += n;
                return if (b) |buf| buf[start .. start + n] else &.{};
            }
            fn res(o: *usize, b: ?[]f32, ra: *ResAct, ci: usize, co: usize, hw: usize, tdim: usize) void {
                ra.gn1 = take(o, b, ci * hw);
                ra.s1 = take(o, b, ci * hw);
                ra.c1 = take(o, b, co * hw);
                ra.t_silu = take(o, b, tdim);
                ra.t_proj = take(o, b, co);
                ra.h2t = take(o, b, co * hw);
                ra.gn2 = take(o, b, co * hw);
                ra.s2 = take(o, b, co * hw);
                ra.c2 = take(o, b, co * hw);
                ra.out = take(o, b, co * hw);
            }
        };

        self.t_sin = A.take(&off, base, C);
        self.t_h1 = A.take(&off, base, td);
        self.t_s1 = A.take(&off, base, td);
        self.t_emb = A.take(&off, base, td);

        self.stem_out = A.take(&off, base, C * HW0);
        A.res(&off, base, &self.enc1_a, C, C, HW0, td);
        self.down1_out = A.take(&off, base, C * HW1);
        A.res(&off, base, &self.enc2_a, C, C2, HW1, td);
        self.down2_out = A.take(&off, base, C2 * HW2);

        A.res(&off, base, &self.mid1_a, C2, C2, HW2, td);
        self.attn_a.gn = A.take(&off, base, C2 * HW2);
        self.attn_a.qkv = A.take(&off, base, 3 * C2 * HW2);
        self.attn_a.probs = A.take(&off, base, HW2 * HW2);
        self.attn_a.att = A.take(&off, base, C2 * HW2);
        self.attn_a.proj = A.take(&off, base, C2 * HW2);
        self.attn_a.out = A.take(&off, base, C2 * HW2);
        A.res(&off, base, &self.mid2_a, C2, C2, HW2, td);

        self.up2_nn = A.take(&off, base, C2 * HW1);
        self.up2_out = A.take(&off, base, C2 * HW1);
        self.cat2 = A.take(&off, base, C2 * 2 * HW1);
        A.res(&off, base, &self.dec2_a, C2 * 2, C2, HW1, td);

        self.up1_nn = A.take(&off, base, C2 * HW0);
        self.up1_out = A.take(&off, base, C * HW0);
        self.cat1 = A.take(&off, base, C * 2 * HW0);
        A.res(&off, base, &self.dec1_a, C * 2, C, HW0, td);

        self.head_gn_out = A.take(&off, base, C * HW0);
        self.head_s_out = A.take(&off, base, C * HW0);
        self.pred_eps = A.take(&off, base, c.C_in * HW0);

        const max_col = @max(C * 2 * 9 * HW0, C2 * 2 * 9 * HW1);
        const max_feat = @max(C * 2 * HW0, C2 * 2 * HW1);
        self.col_buf = A.take(&off, base, max_col);
        self.dcol_buf = A.take(&off, base, max_col);
        self.d_buf_a = A.take(&off, base, max_feat);
        self.d_buf_b = A.take(&off, base, max_feat);
        self.d_skip1 = A.take(&off, base, C * HW0);
        self.d_skip2 = A.take(&off, base, C2 * HW1);
        self.d_t_emb = A.take(&off, base, td);
        self.d_t_tmp = A.take(&off, base, td);
        self.d_res_tmp1 = A.take(&off, base, max_feat);
        self.d_res_tmp2 = A.take(&off, base, max_feat);
        self.d_attn_qkv = A.take(&off, base, 3 * C2 * HW2);
        self.d_attn_att = A.take(&off, base, C2 * HW2);
        self.d_attn_row = A.take(&off, base, HW2);
        self.eps_buf = A.take(&off, base, c.imgLen());
        self.xt_buf = A.take(&off, base, c.imgLen());

        return off;
    }
};

const Model = struct {
    cfg: Cfg,
    n_params: usize,
    slab: []align(64) f32,
    ema_slab: []align(64) f32,
    grad_slab: []align(64) f32,
    adam_m: []align(64) f32,
    adam_v: []align(64) f32,
    p: Params,
    ema_p: Params,
    step: usize = 0,

    fn init(alloc: std.mem.Allocator, cfg: Cfg, rng: *Rng) !Model {
        cfg.validate();
        const n_p = carveTheSlab(cfg, null, null);

        const slab = try alloc.alignedAlloc(f32, 64, n_p);
        const ema_slab = try alloc.alignedAlloc(f32, 64, n_p);
        const grad_slab = try alloc.alignedAlloc(f32, 64, n_p);
        const adam_m = try alloc.alignedAlloc(f32, 64, n_p);
        const adam_v = try alloc.alignedAlloc(f32, 64, n_p);
        @memset(grad_slab, 0.0);
        @memset(adam_m, 0.0);
        @memset(adam_v, 0.0);

        var m = Model{
            .cfg = cfg,
            .n_params = n_p,
            .slab = slab,
            .ema_slab = ema_slab,
            .grad_slab = grad_slab,
            .adam_m = adam_m,
            .adam_v = adam_v,
            .p = .{},
            .ema_p = .{},
        };
        _ = carveTheSlab(cfg, slab, &m.p);
        _ = carveTheSlab(cfg, ema_slab, &m.ema_p);

        initWeights(&m.p, cfg, rng);
        @memcpy(ema_slab, slab);
        return m;
    }

    fn deinit(self: *Model, alloc: std.mem.Allocator) void {
        alloc.free(self.slab);
        alloc.free(self.ema_slab);
        alloc.free(self.grad_slab);
        alloc.free(self.adam_m);
        alloc.free(self.adam_v);
    }
};

fn fillKaiming(w: []f32, fan_in: usize, rng: *Rng) void {
    const std_dev = @sqrt(2.0 / @as(f32, @floatFromInt(fan_in)));
    for (w) |*v| v.* = rng.randn() * std_dev;
}

fn initConv(cp: *ConvP, ci: usize, k: usize, zero_w: bool, rng: *Rng) void {
    if (zero_w) @memset(cp.w, 0.0) else fillKaiming(cp.w, ci * k * k, rng);
    @memset(cp.b, 0.0);
}

fn initGn(gp: *GnP) void {
    @memset(gp.g, 1.0);
    @memset(gp.b, 0.0);
}

fn initLin(lp: *LinP, ci: usize, rng: *Rng) void {
    fillKaiming(lp.w, ci, rng);
    @memset(lp.b, 0.0);
}

fn initRes(rp: *ResP, ci: usize, co: usize, td: usize, rng: *Rng) void {
    initGn(&rp.gn1);
    initConv(&rp.c1, ci, 3, false, rng);
    initLin(&rp.tproj, td, rng);
    initGn(&rp.gn2);
    initConv(&rp.c2, co, 3, false, rng);
    for (rp.c2.w) |*v| v.* *= 0.1;
    if (rp.has_skip) initConv(&rp.skip, ci, 1, false, rng);
}

fn initWeights(p: *Params, c: Cfg, rng: *Rng) void {
    const C = c.C_base;
    const C2 = C * 2;
    const td = c.tDim();

    initLin(&p.t_fc1, C, rng);
    initLin(&p.t_fc2, td, rng);
    initConv(&p.stem, c.C_in, 3, false, rng);
    initRes(&p.enc1, C, C, td, rng);
    initConv(&p.down1, C, 3, false, rng);
    initRes(&p.enc2, C, C2, td, rng);
    initConv(&p.down2, C2, 3, false, rng);
    initRes(&p.mid1, C2, C2, td, rng);
    initGn(&p.mid_attn.gn);
    initConv(&p.mid_attn.qkv, C2, 1, false, rng);
    initConv(&p.mid_attn.out, C2, 1, false, rng);
    for (p.mid_attn.out.w) |*v| v.* *= 0.1;
    initRes(&p.mid2, C2, C2, td, rng);
    initConv(&p.up2, C2, 3, false, rng);
    initRes(&p.dec2, C2 * 2, C2, td, rng);
    initConv(&p.up1, C2, 3, false, rng);
    initRes(&p.dec1, C * 2, C, td, rng);
    initGn(&p.head_gn);
    initConv(&p.head_c, C, 3, true, rng);
}

// ============================================================================
//  6. U-NET FORWARD & BACKWARD (THREAD-SAFE READ-ONLY PARAMS)
// ============================================================================

fn resBlockFwd(
    x: []const f32,
    t_emb: []const f32,
    rp: *const ResP,
    ra: *ResAct,
    col: []f32,
    ci: usize,
    co: usize,
    H: usize,
    W: usize,
    G: usize,
    td: usize,
) void {
    const HW = H * W;
    groupNormFwd(x, rp.gn1.g, rp.gn1.b, ra.gn1, ci, HW, G);
    siluFwd(ra.gn1, ra.s1);
    conv2dFwd(ra.s1, rp.c1.w, rp.c1.b, ra.c1, col, ci, co, H, W, 3, 1, 1);

    siluFwd(t_emb, ra.t_silu);
    linearFwd(ra.t_silu, rp.tproj.w, rp.tproj.b, ra.t_proj, td, co);

    for (0..co) |ch| {
        const tv = ra.t_proj[ch];
        const src = ra.c1[ch * HW ..][0..HW];
        const dst = ra.h2t[ch * HW ..][0..HW];
        for (0..HW) |i| dst[i] = src[i] + tv;
    }

    groupNormFwd(ra.h2t, rp.gn2.g, rp.gn2.b, ra.gn2, co, HW, G);
    siluFwd(ra.gn2, ra.s2);
    conv2dFwd(ra.s2, rp.c2.w, rp.c2.b, ra.c2, col, co, co, H, W, 3, 1, 1);

    if (rp.has_skip) {
        conv2dFwd(x, rp.skip.w, rp.skip.b, ra.out, col, ci, co, H, W, 1, 1, 0);
        for (0..co * HW) |i| ra.out[i] += ra.c2[i];
    } else {
        for (0..co * HW) |i| ra.out[i] = x[i] + ra.c2[i];
    }
}

fn resBlockBwdAcc(
    x: []const f32,
    t_emb: []const f32,
    dy: []const f32,
    dx: []f32,
    d_t_emb: []f32,
    rp: *const ResP,
    rg: *ResP,
    ra: *const ResAct,
    w: *Worker,
    ci: usize,
    co: usize,
    H: usize,
    W: usize,
    G: usize,
    td: usize,
) void {
    const HW = H * W;
    if (rp.has_skip) {
        conv2dBwdAcc(x, rp.skip.w, dy, dx, rg.skip.w, rg.skip.b, w.col_buf, w.dcol_buf, ci, co, H, W, 1, 1, 0);
    } else {
        for (0..co * HW) |i| dx[i] += dy[i];
    }

    const d_s2 = w.d_res_tmp1[0 .. co * HW];
    @memset(d_s2, 0.0);
    conv2dBwdAcc(ra.s2, rp.c2.w, dy, d_s2, rg.c2.w, rg.c2.b, w.col_buf, w.dcol_buf, co, co, H, W, 3, 1, 1);

    const d_gn2 = w.d_res_tmp2[0 .. co * HW];
    @memset(d_gn2, 0.0);
    siluBwdAcc(ra.gn2, d_s2, d_gn2);

    const d_h2t = w.d_res_tmp1[0 .. co * HW];
    @memset(d_h2t, 0.0);
    groupNormBwdAcc(ra.h2t, rp.gn2.g, d_gn2, d_h2t, rg.gn2.g, rg.gn2.b, co, HW, G);

    var d_tproj_buf: [512]f32 = undefined;
    const d_tproj = d_tproj_buf[0..co];
    for (0..co) |ch| {
        var s: f32 = 0.0;
        for (d_h2t[ch * HW ..][0..HW]) |v| s += v;
        d_tproj[ch] = s;
    }
    @memset(w.d_t_tmp, 0.0);
    linearBwdAcc(ra.t_silu, rp.tproj.w, d_tproj, w.d_t_tmp, rg.tproj.w, rg.tproj.b, td, co);
    siluBwdAcc(t_emb, w.d_t_tmp, d_t_emb);

    const d_s1 = w.d_res_tmp2[0 .. ci * HW];
    @memset(d_s1, 0.0);
    conv2dBwdAcc(ra.s1, rp.c1.w, d_h2t, d_s1, rg.c1.w, rg.c1.b, w.col_buf, w.dcol_buf, ci, co, H, W, 3, 1, 1);

    const d_gn1 = w.d_res_tmp1[0 .. ci * HW];
    @memset(d_gn1, 0.0);
    siluBwdAcc(ra.gn1, d_s1, d_gn1);
    groupNormBwdAcc(x, rp.gn1.g, d_gn1, dx, rg.gn1.g, rg.gn1.b, ci, HW, G);
}

fn selfAttn2dFwd(
    x: []const f32,
    ap: *const AttnP,
    aa: *AttnAct,
    col: []f32,
    C: usize,
    H: usize,
    W: usize,
    G: usize,
) void {
    const S = H * W;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(C)));

    groupNormFwd(x, ap.gn.g, ap.gn.b, aa.gn, C, S, G);
    conv2dFwd(aa.gn, ap.qkv.w, ap.qkv.b, aa.qkv, col, C, 3 * C, H, W, 1, 1, 0);

    const Q = aa.qkv[0 .. C * S];
    const K = aa.qkv[C * S .. 2 * C * S];
    const V = aa.qkv[2 * C * S .. 3 * C * S];

    for (0..S) |i| {
        const pr = aa.probs[i * S ..][0..S];
        for (0..S) |j| {
            var sc: f32 = 0.0;
            for (0..C) |ch| sc = @mulAdd(f32, Q[ch * S + i], K[ch * S + j], sc);
            pr[j] = sc * scale;
        }
        softmaxRow(pr);
        for (0..C) |ch| {
            var sum: f32 = 0.0;
            for (0..S) |j| sum = @mulAdd(f32, pr[j], V[ch * S + j], sum);
            aa.att[ch * S + i] = sum;
        }
    }

    conv2dFwd(aa.att, ap.out.w, ap.out.b, aa.proj, col, C, C, H, W, 1, 1, 0);
    for (0..C * S) |i| aa.out[i] = x[i] + aa.proj[i];
}

fn selfAttn2dBwdAcc(
    x: []const f32,
    dy: []const f32,
    dx: []f32,
    ap: *const AttnP,
    ag: *AttnP,
    aa: *const AttnAct,
    w: *Worker,
    C: usize,
    H: usize,
    W: usize,
    G: usize,
) void {
    const S = H * W;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(C)));

    for (0..C * S) |i| dx[i] += dy[i];

    @memset(w.d_attn_att, 0.0);
    conv2dBwdAcc(aa.att, ap.out.w, dy, w.d_attn_att, ag.out.w, ag.out.b, w.col_buf, w.dcol_buf, C, C, H, W, 1, 1, 0);

    @memset(w.d_attn_qkv, 0.0);
    const Q = aa.qkv[0 .. C * S];
    const K = aa.qkv[C * S .. 2 * C * S];
    const V = aa.qkv[2 * C * S .. 3 * C * S];
    const dQ = w.d_attn_qkv[0 .. C * S];
    const dK = w.d_attn_qkv[C * S .. 2 * C * S];
    const dV = w.d_attn_qkv[2 * C * S .. 3 * C * S];

    for (0..S) |i| {
        const pr = aa.probs[i * S ..][0..S];
        var dot: f32 = 0.0;
        for (0..S) |j| {
            var dp: f32 = 0.0;
            for (0..C) |ch| {
                const da = w.d_attn_att[ch * S + i];
                dp = @mulAdd(f32, da, V[ch * S + j], dp);
                dV[ch * S + j] = @mulAdd(f32, pr[j], da, dV[ch * S + j]);
            }
            w.d_attn_row[j] = dp;
            dot = @mulAdd(f32, pr[j], dp, dot);
        }
        for (0..S) |j| {
            const ds = pr[j] * (w.d_attn_row[j] - dot) * scale;
            for (0..C) |ch| {
                dQ[ch * S + i] = @mulAdd(f32, ds, K[ch * S + j], dQ[ch * S + i]);
                dK[ch * S + j] = @mulAdd(f32, ds, Q[ch * S + i], dK[ch * S + j]);
            }
        }
    }

    const d_gn = w.d_res_tmp1[0 .. C * S];
    @memset(d_gn, 0.0);
    conv2dBwdAcc(aa.gn, ap.qkv.w, w.d_attn_qkv, d_gn, ag.qkv.w, ag.qkv.b, w.col_buf, w.dcol_buf, C, 3 * C, H, W, 1, 1, 0);
    groupNormBwdAcc(x, ap.gn.g, d_gn, dx, ag.gn.g, ag.gn.b, C, S, G);
}

fn doTheUnetThing(w: *Worker, p: *const Params, x_t: []const f32, t: usize) []const f32 {
    const c = w.cfg;
    const C = c.C_base;
    const C2 = C * 2;
    const G = c.groups;
    const td = c.tDim();
    const H0 = c.H;
    const W0 = c.W;
    const H1 = H0 / 2;
    const W1 = W0 / 2;
    const H2 = H0 / 4;
    const W2 = W0 / 4;

    sinusoidalTimeEmb(t, w.t_sin);
    linearFwd(w.t_sin, p.t_fc1.w, p.t_fc1.b, w.t_h1, C, td);
    siluFwd(w.t_h1, w.t_s1);
    linearFwd(w.t_s1, p.t_fc2.w, p.t_fc2.b, w.t_emb, td, td);

    conv2dFwd(x_t, p.stem.w, p.stem.b, w.stem_out, w.col_buf, c.C_in, C, H0, W0, 3, 1, 1);
    resBlockFwd(w.stem_out, w.t_emb, &p.enc1, &w.enc1_a, w.col_buf, C, C, H0, W0, G, td);
    conv2dFwd(w.enc1_a.out, p.down1.w, p.down1.b, w.down1_out, w.col_buf, C, C, H0, W0, 3, 2, 1);

    resBlockFwd(w.down1_out, w.t_emb, &p.enc2, &w.enc2_a, w.col_buf, C, C2, H1, W1, G, td);
    conv2dFwd(w.enc2_a.out, p.down2.w, p.down2.b, w.down2_out, w.col_buf, C2, C2, H1, W1, 3, 2, 1);

    resBlockFwd(w.down2_out, w.t_emb, &p.mid1, &w.mid1_a, w.col_buf, C2, C2, H2, W2, G, td);
    selfAttn2dFwd(w.mid1_a.out, &p.mid_attn, &w.attn_a, w.col_buf, C2, H2, W2, G);
    resBlockFwd(w.attn_a.out, w.t_emb, &p.mid2, &w.mid2_a, w.col_buf, C2, C2, H2, W2, G, td);

    upsample2xFwd(w.mid2_a.out, w.up2_nn, C2, H2, W2);
    conv2dFwd(w.up2_nn, p.up2.w, p.up2.b, w.up2_out, w.col_buf, C2, C2, H1, W1, 3, 1, 1);
    const sz2 = C2 * H1 * W1;
    @memcpy(w.cat2[0..sz2], w.up2_out);
    @memcpy(w.cat2[sz2 .. 2 * sz2], w.enc2_a.out);
    resBlockFwd(w.cat2, w.t_emb, &p.dec2, &w.dec2_a, w.col_buf, C2 * 2, C2, H1, W1, G, td);

    upsample2xFwd(w.dec2_a.out, w.up1_nn, C2, H1, W1);
    conv2dFwd(w.up1_nn, p.up1.w, p.up1.b, w.up1_out, w.col_buf, C2, C, H0, W0, 3, 1, 1);
    const sz1 = C * H0 * W0;
    @memcpy(w.cat1[0..sz1], w.up1_out);
    @memcpy(w.cat1[sz1 .. 2 * sz1], w.enc1_a.out);
    resBlockFwd(w.cat1, w.t_emb, &p.dec1, &w.dec1_a, w.col_buf, C * 2, C, H0, W0, G, td);

    groupNormFwd(w.dec1_a.out, p.head_gn.g, p.head_gn.b, w.head_gn_out, C, H0 * W0, G);
    siluFwd(w.head_gn_out, w.head_s_out);
    conv2dFwd(w.head_s_out, p.head_c.w, p.head_c.b, w.pred_eps, w.col_buf, C, c.C_in, H0, W0, 3, 1, 1);

    return w.pred_eps;
}

fn undoTheUnetThing(w: *Worker, p: *const Params, x_t: []const f32, eps_target: []const f32) f32 {
    const c = w.cfg;
    const C = c.C_base;
    const C2 = C * 2;
    const G = c.groups;
    const td = c.tDim();
    const H0 = c.H;
    const W0 = c.W;
    const H1 = H0 / 2;
    const W1 = W0 / 2;
    const H2 = H0 / 4;
    const W2 = W0 / 4;
    const N = c.imgLen();

    var loss: f32 = 0.0;
    const inv_n = 1.0 / @as(f32, @floatFromInt(N));
    const d_pred = w.d_buf_a[0..N];
    for (0..N) |i| {
        const diff = w.pred_eps[i] - eps_target[i];
        loss += diff * diff;
        d_pred[i] = 2.0 * diff * inv_n;
    }
    loss *= inv_n;

    @memset(w.d_t_emb, 0.0);

    const d_hs = w.d_buf_b[0 .. C * H0 * W0];
    @memset(d_hs, 0.0);
    conv2dBwdAcc(w.head_s_out, p.head_c.w, d_pred, d_hs, w.g.head_c.w, w.g.head_c.b, w.col_buf, w.dcol_buf, C, c.C_in, H0, W0, 3, 1, 1);

    const d_hgn = w.d_res_tmp1[0 .. C * H0 * W0];
    @memset(d_hgn, 0.0);
    siluBwdAcc(w.head_gn_out, d_hs, d_hgn);

    const d_dec1_out = w.d_buf_a[0 .. C * H0 * W0];
    @memset(d_dec1_out, 0.0);
    groupNormBwdAcc(w.dec1_a.out, p.head_gn.g, d_hgn, d_dec1_out, w.g.head_gn.g, w.g.head_gn.b, C, H0 * W0, G);

    const sz1 = C * H0 * W0;
    const d_cat1 = w.d_buf_b[0 .. 2 * sz1];
    @memset(d_cat1, 0.0);
    resBlockBwdAcc(w.cat1, w.t_emb, d_dec1_out, d_cat1, w.d_t_emb, &p.dec1, &w.g.dec1, &w.dec1_a, w, C * 2, C, H0, W0, G, td);

    @memcpy(w.d_skip1, d_cat1[sz1 .. 2 * sz1]);

    const d_up1_nn = w.d_buf_a[0 .. C2 * H0 * W0];
    @memset(d_up1_nn, 0.0);
    conv2dBwdAcc(w.up1_nn, p.up1.w, d_cat1[0..sz1], d_up1_nn, w.g.up1.w, w.g.up1.b, w.col_buf, w.dcol_buf, C2, C, H0, W0, 3, 1, 1);

    const d_dec2_out = w.d_buf_b[0 .. C2 * H1 * W1];
    @memset(d_dec2_out, 0.0);
    upsample2xBwdAcc(d_up1_nn, d_dec2_out, C2, H1, W1);

    const sz2 = C2 * H1 * W1;
    const d_cat2 = w.d_buf_a[0 .. 2 * sz2];
    @memset(d_cat2, 0.0);
    resBlockBwdAcc(w.cat2, w.t_emb, d_dec2_out, d_cat2, w.d_t_emb, &p.dec2, &w.g.dec2, &w.dec2_a, w, C2 * 2, C2, H1, W1, G, td);

    @memcpy(w.d_skip2, d_cat2[sz2 .. 2 * sz2]);

    const d_up2_nn = w.d_buf_b[0 .. C2 * H1 * W1];
    @memset(d_up2_nn, 0.0);
    conv2dBwdAcc(w.up2_nn, p.up2.w, d_cat2[0..sz2], d_up2_nn, w.g.up2.w, w.g.up2.b, w.col_buf, w.dcol_buf, C2, C2, H1, W1, 3, 1, 1);

    const d_mid2_out = w.d_buf_a[0 .. C2 * H2 * W2];
    @memset(d_mid2_out, 0.0);
    upsample2xBwdAcc(d_up2_nn, d_mid2_out, C2, H2, W2);

    const d_attn_out = w.d_buf_b[0 .. C2 * H2 * W2];
    @memset(d_attn_out, 0.0);
    resBlockBwdAcc(w.attn_a.out, w.t_emb, d_mid2_out, d_attn_out, w.d_t_emb, &p.mid2, &w.g.mid2, &w.mid2_a, w, C2, C2, H2, W2, G, td);

    const d_mid1_out = w.d_buf_a[0 .. C2 * H2 * W2];
    @memset(d_mid1_out, 0.0);
    selfAttn2dBwdAcc(w.mid1_a.out, d_attn_out, d_mid1_out, &p.mid_attn, &w.g.mid_attn, &w.attn_a, w, C2, H2, W2, G);

    const d_down2_out = w.d_buf_b[0 .. C2 * H2 * W2];
    @memset(d_down2_out, 0.0);
    resBlockBwdAcc(w.down2_out, w.t_emb, d_mid1_out, d_down2_out, w.d_t_emb, &p.mid1, &w.g.mid1, &w.mid1_a, w, C2, C2, H2, W2, G, td);

    const d_enc2_out = w.d_buf_a[0..sz2];
    @memcpy(d_enc2_out, w.d_skip2);
    conv2dBwdAcc(w.enc2_a.out, p.down2.w, d_down2_out, d_enc2_out, w.g.down2.w, w.g.down2.b, w.col_buf, w.dcol_buf, C2, C2, H1, W1, 3, 2, 1);

    const d_down1_out = w.d_buf_b[0 .. C * H1 * W1];
    @memset(d_down1_out, 0.0);
    resBlockBwdAcc(w.down1_out, w.t_emb, d_enc2_out, d_down1_out, w.d_t_emb, &p.enc2, &w.g.enc2, &w.enc2_a, w, C, C2, H1, W1, G, td);

    const d_enc1_out = w.d_buf_a[0..sz1];
    @memcpy(d_enc1_out, w.d_skip1);
    conv2dBwdAcc(w.enc1_a.out, p.down1.w, d_down1_out, d_enc1_out, w.g.down1.w, w.g.down1.b, w.col_buf, w.dcol_buf, C, C, H0, W0, 3, 2, 1);

    const d_stem_out = w.d_buf_b[0..sz1];
    @memset(d_stem_out, 0.0);
    resBlockBwdAcc(w.stem_out, w.t_emb, d_enc1_out, d_stem_out, w.d_t_emb, &p.enc1, &w.g.enc1, &w.enc1_a, w, C, C, H0, W0, G, td);

    const d_xt_sink = w.d_buf_a[0..N];
    @memset(d_xt_sink, 0.0);
    conv2dBwdAcc(x_t, p.stem.w, d_stem_out, d_xt_sink, w.g.stem.w, w.g.stem.b, w.col_buf, w.dcol_buf, c.C_in, C, H0, W0, 3, 1, 1);

    @memset(w.d_t_tmp, 0.0);
    linearBwdAcc(w.t_s1, p.t_fc2.w, w.d_t_emb, w.d_t_tmp, w.g.t_fc2.w, w.g.t_fc2.b, td, td);
    const d_th1 = w.d_res_tmp1[0..td];
    @memset(d_th1, 0.0);
    siluBwdAcc(w.t_h1, w.d_t_tmp, d_th1);
    const d_tsin_sink = w.d_res_tmp2[0..C];
    @memset(d_tsin_sink, 0.0);
    linearBwdAcc(w.t_sin, p.t_fc1.w, d_th1, d_tsin_sink, w.g.t_fc1.w, w.g.t_fc1.b, C, td);

    return loss;
}

// ============================================================================
//  7. LOCK-FREE MULTI-THREADED BATCHING & FUSED SIMD ADAM + EMA
// ============================================================================

fn trainWorkerChunk(
    w: *Worker,
    p: *const Params,
    sched: *const Schedule,
    ds: *const Dataset,
    train_cnt: usize,
    n_samples: usize,
) void {
    @memset(w.grad_slab, 0.0);
    w.loss_acc = 0.0;
    for (0..n_samples) |_| {
        const img = ds.at(w.rng.below(train_cnt));
        const t = w.rng.below(sched.T);
        for (w.eps_buf) |*v| v.* = w.rng.randn();
        slapNoiseOnIt(img, w.eps_buf, w.xt_buf, sched, t);
        _ = doTheUnetThing(w, p, w.xt_buf, t);
        w.loss_acc += undoTheUnetThing(w, p, w.xt_buf, w.eps_buf);
    }
}

fn reduceGradsSimd(dst: []f32, workers: []const Worker) void {
    @memset(dst, 0.0);
    const N = dst.len;
    for (workers) |*w| {
        var i: usize = 0;
        while (i + VEC <= N) : (i += VEC) {
            const a: Vec = dst[i..][0..VEC].*;
            const b: Vec = w.grad_slab[i..][0..VEC].*;
            dst[i..][0..VEC].* = a + b;
        }
        while (i < N) : (i += 1) dst[i] += w.grad_slab[i];
    }
}

// Cosine decay with linear warmup so final training actually converges smoothly.
fn cosineLr(base_lr: f32, step: usize, total_steps: usize) f32 {
    const warmup = @min(total_steps / 10, 100);
    if (warmup > 0 and step < warmup) {
        return base_lr * (@as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(warmup)));
    }
    const denom = @max(total_steps - warmup, 1);
    const prog = @min(@as(f32, @floatFromInt(step - warmup)) / @as(f32, @floatFromInt(denom)), 1.0);
    const min_lr = base_lr * 0.05;
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + @cos(math.pi * prog));
}

fn pleaseConverge(m: *Model, lr: f32, grad_scale: f32, ema_decay: f32) f32 {
    const N = m.n_params;
    var norm2: f64 = 0.0;
    for (0..N) |i| {
        const g = m.grad_slab[i] * grad_scale;
        m.grad_slab[i] = g;
        norm2 += @as(f64, g) * @as(f64, g);
    }
    const gnorm: f32 = @floatCast(@sqrt(norm2));
    const clip: f32 = if (gnorm > 1.0) (1.0 / gnorm) else 1.0;

    m.step += 1;
    const step_f: f32 = @floatFromInt(m.step);
    const ibc1 = 1.0 / (1.0 - math.pow(f32, 0.9, step_f));
    const ibc2 = 1.0 / (1.0 - math.pow(f32, 0.999, step_f));
    const mu = @min(ema_decay, (1.0 + step_f) / (10.0 + step_f));

    const v_clip: Vec = @splat(clip);
    const v_b1: Vec = @splat(0.9);
    const v_1mb1: Vec = @splat(0.1);
    const v_b2: Vec = @splat(0.999);
    const v_1mb2: Vec = @splat(0.001);
    const v_ibc1: Vec = @splat(ibc1);
    const v_ibc2: Vec = @splat(ibc2);
    const v_lr: Vec = @splat(lr);
    const v_eps: Vec = @splat(1e-8);
    const v_mu: Vec = @splat(mu);
    const v_1mmu: Vec = @splat(1.0 - mu);

    var i: usize = 0;
    while (i + VEC <= N) : (i += VEC) {
        const g: Vec = m.grad_slab[i..][0..VEC].* * v_clip;
        const mi = @mulAdd(Vec, v_b1, m.adam_m[i..][0..VEC].*, v_1mb1 * g);
        const vi = @mulAdd(Vec, v_b2, m.adam_v[i..][0..VEC].*, v_1mb2 * g * g);
        m.adam_m[i..][0..VEC].* = mi;
        m.adam_v[i..][0..VEC].* = vi;

        const p_old: Vec = m.slab[i..][0..VEC].*;
        const p_new = p_old - v_lr * (mi * v_ibc1) / (@sqrt(vi * v_ibc2) + v_eps);
        m.slab[i..][0..VEC].* = p_new;
        m.ema_slab[i..][0..VEC].* = @mulAdd(Vec, v_mu, m.ema_slab[i..][0..VEC].*, v_1mmu * p_new);
    }
    while (i < N) : (i += 1) {
        const g = m.grad_slab[i] * clip;
        const mi = 0.9 * m.adam_m[i] + 0.1 * g;
        const vi = 0.999 * m.adam_v[i] + 0.001 * g * g;
        m.adam_m[i] = mi;
        m.adam_v[i] = vi;
        const p_new = m.slab[i] - lr * (mi * ibc1) / (@sqrt(vi * ibc2) + 1e-8);
        m.slab[i] = p_new;
        m.ema_slab[i] = mu * m.ema_slab[i] + (1.0 - mu) * p_new;
    }
    return gnorm;
}

// ============================================================================
//  8. ALGORITHM 2 REVERSE SAMPLING (WITH OPTIONAL SNAPSHOT CAPTURE)
// ============================================================================

const SNAP_COUNT = 8;

fn unfuckTheStatic(
    w: *Worker,
    ema_p: *const Params,
    sched: *const Schedule,
    out_img: []f32,
    snaps: ?[]f32, // if non-null: SNAP_COUNT * imgLen()
    show_live: bool,
) void {
    const N = w.cfg.imgLen();
    for (out_img[0..N]) |*v| v.* = w.rng.randn();

    const snap_ts = [SNAP_COUNT]usize{
        sched.T - 1,
        (sched.T * 7) / 8,
        (sched.T * 3) / 4,
        (sched.T * 5) / 8,
        sched.T / 2,
        sched.T / 4,
        sched.T / 10,
        0,
    };

    var t_idx: usize = sched.T;
    while (t_idx > 0) {
        t_idx -= 1;
        const eps_hat = doTheUnetThing(w, ema_p, out_img[0..N], t_idx);

        const rsa = sched.recip_sqrt_alpha[t_idx];
        const coeff = sched.beta[t_idx] / sched.sqrt_one_minus_alpha_bar[t_idx];
        const sigma = sched.posterior_std[t_idx];

        for (0..N) |i| {
            const mean = rsa * (out_img[i] - coeff * eps_hat[i]);
            out_img[i] = if (t_idx > 0) (mean + sigma * w.rng.randn()) else mean;
        }

        if (snaps) |sb| {
            for (snap_ts, 0..) |st, si| {
                if (t_idx == st) {
                    const dst = sb[si * N ..][0..N];
                    for (0..N) |i| dst[i] = @min(@max(out_img[i], -1.0), 1.0);
                }
            }
        }

        if (show_live and (t_idx == sched.T - 1 or t_idx == sched.T / 2 or t_idx == sched.T / 5 or t_idx == 0)) {
            std.debug.print("\n--- reverse step t={d} ---\n", .{t_idx});
            renderAnsi(out_img[0..N], w.cfg.C_in, w.cfg.H, w.cfg.W);
        }
    }
    for (out_img[0..N]) |*v| v.* = @min(@max(v.*, -1.0), 1.0);
}

// ============================================================================
//  9. STANDARD BENCHMARK DATASETS (MNIST / FASHION-MNIST / CIFAR-10 / BUILT-IN)
// ============================================================================

const Dataset = struct {
    images: []f32, // [count, C * H * W] scaled to [-1, 1]
    count: usize,
    C: usize,
    H: usize,
    W: usize,
    name: []const u8,

    fn deinit(self: *Dataset, alloc: std.mem.Allocator) void {
        alloc.free(self.images);
    }

    fn at(self: *const Dataset, idx: usize) []const f32 {
        const sz = self.C * self.H * self.W;
        return self.images[idx * sz ..][0..sz];
    }
};

// Raw MNIST / Fashion-MNIST IDX3-UBYTE loader (16-byte big-endian header + raw bytes)
fn loadMnistIdx(alloc: std.mem.Allocator, path: []const u8, max_imgs: usize) !Dataset {
    const raw = try std.fs.cwd().readFileAlloc(alloc, path, 256 * 1024 * 1024);
    defer alloc.free(raw);
    if (raw.len < 16) return error.InvalidMnistFile;

    const magic = std.mem.readInt(u32, raw[0..4], .big);
    if (magic != 2051) return error.InvalidMnistMagic;
    const total: usize = std.mem.readInt(u32, raw[4..8], .big);
    const H: usize = std.mem.readInt(u32, raw[8..12], .big);
    const W: usize = std.mem.readInt(u32, raw[12..16], .big);
    const count = @min(total, max_imgs);
    const sz = H * W;

    const imgs = try alloc.alloc(f32, count * sz);
    const px = raw[16..];
    for (0..count * sz) |i| {
        imgs[i] = (@as(f32, @floatFromInt(px[i])) / 127.5) - 1.0;
    }
    return .{ .images = imgs, .count = count, .C = 1, .H = H, .W = W, .name = "IDX3 (MNIST / Fashion-MNIST)" };
}

// Raw CIFAR-10 binary loader (data_batch_1.bin: 3073 bytes/img = 1 label + 3072 CHW RGB bytes)
fn loadCifar10Bin(alloc: std.mem.Allocator, path: []const u8, class_filter: ?u8, max_imgs: usize) !Dataset {
    const raw = try std.fs.cwd().readFileAlloc(alloc, path, 256 * 1024 * 1024);
    defer alloc.free(raw);
    const rec_sz: usize = 3073;
    const total = raw.len / rec_sz;
    if (total == 0) return error.InvalidCifarFile;

    var matched: usize = 0;
    for (0..total) |i| {
        if (class_filter == null or raw[i * rec_sz] == class_filter.?) {
            matched += 1;
            if (matched >= max_imgs) break;
        }
    }
    if (matched == 0) return error.NoMatchingCifarClass;

    const sz: usize = 3 * 32 * 32;
    const imgs = try alloc.alloc(f32, matched * sz);
    var out_i: usize = 0;
    for (0..total) |i| {
        if (class_filter != null and raw[i * rec_sz] != class_filter.?) continue;
        const px = raw[i * rec_sz + 1 ..][0..sz];
        const dst = imgs[out_i * sz ..][0..sz];
        for (0..sz) |k| dst[k] = (@as(f32, @floatFromInt(px[k])) / 127.5) - 1.0;
        out_i += 1;
        if (out_i >= matched) break;
    }
    return .{ .images = imgs, .count = matched, .C = 3, .H = 32, .W = 32, .name = "CIFAR-10 (32x32 RGB)" };
}

// Built-in fallback dataset so `./ddpm.exe train` works out of the box with zero downloads.
fn makeProceduralDataset(alloc: std.mem.Allocator, count: usize, H: usize, W: usize, rng: *Rng) !Dataset {
    const sz = H * W;
    const imgs = try alloc.alloc(f32, count * sz);
    const hf: f32 = @floatFromInt(H);
    const wf: f32 = @floatFromInt(W);

    for (0..count) |n| {
        const dst = imgs[n * sz ..][0..sz];
        const shape = n % 4;
        const cx = (0.5 + (rng.uniform() - 0.5) * 0.22) * wf;
        const cy = (0.5 + (rng.uniform() - 0.5) * 0.22) * hf;
        const rad = (0.28 + rng.uniform() * 0.12) * @min(hf, wf);

        for (0..H) |y| {
            for (0..W) |x| {
                const dx = (@as(f32, @floatFromInt(x)) + 0.5) - cx;
                const dy = (@as(f32, @floatFromInt(y)) + 0.5) - cy;
                const dist = @sqrt(dx * dx + dy * dy);
                const val: f32 = switch (shape) {
                    0 => @min(@max(1.5 - @abs(dist - rad), 0.0), 1.0),
                    1 => blk: {
                        const bar = rad * 0.35;
                        break :blk if ((@abs(dy) < bar and @abs(dx) < rad * 1.15) or (@abs(dx) < bar and @abs(dy) < rad * 1.15)) 1.0 else 0.0;
                    },
                    2 => @min(@max(rad * 1.25 - (@abs(dx) + @abs(dy)) + 0.5, 0.0), 1.0),
                    else => @min(@max(1.3 - @abs(@max(@abs(dx), @abs(dy)) - rad * 0.85), 0.0), 1.0),
                };
                dst[y * W + x] = val * 2.0 - 1.0;
            }
        }
    }
    return .{ .images = imgs, .count = count, .C = 1, .H = H, .W = W, .name = "Procedural 16x16 (fallback)" };
}

// ============================================================================
// 10. VISUALS: ANSI TRUECOLOR + .PPM GRIDS + ZERO-DEP ANIMATED GIF89a
// ============================================================================

inline fn toByte(v: f32) u8 {
    const c = @min(@max((v + 1.0) * 127.5, 0.0), 255.0);
    return @intFromFloat(@round(c));
}

inline fn pixelRgb(img: []const f32, C: usize, H: usize, W: usize, y: usize, x: usize) [3]u8 {
    const HW = H * W;
    if (C == 1) {
        const b = toByte(img[y * W + x]);
        return .{ b, b, b };
    }
    return .{
        toByte(img[0 * HW + y * W + x]),
        toByte(img[1 * HW + y * W + x]),
        toByte(img[2 * HW + y * W + x]),
    };
}

fn renderAnsi(img: []const f32, C: usize, H: usize, W: usize) void {
    var y: usize = 0;
    while (y + 1 < H) : (y += 2) {
        std.debug.print("  ", .{});
        for (0..W) |x| {
            const top = pixelRgb(img, C, H, W, y, x);
            const bot = pixelRgb(img, C, H, W, y + 1, x);
            std.debug.print("\x1b[38;2;{d};{d};{d}m\x1b[48;2;{d};{d};{d}m\xe2\x96\x80", .{
                top[0], top[1], top[2], bot[0], bot[1], bot[2],
            });
        }
        std.debug.print("\x1b[0m\n", .{});
    }
}

fn writePpmMatrix(
    alloc: std.mem.Allocator,
    path: []const u8,
    imgs: []const f32,
    rows: usize,
    cols: usize,
    C: usize,
    H: usize,
    W: usize,
) !void {
    const pad: usize = 2;
    const out_h = rows * (H + pad) + pad;
    const out_w = cols * (W + pad) + pad;
    const img_sz = C * H * W;

    var header_buf: [64]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buf, "P6\n{d} {d}\n255\n", .{ out_w, out_h });
    const buf = try alloc.alloc(u8, header.len + out_w * out_h * 3);
    defer alloc.free(buf);

    @memcpy(buf[0..header.len], header);
    @memset(buf[header.len..], 24);

    const px = buf[header.len..];
    for (0..rows) |gy| {
        for (0..cols) |gx| {
            const img = imgs[(gy * cols + gx) * img_sz ..][0..img_sz];
            for (0..H) |y| {
                for (0..W) |x| {
                    const rgb = pixelRgb(img, C, H, W, y, x);
                    const py = pad + gy * (H + pad) + y;
                    const px_i = pad + gx * (W + pad) + x;
                    const idx = (py * out_w + px_i) * 3;
                    px[idx + 0] = rgb[0];
                    px[idx + 1] = rgb[1];
                    px[idx + 2] = rgb[2];
                }
            }
        }
    }
    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = buf });
}

// Zero-dep GIF89a animated encoder (uncompressed 9-bit LZW with periodic CLEAR).
// Upscales 4x nearest-neighbor so 16x16/28x28/32x32 looks crisp in a browser/README.
fn writeDenoiseGif(
    alloc: std.mem.Allocator,
    path: []const u8,
    frames: []const f32,
    n_frames: usize,
    C: usize,
    H: usize,
    W: usize,
    scale: usize,
) !void {
    const out_w: u16 = @intCast(W * scale);
    const out_h: u16 = @intCast(H * scale);
    const img_sz = C * H * W;

    var out = std.ArrayList(u8).init(alloc);
    defer out.deinit();

    // Header + Logical Screen Descriptor (256-entry Global Color Table)
    try out.appendSlice("GIF89a");
    try out.appendSlice(std.mem.asBytes(&std.mem.nativeToLittle(u16, out_w)));
    try out.appendSlice(std.mem.asBytes(&std.mem.nativeToLittle(u16, out_h)));
    try out.appendSlice(&[_]u8{ 0xF7, 0, 0 });

    // Global Color Table: 256 grayscale OR 6x6x6 RGB cube
    if (C == 1) {
        for (0..256) |i| {
            const b: u8 = @intCast(i);
            try out.appendSlice(&[_]u8{ b, b, b });
        }
    } else {
        for (0..6) |r| {
            for (0..6) |g| {
                for (0..6) |b| {
                    try out.appendSlice(&[_]u8{
                        @intCast(r * 51),
                        @intCast(g * 51),
                        @intCast(b * 51),
                    });
                }
            }
        }
        for (216..256) |_| try out.appendSlice(&[_]u8{ 0, 0, 0 });
    }

    // Netscape 2.0 infinite loop extension
    try out.appendSlice("\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00");

    var lzw = std.ArrayList(u8).init(alloc);
    defer lzw.deinit();

    for (0..n_frames) |fi| {
        const delay: u16 = if (fi == n_frames - 1) 140 else 22; // centiseconds
        try out.appendSlice(&[_]u8{ 0x21, 0xF9, 4, 0 });
        try out.appendSlice(std.mem.asBytes(&std.mem.nativeToLittle(u16, delay)));
        try out.appendSlice(&[_]u8{ 0, 0 });

        // Image Descriptor
        try out.append(0x2C);
        try out.appendSlice(&[_]u8{ 0, 0, 0, 0 });
        try out.appendSlice(std.mem.asBytes(&std.mem.nativeToLittle(u16, out_w)));
        try out.appendSlice(std.mem.asBytes(&std.mem.nativeToLittle(u16, out_h)));
        try out.append(0);
        try out.append(8); // LZW min code size = 8

        lzw.clearRetainingCapacity();
        var bit_buf: u32 = 0;
        var bit_cnt: u5 = 0;

        const Emit = struct {
            fn push(buf: *std.ArrayList(u8), bb: *u32, bc: *u5, code: u32) !void {
                bb.* |= (code & 0x1FF) << bc.*;
                var cnt: u32 = @as(u32, bc.*) + 9;
                while (cnt >= 8) {
                    try buf.append(@intCast(bb.* & 0xFF));
                    bb.* >>= 8;
                    cnt -= 8;
                }
                bc.* = @intCast(cnt);
            }
        };

        try Emit.push(&lzw, &bit_buf, &bit_cnt, 256); // CLEAR
        var since_clear: usize = 0;
        const img = frames[fi * img_sz ..][0..img_sz];

        for (0..H) |y| {
            for (0..scale) |_| {
                for (0..W) |x| {
                    const rgb = pixelRgb(img, C, H, W, y, x);
                    const color_idx: u32 = if (C == 1)
                        rgb[0]
                    else
                        (@as(u32, rgb[0]) * 5 / 255) * 36 +
                            (@as(u32, rgb[1]) * 5 / 255) * 6 +
                            (@as(u32, rgb[2]) * 5 / 255);

                    for (0..scale) |_| {
                        try Emit.push(&lzw, &bit_buf, &bit_cnt, color_idx);
                        since_clear += 1;
                        if (since_clear == 250) {
                            try Emit.push(&lzw, &bit_buf, &bit_cnt, 256);
                            since_clear = 0;
                        }
                    }
                }
            }
        }
        try Emit.push(&lzw, &bit_buf, &bit_cnt, 257); // EOI
        if (bit_cnt > 0) try lzw.append(@intCast(bit_buf & 0xFF));

        var pos: usize = 0;
        while (pos < lzw.items.len) {
            const chunk = @min(lzw.items.len - pos, 255);
            try out.append(@intCast(chunk));
            try out.appendSlice(lzw.items[pos .. pos + chunk]);
            pos += chunk;
        }
        try out.append(0); // block terminator
    }
    try out.append(0x3B); // GIF trailer

    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = out.items });
}

// ============================================================================
// 11. CHECKPOINTING & PAPER-FAITHFUL VALIDATION (BPD + PSNR + NN AUDIT)
// ============================================================================

const CKPT_MAGIC: u32 = 0x4444504D; // "DDPM"

fn saveCkpt(alloc: std.mem.Allocator, m: *const Model, path: []const u8) !void {
    const hdr_sz = @sizeOf(u32) + @sizeOf(Cfg) + @sizeOf(usize);
    const param_bytes = m.n_params * @sizeOf(f32);
    const buf = try alloc.alloc(u8, hdr_sz + param_bytes * 2);
    defer alloc.free(buf);

    var pos: usize = 0;
    @memcpy(buf[pos .. pos + 4], std.mem.asBytes(&CKPT_MAGIC));
    pos += 4;
    @memcpy(buf[pos .. pos + @sizeOf(Cfg)], std.mem.asBytes(&m.cfg));
    pos += @sizeOf(Cfg);
    @memcpy(buf[pos .. pos + @sizeOf(usize)], std.mem.asBytes(&m.step));
    pos += @sizeOf(usize);
    @memcpy(buf[pos .. pos + param_bytes], std.mem.sliceAsBytes(m.slab));
    pos += param_bytes;
    @memcpy(buf[pos .. pos + param_bytes], std.mem.sliceAsBytes(m.ema_slab));

    try std.fs.cwd().writeFile(.{ .sub_path = path, .data = buf });
}

fn loadCkpt(alloc: std.mem.Allocator, path: []const u8, rng: *Rng) !Model {
    const raw = try std.fs.cwd().readFileAlloc(alloc, path, 256 * 1024 * 1024);
    defer alloc.free(raw);

    var pos: usize = 0;
    const magic = std.mem.bytesToValue(u32, raw[pos..][0..4]);
    if (magic != CKPT_MAGIC) return error.InvalidCheckpoint;
    pos += 4;
    const cfg = std.mem.bytesToValue(Cfg, raw[pos..][0..@sizeOf(Cfg)]);
    pos += @sizeOf(Cfg);
    const step = std.mem.bytesToValue(usize, raw[pos..][0..@sizeOf(usize)]);
    pos += @sizeOf(usize);

    var m = try Model.init(alloc, cfg, rng);
    m.step = step;
    const param_bytes = m.n_params * @sizeOf(f32);
    @memcpy(std.mem.sliceAsBytes(m.slab), raw[pos .. pos + param_bytes]);
    pos += param_bytes;
    @memcpy(std.mem.sliceAsBytes(m.ema_slab), raw[pos .. pos + param_bytes]);
    return m;
}

// Paper-faithful validation suite (Ho et al. 2020 Table 1 metrics):
//   1. Held-out L_simple MSE across low/mid/high noise buckets vs. trivial 1.0
//   2. Exact Variational Lower Bound in Bits/Dim (Eq. 5-7, L_0 + sum L_t + L_T)
//   3. One-step x0_hat PSNR (dB) at t = {100, 300, 500, 800}
fn isItActuallyLearningOrLyingToMe(
    w: *Worker,
    ema_p: *const Params,
    sched: *const Schedule,
    ds: *const Dataset,
) void {
    const N = w.cfg.imgLen();
    const inv_n_ln2 = 1.0 / (@as(f64, @floatFromInt(N)) * 0.6931471805599453);
    const val_start = (ds.count * 9) / 10;
    const val_cnt = @max(ds.count - val_start, 1);

    var bucket_mse = [3]f64{ 0, 0, 0 };
    var bucket_n = [3]usize{ 0, 0, 0 };
    var kl_mid_sum: f64 = 0.0;
    var kl_mid_n: usize = 0;
    var l0_sum: f64 = 0.0;
    var lt_sum: f64 = 0.0;
    const eval_samples: usize = 48;

    for (0..eval_samples) |k| {
        const x0 = ds.at(val_start + (k % val_cnt));
        const b = k % 3;
        const lo = @max((b * sched.T) / 3, 1);
        const hi = ((b + 1) * sched.T) / 3;
        const t = lo + w.rng.below(@max(hi - lo, 1));

        for (w.eps_buf) |*v| v.* = w.rng.randn();
        slapNoiseOnIt(x0, w.eps_buf, w.xt_buf, sched, t);
        const pred = doTheUnetThing(w, ema_p, w.xt_buf, t);

        var mse: f64 = 0.0;
        var kl_t: f64 = 0.0;
        const rsa = @as(f64, sched.recip_sqrt_alpha[t]);
        const coeff = @as(f64, sched.beta[t]) / @as(f64, sched.sqrt_one_minus_alpha_bar[t]);
        const c1 = @as(f64, sched.post_mean_c1[t]);
        const c2 = @as(f64, sched.post_mean_c2[t]);
        const pvar = @max(@as(f64, sched.posterior_var[t]), 1e-20);

        for (0..N) |i| {
            const d = @as(f64, pred[i] - w.eps_buf[i]);
            mse += d * d;
            const mu_true = c1 * @as(f64, x0[i]) + c2 * @as(f64, w.xt_buf[i]);
            const mu_pred = rsa * (@as(f64, w.xt_buf[i]) - coeff * @as(f64, pred[i]));
            const md = mu_true - mu_pred;
            kl_t += 0.5 * (md * md) / pvar;
        }
        bucket_mse[b] += mse / @as(f64, @floatFromInt(N));
        bucket_n[b] += 1;
        kl_mid_sum += kl_t * inv_n_ln2;
        kl_mid_n += 1;

        // L_0 (discretized Gaussian NLL at t = 0) and L_T (prior KL) on first 16 val images
        if (k < 16) {
            for (w.eps_buf) |*v| v.* = w.rng.randn();
            slapNoiseOnIt(x0, w.eps_buf, w.xt_buf, sched, 0);
            const p0 = doTheUnetThing(w, ema_p, w.xt_buf, 0);
            const sigma0 = @sqrt(@as(f64, sched.beta[0]));
            const rsa0 = @as(f64, sched.recip_sqrt_alpha[0]);
            const coeff0 = @as(f64, sched.beta[0]) / @as(f64, sched.sqrt_one_minus_alpha_bar[0]);
            var nll0: f64 = 0.0;
            var prior_kl: f64 = 0.0;
            const ab_last = @as(f64, sched.alpha_bar[sched.T - 1]);
            for (0..N) |i| {
                const xv = @as(f64, x0[i]);
                const mu0 = rsa0 * (@as(f64, w.xt_buf[i]) - coeff0 * @as(f64, p0[i]));
                const cdf_hi = if (xv > 0.999) 1.0 else stdNormalCdf((xv + (1.0 / 255.0) - mu0) / sigma0);
                const cdf_lo = if (xv < -0.999) 0.0 else stdNormalCdf((xv - (1.0 / 255.0) - mu0) / sigma0);
                nll0 -= @log(@max(cdf_hi - cdf_lo, 1e-12));
                prior_kl += 0.5 * (ab_last * xv * xv + (1.0 - ab_last) - 1.0 - @log(1.0 - ab_last));
            }
            l0_sum += nll0 * inv_n_ln2;
            lt_sum += prior_kl * inv_n_ln2;
        }
    }

    // One-step x0_hat PSNR at 4 noise levels
    const psnr_ts = [4]usize{
        @min(100, sched.T - 1),
        @min(300, sched.T - 1),
        @min(500, sched.T - 1),
        @min(800, sched.T - 1),
    };
    var psnrs = [4]f64{ 0, 0, 0, 0 };
    for (psnr_ts, 0..) |pt, pi| {
        var mse_x0: f64 = 0.0;
        const n_p: usize = 8;
        for (0..n_p) |k| {
            const x0 = ds.at(val_start + (k % val_cnt));
            for (w.eps_buf) |*v| v.* = w.rng.randn();
            slapNoiseOnIt(x0, w.eps_buf, w.xt_buf, sched, pt);
            const pred = doTheUnetThing(w, ema_p, w.xt_buf, pt);
            const inv_sab = 1.0 / @as(f64, sched.sqrt_alpha_bar[pt]);
            const somab = @as(f64, sched.sqrt_one_minus_alpha_bar[pt]);
            for (0..N) |i| {
                const x0_hat = @min(@max((@as(f64, w.xt_buf[i]) - somab * @as(f64, pred[i])) * inv_sab, -1.0), 1.0);
                const d = x0_hat - @as(f64, x0[i]);
                mse_x0 += d * d;
            }
        }
        mse_x0 /= @as(f64, @floatFromInt(n_p * N));
        // Signal range is [-1, 1] -> peak-to-peak = 2.0 -> PSNR = 10*log10(4 / MSE)
        psnrs[pi] = 10.0 * math.log10(4.0 / @max(mse_x0, 1e-10));
    }

    const m0 = bucket_mse[0] / @as(f64, @floatFromInt(bucket_n[0]));
    const m1 = bucket_mse[1] / @as(f64, @floatFromInt(bucket_n[1]));
    const m2 = bucket_mse[2] / @as(f64, @floatFromInt(bucket_n[2]));
    const overall = (m0 + m1 + m2) / 3.0;
    const gain = (1.0 - overall) * 100.0;
    const sign: []const u8 = if (gain >= 0.0) "+" else "";

    const bpd_l0 = l0_sum / 16.0;
    const bpd_lt = lt_sum / 16.0;
    const bpd_mid = (kl_mid_sum / @as(f64, @floatFromInt(kl_mid_n))) * @as(f64, @floatFromInt(sched.T - 1));
    const bpd_total = bpd_l0 + bpd_mid + bpd_lt;

    std.debug.print("\n==================== DDPM SELF-CHECK (EMA weights) ====================\n", .{});
    std.debug.print("  Dataset                        : {s}\n", .{ds.name});
    std.debug.print("  Trivial baseline (eps_hat = 0) : MSE = 1.0000  | Uniform = 8.00 bpd\n", .{});
    std.debug.print("  Low noise  t in [  1, 333)     : MSE = {d:.4}\n", .{m0});
    std.debug.print("  Mid noise  t in [333, 666)     : MSE = {d:.4}\n", .{m1});
    std.debug.print("  High noise t in [666,1000)     : MSE = {d:.4}\n", .{m2});
    std.debug.print("  Overall held-out L_simple      : MSE = {d:.4}  ({s}{d:.1}% vs trivial)\n", .{
        overall, sign, gain,
    });
    std.debug.print("-----------------------------------------------------------------------\n", .{});
    std.debug.print("  Exact VLB Bits/Dim (Ho Eq. 5)  : {d:.3} bpd  (L0={d:.2} + Lt={d:.2} + LT={d:.3})\n", .{
        bpd_total, bpd_l0, bpd_mid, bpd_lt,
    });
    std.debug.print("  1-Step x0_hat PSNR (dB)        : t100={d:.1} | t300={d:.1} | t500={d:.1} | t800={d:.1}\n", .{
        psnrs[0], psnrs[1], psnrs[2], psnrs[3],
    });
    std.debug.print("  VERDICT: [{s}]\n", .{
        if (overall < 0.70 and bpd_total < 8.0) "PASS - GENUINELY DENOISING" else "NEEDS MORE STEPS",
    });
    std.debug.print("=======================================================================\n", .{});
}

// Memorization Audit: finds nearest training image (L2) for each generated sample
// and writes a side-by-side .ppm strip: [Generated | Nearest Train].
fn auditMemorization(
    alloc: std.mem.Allocator,
    samples: []const f32,
    n_samples: usize,
    ds: *const Dataset,
) !void {
    const sz = ds.C * ds.H * ds.W;
    const train_cnt = (ds.count * 9) / 10;
    const strip = try alloc.alloc(f32, n_samples * 2 * sz);
    defer alloc.free(strip);

    var avg_l2: f64 = 0.0;
    for (0..n_samples) |si| {
        const gen = samples[si * sz ..][0..sz];
        var best_idx: usize = 0;
        var best_d2: f64 = math.inf(f64);
        for (0..train_cnt) |ti| {
            const tr = ds.at(ti);
            var d2: f64 = 0.0;
            for (0..sz) |k| {
                const d = @as(f64, gen[k] - tr[k]);
                d2 += d * d;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_idx = ti;
            }
        }
        const rmse = @sqrt(best_d2 / @as(f64, @floatFromInt(sz)));
        avg_l2 += rmse;
        @memcpy(strip[(si * 2 + 0) * sz ..][0..sz], gen);
        @memcpy(strip[(si * 2 + 1) * sz ..][0..sz], ds.at(best_idx));
    }
    avg_l2 /= @as(f64, @floatFromInt(n_samples));
    try writePpmMatrix(alloc, "nn_audit.ppm", strip, n_samples, 2, ds.C, ds.H, ds.W);
    std.debug.print("  Memorization Audit (NN RMSE)   : {d:.4}  (>0.15 = novel synthesis, wrote nn_audit.ppm)\n", .{avg_l2});
}

// ============================================================================
// 12. CLI ENTRY POINT (ZIG 0.13.0)
// ============================================================================

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);

    const mode = if (args.len > 1) args[1] else "train";
    var steps: usize = 500;
    var batch: usize = 8;
    var lr: f32 = 1e-3;
    var c_base: usize = 24;
    var n_threads: usize = std.Thread.getCpuCount() catch 4;
    var save_every: usize = 250;
    var resume_ckpt = false;
    var mnist_path: ?[]const u8 = null;
    var cifar_path: ?[]const u8 = null;
    var cifar_class: ?u8 = null;
    var max_imgs: usize = 5000;

    var ai: usize = 2;
    while (ai < args.len) : (ai += 1) {
        if (std.mem.eql(u8, args[ai], "--steps") and ai + 1 < args.len) {
            ai += 1;
            steps = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--batch") and ai + 1 < args.len) {
            ai += 1;
            batch = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--lr") and ai + 1 < args.len) {
            ai += 1;
            lr = try std.fmt.parseFloat(f32, args[ai]);
        } else if (std.mem.eql(u8, args[ai], "--channels") and ai + 1 < args.len) {
            ai += 1;
            c_base = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--threads") and ai + 1 < args.len) {
            ai += 1;
            n_threads = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--save-every") and ai + 1 < args.len) {
            ai += 1;
            save_every = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--max-imgs") and ai + 1 < args.len) {
            ai += 1;
            max_imgs = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, args[ai], "--resume")) {
            resume_ckpt = true;
        } else if (std.mem.eql(u8, args[ai], "--mnist") and ai + 1 < args.len) {
            ai += 1;
            mnist_path = args[ai];
        } else if (std.mem.eql(u8, args[ai], "--cifar") and ai + 1 < args.len) {
            ai += 1;
            cifar_path = args[ai];
        } else if (std.mem.eql(u8, args[ai], "--class") and ai + 1 < args.len) {
            ai += 1;
            cifar_class = try std.fmt.parseInt(u8, args[ai], 10);
        }
    }

    var rng = Rng.seed(1337);

    var ds = if (cifar_path) |path|
        try loadCifar10Bin(alloc, path, cifar_class, max_imgs)
    else if (mnist_path) |path|
        try loadMnistIdx(alloc, path, max_imgs)
    else
        try makeProceduralDataset(alloc, 512, 16, 16, &rng);
    defer ds.deinit(alloc);

    if (std.mem.eql(u8, mode, "sample")) {
        var m = try loadCkpt(alloc, "ddpm.bin", &rng);
        defer m.deinit(alloc);
        var sched = try Schedule.init(alloc, m.cfg.T);
        defer sched.deinit(alloc);
        var w = try Worker.init(alloc, m.cfg, m.n_params, 9001);
        defer w.deinit(alloc);

        const grid_n: usize = 2;
        const n_gen = grid_n * grid_n;
        const sz = m.cfg.imgLen();
        const grid = try alloc.alloc(f32, n_gen * sz);
        defer alloc.free(grid);
        const filmstrip = try alloc.alloc(f32, n_gen * SNAP_COUNT * sz);
        defer alloc.free(filmstrip);

        for (0..n_gen) |k| {
            std.debug.print("Sampling image {d}/{d}...\n", .{ k + 1, n_gen });
            unfuckTheStatic(
                &w,
                &m.ema_p,
                &sched,
                grid[k * sz ..][0..sz],
                filmstrip[k * SNAP_COUNT * sz ..][0 .. SNAP_COUNT * sz],
                k == 0,
            );
        }
        try writePpmMatrix(alloc, "samples.ppm", grid, grid_n, grid_n, m.cfg.C_in, m.cfg.H, m.cfg.W);
        try writePpmMatrix(alloc, "filmstrip.ppm", filmstrip, n_gen, SNAP_COUNT, m.cfg.C_in, m.cfg.H, m.cfg.W);
        try writeDenoiseGif(alloc, "denoise.gif", filmstrip[0 .. SNAP_COUNT * sz], SNAP_COUNT, m.cfg.C_in, m.cfg.H, m.cfg.W, 4);
        std.debug.print("Saved samples.ppm, filmstrip.ppm, and denoise.gif\n", .{});
        if (ds.C == m.cfg.C_in and ds.H == m.cfg.H and ds.W == m.cfg.W) {
            try auditMemorization(alloc, grid, n_gen, &ds);
        }
        return;
    }

    if (std.mem.eql(u8, mode, "eval")) {
        var m = try loadCkpt(alloc, "ddpm.bin", &rng);
        defer m.deinit(alloc);
        var sched = try Schedule.init(alloc, m.cfg.T);
        defer sched.deinit(alloc);
        var w = try Worker.init(alloc, m.cfg, m.n_params, 7777);
        defer w.deinit(alloc);
        isItActuallyLearningOrLyingToMe(&w, &m.ema_p, &sched, &ds);
        return;
    }

    // Train mode
    var m = if (resume_ckpt)
        try loadCkpt(alloc, "ddpm.bin", &rng)
    else blk: {
        const cfg = Cfg{
            .H = ds.H,
            .W = ds.W,
            .C_in = ds.C,
            .C_base = c_base,
            .groups = 4,
            .T = 1000,
        };
        break :blk try Model.init(alloc, cfg, &rng);
    };
    defer m.deinit(alloc);

    var sched = try Schedule.init(alloc, m.cfg.T);
    defer sched.deinit(alloc);

    const active_threads = @max(@min(n_threads, batch), 1);
    var pool: std.Thread.Pool = undefined;
    try pool.init(.{ .allocator = alloc, .n_jobs = @intCast(active_threads) });
    defer pool.deinit();

    const workers = try alloc.alloc(Worker, active_threads);
    defer {
        for (workers) |*wk| wk.deinit(alloc);
        alloc.free(workers);
    }
    for (workers, 0..) |*wk, wi| {
        wk.* = try Worker.init(alloc, m.cfg, m.n_params, 1337 + @as(u64, wi) * 7919);
    }

    std.debug.print(
        "ddpm.zig | {s} ({d} imgs) | {d}x{d}x{d} | C={d} | params={d} | SIMD={d} | threads={d} | batch={d} | steps={d}\n",
        .{ ds.name, ds.count, m.cfg.H, m.cfg.W, m.cfg.C_in, m.cfg.C_base, m.n_params, VEC, active_threads, batch, steps },
    );

    const train_cnt = (ds.count * 9) / 10;
    var timer = try std.time.Timer.start();

    // Algorithm 1 (Ho et al., 2020) — lock-free multi-threaded mini-batch
    for (0..steps) |step| {
        const step_t0 = timer.read();
        var wg: std.Thread.WaitGroup = .{};

        const base_chunk = batch / active_threads;
        const rem = batch % active_threads;
        for (workers, 0..) |*wk, wi| {
            const n_samp = base_chunk + (if (wi < rem) @as(usize, 1) else 0);
            if (n_samp > 0) {
                pool.spawnWg(&wg, trainWorkerChunk, .{ wk, &m.p, &sched, &ds, train_cnt, n_samp });
            }
        }
        pool.waitAndWork(&wg);

        reduceGradsSimd(m.grad_slab, workers);
        var loss_sum: f32 = 0.0;
        for (workers) |*wk| loss_sum += wk.loss_acc;

        const cur_lr = cosineLr(lr, step, steps);
        const gnorm = pleaseConverge(&m, cur_lr, 1.0 / @as(f32, @floatFromInt(batch)), 0.999);

        if (step % 25 == 0 or step == steps - 1) {
            const ms = @as(f64, @floatFromInt(timer.read() - step_t0)) / 1e6;
            const ips = @as(f64, @floatFromInt(batch)) / (@max(ms, 0.001) / 1000.0);
            std.debug.print("[{d:4}/{d:4}] L_simple={d:.4}  gnorm={d:.2}  lr={e:.2}  {d:.1} ms/step ({d:.1} img/s)\n", .{
                step, steps, loss_sum / @as(f32, @floatFromInt(batch)), gnorm, cur_lr, ms, ips,
            });
        }
        if (save_every > 0 and step > 0 and step % save_every == 0) {
            try saveCkpt(alloc, &m, "ddpm.bin");
        }
    }

    try saveCkpt(alloc, &m, "ddpm.bin");
    std.debug.print("Saved ddpm.bin (total step={d})\n", .{m.step});

    isItActuallyLearningOrLyingToMe(&workers[0], &m.ema_p, &sched, &ds);

    const sz = m.cfg.imgLen();
    const sample_img = try alloc.alloc(f32, sz);
    defer alloc.free(sample_img);
    const snaps = try alloc.alloc(f32, SNAP_COUNT * sz);
    defer alloc.free(snaps);

    unfuckTheStatic(&workers[0], &m.ema_p, &sched, sample_img, snaps, true);
    try writePpmMatrix(alloc, "filmstrip.ppm", snaps, 1, SNAP_COUNT, m.cfg.C_in, m.cfg.H, m.cfg.W);
    try writeDenoiseGif(alloc, "denoise.gif", snaps, SNAP_COUNT, m.cfg.C_in, m.cfg.H, m.cfg.W, 4);
    try auditMemorization(alloc, sample_img, 1, &ds);
    std.debug.print("Saved filmstrip.ppm, denoise.gif, and nn_audit.ppm\n", .{});
}

// ============================================================================
// 13. FINITE-DIFFERENCE GRADCHECK & SANITY TESTS (`zig test ddpm.zig`)
// ============================================================================

test "evilFastExp accuracy" {
    var i: i32 = -150;
    while (i <= 150) : (i += 1) {
        const x = @as(f32, @floatFromInt(i)) * 0.1;
        const ref = @exp(x);
        const got = evilFastExpScalar(x);
        const rel = @abs(got - ref) / @max(ref, 1e-30);
        try std.testing.expect(rel < 1e-4);
    }
}

test "full RGB U-Net finite-difference gradcheck" {
    const alloc = std.testing.allocator;
    var rng = Rng.seed(42);
    const cfg = Cfg{ .H = 8, .W = 8, .C_in = 3, .C_base = 4, .groups = 2, .T = 100 };

    var m = try Model.init(alloc, cfg, &rng);
    defer m.deinit(alloc);
    var w = try Worker.init(alloc, cfg, m.n_params, 99);
    defer w.deinit(alloc);
    fillKaiming(m.p.head_c.w, cfg.C_base * 9, &rng);

    const N = cfg.imgLen();
    for (0..N) |i| {
        w.xt_buf[i] = rng.randn() * 0.5;
        w.eps_buf[i] = rng.randn() * 0.5;
    }

    @memset(w.grad_slab, 0.0);
    _ = doTheUnetThing(&w, &m.p, w.xt_buf, 37);
    _ = undoTheUnetThing(&w, &m.p, w.xt_buf, w.eps_buf);

    const delta: f32 = 1e-3;
    const stride = @max(m.n_params / 64, 1);
    var i: usize = 0;
    while (i < m.n_params) : (i += stride) {
        const orig = m.slab[i];
        m.slab[i] = orig + delta;
        const p_plus = doTheUnetThing(&w, &m.p, w.xt_buf, 37);
        var lp: f32 = 0.0;
        for (0..N) |k| lp += (p_plus[k] - w.eps_buf[k]) * (p_plus[k] - w.eps_buf[k]);
        lp /= @as(f32, @floatFromInt(N));

        m.slab[i] = orig - delta;
        const p_minus = doTheUnetThing(&w, &m.p, w.xt_buf, 37);
        var lm: f32 = 0.0;
        for (0..N) |k| lm += (p_minus[k] - w.eps_buf[k]) * (p_minus[k] - w.eps_buf[k]);
        lm /= @as(f32, @floatFromInt(N));

        m.slab[i] = orig;

        const num = (lp - lm) / (2.0 * delta);
        const ana = w.grad_slab[i];
        const abs_err = @abs(num - ana);
        const rel_err = abs_err / @max(@abs(num) + @abs(ana), 1e-4);
        if (rel_err > 5e-2 and abs_err > 2e-3) {
            std.debug.print("GRADCHECK FAIL idx={d}: num={d:.6} ana={d:.6} abs={e:.2}\n", .{ i, num, ana, abs_err });
            return error.GradcheckFailed;
        }
    }
}
