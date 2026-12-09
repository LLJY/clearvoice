//! Takuya Ooura's `fft4g.c` real FFT as WebRTC 0.3.1 wraps it (`RealFourierOoura`), for the one
//! size the beamformer uses: 256 real samples, 129 complex bins.
//!
//! The transform is a literal port of `WebRtc_rdft` / `cft1st` / `cftmdl` / `cftfsub` /
//! `cftbsub` / `rftfsub` / `rftbsub` / `bitrv2` with `n = 256`, plus the wrapper's conjugation and
//! `2/n` inverse scale. The twiddle tables come from the same libm calls (`sincos`, `cos` of a
//! float argument widened to double) and are built once.
//!
//! # Contraction
//!
//! GCC compiled `fft4g.c` with `-O3 -march=znver4`, so many `a*b + c*d` became FMAs, and *which*
//! of the two products is fused depends on how the loop was vectorized. For `n = 256` the
//! reference runs:
//!
//! * `cft1st`'s 15-iteration loop as a single masked AVX-512 vector iteration: for the complex
//!   twiddle products the real part fuses the *second* product (`wr*xr` rounded, `-wi*xi`
//!   fused) and the imaginary part the first;
//! * `cftmdl` (`l = 8`, `l = 32`) as scalar code: the first product is fused everywhere;
//! * `rftfsub` / `rftbsub` as vector loops of 16, 8 and 4 iterations followed by scalar
//!   iterations. In the vector loops `yi` fuses its second product, in the scalar ones its first
//!   (`yr` is the same in both); [`RANGES`] says which form each of the 63 iterations used, for the
//!   update of `a[j..]` and of `a[k..]` separately (the 8-wide epilogue mixes them).
//!
//! The patterns were found from GCC's dump of the optimized code and checked against the
//! installed library's exported `WebRtc_rdft`: 4000 random vectors in each direction, bit for
//! bit.

pub(crate) const N: usize = 256;
/// Complex bins of a real FFT of [`N`] samples.
pub(crate) const BINS: usize = N / 2 + 1;

/// Plane length of a [`Spectrum`]: the bins rounded up to whole vectors of 16, so lane loads
/// never run off the end. The padding stays zero.
pub(crate) const PLANE: usize = 144;

/// The 129 bins of one real FFT, as separate real and imaginary planes so that per-bin
/// processing vectorizes across bins.
#[derive(Clone, Copy)]
pub(crate) struct Spectrum {
    pub re: [f32; PLANE],
    pub im: [f32; PLANE],
}

impl Default for Spectrum {
    fn default() -> Self {
        Self {
            re: [0.0; PLANE],
            im: [0.0; PLANE],
        }
    }
}

const NW: usize = N / 4;
const NC: usize = N / 4;
/// `atanf(1.0f)`, which GCC folds at compile time. WebRTC's own literal, kept as written (not
/// `FRAC_PI_4`) so that the tables stay bit-identical.
#[allow(clippy::approx_constant)]
const ATAN_1: f32 = 0.785_398_2;

/// How the reference's `yi = wkr*xi +/- wki*xr` was contracted, for the update of `a[j..]` and
/// of `a[k..]` (`k = n - j`) separately: the vector form fuses the second product, the scalar
/// form the first. The 63 iterations were split into three 16-wide vector iterations (`0..48`),
/// an 8-wide SLP epilogue (`48..56`) that updates `a[j..]` in vector form but `a[k..]` through
/// the scalar-form `fmaddsub`, a 4-wide vector epilogue (`56..60`) and three scalar iterations
/// (`60..63`). `(j side vector, k side vector)` per range:
const RANGES: [(usize, bool, bool); 4] = [
    (48, true, true),
    (56, true, false),
    (60, true, true),
    (63, false, false),
];

/// Bit-reversal permutation table of `bitrv2` for `n = 256` (`ip[2..]` in the C code).
fn bitrv2_table(n: usize, ip: &mut [usize]) -> usize {
    ip[0] = 0;
    let mut l = n;
    let mut m = 1;
    while (m << 3) < l {
        l >>= 1;
        for j in 0..m {
            ip[m + j] = ip[j] + l;
        }
        m <<= 1;
    }
    assert!(
        (m << 3) != l,
        "only the `n = 64` and `n = 256` layouts are ported"
    );
    m
}

fn bitrv2(n: usize, ip: &[usize], m: usize, a: &mut [f32]) {
    debug_assert!(n == 64 || n == 256);
    let m2 = 2 * m;
    for k in 1..m {
        for j in 0..k {
            let mut j1 = 2 * j + ip[k];
            let mut k1 = 2 * k + ip[j];
            a.swap(j1, k1);
            a.swap(j1 + 1, k1 + 1);
            j1 += m2;
            k1 += m2;
            a.swap(j1, k1);
            a.swap(j1 + 1, k1 + 1);
        }
    }
}

/// Real FFT of 256 samples with the tables built.
pub(crate) struct RealFft {
    /// Twiddles `w[0..64)` and the real-FFT cosine/sine table `w[64..128)`.
    w: [f32; BINS],
    /// `ip[2..]` for `n = 256`.
    ip: [usize; 16],
    ip_m: usize,
    /// `bitrv2` as a permutation of the 128 complex slots: `a[i] = a_old[permutation[i]]`.
    permutation: [u8; N / 2],
}

impl RealFft {
    pub fn new() -> Self {
        let mut w = [0.0f32; BINS];
        // makewt(nw = 64): twiddles, then bit-reversed with the n = 64 table.
        let nwh = NW >> 1;
        let delta = ATAN_1 / nwh as f32;
        w[0] = 1.0;
        w[1] = 0.0;
        w[nwh] = super::cmath::cos_f64(f64::from(delta * nwh as f32)) as f32;
        w[nwh + 1] = w[nwh];
        let mut j = 2;
        while j < nwh {
            let (s, c) = super::cmath::sincos_f64(f64::from(delta * j as f32));
            let (x, y) = (c as f32, s as f32);
            w[j] = x;
            w[j + 1] = y;
            w[NW - j] = y;
            w[NW - j + 1] = x;
            j += 2;
        }
        let mut ip64 = [0usize; 16];
        let m64 = bitrv2_table(NW, &mut ip64);
        bitrv2(NW, &ip64, m64, &mut w[..NW]);

        // makect(nc = 64) at w + nw.
        let nch = NC >> 1;
        let delta = ATAN_1 / nch as f32;
        let c = &mut w[NW..];
        c[0] = super::cmath::cos_f64(f64::from(delta * nch as f32)) as f32;
        c[nch] = 0.5 * c[0];
        for j in 1..nch {
            let (s, co) = super::cmath::sincos_f64(f64::from(delta * j as f32));
            c[j] = 0.5 * co as f32;
            c[NC - j] = 0.5 * s as f32;
        }

        let mut ip = [0usize; 16];
        let ip_m = bitrv2_table(N, &mut ip);
        // bitrv2 swaps disjoint pairs of complex slots, so it is its own inverse.
        let mut slots = [0.0f32; N];
        for (i, pair) in slots.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair[0] = i as f32;
        }
        bitrv2(N, &ip, ip_m, &mut slots);
        let mut permutation = [0u8; N / 2];
        for (p, pair) in permutation.iter_mut().zip(slots.as_chunks::<2>().0) {
            *p = pair[0] as u8;
        }
        Self {
            w,
            ip,
            ip_m,
            permutation,
        }
    }

    /// `RealFourierOoura::Forward`: 256 reals to 129 complex bins (conjugated, as WebRTC does).
    #[inline(always)]
    pub fn forward(&self, src: &[f32; N], dst: &mut Spectrum) {
        let mut a = [0.0f32; N];
        for (pair, &p) in a.as_chunks_mut::<2>().0.iter_mut().zip(&self.permutation) {
            let p = 2 * usize::from(p);
            pair.copy_from_slice(&src[p..p + 2]);
        }
        cftfsub(&mut a, &self.w);
        rftfsub(&mut a, &self.w[NW..]);
        let xi = a[0] - a[1];
        a[0] += a[1];
        a[1] = xi;
        dst.re[0] = a[0];
        dst.im[0] = -0.0;
        dst.re[BINS - 1] = a[1];
        dst.im[BINS - 1] = -0.0;
        for k in 1..BINS - 1 {
            dst.re[k] = a[2 * k];
            dst.im[k] = -a[2 * k + 1];
        }
    }

    /// `RealFourierOoura::Inverse`: 129 complex bins to 256 reals, scaled by `2 / 256`.
    #[inline(always)]
    pub fn inverse(&self, src: &Spectrum, dst: &mut [f32; N]) {
        for k in 0..BINS - 1 {
            dst[2 * k] = src.re[k];
            dst[2 * k + 1] = -src.im[k];
        }
        dst[1] = src.re[BINS - 1];
        self.rdft_backward(dst);
        const SCALE: f32 = 2.0 / N as f32;
        for v in dst.iter_mut() {
            *v *= SCALE;
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    fn rdft_forward(&self, a: &mut [f32; N]) {
        bitrv2(N, &self.ip, self.ip_m, a);
        cftfsub(a, &self.w);
        rftfsub(a, &self.w[NW..]);
        let xi = a[0] - a[1];
        a[0] += a[1];
        a[1] = xi;
    }

    #[inline(always)]
    fn rdft_backward(&self, a: &mut [f32; N]) {
        a[1] = 0.5 * (a[0] - a[1]);
        a[0] -= a[1];
        rftbsub(a, &self.w[NW..]);
        bitrv2(N, &self.ip, self.ip_m, a);
        cftbsub(a, &self.w);
    }

    /// `WebRtc_rdft(256, isgn, a, ..)`, for checking against the C library.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn rdft(&self, isgn: i32, a: &mut [f32; N]) {
        if isgn >= 0 {
            self.rdft_forward(a);
        } else {
            self.rdft_backward(a);
        }
    }
}

/// `cftfsub` for n = 256: the radix-4 passes, then a final radix-2 pass.
#[inline(always)]
fn cftfsub(a: &mut [f32; N], w: &[f32]) {
    cft1st(a, w);
    cftmdl(a, 8, w);
    cftmdl(a, 32, w);
    let l = 128;
    for j in (0..l).step_by(2) {
        let j1 = j + l;
        let x0r = a[j] - a[j1];
        let x0i = a[j + 1] - a[j1 + 1];
        a[j] += a[j1];
        a[j + 1] += a[j1 + 1];
        a[j1] = x0r;
        a[j1 + 1] = x0i;
    }
}

/// `cftbsub` for n = 256.
#[inline(always)]
fn cftbsub(a: &mut [f32; N], w: &[f32]) {
    cft1st(a, w);
    cftmdl(a, 8, w);
    cftmdl(a, 32, w);
    let l = 128;
    for j in (0..l).step_by(2) {
        let j1 = j + l;
        let x0r = a[j] - a[j1];
        let x0i = -a[j + 1] + a[j1 + 1];
        a[j] += a[j1];
        a[j + 1] = -a[j + 1] - a[j1 + 1];
        a[j1] = x0r;
        a[j1 + 1] = x0i;
    }
}

/// `wk3 = (wk1r - 2*wk2i*wk1i, 2*wk2i*wk1r - wk1i)`, both fused as GCC did.
#[inline(always)]
fn wk3(wk2: f32, wk1r: f32, wk1i: f32) -> (f32, f32) {
    let t = 2.0 * wk2;
    ((-t).mul_add(wk1i, wk1r), t.mul_add(wk1r, -wk1i))
}

#[inline(always)]
fn cft1st(a: &mut [f32; N], w: &[f32]) {
    let mut x0r = a[0] + a[2];
    let mut x0i = a[1] + a[3];
    let mut x1r = a[0] - a[2];
    let mut x1i = a[1] - a[3];
    let mut x2r = a[4] + a[6];
    let mut x2i = a[5] + a[7];
    let mut x3r = a[4] - a[6];
    let mut x3i = a[5] - a[7];
    a[0] = x0r + x2r;
    a[1] = x0i + x2i;
    a[4] = x0r - x2r;
    a[5] = x0i - x2i;
    a[2] = x1r - x3i;
    a[3] = x1i + x3r;
    a[6] = x1r + x3i;
    a[7] = x1i - x3r;
    let wk1r = w[2];
    x0r = a[8] + a[10];
    x0i = a[9] + a[11];
    x1r = a[8] - a[10];
    x1i = a[9] - a[11];
    x2r = a[12] + a[14];
    x2i = a[13] + a[15];
    x3r = a[12] - a[14];
    x3i = a[13] - a[15];
    a[8] = x0r + x2r;
    a[9] = x0i + x2i;
    a[12] = x2i - x0i;
    a[13] = x0r - x2r;
    x0r = x1r - x3i;
    x0i = x1i + x3r;
    a[10] = wk1r * (x0r - x0i);
    a[11] = wk1r * (x0r + x0i);
    x0r = x3i + x1r;
    x0i = x3r - x1i;
    a[14] = wk1r * (x0i - x0r);
    a[15] = wk1r * (x0i + x0r);
    let mut k1 = 0;
    let mut j = 16;
    while j < N {
        k1 += 2;
        let k2 = 2 * k1;
        let wk2r = w[k1];
        let wk2i = w[k1 + 1];
        let wk1r = w[k2];
        let wk1i = w[k2 + 1];
        let (wk3r, wk3i) = wk3(wk2i, wk1r, wk1i);
        x0r = a[j] + a[j + 2];
        x0i = a[j + 1] + a[j + 3];
        x1r = a[j] - a[j + 2];
        x1i = a[j + 1] - a[j + 3];
        x2r = a[j + 4] + a[j + 6];
        x2i = a[j + 5] + a[j + 7];
        x3r = a[j + 4] - a[j + 6];
        x3i = a[j + 5] - a[j + 7];
        a[j] = x0r + x2r;
        a[j + 1] = x0i + x2i;
        x0r -= x2r;
        x0i -= x2i;
        a[j + 4] = (-wk2i).mul_add(x0i, wk2r * x0r);
        a[j + 5] = wk2r.mul_add(x0i, x0r * wk2i);
        x0r = x1r - x3i;
        x0i = x1i + x3r;
        a[j + 2] = (-wk1i).mul_add(x0i, wk1r * x0r);
        a[j + 3] = wk1r.mul_add(x0i, x0r * wk1i);
        x0r = x1r + x3i;
        x0i = x1i - x3r;
        a[j + 6] = (-wk3i).mul_add(x0i, wk3r * x0r);
        a[j + 7] = wk3r.mul_add(x0i, x0r * wk3i);
        let wk1r = w[k2 + 2];
        let wk1i = w[k2 + 3];
        let (wk3r, wk3i) = wk3(wk2r, wk1r, wk1i);
        x0r = a[j + 8] + a[j + 10];
        x0i = a[j + 9] + a[j + 11];
        x1r = a[j + 8] - a[j + 10];
        x1i = a[j + 9] - a[j + 11];
        x2r = a[j + 12] + a[j + 14];
        x2i = a[j + 13] + a[j + 15];
        x3r = a[j + 12] - a[j + 14];
        x3i = a[j + 13] - a[j + 15];
        a[j + 8] = x0r + x2r;
        a[j + 9] = x0i + x2i;
        x0r -= x2r;
        x0i -= x2i;
        a[j + 12] = (-wk2r).mul_add(x0i, (-wk2i) * x0r);
        a[j + 13] = (-wk2i).mul_add(x0i, wk2r * x0r);
        x0r = x1r - x3i;
        x0i = x1i + x3r;
        a[j + 10] = (-wk1i).mul_add(x0i, wk1r * x0r);
        a[j + 11] = wk1r.mul_add(x0i, x0r * wk1i);
        x0r = x1r + x3i;
        x0i = x1i - x3r;
        a[j + 14] = (-wk3i).mul_add(x0i, wk3r * x0r);
        a[j + 15] = wk3r.mul_add(x0i, x0r * wk3i);
        j += 16;
    }
}

/// `cftmdl(n = 256, l, ..)` for `l = 8` and `l = 32` (scalar in the reference).
#[inline(always)]
fn cftmdl(a: &mut [f32; N], l: usize, w: &[f32]) {
    let m = l << 2;
    for j in (0..l).step_by(2) {
        let j1 = j + l;
        let j2 = j1 + l;
        let j3 = j2 + l;
        let x0r = a[j] + a[j1];
        let x0i = a[j + 1] + a[j1 + 1];
        let x1r = a[j] - a[j1];
        let x1i = a[j + 1] - a[j1 + 1];
        let x2r = a[j2] + a[j3];
        let x2i = a[j2 + 1] + a[j3 + 1];
        let x3r = a[j2] - a[j3];
        let x3i = a[j2 + 1] - a[j3 + 1];
        a[j] = x0r + x2r;
        a[j + 1] = x0i + x2i;
        a[j2] = x0r - x2r;
        a[j2 + 1] = x0i - x2i;
        a[j1] = x1r - x3i;
        a[j1 + 1] = x1i + x3r;
        a[j3] = x1r + x3i;
        a[j3 + 1] = x1i - x3r;
    }
    let wk1r = w[2];
    for j in (m..l + m).step_by(2) {
        let j1 = j + l;
        let j2 = j1 + l;
        let j3 = j2 + l;
        let x0r = a[j] + a[j1];
        let x0i = a[j + 1] + a[j1 + 1];
        let x1r = a[j] - a[j1];
        let x1i = a[j + 1] - a[j1 + 1];
        let x2r = a[j2] + a[j3];
        let x2i = a[j2 + 1] + a[j3 + 1];
        let x3r = a[j2] - a[j3];
        let x3i = a[j2 + 1] - a[j3 + 1];
        a[j] = x0r + x2r;
        a[j + 1] = x0i + x2i;
        a[j2] = x2i - x0i;
        a[j2 + 1] = x0r - x2r;
        let x0r = x1r - x3i;
        let x0i = x1i + x3r;
        a[j1] = wk1r * (x0r - x0i);
        a[j1 + 1] = wk1r * (x0r + x0i);
        let x0r = x3i + x1r;
        let x0i = x3r - x1i;
        a[j3] = wk1r * (x0i - x0r);
        a[j3 + 1] = wk1r * (x0i + x0r);
    }
    let mut k1 = 0;
    let m2 = 2 * m;
    let mut k = m2;
    while k < N {
        k1 += 2;
        let k2 = 2 * k1;
        let wk2r = w[k1];
        let wk2i = w[k1 + 1];
        let wk1r = w[k2];
        let wk1i = w[k2 + 1];
        let (wk3r, wk3i) = wk3(wk2i, wk1r, wk1i);
        for j in (k..l + k).step_by(2) {
            let (j1, j2, j3) = (j + l, j + 2 * l, j + 3 * l);
            let x0r = a[j] + a[j1];
            let x0i = a[j + 1] + a[j1 + 1];
            let x1r = a[j] - a[j1];
            let x1i = a[j + 1] - a[j1 + 1];
            let x2r = a[j2] + a[j3];
            let x2i = a[j2 + 1] + a[j3 + 1];
            let x3r = a[j2] - a[j3];
            let x3i = a[j2 + 1] - a[j3 + 1];
            a[j] = x0r + x2r;
            a[j + 1] = x0i + x2i;
            let x0r = x0r - x2r;
            let x0i = x0i - x2i;
            a[j2] = wk2r.mul_add(x0r, -(wk2i * x0i));
            a[j2 + 1] = wk2r.mul_add(x0i, wk2i * x0r);
            let x0r = x1r - x3i;
            let x0i = x1i + x3r;
            a[j1] = wk1r.mul_add(x0r, -(wk1i * x0i));
            a[j1 + 1] = wk1r.mul_add(x0i, wk1i * x0r);
            let x0r = x1r + x3i;
            let x0i = x1i - x3r;
            a[j3] = wk3r.mul_add(x0r, -(wk3i * x0i));
            a[j3 + 1] = wk3r.mul_add(x0i, wk3i * x0r);
        }
        let wk1r = w[k2 + 2];
        let wk1i = w[k2 + 3];
        let (wk3r, wk3i) = wk3(wk2r, wk1r, wk1i);
        for j in (k + m..l + (k + m)).step_by(2) {
            let (j1, j2, j3) = (j + l, j + 2 * l, j + 3 * l);
            let x0r = a[j] + a[j1];
            let x0i = a[j + 1] + a[j1 + 1];
            let x1r = a[j] - a[j1];
            let x1i = a[j + 1] - a[j1 + 1];
            let x2r = a[j2] + a[j3];
            let x2i = a[j2 + 1] + a[j3 + 1];
            let x3r = a[j2] - a[j3];
            let x3i = a[j2 + 1] - a[j3 + 1];
            a[j] = x0r + x2r;
            a[j + 1] = x0i + x2i;
            let x0r = x0r - x2r;
            let x0i = x0i - x2i;
            a[j2] = (-wk2i).mul_add(x0r, -(wk2r * x0i));
            a[j2 + 1] = (-wk2i).mul_add(x0i, wk2r * x0r);
            let x0r = x1r - x3i;
            let x0i = x1i + x3r;
            a[j1] = wk1r.mul_add(x0r, -(wk1i * x0i));
            a[j1 + 1] = wk1r.mul_add(x0i, wk1i * x0r);
            let x0r = x1r + x3i;
            let x0i = x1i - x3r;
            a[j3] = wk3r.mul_add(x0r, -(wk3i * x0i));
            a[j3 + 1] = wk3r.mul_add(x0i, wk3i * x0r);
        }
        k += m2;
    }
}

/// One iteration of `rftfsub` (`j = 2 * (iteration + 1)`).
#[inline(always)]
fn rftfsub_step<const J_VECTOR: bool, const K_VECTOR: bool>(
    a: &mut [f32; N],
    c: &[f32],
    iteration: usize,
) {
    let j = 2 * (iteration + 1);
    let k = N - j;
    let kk = iteration + 1;
    let wkr = 0.5 - c[NC - kk];
    let wki = c[kk];
    let xr = a[j] - a[k];
    let xi = a[j + 1] + a[k + 1];
    let yr = wkr.mul_add(xr, -(wki * xi));
    let yi_vector = wki.mul_add(xr, wkr * xi);
    let yi_scalar = wkr.mul_add(xi, wki * xr);
    a[j] -= yr;
    a[j + 1] -= if J_VECTOR { yi_vector } else { yi_scalar };
    a[k] += yr;
    a[k + 1] -= if K_VECTOR { yi_vector } else { yi_scalar };
}

/// `rftfsub(256, a, 64, c)` (`ks = 1`, so `kk = iteration + 1`).
#[inline(always)]
fn rftfsub(a: &mut [f32; N], c: &[f32]) {
    let mut start = 0;
    for (end, j_vector, k_vector) in RANGES {
        for iteration in start..end {
            match (j_vector, k_vector) {
                (true, true) => rftfsub_step::<true, true>(a, c, iteration),
                (true, false) => rftfsub_step::<true, false>(a, c, iteration),
                _ => rftfsub_step::<false, false>(a, c, iteration),
            }
        }
        start = end;
    }
}

/// One iteration of `rftbsub`.
#[inline(always)]
fn rftbsub_step<const J_VECTOR: bool, const K_VECTOR: bool>(
    a: &mut [f32; N],
    c: &[f32],
    iteration: usize,
) {
    let j = 2 * (iteration + 1);
    let k = N - j;
    let kk = iteration + 1;
    let wkr = 0.5 - c[NC - kk];
    let wki = c[kk];
    let xr = a[j] - a[k];
    let xi = a[j + 1] + a[k + 1];
    let yr = wkr.mul_add(xr, wki * xi);
    let yi_vector = (-wki).mul_add(xr, wkr * xi);
    let yi_scalar = xi.mul_add(wkr, -(wki * xr));
    a[j] -= yr;
    a[j + 1] = (if J_VECTOR { yi_vector } else { yi_scalar }) - a[j + 1];
    a[k] += yr;
    a[k + 1] = (if K_VECTOR { yi_vector } else { yi_scalar }) - a[k + 1];
}

/// `rftbsub(256, a, 64, c)`.
#[inline(always)]
fn rftbsub(a: &mut [f32; N], c: &[f32]) {
    a[1] = -a[1];
    let mut start = 0;
    for (end, j_vector, k_vector) in RANGES {
        for iteration in start..end {
            match (j_vector, k_vector) {
                (true, true) => rftbsub_step::<true, true>(a, c, iteration),
                (true, false) => rftbsub_step::<true, false>(a, c, iteration),
                _ => rftbsub_step::<false, false>(a, c, iteration),
            }
        }
        start = end;
    }
    a[N / 2 + 1] = -a[N / 2 + 1];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_input() -> [f32; N] {
        let mut state = 99u32;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        })
    }

    /// The bins are the DFT `sum x[n] e^{-j 2 pi k n / N}` (Ooura's transform returns its
    /// conjugate and the wrapper conjugates it back) and the inverse undoes it.
    #[test]
    fn matches_the_dft_and_inverts_it() {
        let fft = RealFft::new();
        let x = test_input();
        let mut spectrum = Spectrum::default();
        fft.forward(&x, &mut spectrum);
        for k in [0usize, 1, 2, 17, 64, 100, 127, 128] {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, v) in x.iter().enumerate() {
                let phase = 2.0 * std::f64::consts::PI * (k * n % N) as f64 / N as f64;
                re += f64::from(*v) * phase.cos();
                im += f64::from(*v) * phase.sin();
            }
            assert!((f64::from(spectrum.re[k]) - re).abs() < 1e-4, "bin {k} re");
            assert!((f64::from(spectrum.im[k]) + im).abs() < 1e-4, "bin {k} im");
        }
        let mut back = [0.0f32; N];
        fft.inverse(&spectrum, &mut back);
        let scale = back
            .iter()
            .zip(&x)
            .map(|(b, x)| f64::from(*b / *x))
            .sum::<f64>()
            / N as f64;
        assert!((scale - 1.0).abs() < 1e-3, "round trip scale {scale}");
        for (b, x) in back.iter().zip(&x) {
            assert!((f64::from(*b) - f64::from(*x)).abs() < 1e-5);
        }
    }
}
