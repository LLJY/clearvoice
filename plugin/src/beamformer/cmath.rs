//! The libm and libgcc entry points the WebRTC 0.3.1 code calls, and `std::complex<float>`.
//!
//! Where the reference calls libm the port calls the same symbol (`j0`, `sincos`, `sincosf`,
//! `cos`, `cosf`, `hypotf`, `csqrtf`) instead of re-deriving it, so a port built and run against
//! the same glibc is bit-identical by construction, whatever that glibc's internals are. They
//! are declared here rather than reached through `f32::hypot`/`f64::cos`, which LLVM may fold,
//! split or merge.
//!
//! `C32` follows GCC's `complex<float>` lowering as compiled into the reference: `cmul` is the
//! contracted product, `cmul_plain` the one GCC left unfused, and both fall back to libgcc's
//! `__mulsc3` when either part is NaN, which only matters for NaN or infinite input. The two
//! libgcc routines are ported because Rust's own `__divsc3`/`__mulsc3` differ.

/// `std::complex<float>`; `repr(C)` so it can cross the libm/libgcc ABI by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct C32 {
    pub re: f32,
    pub im: f32,
}

pub(crate) const ZERO: C32 = C32 { re: 0.0, im: 0.0 };

unsafe extern "C" {
    fn j0(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn cosf(x: f32) -> f32;
    fn sincos(x: f64, sin: *mut f64, cos: *mut f64);
    fn sincosf(x: f32, sin: *mut f32, cos: *mut f32);
    fn hypotf(x: f32, y: f32) -> f32;
    fn csqrtf(z: C32) -> C32;
}

/// `j0` of a double (the reference widens its float argument and narrows the result).
pub(crate) fn bessel_j0(x: f32) -> f32 {
    // SAFETY: pure libm function.
    unsafe { j0(f64::from(x)) as f32 }
}

pub(crate) fn cos_f64(x: f64) -> f64 {
    // SAFETY: pure libm function.
    unsafe { cos(x) }
}

pub(crate) fn cos_f32(x: f32) -> f32 {
    // SAFETY: pure libm function.
    unsafe { cosf(x) }
}

/// `(sin, cos)` of a double, as GCC's `cexpi` expands to.
pub(crate) fn sincos_f64(x: f64) -> (f64, f64) {
    let (mut s, mut c) = (0.0, 0.0);
    // SAFETY: both pointers are valid for a write.
    unsafe { sincos(x, &mut s, &mut c) };
    (s, c)
}

/// `(sin, cos)` of a float.
pub(crate) fn sincos_f32(x: f32) -> (f32, f32) {
    let (mut s, mut c) = (0.0, 0.0);
    // SAFETY: both pointers are valid for a write.
    unsafe { sincosf(x, &mut s, &mut c) };
    (s, c)
}

/// `std::abs(complex<float>)`, i.e. `cabsf`, i.e. glibc's `hypotf`.
#[inline]
pub(crate) fn abs(z: C32) -> f32 {
    // SAFETY: pure libm function.
    unsafe { hypotf(z.re, z.im) }
}

/// `std::sqrt(complex<float>)`.
pub(crate) fn sqrt(z: C32) -> C32 {
    // SAFETY: pure libm function.
    unsafe { csqrtf(z) }
}

/// `float / complex<float>`: libgcc's `__divsc3(x, 0, z.re, z.im)`.
///
/// Since GCC 12 libgcc divides single-precision complex numbers in double precision,
/// `(a*c + b*d) / (c*c + d*d)` and `(b*c - a*d) / (c*c + d*d)` (contracted to FMAs in the build
/// ClearVoice runs), rounded to float at the end. It is ported rather than called because Rust
/// links its own, different `__divsc3`. The NaN/infinity recovery paths are left out: the
/// operand here is always a finite, non-zero norm.
pub(crate) fn recip_scale(x: f32, z: C32) -> C32 {
    let (a, c, d) = (f64::from(x), f64::from(z.re), f64::from(z.im));
    let denom = c.mul_add(c, d * d);
    let re = a.mul_add(c, 0.0 * d) / denom;
    let im = 0.0f64.mul_add(c, -(a * d)) / denom;
    C32::new(re as f32, im as f32)
}

/// glibc's `hypotf` (and so `cabsf`) for finite arguments with a finite result, as 2.44 computes
/// it: the squares in double (the second one fused into the first), a double square root, one
/// rounding to float. This is the formula the vectorized mask loop uses; [`abs_formula_is_libm`]
/// says whether the libm in use agrees.
#[inline(always)]
pub(crate) fn hypot_formula(x: f32, y: f32) -> f32 {
    let (x, y) = (f64::from(x), f64::from(y));
    x.mul_add(x, y * y).sqrt() as f32
}

/// Checks [`hypot_formula`] against the libm `hypotf` on a deterministic spread of magnitudes
/// (including cancellation-prone ratios). The vectorized path is only used when this holds.
pub(crate) fn abs_formula_is_libm() -> bool {
    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    (0..8192).all(|_| {
        let (a, b) = (next(), next());
        let x = f32::from_bits((a & 0x807F_FFFF) | ((64 + (a >> 23) % 128) << 23));
        let y = f32::from_bits((b & 0x807F_FFFF) | ((64 + (b >> 23) % 128) << 23));
        let z = C32::new(x, y);
        abs(z).to_bits() == hypot_formula(x, y).to_bits()
    })
}

impl C32 {
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    /// `z *= scalar` for a float scalar.
    #[inline(always)]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

/// `a * b` with the real part `a.re*b.re - (a.im*b.im)` and the imaginary part
/// `a.im*b.re + a.re*b.im`, each with its first product fused: the form GCC's FMA contraction
/// gave this multiplication wherever the reference's hot loop and its mask application use it.
#[inline(always)]
pub(crate) fn cmul(a: C32, b: C32) -> C32 {
    let re = a.re.mul_add(b.re, -(a.im * b.im));
    let im = a.im.mul_add(b.re, a.re * b.im);
    if re.is_nan() || im.is_nan() {
        return mulsc3(a, b);
    }
    C32::new(re, im)
}

/// `a * b` with the real part as in [`cmul`] but the imaginary part fusing `a.re*b.im`:
/// `a.re*b.im + (a.im*b.re)`.
#[inline(always)]
pub(crate) fn cmul_re_im(a: C32, b: C32) -> C32 {
    let re = a.re.mul_add(b.re, -(a.im * b.im));
    let im = a.re.mul_add(b.im, a.im * b.re);
    if re.is_nan() || im.is_nan() {
        return mulsc3(a, b);
    }
    C32::new(re, im)
}

/// `a * b` without contraction: `(a.re*b.re) - (a.im*b.im)`, `(a.im*b.re) + (a.re*b.im)`.
#[inline(always)]
pub(crate) fn cmul_plain(a: C32, b: C32) -> C32 {
    let re = a.re * b.re - a.im * b.im;
    let im = a.im * b.re + a.re * b.im;
    if re.is_nan() || im.is_nan() {
        return mulsc3(a, b);
    }
    C32::new(re, im)
}

/// libgcc's `__mulsc3`: the naive product, with infinities recovered when it comes out NaN.
/// Only reached when a product is NaN, i.e. for NaN or infinite input.
#[cold]
fn mulsc3(x: C32, y: C32) -> C32 {
    let (mut a, mut b, mut c, mut d) = (x.re, x.im, y.re, y.im);
    let (ac, bd, ad, bc) = (a * c, b * d, a * d, b * c);
    let mut re = ac - bd;
    let mut im = ad + bc;
    if re.is_nan() && im.is_nan() {
        let mut recalc = false;
        let unit = |v: f32| {
            if v.is_infinite() {
                1.0f32.copysign(v)
            } else {
                0.0f32.copysign(v)
            }
        };
        let zero_nan = |v: f32| if v.is_nan() { 0.0f32.copysign(v) } else { v };
        if a.is_infinite() || b.is_infinite() {
            a = unit(a);
            b = unit(b);
            c = zero_nan(c);
            d = zero_nan(d);
            recalc = true;
        }
        if c.is_infinite() || d.is_infinite() {
            c = unit(c);
            d = unit(d);
            a = zero_nan(a);
            b = zero_nan(b);
            recalc = true;
        }
        if !recalc && (ac.is_infinite() || bd.is_infinite() || ad.is_infinite() || bc.is_infinite())
        {
            a = zero_nan(a);
            b = zero_nan(b);
            c = zero_nan(c);
            d = zero_nan(d);
            recalc = true;
        }
        if recalc {
            re = f32::INFINITY * (a * c - b * d);
            im = f32::INFINITY * (a * d + b * c);
        }
    }
    C32::new(re, im)
}
