//! The Bessel function and its argument inside `WindowGenerator::KaiserBesselDerived`.
//!
//! The reference does this in `std::complex<float>` with a zero imaginary part throughout, so
//! only real arithmetic is left; the one contraction GCC found is the innermost
//! `0.0360768 + y * 0.00458130` of the polynomial, a fused multiply-add. Every other step of the
//! Horner scheme multiplies, rounds, then adds.

use super::cmath::{self, C32};

/// `pi * alpha * sqrt(1 - r*r)` as the reference evaluates it: `r*r` rounded, `1 - r*r` through
/// libm's `csqrtf`, the float constant `pi * alpha` applied last.
pub(super) fn bessel_argument(r: f32, alpha: f32) -> f32 {
    let one_minus = C32::new(1.0 - r * r, 0.0);
    (std::f32::consts::PI * alpha) * cmath::sqrt(one_minus).re
}

/// `I0` as a polynomial in `(x / 3.75)^2` (Abramowitz & Stegun 9.8.1).
pub(super) fn i0(x: f32) -> f32 {
    let y = x / 3.75;
    let y = y * y;
    let mut h = y.mul_add(0.45813e-2, 0.360768e-1);
    h = y * h + 0.2659732;
    h = y * h + 1.2067492;
    h = y * h + 3.0899424;
    h = y * h + 3.5156229;
    1.0 + y * h
}
