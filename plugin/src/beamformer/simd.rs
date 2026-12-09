//! Sixteen `f32` lanes as a plain array, so the per-bin mask arithmetic can be written once as
//! scalar-looking code and still compile to one vector instruction per operation.
//!
//! Every operation is the lane-wise IEEE operation, with no reassociation and no hidden fusing
//! (`mul_add` is the only fused one), so a lane computes exactly what the scalar expression would.

use std::ops::{Add, Div, Mul, Neg, Sub};

pub(crate) const LANES: usize = 16;

#[derive(Clone, Copy)]
pub(crate) struct V(pub [f32; LANES]);

/// One boolean per lane.
#[derive(Clone, Copy)]
pub(crate) struct Mask([bool; LANES]);

macro_rules! lanewise {
    ($self:ident, $other:ident, $op:tt) => {{
        let mut out = [0.0f32; LANES];
        for i in 0..LANES {
            out[i] = $self.0[i] $op $other.0[i];
        }
        V(out)
    }};
}

impl Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, o: V) -> V {
        lanewise!(self, o, +)
    }
}

impl Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, o: V) -> V {
        lanewise!(self, o, -)
    }
}

impl Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, o: V) -> V {
        lanewise!(self, o, *)
    }
}

impl Div for V {
    type Output = V;
    #[inline(always)]
    fn div(self, o: V) -> V {
        lanewise!(self, o, /)
    }
}

impl Neg for V {
    type Output = V;
    #[inline(always)]
    fn neg(self) -> V {
        let mut out = [0.0f32; LANES];
        for i in 0..LANES {
            out[i] = -self.0[i];
        }
        V(out)
    }
}

impl V {
    #[inline(always)]
    pub fn splat(x: f32) -> V {
        V([x; LANES])
    }

    /// `LANES` samples starting at `at`.
    #[inline(always)]
    pub fn load(plane: &[f32], at: usize) -> V {
        V(plane[at..at + LANES].try_into().unwrap())
    }

    #[inline(always)]
    pub fn store(self, plane: &mut [f32], at: usize) {
        plane[at..at + LANES].copy_from_slice(&self.0);
    }

    /// `self * b + c` with a single rounding.
    #[inline(always)]
    pub fn mul_add(self, b: V, c: V) -> V {
        let mut out = [0.0f32; LANES];
        for i in 0..LANES {
            out[i] = self.0[i].mul_add(b.0[i], c.0[i]);
        }
        V(out)
    }

    #[inline(always)]
    pub fn sqrt(self) -> V {
        let mut out = [0.0f32; LANES];
        for i in 0..LANES {
            out[i] = self.0[i].sqrt();
        }
        V(out)
    }

    #[inline(always)]
    pub fn gt(self, o: V) -> Mask {
        let mut out = [false; LANES];
        for i in 0..LANES {
            out[i] = self.0[i] > o.0[i];
        }
        Mask(out)
    }

    #[inline(always)]
    pub fn lt(self, o: V) -> Mask {
        let mut out = [false; LANES];
        for i in 0..LANES {
            out[i] = self.0[i] < o.0[i];
        }
        Mask(out)
    }

    #[inline(always)]
    pub fn ne(self, o: V) -> Mask {
        let mut out = [false; LANES];
        for i in 0..LANES {
            out[i] = self.0[i] != o.0[i];
        }
        Mask(out)
    }
}

impl Mask {
    /// `if self { a } else { b }` per lane.
    #[inline(always)]
    pub fn select(self, a: V, b: V) -> V {
        let mut out = [0.0f32; LANES];
        for i in 0..LANES {
            out[i] = if self.0[i] { a.0[i] } else { b.0[i] };
        }
        V(out)
    }
}

/// `std::min(a, b)`, which is `b < a ? b : a`.
#[inline(always)]
pub(crate) fn min(a: V, b: V) -> V {
    b.lt(a).select(b, a)
}

/// `hypotf` as glibc computes it for finite arguments with a finite result:
/// `(float) sqrt(fma((double) x, (double) x, (double) y * (double) y))`.
#[inline(always)]
pub(crate) fn hypot(x: V, y: V) -> V {
    let mut out = [0.0f32; LANES];
    for i in 0..LANES {
        out[i] = super::cmath::hypot_formula(x.0[i], y.0[i]);
    }
    V(out)
}
