//! WebRTC's `ThreeBandFilterBank` (with its `SparseFIRFilter`s) for 48 kHz: splits one 480-sample
//! (10 ms) frame into three 160-sample bands of 16 kHz and merges them back.
//!
//! The bank is a 12-phase polyphase cosine-modulated filter bank. The input is downsampled by 3
//! into three phases; each phase goes through four sparse FIRs (four taps, spaced four samples
//! apart, delayed by the filter's index `j`), and every filter's output is modulated into the
//! three bands by a row of the DCT table `dct[f][band]` and summed. Synthesis runs the same
//! structure backwards and upsamples with a gain of 3. Filter `f = phase + 3 * j` uses
//! coefficient row `f` and delay `j`.
//!
//! The arithmetic is the reference's, operation for operation:
//!
//! * a FIR output is `(((0 + c0*x0) + c1*x1) + c2*x2) + c3*x3` with every product and sum rounded
//!   (GCC left the accumulation in `SparseFIRFilter::Filter` uncontracted, because it is a
//!   loop-carried chain);
//! * modulation and the 3x upsampling accumulate with a fused multiply-add into the running band
//!   (`out += dct * y`), in filter order `f = 0, 3, 6, 9, 1, 4, ...`.
//!
//! The reference keeps a history per FIR; the four analysis FIRs of a phase see the same samples,
//! so they share one 15-sample history here. Only channel 0 is synthesized: the second microphone
//! does not exist after the beamformer, and its bank never feeds the first one.

use super::cmath::cos_f64;

/// Samples per band per frame (10 ms at 16 kHz) and per frame at 48 kHz.
pub(crate) const BAND_LEN: usize = 160;
pub(crate) const FRAME_LEN: usize = 3 * BAND_LEN;
pub(crate) const BANDS: usize = 3;

const SPARSITY: usize = 4;
const TAPS: usize = 4;
const FILTERS: usize = BANDS * SPARSITY;
/// Longest FIR memory: `sparsity * (taps - 1) + delay` for delay 3.
const HISTORY: usize = SPARSITY * (TAPS - 1) + (SPARSITY - 1);

#[rustfmt::skip]
const LOWPASS: [[f32; TAPS]; FILTERS] = [
    [-0.00047749, -0.00496888, 0.16547118, 0.00425496],
    [-0.00173287, -0.01585778, 0.14989004, 0.00994113],
    [-0.00304815, -0.02536082, 0.12154542, 0.01157993],
    [-0.00383509, -0.02982767, 0.08543175, 0.00983212],
    [-0.00346946, -0.02587886, 0.04760441, 0.00607594],
    [-0.00154717, -0.01136076, 0.01387458, 0.00186353],
    [0.00186353, 0.01387458, -0.01136076, -0.00154717],
    [0.00607594, 0.04760441, -0.02587886, -0.00346946],
    [0.00983212, 0.08543175, -0.02982767, -0.00383509],
    [0.01157993, 0.12154542, -0.02536082, -0.00304815],
    [0.00994113, 0.14989004, -0.01585778, -0.00173287],
    [0.00425496, 0.16547118, -0.00496888, -0.00047749],
];

/// `2 * cos(2*pi * i * (2*j + 1) / 12)`, evaluated in double like the reference and rounded.
fn dct_modulation() -> [[f32; BANDS]; FILTERS] {
    let mut table = [[0.0f32; BANDS]; FILTERS];
    for (i, row) in table.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let odd = f64::from(2.0f32 * j as f32 + 1.0);
            let angle = 2.0 * std::f64::consts::PI * i as f64 * odd / FILTERS as f64;
            *v = (2.0 * cos_f64(angle)) as f32;
        }
    }
    table
}

const L: usize = BAND_LEN;
/// `[history | block]` of one FIR input.
type Buf = [f32; HISTORY + L];

/// The four tap windows of a sparse FIR with delay `delay`: tap `m` of output `n` reads
/// `buf[HISTORY + n - delay - 4 * m]`.
#[inline(always)]
fn taps(buf: &Buf, delay: usize) -> [&[f32; L]; TAPS] {
    std::array::from_fn(|m| {
        <&[f32; L]>::try_from(&buf[HISTORY - delay - SPARSITY * m..][..L]).unwrap()
    })
}

/// One output of a sparse FIR: `(((0 + c0*x0) + c1*x1) + c2*x2) + c3*x3`, every product and sum
/// rounded (`SparseFIRFilter::Filter`'s `out[i] += in[..] * coeff[j]`).
#[inline(always)]
fn fir(taps: &[&[f32; L]; TAPS], c: &[f32; TAPS], n: usize) -> f32 {
    let mut acc = c[0] * taps[0][n] + 0.0;
    acc += c[1] * taps[1][n];
    acc += c[2] * taps[2][n];
    c[3] * taps[3][n] + acc
}

/// Analysis (two channels) and synthesis (channel 0) state of the 3-band split.
pub(crate) struct FilterBank {
    dct: [[f32; BANDS]; FILTERS],
    /// Per analysis channel and phase: the last 15 downsampled samples.
    analysis: [[[f32; HISTORY]; BANDS]; 2],
    /// Per synthesis filter: the last 15 modulated samples.
    synthesis: [[f32; HISTORY]; FILTERS],
}

impl FilterBank {
    pub fn new() -> Self {
        Self {
            dct: dct_modulation(),
            analysis: [[[0.0; HISTORY]; BANDS]; 2],
            synthesis: [[0.0; HISTORY]; FILTERS],
        }
    }

    /// Clears the delay lines (a fresh `ThreeBandFilterBank`).
    pub fn reset(&mut self) {
        self.analysis = [[[0.0; HISTORY]; BANDS]; 2];
        self.synthesis = [[0.0; HISTORY]; FILTERS];
    }

    /// `ThreeBandFilterBank::Analysis` of `channel`: 480 samples to three bands of 160.
    ///
    /// One pass over the 160 outputs does all 12 FIRs and the 36 modulations; for each sample
    /// the filters are visited in the reference's order (phase by phase, `f = 0, 3, 6, 9, 1,
    /// ...`), so each band accumulates exactly as there.
    #[inline(always)]
    pub fn analysis(
        &mut self,
        channel: usize,
        input: &[f32; FRAME_LEN],
        out: &mut [[f32; L]; BANDS],
    ) {
        let mut bufs = [[0.0f32; HISTORY + L]; BANDS];
        for (phase, buf) in bufs.iter_mut().enumerate() {
            buf[..HISTORY].copy_from_slice(&self.analysis[channel][phase]);
            let offset = BANDS - phase - 1;
            for (n, x) in buf[HISTORY..].iter_mut().enumerate() {
                *x = input[BANDS * n + offset];
            }
        }
        let windows: [[&[f32; L]; TAPS]; FILTERS] =
            std::array::from_fn(|f| taps(&bufs[f % BANDS], f / BANDS));
        let dct = &self.dct;
        let [out0, out1, out2] = out;
        for n in 0..L {
            let mut band = [0.0f32; BANDS];
            for phase in 0..BANDS {
                for j in 0..SPARSITY {
                    let f = phase + BANDS * j;
                    let y = fir(&windows[f], &LOWPASS[f], n);
                    for b in 0..BANDS {
                        band[b] = dct[f][b].mul_add(y, band[b]);
                    }
                }
            }
            out0[n] = band[0];
            out1[n] = band[1];
            out2[n] = band[2];
        }
        for (phase, buf) in bufs.iter().enumerate() {
            self.analysis[channel][phase].copy_from_slice(&buf[L..]);
        }
    }

    /// `ThreeBandFilterBank::Synthesis` of channel 0: three bands of 160 to 480 samples.
    #[inline(always)]
    pub fn synthesis(&mut self, bands: &[[f32; L]; BANDS], out: &mut [f32; FRAME_LEN]) {
        // Modulate the bands into each filter's input.
        let mut bufs = [[0.0f32; HISTORY + L]; FILTERS];
        for (f, buf) in bufs.iter_mut().enumerate() {
            buf[..HISTORY].copy_from_slice(&self.synthesis[f]);
            let (_, modulated) = buf.split_at_mut(HISTORY);
            for n in 0..L {
                let mut m = 0.0f32;
                for (b, samples) in bands.iter().enumerate() {
                    m = self.dct[f][b].mul_add(samples[n], m);
                }
                modulated[n] = m;
            }
            self.synthesis[f].copy_from_slice(&buf[L..]);
        }
        let windows: [[&[f32; L]; TAPS]; FILTERS] =
            std::array::from_fn(|f| taps(&bufs[f], f / BANDS));
        // Filter, upsample by 3 with gain 3 (`out[3n + phase] += 3 * y`) and interleave.
        for n in 0..L {
            for phase in 0..BANDS {
                let mut acc = 0.0f32;
                for j in 0..SPARSITY {
                    let f = phase + BANDS * j;
                    acc = fir(&windows[f], &LOWPASS[f], n).mul_add(3.0, acc);
                }
                out[BANDS * n + phase] = acc;
            }
        }
    }
}
