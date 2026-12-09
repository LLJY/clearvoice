//! WebRTC's `LappedTransform` over a `Blocker`: a streaming STFT with a 256-sample
//! Kaiser-Bessel-derived window, a hop of 128 samples, fed in 160-sample chunks (the 16 kHz band
//! of a 10 ms frame).
//!
//! Each chunk is appended to the input history; every 128 samples one block of 256 is windowed,
//! transformed by [`RealFft`] to 129 bins, handed to the caller's per-block function, transformed
//! back, windowed again and overlap-added into the output history. Because the hop does not
//! divide the chunk, a chunk holds one or two blocks (the pattern repeats every four chunks) and
//! the output chunk is delayed by 224 samples: the first 224 output samples are the leading zeros
//! of the overlap-add history, so a 16 kHz signal comes out 14 ms late (the 3-band filter bank
//! adds its own delay on top).
//!
//! The per-block function is the spectral processing: it receives all input channels' bins and
//! writes one output channel's bins. [`super::nonlinear`] is one; the planned MVDR is another.

use super::fft::{N, RealFft, Spectrum};

/// Samples per chunk (band rate).
pub(crate) const CHUNK: usize = 160;
const HOP: usize = N / 2;
/// Input history kept ahead of each chunk, `N - gcd(CHUNK, HOP)`.
const DELAY: usize = N - 32;
const BUF: usize = CHUNK + DELAY;

/// Kaiser-Bessel-derived window of length 256 and `alpha = 1.5`, `WindowGenerator::
/// KaiserBesselDerived` operation for operation (including the single-precision complex
/// arithmetic of its Bessel polynomial).
pub(crate) fn kaiser_bessel_derived() -> [f32; N] {
    const ALPHA: f32 = 1.5;
    const LENGTH: usize = N;
    let half = LENGTH.div_ceil(2);
    let mut window = [0.0f32; N];
    let mut sum = 0.0f32;
    for (i, w) in window.iter_mut().enumerate().take(half + 1) {
        let r = (4.0f32 * i as f32) / LENGTH as f32 - 1.0f32;
        let x = super::window::bessel_argument(r, ALPHA);
        sum += super::window::i0(x);
        *w = sum;
    }
    let mut i = LENGTH - 1;
    while i >= half {
        window[LENGTH - i - 1] = (window[LENGTH - i - 1] / sum).sqrt();
        window[i] = window[LENGTH - i - 1];
        i -= 1;
    }
    window
}

/// Streaming STFT with `CH` input channels and one output channel.
pub(crate) struct Stft<const CH: usize> {
    fft: RealFft,
    window: [f32; N],
    /// `[DELAY history | CHUNK new]` per channel.
    input: [[f32; BUF]; CH],
    /// Overlap-add accumulator.
    output: [f32; BUF],
    frame_offset: usize,
    block: [f32; N],
    spectrum: [Spectrum; CH],
    result: Spectrum,
}

impl<const CH: usize> Stft<CH> {
    pub fn new(window: [f32; N]) -> Self {
        Self {
            fft: RealFft::new(),
            window,
            input: [[0.0; BUF]; CH],
            output: [0.0; BUF],
            frame_offset: 0,
            block: [0.0; N],
            spectrum: [Spectrum::default(); CH],
            result: Spectrum::default(),
        }
    }

    pub fn reset(&mut self) {
        self.input = [[0.0; BUF]; CH];
        self.output = [0.0; BUF];
        self.frame_offset = 0;
    }

    #[allow(dead_code)]
    pub fn window(&self) -> &[f32; N] {
        &self.window
    }

    /// `LappedTransform::ProcessChunk`: consumes `CHUNK` samples per channel, produces `CHUNK`
    /// output samples. `process` is called once per 256-sample block with the spectra of all
    /// channels and fills the output spectrum.
    #[inline(always)]
    pub fn process_chunk(
        &mut self,
        input: [&[f32; CHUNK]; CH],
        output: &mut [f32; CHUNK],
        mut process: impl FnMut(&[Spectrum; CH], &mut Spectrum),
    ) {
        for (history, chunk) in self.input.iter_mut().zip(input) {
            history[DELAY..].copy_from_slice(chunk);
        }
        let mut first = self.frame_offset;
        while first < CHUNK {
            for (spectrum, history) in self.spectrum.iter_mut().zip(&self.input) {
                for (n, v) in self.block.iter_mut().enumerate() {
                    *v = history[first + n] * self.window[n];
                }
                self.fft.forward(&self.block, spectrum);
            }
            process(&self.spectrum, &mut self.result);
            self.fft.inverse(&self.result, &mut self.block);
            for n in 0..N {
                let windowed = self.block[n] * self.window[n];
                self.output[first + n] += windowed;
            }
            first += HOP;
        }
        output.copy_from_slice(&self.output[..CHUNK]);
        self.output.copy_within(CHUNK..CHUNK + DELAY, 0);
        self.output[DELAY..].fill(0.0);
        for history in &mut self.input {
            history.copy_within(CHUNK..BUF, 0);
        }
        self.frame_offset = first - CHUNK;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Princen-Bradley window: `w[n]^2 + w[n + 128]^2 = 1`, symmetric.
    #[test]
    fn window_is_power_complementary_and_symmetric() {
        let w = kaiser_bessel_derived();
        for n in 0..N / 2 {
            assert!(
                (w[n] * w[n] + w[n + N / 2] * w[n + N / 2] - 1.0).abs() < 1e-5,
                "n={n}"
            );
            assert_eq!(w[n].to_bits(), w[N - 1 - n].to_bits(), "n={n}");
        }
    }

    /// With the identity as per-block function the STFT is a delay of 224 samples.
    #[test]
    fn identity_processing_reconstructs_the_input_224_samples_late() {
        let mut stft = Stft::<1>::new(kaiser_bessel_derived());
        let mut state = 5u32;
        let input: Vec<f32> = (0..CHUNK * 16)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect();
        let mut output = Vec::new();
        for chunk in input.chunks_exact(CHUNK) {
            let mut out = [0.0f32; CHUNK];
            stft.process_chunk([chunk.try_into().unwrap()], &mut out, |spectra, result| {
                *result = spectra[0];
            });
            output.extend_from_slice(&out);
        }
        for t in DELAY..input.len() {
            assert!((output[t] - input[t - DELAY]).abs() < 1e-4, "t={t}");
        }
    }
}
