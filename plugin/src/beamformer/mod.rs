// Parts of this module are ported from the WebRTC audio processing library, version 0.3.1:
// `AudioBuffer`, `ThreeBandFilterBank`, `SparseFIRFilter`, `Blocker`, `LappedTransform`,
// `RealFourierOoura`, `fft4g.c`, `WindowGenerator`, `NonlinearBeamformer`,
// `CovarianceMatrixGenerator` and `array_util`.
//
// Copyright (c) 2011, Google Inc. All rights reserved. The ported sources carry "Copyright (c)
// 2012-2015 The WebRTC project authors"; `fft4g.c` is Copyright Takuya OOURA, 1996-2001.
// The BSD-3-Clause license text and Ooura's permission notice are in `LICENSE.webrtc` next to
// this file.

//! Two-microphone beamformer: a bit-exact port of what ClearVoice ran through the private
//! `libspa-aec-webrtc` with the legacy WebRTC 0.3.1 audio processing module, echo canceller off.
//!
//! # The reference
//!
//! `AudioProcessing::ProcessStream` was configured by PipeWire's `aec-webrtc.cpp` for 48 kHz,
//! two input channels, one output channel, beamforming on with microphones at
//! `[-d/2, 0, 0]` / `[d/2, 0, 0]` and target direction `[pi/2, 0, 1]` (broadside), and
//! high-pass, noise suppression, AGC, VAD and transient suppression off. With the echo canceller
//! off that leaves, per 10 ms block of 480 samples:
//!
//! 1. `AudioBuffer::CopyFrom`: the float samples of each channel are scaled to the 16-bit range
//!    (`FloatToFloatS16`: `v * 32767` for positive samples, `v * 32768` otherwise).
//! 2. `SplitIntoFrequencyBands`: a [`filterbank::FilterBank`] splits each channel into three
//!    160-sample bands of 16 kHz (0-8 kHz, 8-16 kHz, 16-24 kHz at the input rate).
//! 3. `NonlinearBeamformer::ProcessChunk` on the two channels: band 0 of both microphones goes
//!    through the [`stft::Stft`] (256-point KBD-windowed blocks every 128 samples) and
//!    [`nonlinear::Nonlinear`]'s mask estimation, producing one channel; bands 1 and 2 of
//!    microphone 0 are scaled by the ramped mean high-frequency mask; microphone 1's upper
//!    bands are dropped.
//! 4. `MergeFrequencyBands`: the bank's synthesis of channel 0.
//! 5. `CopyTo`: back to the float range (`FloatS16ToFloat`: `v / 32767` or `v / 32768`).
//!
//! # Fidelity
//!
//! The port reproduces the reference's output exactly, not just closely: same operations in the
//! same order at the same precision, the same libm calls ([`cmath`]) and the contractions
//! (`a*b + c` fused into one rounding) that GCC applied when it compiled the library with
//! `-O3 -march=znver4`. The installed `libwebrtc_audio_processing.so` was the arbiter: the
//! module's tests pin its output, and the null test that produced the pins compares whole files
//! bit for bit.
//!
//! Two consequences worth knowing. The result matches a library built *with* FMA contraction; a
//! generic x86-64 build of WebRTC differs from it in the last bits (about 1e-7 relative). And
//! the port runs `mul_add` as a hardware FMA only when compiled for it
//! (`-C target-cpu=native`, as `plugin/.cargo/config.toml` does); without the feature Rust falls
//! back to libm's exact `fmaf`, which is correct but slower.
//!
//! # Streaming
//!
//! The reference processes exactly 480 samples per call. [`Beamformer`] accepts any run length
//! by buffering: it emits 480 zeros first and then each processed frame as it completes, so its
//! output is the reference's delayed by [`FRAME`] samples, whatever the host's cut of the stream.
//! The reference itself is about 718 samples (15 ms) late (3-band filter bank plus the STFT's
//! 224 band samples of overlap), so a signal comes out `FRAME + 718` samples after it went in.
//!
//! # Reuse
//!
//! The pieces are independent on purpose: [`filterbank`] is the 3-band split/merge,
//! [`stft::Stft`] a streaming 256/128 STFT that hands the per-block spectra (planar, see
//! [`fft::Spectrum`]) of all channels to any closure, and [`nonlinear`] is the first such
//! closure; [`simd`] gives the sixteen-lane arithmetic its mask estimation uses. A different
//! spatial filter (an MVDR, say) replaces [`nonlinear`] and keeps the rest.
//!
//! # Speed
//!
//! About 7 us per 10 ms frame on one Zen 5 core (generic x86-64 builds select the FMA/AVX2 code
//! at run time and run at nearly the same speed), against about 58 us for the C++ APM path. The
//! mask estimation runs sixteen bins per vector instruction (the reference's arithmetic
//! lane by lane, with `hypotf` evaluated in its double-precision formula once
//! [`cmath::abs_formula_is_libm`] has confirmed it against this machine's libm), the filter
//! bank does all twelve FIRs and their modulation in one pass, and nothing allocates after
//! construction. Input that is not finite, or larger than 1e15, takes the scalar path that
//! keeps the reference's NaN handling.

mod cmath;
mod fft;
mod filterbank;
mod nonlinear;
mod simd;
mod stft;
mod window;

use filterbank::{BAND_LEN, BANDS, FRAME_LEN, FilterBank};
use nonlinear::{MICS, Nonlinear};

/// Samples per processing unit (10 ms at 48 kHz) and the constant delay [`Beamformer`] adds.
pub const FRAME: usize = FRAME_LEN;

/// Default and allowed microphone spacing in millimetres.
pub const DEFAULT_SPACING_MM: f32 = 50.0;
pub const MIN_SPACING_MM: f32 = 10.0;
pub const MAX_SPACING_MM: f32 = 500.0;

/// `1 / 32767`, `FloatS16ToFloat`'s scale for positive samples (negative ones use `1 / 32768`).
const FROM_S16_POSITIVE: f32 = 1.0 / 32767.0;
const FROM_S16_NEGATIVE: f32 = 1.0 / 32768.0;

/// Half the spacing in metres as ClearVoice hands it to WebRTC: `spacing_mm / 2000` computed in
/// double, then parsed as a float.
fn half_spacing(spacing_mm: f32) -> f32 {
    (f64::from(spacing_mm) / 2000.0) as f32
}

/// The streaming beamformer: any run length in, the same length out, 480 samples late.
pub struct Beamformer {
    nonlinear: Nonlinear,
    bank: FilterBank,
    spacing_mm: f32,
    /// Samples of the current frame received so far, per microphone.
    pending: [[f32; FRAME_LEN]; MICS],
    fill: usize,
    /// The last processed frame; samples `0..fill` have been emitted already.
    ready: [f32; FRAME_LEN],
    bands: [[[f32; BAND_LEN]; BANDS]; MICS],
    frame: [f32; FRAME_LEN],
    /// The CPU has FMA and AVX2 and this build was not compiled for them: frames run through
    /// [`Self::process_frame_fma`]. Decided once, in [`Self::new`].
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    fma: bool,
}

impl Beamformer {
    /// A beamformer for the default spacing, in its initial state.
    pub fn new() -> Box<Self> {
        Box::new(Self {
            nonlinear: Nonlinear::new(half_spacing(DEFAULT_SPACING_MM)),
            bank: FilterBank::new(),
            spacing_mm: DEFAULT_SPACING_MM,
            pending: [[0.0; FRAME_LEN]; MICS],
            fill: 0,
            ready: [0.0; FRAME_LEN],
            bands: [[[0.0; BAND_LEN]; BANDS]; MICS],
            frame: [0.0; FRAME_LEN],
            #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
            fma: is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx2"),
        })
    }

    /// Applies a microphone spacing (clamped to 10-500 mm; non-finite values mean the default).
    ///
    /// Re-applying the current spacing keeps all state: the reference's echo canceller never
    /// re-initializes its processing module when PipeWire pauses and resumes a node, so a
    /// reactivation continues the stream. A different spacing rebuilds the geometry tables and
    /// restarts the stream from silence, as a new processing module would.
    pub fn set_spacing_mm(&mut self, spacing_mm: f32) {
        let spacing = if spacing_mm.is_finite() {
            spacing_mm.clamp(MIN_SPACING_MM, MAX_SPACING_MM)
        } else {
            DEFAULT_SPACING_MM
        };
        if spacing.to_bits() == self.spacing_mm.to_bits() {
            return;
        }
        self.spacing_mm = spacing;
        self.nonlinear.configure(half_spacing(spacing));
        self.bank.reset();
        self.pending = [[0.0; FRAME_LEN]; MICS];
        self.fill = 0;
        self.ready = [0.0; FRAME_LEN];
    }

    /// Forces the one-bin-at-a-time mask arithmetic (the reference's own order of operations,
    /// with its NaN handling) instead of the vectorized one.
    #[cfg(test)]
    fn set_vectorized(&mut self, on: bool) {
        self.nonlinear.set_vectorized(on);
    }

    /// Processes one run: `left` and `right` in, `out` out (same lengths).
    pub fn process(&mut self, left: &[f32], right: &[f32], out: &mut [f32]) {
        let n = out.len().min(left.len()).min(right.len());
        // SAFETY: the pointers come from live slices of at least `n` elements, and `out` is a
        // distinct `&mut`.
        unsafe { self.process_raw(left.as_ptr(), right.as_ptr(), out.as_mut_ptr(), n) }
    }

    /// [`Self::process`] for host buffers that may alias (an in-place LADSPA run).
    ///
    /// # Safety
    ///
    /// `left`, `right` and `out` must be valid for `n` samples; `out` may overlap either input.
    pub unsafe fn process_raw(
        &mut self,
        left: *const f32,
        right: *const f32,
        out: *mut f32,
        n: usize,
    ) {
        let mut done = 0;
        while done < n {
            let take = (n - done).min(FRAME_LEN - self.fill);
            let fill = self.fill;
            // SAFETY: `take` samples are in range for all three buffers at offset `done`; the
            // inputs are read before the output, which may overlap them, is written.
            unsafe {
                std::ptr::copy(left.add(done), self.pending[0][fill..].as_mut_ptr(), take);
                std::ptr::copy(right.add(done), self.pending[1][fill..].as_mut_ptr(), take);
                std::ptr::copy(self.ready[fill..].as_ptr(), out.add(done), take);
            }
            self.fill += take;
            done += take;
            if self.fill == FRAME_LEN {
                self.process_frame();
                self.fill = 0;
            }
        }
    }

    /// One 480-sample frame through the APM path.
    ///
    /// The whole call tree is `#[inline(always)]` into [`Self::process_frame_impl`], so each
    /// `mul_add` becomes one FMA instruction when the entry point is compiled with the feature
    /// and a libm `fmaf` call otherwise (same result, about ten times slower). A build for FMA
    /// hardware (`-C target-cpu=native`) calls it directly; a generic x86-64 build picks the
    /// `fma,avx2` copy at run time.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    fn process_frame(&mut self) {
        if self.fma {
            // SAFETY: `fma` is only set when the CPU reports FMA and AVX2.
            unsafe { self.process_frame_fma() }
        } else {
            self.process_frame_impl()
        }
    }

    #[cfg(any(not(target_arch = "x86_64"), target_feature = "fma"))]
    fn process_frame(&mut self) {
        self.process_frame_impl()
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    #[target_feature(enable = "fma,avx2")]
    unsafe fn process_frame_fma(&mut self) {
        self.process_frame_impl()
    }

    #[inline(always)]
    fn process_frame_impl(&mut self) {
        for (channel, pending) in self.pending.iter().enumerate() {
            for (s, v) in self.frame.iter_mut().zip(pending) {
                *s = *v * if *v > 0.0 { 32767.0 } else { 32768.0 };
            }
            self.bank
                .analysis(channel, &self.frame, &mut self.bands[channel]);
        }
        self.nonlinear.process_chunk(&mut self.bands);
        self.bank.synthesis(&self.bands[0], &mut self.frame);
        for (out, v) in self.ready.iter_mut().zip(&self.frame) {
            *out = *v
                * if *v > 0.0 {
                    FROM_S16_POSITIVE
                } else {
                    FROM_S16_NEGATIVE
                };
        }
    }
}

#[cfg(test)]
mod test_signal;

#[cfg(test)]
mod tests {
    use super::cmath::{self, C32};
    use super::test_signal::{SEGMENT, SEGMENTS, signal};
    use super::*;

    fn render(spacing_mm: f32, run_len: usize) -> Vec<f32> {
        let (left, right) = signal();
        let mut beamformer = Beamformer::new();
        beamformer.set_spacing_mm(spacing_mm);
        let mut out = vec![0.0f32; left.len()];
        let runs = left
            .chunks(run_len)
            .zip(right.chunks(run_len))
            .zip(out.chunks_mut(run_len));
        for ((l, r), o) in runs {
            beamformer.process(l, r, o);
        }
        out
    }

    const SAMPLES_50: [(usize, f32); 24] = [
        (3000, 0.0),
        (11000, 0.0),
        (19000, 0.0),
        (27000, 1.560082e-01),
        (35000, 9.585748e-02),
        (43000, 3.7977892e-01),
        (51000, -1.6794859e-01),
        (59000, 5.5114e-02),
        (67000, 6.008617e-02),
        (75000, 3.4489986e-02),
        (83000, -2.322894e-02),
        (91000, 9.464176e-03),
        (99000, 5.818416e-01),
        (107000, 4.9192804e-01),
        (115000, 5.8320177e-01),
        (123000, -8.421204e-08),
        (131000, -2.649176e-07),
        (139000, 5.356031e-07),
        (147000, 2.7160581e-02),
        (155000, 2.4249526e-02),
        (163000, 1.1509798e-02),
        (171000, 0.0),
        (179000, 0.0),
        (187000, 6.7303226e-06),
    ];
    const SUMS_50: [f64; 8] = [
        0.0, 6916.805, 1691.719, 473.6011, 24138.04, 1297.002, 425.5179, 33.80883,
    ];
    const SAMPLES_75: [(usize, f32); 24] = [
        (3000, 0.0),
        (11000, 0.0),
        (19000, 0.0),
        (27000, 1.560082e-01),
        (35000, 9.585749e-02),
        (43000, 3.7977898e-01),
        (51000, -1.7668465e-01),
        (59000, 7.0284314e-02),
        (67000, 7.3329344e-02),
        (75000, 1.5298255e-02),
        (83000, -1.1000315e-02),
        (91000, 7.0074103e-03),
        (99000, 5.7864165e-01),
        (107000, 4.9196005e-01),
        (115000, 5.8320135e-01),
        (123000, -8.2277886e-08),
        (131000, -2.639919e-07),
        (139000, 5.352313e-07),
        (147000, 2.9158298e-02),
        (155000, 2.4404524e-02),
        (163000, 1.2388991e-02),
        (171000, 0.0),
        (179000, 0.0),
        (187000, 1.6263383e-06),
    ];
    const SUMS_75: [f64; 8] = [
        0.0, 6916.805, 1812.709, 285.909, 24126.36, 1297.002, 419.2071, 33.11096,
    ];

    /// Whether this machine's libm returns what the machine that produced the pins returned
    /// (glibc 2.44): the port is bit-exact only against the same libm calls.
    fn libm_is_reference() -> bool {
        cmath::bessel_j0(1.7).to_bits() == 0x3ecb_c4ab
            && cmath::sincos_f64(0.3).0.to_bits() == 0x3fd2_e9cd_95ba_ba33
            && cmath::sincos_f64(0.3).1.to_bits() == 0x3fee_921d_d42f_09ba
            && cmath::cos_f64(1.234).to_bits() == 0x3fd5_2657_1fe8_c7a5
            && cmath::sincos_f32(1.234).0.to_bits() == 0x3f71_9e12
            && cmath::sincos_f32(1.234).1.to_bits() == 0x3ea9_32ba
            && cmath::abs(C32::new(3.1, -4.2)).to_bits() == 0x40a7_0b7e
            && cmath::sqrt(C32::new(2.0, 0.0)).re.to_bits() == 0x3fb5_04f3
            && cmath::sqrt(C32::new(0.37, 0.0)).re.to_bits() == 0x3f1b_b7fe
    }

    /// Output of the real WebRTC 0.3.1 APM (`libwebrtc_audio_processing.so`, beamformer only,
    /// configured as PipeWire's `aec-webrtc.cpp` does for 48 kHz, 2 channels in, 1 out, mic
    /// spacing 50 / 75 mm, FTZ/DAZ set) fed `signal()` in 480-sample blocks, shifted by this
    /// port's 480 samples of delay. The port reproduces every sample bit for bit; the tolerance
    /// only leaves room for a libm whose `j0`, `sincos` or `hypotf` differ in the last bit.
    #[test]
    fn matches_real_webrtc_output() {
        let exact = libm_is_reference();
        for (spacing, samples, sums) in [
            (50.0, SAMPLES_50.as_slice(), SUMS_50),
            (75.0, SAMPLES_75.as_slice(), SUMS_75),
        ] {
            let out = render(spacing, 256);
            assert!(
                out[..FRAME].iter().all(|s| s.to_bits() == 0),
                "{spacing} mm: starts with silence"
            );
            for &(index, expected) in samples {
                if exact {
                    assert_eq!(
                        out[index].to_bits(),
                        expected.to_bits(),
                        "{spacing} mm sample {index}: {} vs {expected}",
                        out[index]
                    );
                } else {
                    assert!(
                        (out[index] - expected).abs() < 2e-6,
                        "{spacing} mm sample {index}: {} vs {expected}",
                        out[index]
                    );
                }
            }
            for (segment, expected) in sums.into_iter().enumerate() {
                let sum: f64 = out[segment * SEGMENT..(segment + 1) * SEGMENT]
                    .iter()
                    .map(|s| f64::from(s.abs()))
                    .sum();
                assert!(
                    (sum - expected).abs() <= 1e-4 * expected.max(1.0),
                    "{spacing} mm segment {segment}: {sum} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn output_does_not_depend_on_how_the_host_cuts_runs() {
        let reference = render(50.0, 480);
        for run_len in [1, 7, 100, 256, 1000, 4800] {
            assert!(render(50.0, run_len) == reference, "run_len={run_len}");
        }
    }

    #[test]
    fn same_spacing_continues_the_stream_and_a_new_one_restarts_it() {
        let (left, right) = signal();
        let reference = render(50.0, 480);
        let mut beamformer = Beamformer::new();
        let mut out = vec![0.0f32; left.len()];
        // PipeWire pauses and resumes a node mid-stream: deactivate + activate with the same
        // spacing must not disturb it.
        for (index, ((l, r), o)) in left
            .chunks(480)
            .zip(right.chunks(480))
            .zip(out.chunks_mut(480))
            .enumerate()
        {
            if index % 37 == 5 {
                beamformer.set_spacing_mm(50.0);
            }
            beamformer.process(l, r, o);
        }
        assert!(out == reference, "reactivation continues");

        // A different spacing starts over: silence for 480 samples, then what a fresh
        // beamformer at that spacing makes of the rest.
        let split = 40 * 480;
        let mut changed = Beamformer::new();
        let mut first = vec![0.0f32; split];
        changed.process(&left[..split], &right[..split], &mut first);
        changed.set_spacing_mm(75.0);
        let mut rest = vec![0.0f32; left.len() - split];
        changed.process(&left[split..], &right[split..], &mut rest);
        let mut fresh = Beamformer::new();
        fresh.set_spacing_mm(75.0);
        let mut expected = vec![0.0f32; left.len() - split];
        fresh.process(&left[split..], &right[split..], &mut expected);
        assert!(rest == expected && rest[..FRAME].iter().all(|s| *s == 0.0));
    }

    #[test]
    fn out_of_range_spacings_are_clamped_and_garbage_means_the_default() {
        let at = |mm: f32| render(mm, 480)[..24_000 * 3].to_vec();
        assert!(at(1.0) == at(MIN_SPACING_MM));
        assert!(at(1.0e9) == at(MAX_SPACING_MM));
        assert!(at(f32::NAN) == at(DEFAULT_SPACING_MM));
        assert!(at(f32::INFINITY) == at(DEFAULT_SPACING_MM));
    }

    #[test]
    fn scalar_and_vectorized_mask_arithmetic_agree_bit_for_bit() {
        let (left, right) = signal();
        let mut out = [vec![0.0f32; left.len()], vec![0.0f32; left.len()]];
        for (vectorized, out) in [true, false].into_iter().zip(&mut out) {
            let mut beamformer = Beamformer::new();
            beamformer.set_vectorized(vectorized);
            beamformer.process(&left, &right, out);
        }
        assert!(out[0] == out[1]);
        assert!(out[0] == render(50.0, 480));
    }

    /// NaN and infinity in the input spoil the blocks and filter taps they pass through, as in
    /// the reference (a NaN bin zeroes its own mask: `min` with NaN yields the cut-off), and
    /// then the stream recovers. The port must not panic on the way, whichever arithmetic runs.
    #[test]
    fn non_finite_input_spoils_only_the_blocks_it_passes_through() {
        let (mut left, right) = signal();
        left[30_000] = f32::NAN;
        left[31_000] = f32::INFINITY;
        let mut outputs = Vec::new();
        for vectorized in [true, false] {
            let mut beamformer = Beamformer::new();
            beamformer.set_vectorized(vectorized);
            let mut out = vec![0.0f32; left.len()];
            beamformer.process(&left, &right, &mut out);
            assert!(out[..30_000].iter().all(|s| s.is_finite()));
            assert!(out[30_000..34_000].iter().any(|s| !s.is_finite()));
            assert!(out[34_000..].iter().all(|s| s.is_finite()), "recovers");
            outputs.push(out.iter().map(|s| s.to_bits()).collect::<Vec<_>>());
        }
        assert!(outputs[0] == outputs[1]);
    }

    #[test]
    fn in_place_runs_give_the_same_output() {
        let (left, right) = signal();
        let reference = render(50.0, 480);
        let mut beamformer = Beamformer::new();
        let mut shared = left.clone();
        for (offset, r) in (0..left.len()).step_by(333).zip(right.chunks(333)) {
            let n = r.len();
            // SAFETY: both ranges are inside `shared`/`right`; output overlaps the left input.
            unsafe {
                let p = shared.as_mut_ptr().add(offset);
                beamformer.process_raw(p, r.as_ptr(), p, n);
            }
        }
        assert!(shared == reference);
        assert_eq!(SEGMENTS * SEGMENT, left.len());
    }
}
