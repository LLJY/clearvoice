//! Backend-neutral DeepFilterNet3-LL streaming: libDF analysis, features, mask, deep
//! filter and synthesis on the CPU around a per-hop network ([`DfnNetwork`]) that a
//! runtime backend supplies.
//!
//! # Adding a DFN3-LL backend
//!
//! 1. Implement [`DfnNetwork`] in `backend/dfn_<runtime>.rs` and declare it in
//!    `backend/mod.rs`. Document the state policy (does a decoder skipped by the
//!    decision keep its state frozen or advance?) and follow the error semantics below.
//! 2. `reset` must restore exactly the state of a fresh instance, device-side state
//!    included; the conformance test checks it bit-for-bit.
//! 3. Load the runtime optionally (dlopen or an environment-selected library at
//!    construction, never at link time) so the plugin still loads without that runtime.
//!    A missing runtime is an `Err` from the factory, not a panic.
//! 4. Expose `pub fn stream() -> Result<DfnStream, String>` (built with
//!    [`DfnStream::new`]) and `pub fn factory() -> BackendFactory`.
//! 5. In `ladspa.rs` add a `static ..._SPEC = dfn_spec("<model id>", c"<label>", factory)`
//!    and a descriptor with a new unique id, appended at the END of `DESCRIPTORS`
//!    (the index order is ABI).
//! 6. Add the model to the ClearVoice model registry in `clearvoice.py`
//!    (`NOISE_MODEL_REGISTRY`).
//! 7. Add one `assert_conformance("<name>", dfn_<runtime>::stream)` line to the tests
//!    below (`#[ignore]` it when it needs hardware).

use std::collections::VecDeque;

use df::{Complex32, DFState, post_filter};

use crate::backend::dfn;
use crate::engine::Backend;

pub const HOP: usize = 480;
pub const DELAY: usize = 480;
const SAMPLE_RATE: usize = 48_000;
const FFT_SIZE: usize = 960;
pub(crate) const NB_ERB: usize = 32;
pub(crate) const NB_DF: usize = 96;
pub(crate) const DF_ORDER: usize = 5;
const MIN_NB_ERB_FREQS: usize = 2;
const N_FREQS: usize = FFT_SIZE / 2 + 1;

/// What the stream applies this hop, decided from lsnr and the thresholds. These are
/// application decisions, not a record of what the network computed: a network may
/// compute more than it is asked to apply (the stream ignores the surplus).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageDecision {
    /// Apply the ERB decoder's mask (`mask` must be written).
    pub apply_gains: bool,
    /// Apply an all-zero mask instead (lsnr below the minimum threshold).
    pub apply_gain_zeros: bool,
    /// Apply the deep filter (`coefs` must be written).
    pub apply_df: bool,
}

/// The stage decision for one hop from its lsnr and the three thresholds.
pub(crate) fn apply_stages(
    lsnr: f32,
    min_db_thresh: f32,
    max_db_erb_thresh: f32,
    max_db_df_thresh: f32,
) -> StageDecision {
    let (apply_gains, apply_gain_zeros, apply_df) = if lsnr < min_db_thresh {
        (false, true, false)
    } else if lsnr > max_db_erb_thresh {
        (false, false, false)
    } else if lsnr > max_db_df_thresh {
        (true, false, false)
    } else {
        (true, false, true)
    };
    StageDecision {
        apply_gains,
        apply_gain_zeros,
        apply_df,
    }
}

/// The per-hop network of DeepFilterNet3-LL (encoder, ERB decoder, DF decoder):
/// (feat_erb, feat_spec) -> lsnr, the stage decision, and the mask (when gains are
/// applied) and DF coefficients (when DF is applied) written in place; a buffer the
/// decision does not apply is left untouched.
///
/// Contract for implementations:
/// - Device and runtime selection happen at construction (the factory), never in `infer`.
/// - `infer` receives the thresholds `[min, max_erb, max_df]` so a backend that skips
///   decoders can decide after computing lsnr; a backend that always runs everything
///   returns [`apply_stages`] of its lsnr.
/// - State policy: each implementation MUST document whether a decoder skipped by the
///   decision keeps its recurrent state frozen (ONNX Runtime) or advances anyway (XDNA2:
///   every stage always runs). The encoder always advances.
/// - An `Err` invalidates the hop and the network's state. The stream propagates it from
///   `process`; the engine then goes dry and ClearVoice falls back to stock
///   DeepFilterNet. There is no retry.
/// - `reset` restores the state of a freshly constructed network, including any state
///   held by the device. It is fallible: the stream keeps the error and returns it from
///   its next `process`.
pub(crate) trait DfnNetwork {
    fn infer(
        &mut self,
        feat_erb: &[f32],
        feat_spec: &[f32],
        thresholds: [f32; 3],
        mask: &mut [f32],
        coefs: &mut [f32],
    ) -> Result<(f32, StageDecision), String>;

    fn reset(&mut self) -> Result<(), String>;
}

/// libDF's `frame_analysis` and `frame_synthesis` for `FFT_SIZE == 2 * HOP`, operation for
/// operation, on preallocated buffers (libDF allocates two FFT-sized vectors per call and keeps
/// the overlap memories private). The `DFState` supplies the window, the FFT plans and the
/// analysis normalisation, and keeps the feature statistics.
struct LappedTransform {
    analysis_mem: Vec<f32>,
    synthesis_mem: Vec<f32>,
    /// FFT input of the analysis, FFT output of the synthesis.
    time: Vec<f32>,
    forward_scratch: Vec<Complex32>,
    inverse_scratch: Vec<Complex32>,
}

const _: () = assert!(FFT_SIZE == 2 * HOP);

impl LappedTransform {
    fn new(df: &DFState) -> Self {
        Self {
            analysis_mem: vec![0.0; FFT_SIZE - HOP],
            synthesis_mem: vec![0.0; FFT_SIZE - HOP],
            time: vec![0.0; FFT_SIZE],
            forward_scratch: df.fft_forward.make_scratch_vec(),
            inverse_scratch: df.fft_inverse.make_scratch_vec(),
        }
    }

    fn reset(&mut self) {
        self.analysis_mem.fill(0.0);
        self.synthesis_mem.fill(0.0);
    }

    fn analysis(
        &mut self,
        df: &DFState,
        input: &[f32],
        output: &mut [Complex32],
    ) -> Result<(), String> {
        let (first, second) = self.time.split_at_mut(FFT_SIZE - HOP);
        let (window_first, window_second) = df.window.split_at(FFT_SIZE - HOP);
        for ((x, &previous), &w) in first.iter_mut().zip(&self.analysis_mem).zip(window_first) {
            *x = previous * w;
        }
        for ((x, &current), &w) in second.iter_mut().zip(input).zip(window_second) {
            *x = current * w;
        }
        self.analysis_mem.copy_from_slice(input);
        df.fft_forward
            .process_with_scratch(&mut self.time, output, &mut self.forward_scratch)
            .map_err(|error| format!("DeepFilterNet analysis FFT failed: {error}"))?;
        for x in output.iter_mut() {
            *x *= df.wnorm;
        }
        Ok(())
    }

    fn synthesis(
        &mut self,
        df: &DFState,
        spectrum: &mut [Complex32],
        output: &mut [f32],
    ) -> Result<(), String> {
        // The inverse FFT zeroes the imaginary parts of DC and Nyquist and reports it as an
        // error that libDF ignores; do the same here so every remaining error is real.
        for bin in [0, N_FREQS - 1] {
            if spectrum[bin].im != 0.0 {
                spectrum[bin].im = 0.0;
            }
        }
        df.fft_inverse
            .process_with_scratch(spectrum, &mut self.time, &mut self.inverse_scratch)
            .map_err(|error| format!("DeepFilterNet synthesis FFT failed: {error}"))?;
        for (x, &w) in self.time.iter_mut().zip(&df.window) {
            *x *= w;
        }
        let (first, second) = self.time.split_at(HOP);
        for ((out, &x), &mem) in output.iter_mut().zip(first).zip(&self.synthesis_mem) {
            *out = x + mem;
        }
        self.synthesis_mem.copy_from_slice(second);
        Ok(())
    }
}

/// DeepFilterNet3-LL streaming: libDF analysis, features, mask, deep filter and
/// synthesis on the CPU around a per-hop network.
pub struct DfnStream {
    net: Box<dyn DfnNetwork>,
    reset_error: Option<String>,
    df_state: DFState,
    pristine_df_state: DFState,
    transform: LappedTransform,
    spec: Vec<Complex32>,
    /// The last `DF_ORDER` noisy spectra, newest last: the deep filter, the post-filter and
    /// the attenuation limit read them.
    noisy_history: VecDeque<Vec<Complex32>>,
    feat_erb: Vec<f32>,
    feat_cplx: Vec<Complex32>,
    feat_spec: Vec<f32>,
    mask: Vec<f32>,
    coefs: Vec<f32>,
    skip_counter: usize,
    alpha: f32,
    atten_lim: Option<f32>,
    min_db_thresh: f32,
    max_db_erb_thresh: f32,
    max_db_df_thresh: f32,
    post_filter: bool,
    post_filter_beta: f32,
    controls: [f32; 5],
}

impl DfnStream {
    pub(crate) fn new(net: Box<dyn DfnNetwork>) -> DfnStream {
        let mut df_state = DFState::new(SAMPLE_RATE, FFT_SIZE, HOP, NB_ERB, MIN_NB_ERB_FREQS);
        df_state.init_norm_states(NB_DF);
        let pristine_df_state = df_state.clone();
        let transform = LappedTransform::new(&df_state);

        Self {
            net,
            reset_error: None,
            df_state,
            pristine_df_state,
            transform,
            spec: vec![Complex32::default(); N_FREQS],
            noisy_history: (0..DF_ORDER)
                .map(|_| vec![Complex32::default(); N_FREQS])
                .collect(),
            feat_erb: vec![0.0; NB_ERB],
            feat_cplx: vec![Complex32::default(); NB_DF],
            feat_spec: vec![0.0; 2 * NB_DF],
            mask: vec![0.0; NB_ERB],
            coefs: vec![0.0; NB_DF * DF_ORDER * 2],
            skip_counter: 0,
            alpha: calc_norm_alpha(SAMPLE_RATE, HOP, 1.0),
            atten_lim: None,
            min_db_thresh: dfn::CONTROL_DEFAULTS[1],
            max_db_erb_thresh: dfn::CONTROL_DEFAULTS[2],
            max_db_df_thresh: dfn::CONTROL_DEFAULTS[3],
            post_filter: false,
            post_filter_beta: dfn::CONTROL_DEFAULTS[4],
            controls: dfn::CONTROL_DEFAULTS,
        }
    }

    fn apply_control(&mut self, index: usize, value: f32) {
        let Some(value) = dfn::normalized_control(index, value) else {
            return;
        };
        // The engine performs the aligned dry bypass; don't hand libDF its zero-delay mode.
        if index == 0 && dfn::attenuation_bypasses(value) {
            return;
        }
        if self.controls[index].to_bits() == value.to_bits() {
            return;
        }
        self.controls[index] = value;
        match index {
            0 => {
                let limit = value.abs();
                self.atten_lim = if limit >= 100.0 {
                    None
                } else if limit < 0.01 {
                    Some(1.0)
                } else {
                    Some(10.0f32.powf(-limit / 20.0))
                };
            }
            1 => self.min_db_thresh = value,
            2 => self.max_db_erb_thresh = value,
            3 => self.max_db_df_thresh = value,
            4 => {
                self.post_filter_beta = value;
                self.post_filter = value > 0.0;
            }
            _ => {}
        }
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<f32, String> {
        if input.len() != HOP || output.len() != HOP {
            return Err(format!(
                "expected {HOP}-sample frame, got input={} output={}",
                input.len(),
                output.len()
            ));
        }

        let energy = input.iter().map(|sample| sample.powi(2)).sum::<f32>();
        if energy / (input.len() as f32) < 1e-7 {
            self.skip_counter += 1;
        } else {
            self.skip_counter = 0;
        }
        if self.skip_counter > 5 {
            output.fill(0.0);
            return Ok(-15.0);
        }

        self.transform
            .analysis(&self.df_state, input, &mut self.spec)?;
        let mut noisy = self
            .noisy_history
            .pop_front()
            .ok_or_else(|| "DeepFilterNet noisy spectrum history is empty".to_owned())?;
        noisy.copy_from_slice(&self.spec);
        self.noisy_history.push_back(noisy);

        if self.atten_lim == Some(1.0) {
            output.copy_from_slice(input);
            return Ok(35.0);
        }

        self.df_state
            .feat_erb(&self.spec, self.alpha, &mut self.feat_erb);
        self.df_state
            .feat_cplx(&self.spec[..NB_DF], self.alpha, &mut self.feat_cplx);
        for (index, value) in self.feat_cplx.iter().enumerate() {
            self.feat_spec[index] = value.re;
            self.feat_spec[NB_DF + index] = value.im;
        }
        let thresholds = [self.min_db_thresh, self.max_db_erb_thresh, self.max_db_df_thresh];
        let (lsnr, stages) = self.net.infer(
            &self.feat_erb,
            &self.feat_spec,
            thresholds,
            &mut self.mask,
            &mut self.coefs,
        )?;
        if stages.apply_gains {
            self.skip_counter = 0;
        } else if stages.apply_gain_zeros {
            self.mask.fill(0.0);
            self.skip_counter = 0;
        } else {
            self.skip_counter += 1;
        }

        // `spec` is the enhanced spectrum from here on; the noisy one stays in the history.
        if stages.apply_gains || stages.apply_gain_zeros {
            self.df_state.apply_mask(&mut self.spec, &self.mask);
        }
        if stages.apply_df {
            apply_df_filter(&self.noisy_history, &self.coefs, &mut self.spec)?;
        }

        let Some(noisy) = self.noisy_history.get(DF_ORDER - 1) else {
            return Err("DeepFilterNet noisy spectrum history is incomplete".to_owned());
        };
        if stages.apply_gains && self.post_filter {
            post_filter(noisy, &mut self.spec, self.post_filter_beta);
        }
        if let Some(limit) = self.atten_lim {
            let keep = 1.0 - limit;
            for (enhanced, &noisy) in self.spec.iter_mut().zip(noisy) {
                *enhanced *= keep;
                *enhanced += noisy * limit;
            }
        }
        self.transform
            .synthesis(&self.df_state, &mut self.spec, output)?;
        Ok(lsnr)
    }

    /// Everything but the network and the controls.
    fn reset_history(&mut self) {
        self.df_state = self.pristine_df_state.clone();
        self.transform.reset();
        self.spec.fill(Complex32::default());
        for spectrum in &mut self.noisy_history {
            spectrum.fill(Complex32::default());
        }
        self.feat_erb.fill(0.0);
        self.feat_cplx.fill(Complex32::default());
        self.feat_spec.fill(0.0);
        self.mask.fill(0.0);
        self.coefs.fill(0.0);
        self.skip_counter = 0;
    }
}

impl Backend for DfnStream {
    fn hop(&self) -> usize {
        HOP
    }

    fn delay(&self) -> usize {
        DELAY
    }

    fn settle_frames(&self) -> usize {
        DELAY.div_ceil(HOP)
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        // Backend::reset cannot fail; a network that failed to reset is reported here.
        if let Some(error) = self.reset_error.take() {
            return Err(error);
        }
        self.process_frame(input, output).map(|_| ())
    }

    fn reset(&mut self) {
        let controls = self.controls;
        self.reset_error = self.net.reset().err();
        self.reset_history();
        self.controls = dfn::CONTROL_DEFAULTS;
        self.atten_lim = None;
        self.min_db_thresh = dfn::CONTROL_DEFAULTS[1];
        self.max_db_erb_thresh = dfn::CONTROL_DEFAULTS[2];
        self.max_db_df_thresh = dfn::CONTROL_DEFAULTS[3];
        self.post_filter = false;
        self.post_filter_beta = dfn::CONTROL_DEFAULTS[4];
        for (index, value) in controls.into_iter().enumerate() {
            self.apply_control(index, value);
        }
    }

    fn set_control(&mut self, index: usize, value: f32) {
        self.apply_control(index, value);
    }
}

fn calc_norm_alpha(sr: usize, hop_size: usize, tau: f32) -> f32 {
    let dt = hop_size as f32 / sr as f32;
    let alpha = f32::exp(-dt / tau);
    let mut rounded = 1.0;
    let mut precision = 3;
    while rounded >= 1.0 {
        let scale = 10i32.pow(precision) as f32;
        rounded = (alpha * scale).round() / scale;
        precision += 1;
    }
    rounded
}

fn apply_df_filter(
    spectra: &VecDeque<Vec<Complex32>>,
    coefs: &[f32],
    output: &mut [Complex32],
) -> Result<(), String> {
    if spectra.len() < DF_ORDER || coefs.len() != NB_DF * DF_ORDER * 2 || output.len() < NB_DF {
        return Err("DeepFilterNet DF coefficient or spectrum geometry is invalid".to_owned());
    }
    output[..NB_DF].fill(Complex32::default());
    for (order, spectrum) in spectra.iter().take(DF_ORDER).enumerate() {
        if spectrum.len() != N_FREQS {
            return Err("DeepFilterNet DF spectrum history has invalid geometry".to_owned());
        }
        for (bin, out) in output[..NB_DF].iter_mut().enumerate() {
            let index = (bin * DF_ORDER + order) * 2;
            let coefficient = Complex32::new(coefs[index], coefs[index + 1]);
            *out += spectrum[bin] * coefficient;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::dfn::DfnBackend;
    use crate::backend::{dfn_npu, dfn_ort};
    use crate::engine::TEST_LOCK;

    const PARITY_SECONDS: usize = 20;
    const MODEL_FP32: &str = "DeepFilterNet3-LL fp32 (test)";

    /// The reference network: the fp32 graphs on ONNX Runtime.
    fn fp32_backend() -> DfnStream {
        let models = [
            "dfn3_ll_fp32_enc.onnx",
            "dfn3_ll_fp32_erb_dec.onnx",
            "dfn3_ll_fp32_df_dec.onnx",
        ]
        .map(|name| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .join(name);
            std::fs::read(&path).unwrap_or_else(|error| {
                panic!(
                    "required fp32 test graph {} is missing: {error}",
                    path.display()
                )
            })
        });
        dfn_ort::from_graph_bytes(&models[0], &models[1], &models[2], MODEL_FP32)
            .expect("fp32 ORT DeepFilterNet graphs")
    }

    fn broadband(frames: usize) -> Vec<f32> {
        let mut state = 0x8a5c_13d7_9b4e_206f_u64;
        (0..frames * HOP)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
                (unit - 0.5) * 0.4
            })
            .collect()
    }

    fn speech_like_signal() -> Vec<f32> {
        let frames = PARITY_SECONDS * SAMPLE_RATE / HOP;
        let mut signal = Vec::with_capacity(frames * HOP);
        let mut random = 0xd4c3_b2a1_91e7_6f05_u64;
        let mut phase = 0.0f64;
        for sample in 0..frames * HOP {
            let frame = sample / HOP;
            if (800..812).contains(&frame) {
                signal.push(0.0);
                continue;
            }
            let time = sample as f64 / SAMPLE_RATE as f64;
            let f0 = 105.0 + 85.0 * time / PARITY_SECONDS as f64;
            phase += std::f64::consts::TAU * f0 / SAMPLE_RATE as f64;
            let harmonics = (1..=9)
                .map(|harmonic| (phase * harmonic as f64).sin() / harmonic as f64)
                .sum::<f64>();
            let syllable_phase = sample % (SAMPLE_RATE / 4);
            let gate = if syllable_phase < SAMPLE_RATE / 5 {
                (std::f64::consts::PI * syllable_phase as f64 / (SAMPLE_RATE / 5) as f64)
                    .sin()
                    .max(0.0)
            } else {
                0.0
            };
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let noise = (random >> 40) as f64 / ((1_u64 << 24) - 1) as f64 - 0.5;
            let (voice_level, noise_level) = if (1_200..1_600).contains(&frame) {
                (0.018, 0.0003)
            } else {
                (0.075, 0.012)
            };
            signal.push((harmonics * gate * voice_level + noise * noise_level) as f32);
        }
        signal
    }

    fn process_frames(backend: &mut DfnStream, input: &[f32]) -> Vec<f32> {
        assert!(input.len().is_multiple_of(HOP));
        let mut output = vec![0.0; input.len()];
        let (sources, input_remainder) = input.as_chunks::<HOP>();
        let (targets, output_remainder) = output.as_chunks_mut::<HOP>();
        assert!(input_remainder.is_empty() && output_remainder.is_empty());
        for (source, target) in sources.iter().zip(targets) {
            backend
                .process(source, target)
                .expect("DeepFilterNet frame");
        }
        output
    }

    fn correlation(left: &[f32], right: &[f32]) -> f64 {
        let dot = left
            .iter()
            .zip(right)
            .map(|(x, y)| *x as f64 * *y as f64)
            .sum::<f64>();
        let power = |samples: &[f32]| {
            samples
                .iter()
                .map(|sample| (*sample as f64).powi(2))
                .sum::<f64>()
        };
        dot / (power(left) * power(right)).sqrt().max(f64::MIN_POSITIVE)
    }

    fn snr_db(actual: &[f32], reference: &[f32]) -> f64 {
        let reference_power = reference
            .iter()
            .map(|sample| (*sample as f64).powi(2))
            .sum::<f64>();
        let error_power = actual
            .iter()
            .zip(reference)
            .map(|(actual, reference)| ((*actual - *reference) as f64).powi(2))
            .sum::<f64>();
        assert!(reference_power > 0.0, "reference output has zero power");
        10.0 * (reference_power / error_power.max(f64::MIN_POSITIVE)).log10()
    }

    fn reference_tract() -> DfnBackend {
        DfnBackend::new().expect("tract DeepFilterNet3-LL")
    }

    /// What every DFN3-LL backend must satisfy: finite output, close to the fp32 ORT
    /// reference, and a reset that equals a fresh instance bit-for-bit.
    fn assert_conformance(name: &str, make: fn() -> Result<DfnStream, String>) {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let signal = speech_like_signal();
        let mut candidate = make().unwrap_or_else(|error| panic!("{name}: {error}"));
        let output = process_frames(&mut candidate, &signal);
        assert!(
            output.iter().all(|sample| sample.is_finite()),
            "{name} produced non-finite output"
        );
        let reference = process_frames(&mut fp32_backend(), &signal);
        let snr = snr_db(&output, &reference);
        eprintln!("{name} vs fp32 ORT output SNR={snr:.2} dB");
        assert!(snr >= 35.0, "{name} output SNR {snr:.2} dB < 35 dB");

        candidate.reset();
        let after_reset = process_frames(&mut candidate, &signal[..20 * HOP]);
        // A device may admit one instance at a time: release it before opening the oracle.
        drop(candidate);
        let mut fresh = make().unwrap_or_else(|error| panic!("{name} (fresh): {error}"));
        let oracle = process_frames(&mut fresh, &signal[..20 * HOP]);
        assert_eq!(
            after_reset, oracle,
            "{name}: reset must match a fresh instance bit-for-bit"
        );
    }

    #[test]
    fn int8_conformance() {
        assert_conformance("int8 ORT", dfn_ort::int8);
    }

    #[test]
    #[ignore = "needs an XDNA2 NPU and ./build-npu.sh"]
    fn xdna2_conformance() {
        assert_conformance("XDNA2 NPU", dfn_npu::stream);
    }

    /// Runs every stage with zero output; only its failing reset matters.
    struct FailingResetNetwork;

    impl DfnNetwork for FailingResetNetwork {
        fn infer(
            &mut self,
            _feat_erb: &[f32],
            _feat_spec: &[f32],
            thresholds: [f32; 3],
            _mask: &mut [f32],
            _coefs: &mut [f32],
        ) -> Result<(f32, StageDecision), String> {
            Ok((0.0, apply_stages(0.0, thresholds[0], thresholds[1], thresholds[2])))
        }

        fn reset(&mut self) -> Result<(), String> {
            Err("device lost".to_owned())
        }
    }

    #[test]
    fn failed_network_reset_is_returned_by_the_next_process() {
        let mut stream = DfnStream::new(Box::new(FailingResetNetwork));
        let silence = [0.0f32; HOP];
        let mut output = [0.0f32; HOP];
        stream.process(&silence, &mut output).expect("fresh stream");
        stream.reset();
        assert_eq!(
            stream.process(&silence, &mut output),
            Err("device lost".to_owned())
        );
        assert!(stream.process(&silence, &mut output).is_ok());
    }

    #[test]
    fn fp32_ort_matches_tract_on_speech_silence_and_clean_frames() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let signal = speech_like_signal();
        assert!(signal.len() >= 20 * SAMPLE_RATE);
        assert!(
            signal[800 * HOP..812 * HOP]
                .iter()
                .all(|sample| *sample == 0.0)
        );
        let mut ort_backend = fp32_backend();
        let mut tract = reference_tract();
        let mut tract_output = [0.0f32; HOP];
        let mut ort_output = [0.0f32; HOP];
        let mut reference_power = 0.0f64;
        let mut error_power = 0.0f64;
        let mut control_reference_power = 0.0f64;
        let mut control_error_power = 0.0f64;
        let mut silence_reference_power = 0.0f64;
        let mut silence_error_power = 0.0f64;
        let mut silence_reference_max = 0.0f32;
        let mut silence_max_abs_diff = 0.0f32;
        let mut resume_reference_power = 0.0f64;
        let mut resume_error_power = 0.0f64;
        let mut resume_reference_max = 0.0f32;
        let mut resume_max_abs_diff = 0.0f32;
        let mut max_abs_diff = 0.0f32;
        let mut decisions = [0usize; 4];
        let mut compared = 0usize;
        let mut thresholds = (-15.0f32, 35.0f32, 35.0f32);

        let (signal_frames, remainder) = signal.as_chunks::<HOP>();
        assert!(remainder.is_empty());
        for (frame, source) in signal_frames.iter().enumerate() {
            if frame == 500 {
                ort_backend.set_control(0, 12.0);
                ort_backend.set_control(4, 0.02);
                tract.set_control(0, 12.0);
                tract.set_control(4, 0.02);
            } else if frame == 700 {
                ort_backend.set_control(0, 100.0);
                ort_backend.set_control(4, 0.0);
                tract.set_control(0, 100.0);
                tract.set_control(4, 0.0);
            } else if frame == 800 {
                ort_backend.set_control(2, -15.0);
                tract.set_control(2, -15.0);
                thresholds.1 = -15.0;
            } else if frame == 812 {
                ort_backend.set_control(2, 35.0);
                tract.set_control(2, 35.0);
                thresholds.1 = 35.0;
            } else if frame == 1_200 {
                ort_backend.set_control(2, -15.0);
                ort_backend.set_control(3, -15.0);
                tract.set_control(2, -15.0);
                tract.set_control(3, -15.0);
                thresholds.1 = -15.0;
                thresholds.2 = -15.0;
            } else if frame == 1_250 {
                ort_backend.set_control(1, 35.0);
                tract.set_control(1, 35.0);
                thresholds.0 = 35.0;
            } else if frame == 1_300 {
                ort_backend.set_control(1, -15.0);
                ort_backend.set_control(2, 35.0);
                tract.set_control(1, -15.0);
                tract.set_control(2, 35.0);
                thresholds.0 = -15.0;
                thresholds.1 = 35.0;
            } else if frame == 1_400 {
                ort_backend.set_control(3, 35.0);
                tract.set_control(3, 35.0);
                thresholds.2 = 35.0;
            }
            let ort_lsnr = ort_backend
                .process_frame(source, &mut ort_output)
                .expect("fp32 ORT frame");
            tract
                .process(source, &mut tract_output)
                .expect("tract frame");
            let ort_decision = apply_stages(ort_lsnr, thresholds.0, thresholds.1, thresholds.2);
            let decision_index = match (
                ort_decision.apply_gains,
                ort_decision.apply_gain_zeros,
                ort_decision.apply_df,
            ) {
                (false, true, false) => 0,
                (false, false, false) => 1,
                (true, false, false) => 2,
                (true, false, true) => 3,
                _ => unreachable!(),
            };
            decisions[decision_index] += 1;
            if (800..812).contains(&frame) {
                let input_rms = (source
                    .iter()
                    .map(|sample| (*sample as f64).powi(2))
                    .sum::<f64>()
                    / HOP as f64)
                    .sqrt();
                assert!(input_rms < 1e-7, "silence frame {frame} RMS={input_rms}");
            }
            if (803..812).contains(&frame) {
                assert!(
                    ort_backend.skip_counter > 5,
                    "fp32 ORT skip counter did not exceed five at frame {frame}"
                );
                assert!(
                    ort_output.iter().all(|sample| *sample == 0.0),
                    "fp32 ORT silence skip did not zero frame {frame}"
                );
                assert!(
                    tract_output.iter().all(|sample| sample.abs() <= 1e-7),
                    "tract silence skip did not zero frame {frame}"
                );
            }
            if frame >= 5 {
                for (&actual, &reference) in ort_output.iter().zip(&tract_output) {
                    let diff = actual - reference;
                    max_abs_diff = max_abs_diff.max(diff.abs());
                    reference_power += (reference as f64).powi(2);
                    error_power += (diff as f64).powi(2);
                    if (500..700).contains(&frame) {
                        control_reference_power += (reference as f64).powi(2);
                        control_error_power += (diff as f64).powi(2);
                    }
                    if (800..812).contains(&frame) {
                        silence_reference_power += (reference as f64).powi(2);
                        silence_error_power += (diff as f64).powi(2);
                        silence_reference_max = silence_reference_max.max(reference.abs());
                        silence_max_abs_diff = silence_max_abs_diff.max(diff.abs());
                    }
                    if (812..827).contains(&frame) {
                        resume_reference_power += (reference as f64).powi(2);
                        resume_error_power += (diff as f64).powi(2);
                        resume_reference_max = resume_reference_max.max(reference.abs());
                        resume_max_abs_diff = resume_max_abs_diff.max(diff.abs());
                    }
                }
                compared += 1;
            }
        }
        let snr_db = 10.0 * (reference_power / error_power.max(f64::MIN_POSITIVE)).log10();
        eprintln!(
            "fp32 ORT vs tract: SNR={snr_db:.2} dB max_abs_diff={max_abs_diff:.8e} frames={} decisions={decisions:?}",
            signal.len().div_ceil(HOP),
        );
        let control_snr_db =
            10.0 * (control_reference_power / control_error_power.max(f64::MIN_POSITIVE)).log10();
        eprintln!("attenuation/post-filter control segment SNR={control_snr_db:.2} dB");
        assert!(
            control_reference_power > 0.0,
            "control segment has no reference power"
        );
        assert!(
            control_snr_db >= 60.0,
            "controlled-segment parity SNR {control_snr_db:.2} dB < 60 dB"
        );
        if silence_reference_max <= 1e-5 {
            assert!(
                silence_max_abs_diff <= 1e-5,
                "silence-window max diff {silence_max_abs_diff:.8e} > 1e-5"
            );
        } else {
            let silence_snr_db = 10.0
                * (silence_reference_power / silence_error_power.max(f64::MIN_POSITIVE)).log10();
            eprintln!("silence-window parity SNR={silence_snr_db:.2} dB");
            assert!(
                silence_snr_db >= 40.0,
                "silence-window SNR {silence_snr_db:.2} dB < 40 dB"
            );
        }
        if resume_reference_max <= 1e-5 {
            assert!(
                resume_max_abs_diff <= 1e-5,
                "resume-window max diff {resume_max_abs_diff:.8e} > 1e-5"
            );
        } else {
            let resume_snr_db =
                10.0 * (resume_reference_power / resume_error_power.max(f64::MIN_POSITIVE)).log10();
            eprintln!("15-frame resume-window parity SNR={resume_snr_db:.2} dB");
            assert!(
                resume_snr_db >= 40.0,
                "resume-window SNR {resume_snr_db:.2} dB < 40 dB"
            );
        }
        assert!(compared >= 20 * SAMPLE_RATE / HOP - 5);
        assert!(snr_db >= 40.0, "fp32 parity SNR {snr_db:.2} dB < 40 dB");
        assert!(decisions[0] > 0, "no zero-mask frames were tested");
        assert!(decisions[1] > 0, "no clean-frame stage skips were tested");
        assert!(decisions[2] > 0, "no ERB-only frames were tested");
        assert!(decisions[3] > 0, "no full DF frames were tested");
    }

    #[test]
    fn delay_is_480_by_correlation_and_reset_matches_fresh_with_derived_settling() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut backend = dfn_ort::int8().expect("int8 ORT DeepFilterNet3-LL");
        backend.set_control(0, 1.0);
        let input = broadband(40);
        let output = process_frames(&mut backend, &input);
        let start = 3 * HOP;
        let mut best = (f64::NEG_INFINITY, 0usize);
        for lag in 0..=2 * HOP {
            let dot = (start..input.len())
                .map(|index| input[index - lag] as f64 * output[index] as f64)
                .sum::<f64>();
            let input_power = (start..input.len())
                .map(|index| (input[index - lag] as f64).powi(2))
                .sum::<f64>();
            let output_power = (start..input.len())
                .map(|index| (output[index] as f64).powi(2))
                .sum::<f64>();
            let value = dot / (input_power * output_power).sqrt();
            if value > best.0 {
                best = (value, lag);
            }
        }
        assert_eq!(best.1, DELAY, "best normalized correlation {}", best.0);
        assert!(best.0 > 0.8, "delay correlation too weak: {}", best.0);

        let mut backend = dfn_ort::int8().expect("int8 ORT reset backend");
        let mut fresh = dfn_ort::int8().expect("int8 ORT fresh backend");
        for candidate in [&mut backend, &mut fresh] {
            candidate.set_control(0, 1.0);
            candidate.set_control(4, 0.02);
        }
        let prior = broadband(8);
        let stream = broadband(10);
        let _ = process_frames(&mut backend, &prior);
        backend.reset();
        let output = process_frames(&mut backend, &stream[HOP..]);
        let oracle = process_frames(&mut fresh, &stream[HOP..]);
        assert_eq!(
            output, oracle,
            "reset must match a fresh backend bit-for-bit"
        );
        assert_eq!(backend.settle_frames(), DELAY.div_ceil(HOP));
        assert_eq!(backend.settle_frames(), 1);
        let first_valid = (0..8)
            .find(|&frame| {
                correlation(
                    &output[frame * HOP..(frame + 1) * HOP],
                    &stream[frame * HOP..(frame + 1) * HOP],
                ) > 0.8
            })
            .expect("first aligned post-reset frame");
        assert_eq!(first_valid, backend.settle_frames());
    }
}
