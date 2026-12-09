//! Mono port of the mic post-processing ClearVoice ran through three Calf 0.90.9 LV2
//! plugins (Compressor, Deesser, Limiter), configured as `clearvoice.py` configured them.
//!
//! Derived from Calf 0.90.9 (`modules_comp.cpp`, `modules_limit.cpp`, `audio_fx.cpp`):
//! Copyright (C) 2001-2010 Krzysztof Foltman, Markus Schmidt, Thor Harald Johansen and others,
//! licensed under the GNU LGPL 2.1 or later.
//!
//! Calf instances are stereo and ClearVoice fed both inputs the same mono signal with linked
//! detection, so L and R stay bit-identical through the whole chain and one channel carries all
//! the state. Meters, bypass crossfades, GUI state and the unused parameters (mix, level in/out,
//! peak detection, auto-level, oversampling) are dropped; everything else follows Calf's code,
//! including its quirks:
//!
//! * `dsp::sanitize` zeroes anything below 2^-24, also the compressor's squared-level envelope,
//!   the biquad states and the biquad *input*.
//! * The de-esser's SPLIT mode runs the `hp` filter twice per sample on the same state (side
//!   chain, then signal). Calf's extra `sanitize()` calls on the filters, per sample and at
//!   the end of each 256-sample slice (`MAX_SAMPLE_RUN`), change nothing: `biquad_d2::process`
//!   sanitises its state on entry, so the port needs no slicing.
//! * The limiter's lookahead is `attack * rate * 2` interleaved floats; its bookkeeping works in
//!   interleaved positions. Here the audio ring holds one channel and positions count samples,
//!   while the float expressions keep the interleaved constants (`ring`, factor 2).
//! * `audio_module::process_slice` skips a stage whose input has a non-finite sample or one
//!   above 2^32 and outputs zeros for that run. (In the shipped binary `-ffinite-math-only`
//!   folded `isfinite` away, so only |x| > 2^32 and infinities are caught and a NaN passes
//!   through into the compressor state. Here NaN is refused too.)
//!
//! Precision follows Calf per variable (float stage state and curves, double biquads, the
//! limiter's `1.0 - att` release delta in double). The shipped `libcalf.so` was built with
//! `-ffast-math -march=znver4`: where its code differs from the source only by FMA contraction
//! or reciprocal math, the compiled form is used (marked `binary:`), so the port matches the
//! plugin that actually ran.

use std::f64::consts::PI;

/// Lowest sample rate the limiter's lookahead (`rate * 0.5 ms * 2` floats) supports.
const MIN_SAMPLE_RATE: u32 = 8_000;

/// `dsp::small_value<float>()` and `<double>()`: 2^-24.
const SMALL: f32 = 1.0 / 16_777_216.0;
const SMALL64: f64 = 1.0 / 16_777_216.0;

#[inline(always)]
fn sanitize(value: f32) -> f32 {
    // Calf also tests for denormals; those are all below 2^-24 already.
    if value.abs() < SMALL { 0.0 } else { value }
}

#[inline(always)]
fn sanitize64(value: f64) -> f64 {
    if value.abs() < SMALL64 { 0.0 } else { value }
}

/// `dsp::biquad_d2`: direct form II, double precision.
#[derive(Clone, Copy, Default)]
struct Biquad {
    a0: f64,
    a1: f64,
    a2: f64,
    b1: f64,
    b2: f64,
    w1: f64,
    w2: f64,
}

impl Biquad {
    /// `set_hp_rbj`; the arguments are floats as in Calf.
    fn highpass(fc: f32, q: f32, rate: f32, gain: f32) -> Self {
        let omega = 2.0 * PI * f64::from(fc) / f64::from(rate);
        let (sn, cs) = (omega.sin(), omega.cos());
        let alpha = sn / f64::from(2.0 * q);
        let inv = 1.0 / (1.0 + alpha);
        let a0 = f64::from(gain) * inv * (1.0 + cs) / 2.0;
        Self {
            a0,
            a1: -2.0 * a0,
            a2: a0,
            b1: -2.0 * cs * inv,
            b2: (1.0 - alpha) * inv,
            ..Self::default()
        }
    }

    /// `set_lp_rbj` with Calf's default gain of 1.
    fn lowpass(fc: f32, q: f32, rate: f32) -> Self {
        let omega = 2.0 * PI * f64::from(fc) / f64::from(rate);
        let (sn, cs) = (omega.sin(), omega.cos());
        let alpha = sn / f64::from(2.0 * q);
        let inv = 1.0 / (1.0 + alpha);
        let a0 = inv * (1.0 - cs) * 0.5;
        Self {
            a0,
            a1: a0 + a0,
            a2: a0,
            b1: -2.0 * cs * inv,
            b2: (1.0 - alpha) * inv,
            ..Self::default()
        }
    }

    /// `set_peakeq_rbj`.
    fn peak(freq: f64, q: f64, peak: f64, rate: f64) -> Self {
        let a = peak.sqrt();
        let w0 = freq * 2.0 * PI * (1.0 / rate);
        let alpha = w0.sin() / (2.0 * q);
        let ib0 = 1.0 / (1.0 + alpha / a);
        let b1 = -2.0 * w0.cos() * ib0;
        Self {
            a0: ib0 * (1.0 + alpha * a),
            a1: b1,
            a2: ib0 * (1.0 - alpha * a),
            b1,
            b2: ib0 * (1.0 - alpha / a),
            ..Self::default()
        }
    }

    #[inline(always)]
    fn process(&mut self, input: f64) -> f64 {
        // Calf also zeroes non-normal input (NaN, inf), which `guarded` keeps out, and
        // sanitises both states here and again at the end of every slice. `w2` only ever
        // receives an already sanitised `w1`, and `w1` is sanitised on entry, so one check
        // reproduces all of them.
        let n = sanitize64(input);
        self.w1 = sanitize64(self.w1);
        let tmp = n - self.w1 * self.b1 - self.w2 * self.b2;
        let out = tmp * self.a0 + self.w1 * self.a1 + self.w2 * self.a2;
        self.w2 = self.w1;
        self.w1 = tmp;
        out
    }

    fn reset(&mut self) {
        self.w1 = 0.0;
        self.w2 = 0.0;
    }
}

/// `1.f / (ms * rate / 4000.f)` as compiled: `-freciprocal-math` turned it into
/// `(1 / (1 / 4000)) / (rate * ms)` with the float constant below.
const ATTACK_NUMERATOR: f32 = 1.0 / (1.0 / 4000.0_f32);

/// `gain_reduction_audio_module` with RMS detection (the only mode ClearVoice used) and
/// finite ratios.
struct GainReduction {
    lin_slope: f32,
    attack_coeff: f32,
    release_coeff: f32,
    makeup: f32,
    knee: f32,
    ratio: f32,
    /// Slope of the curve above the knee, `1 / ratio`.
    delta: f32,
    adj_knee_start: f32,
    thres: f32,
    knee_start: f32,
    knee_stop: f32,
    compressed_knee_stop: f32,
    /// `stereo_link == 0`: mean of the two detection channels instead of their maximum.
    average: bool,
}

impl GainReduction {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rate: u32,
        attack: f32,
        release: f32,
        threshold: f32,
        ratio: f32,
        knee: f32,
        makeup: f32,
        average: bool,
    ) -> Self {
        let rate = rate as f32;
        // `update_curve`
        let lin_knee_sqrt = knee.sqrt();
        let lin_knee_start = threshold / lin_knee_sqrt;
        let adj_knee_start = lin_knee_start * lin_knee_start;
        let lin_knee_stop = threshold * lin_knee_sqrt;
        let thres = threshold.ln();
        let knee_start = lin_knee_start.ln();
        let knee_stop = lin_knee_stop.ln();
        Self {
            lin_slope: 0.0,
            attack_coeff: (ATTACK_NUMERATOR / (rate * attack)).min(1.0),
            release_coeff: (ATTACK_NUMERATOR / (rate * release)).min(1.0),
            makeup,
            knee,
            ratio,
            delta: 1.0 / ratio,
            adj_knee_start,
            thres,
            knee_start,
            knee_stop,
            compressed_knee_stop: (knee_stop - thres) / ratio + thres,
            average,
        }
    }

    fn reset(&mut self) {
        self.lin_slope = 0.0;
    }

    /// `activate()`: one `process` call on silence with the stored parameters. Only the
    /// envelope moves; it decays one release step.
    fn activate(&mut self) {
        let slope = sanitize(self.lin_slope);
        self.lin_slope = self.release_coeff.mul_add(0.0 - slope, slope);
    }

    /// `dsp::hermite_interpolation(slope, knee_start, knee_stop, knee_start,
    /// compressed_knee_stop, 1, delta)` as compiled (FMA contraction).
    #[inline(always)]
    fn hermite(&self, x: f32) -> f32 {
        let p0 = self.knee_start;
        let p1 = self.compressed_knee_stop;
        let width = self.knee_stop - p0;
        let t = (x - p0) / width;
        let t2 = t * t;
        let two_width = width + width;
        let two_p1 = p1 + p1;
        let ct2 = p0.mul_add(-3.0, p1 * 3.0) - self.delta.mul_add(width, two_width);
        let ct3 = self.delta.mul_add(width, -two_p1) + p0.mul_add(2.0, width);
        t.mul_add(ct3.mul_add(t2, width), t2.mul_add(ct2, p0))
    }

    /// `output_gain(lin_slope, rms = true)`.
    #[inline(always)]
    fn output_gain(&self, lin_slope: f32) -> f32 {
        if lin_slope > self.adj_knee_start {
            let slope = lin_slope.ln() * 0.5;
            let mut gain = (slope - self.thres) / self.ratio + self.thres;
            if self.knee > 1.0 && slope < self.knee_stop {
                gain = self.hermite(slope);
            }
            return (gain - slope).exp();
        }
        1.0
    }

    /// `process(left, right, det_left, det_right)` for identical channels: the detector
    /// listens to `detect`, the gain is applied to `signal`.
    #[inline(always)]
    fn process(&mut self, signal: f32, detect: f32) -> f32 {
        let magnitude = detect.abs();
        let level = if self.average {
            (magnitude + magnitude) * 0.5
        } else {
            magnitude
        };
        let level = level * level;
        let slope = sanitize(self.lin_slope);
        let coeff = if level > slope {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        // binary: fused multiply-add.
        self.lin_slope = coeff.mul_add(level - slope, slope);
        let gain = if self.lin_slope > 0.0 {
            self.output_gain(self.lin_slope)
        } else {
            1.0
        };
        // binary: `(signal * makeup) * gain`.
        signal * self.makeup * gain
    }
}

/// `deesser_audio_module` in SPLIT mode with RMS detection, bypass and S/C listen off.
struct Deesser {
    hp: Biquad,
    lp: Biquad,
    peak: Biquad,
    compressor: GainReduction,
}

impl Deesser {
    fn new(rate: u32) -> Self {
        let rate_f = rate as f32;
        let (f1_freq, f2_freq, f1_level, f2_level, f2_q) = (6000.0_f32, 6000.0_f32, 1.0_f32, 4.0_f32, 1.0_f32);
        let q = 0.707_f64 as f32;
        let laxity = 15.0_f32;
        Self {
            // `(float)f1_freq * (1 - 0.17)` is a double product narrowed to the float argument.
            hp: Biquad::highpass((f64::from(f1_freq) * (1.0 - 0.17)) as f32, q, rate_f, f1_level),
            lp: Biquad::lowpass((f64::from(f1_freq) * (1.0 + 0.17)) as f32, q, rate_f),
            peak: Biquad::peak(
                f64::from(f2_freq),
                f64::from(f2_q),
                f64::from(f2_level),
                f64::from(rate_f),
            ),
            compressor: GainReduction::new(
                rate,
                laxity,
                (f64::from(laxity) * 1.33) as f32,
                0.18,
                3.0,
                2.8_f64 as f32,
                1.0,
                true,
            ),
        }
    }

    /// Filters and envelope back to silence (Studio Voice switched on again).
    fn reset(&mut self) {
        self.hp.reset();
        self.lp.reset();
        self.peak.reset();
        self.compressor.reset();
    }

    #[inline(always)]
    fn sample(&mut self, input: f32) -> f32 {
        let x = f64::from(input);
        let side_chain = self.peak.process(self.hp.process(x)) as f32;
        // SPLIT mode runs the same `hp` state a second time for the signal path.
        let high = self.hp.process(x) as f32;
        let high = self.compressor.process(high, side_chain);
        let low = self.lp.process(x) as f32;
        low + high
    }

    fn run(&mut self, buf: &mut [f32]) {
        for sample in buf.iter_mut() {
            *sample = self.sample(*sample);
        }
    }
}

/// `volatile` float round trip through 1e-18 that Calf applies to the limiter output.
#[inline(always)]
fn denormal(value: f32) -> f32 {
    let value = (f64::from(value) + 1e-18) as f32;
    (f64::from(value) - 1e-18) as f32
}

/// `lookahead_limiter` + `limiter_audio_module` with oversampling 1 (the resampler is then a
/// pass-through), ASC on with coefficient 0.5 (`asc_coeff` 1), weight 1, no auto-level.
struct Limiter {
    limit: f32,
    /// `rate * release`, seconds of release in samples.
    release_samples: f32,
    /// Calf's `buffer_size / channels`: samples of lookahead.
    lookahead: i32,
    /// Calf's `buffer_size`: also the size of the `next*` rings.
    ring: i32,
    buffer: Vec<f32>,
    next_pos: Vec<i32>,
    next_delta: Vec<f32>,
    pos: i32,
    att: f32,
    delta: f32,
    asc: f32,
    asc_c: i32,
    asc_pos: i32,
    asc_changed: bool,
    next_iter: i32,
    next_len: i32,
    sanitizing: bool,
}

impl Limiter {
    fn new(rate: u32) -> Self {
        let limit = 0.891_251_f32;
        let attack = 0.5_f32 / 1000.0;
        let release = 50.0_f32 / 1000.0;
        let channels = 2;
        let interleaved = (rate as f32 * attack * channels as f32) as i32;
        let ring = interleaved - interleaved % channels;
        let mut limiter = Self {
            limit,
            release_samples: rate as f32 * release,
            lookahead: ring / channels,
            ring,
            buffer: vec![0.0; (ring / channels) as usize],
            next_pos: vec![-1; ring as usize],
            next_delta: vec![0.0; ring as usize],
            pos: 0,
            att: 1.0,
            delta: 0.0,
            asc: 0.0,
            asc_c: 0,
            asc_pos: 0,
            asc_changed: true,
            next_iter: 0,
            next_len: 0,
            sanitizing: true,
        };
        limiter.reset();
        limiter
    }

    /// A fresh limiter, as after `lookahead_limiter::set_sample_rate` + `activate` (new zeroed
    /// buffers, `reset()`, `pos = 0`).
    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.next_pos.fill(-1);
        self.next_delta.fill(0.0);
        self.pos = 0;
        self.att = 1.0;
        self.delta = 0.0;
        self.asc = 0.0;
        self.asc_c = 0;
        self.asc_pos = 0;
        self.asc_changed = true;
        self.next_iter = 0;
        self.next_len = 0;
        self.sanitizing = true;
    }

    /// `get_rdelta`; the peak and limit arguments are unused in Calf.
    #[inline(always)]
    fn release_delta(&self, att: f32, use_asc: bool) -> f32 {
        let mut rdelta = ((1.0 - f64::from(att)) / f64::from(self.release_samples)) as f32;
        if use_asc && self.asc_c > 0 {
            let average_att = self.limit / self.asc * self.asc_c as f32;
            if average_att > att {
                let steeper = ((average_att - att) / self.release_samples).max(rdelta / 10.0);
                if steeper < rdelta {
                    rdelta = steeper;
                }
            }
        }
        rdelta
    }

    #[inline(always)]
    fn sample(&mut self, input: f32) -> f32 {
        let lookahead = self.lookahead;
        let ring = self.ring;
        let pos = self.pos;
        let limit = self.limit;
        self.buffer[pos as usize] = if self.sanitizing { 0.0 } else { input };
        let peak = input.abs();

        if peak > limit {
            self.asc += peak;
            self.asc_c += 1;
            let wanted = limit / peak;
            let mut delta = (wanted - self.att) / ring as f32 * 2.0;
            if delta < self.delta {
                self.next_pos[0] = pos;
                self.next_pos[1] = -1;
                self.next_delta[0] = self.release_delta(wanted.min(1.0), false);
                self.next_len = 1;
                self.next_iter = 0;
                self.delta = delta;
            } else {
                let mut found = false;
                let mut i = self.next_iter;
                while i < self.next_iter + self.next_len {
                    let j = (i % ring) as usize;
                    let stored = self.next_pos[j];
                    let stored_peak = self.buffer[stored as usize].abs();
                    delta = (wanted - limit / stored_peak)
                        / ((lookahead - stored + pos) % lookahead) as f32;
                    if delta < self.next_delta[j] {
                        self.next_delta[j] = delta;
                        found = true;
                        break;
                    }
                    i += 1;
                }
                if found {
                    self.next_len = i - self.next_iter + 1;
                    let slot = ((self.next_iter + self.next_len) % ring) as usize;
                    self.next_pos[slot] = pos;
                    self.next_delta[slot] = self.release_delta(wanted.min(1.0), false);
                    self.next_pos[((self.next_iter + self.next_len + 1) % ring) as usize] = -1;
                    self.next_len += 1;
                }
            }
        }

        // The sample leaving the lookahead.
        let out_pos = if pos + 1 == lookahead { 0 } else { pos + 1 };
        let mut out = self.buffer[out_pos as usize];
        let out_peak = out.abs();
        if pos == self.asc_pos && !self.asc_changed {
            self.asc_pos = -1;
        }
        if self.asc_pos == -1 && out_peak > limit {
            self.asc -= out_peak;
            self.asc_c -= 1;
        }

        self.att += self.delta;
        out *= self.att;

        if out_pos == self.next_pos[self.next_iter as usize] {
            self.delta = self.release_delta(self.att, true);
            if self.next_len > 1 {
                let next = self.next_pos[((self.next_iter + 1) % ring) as usize];
                let next_peak = self.buffer[next as usize].abs();
                let to_next = (limit / next_peak - self.att)
                    / ((lookahead + next - out_pos) % lookahead) as f32;
                if to_next < self.delta {
                    self.delta = to_next;
                }
            }
            self.next_len -= 1;
            self.next_pos[self.next_iter as usize] = -1;
            self.next_iter = (self.next_iter + 1) % ring;
        }

        if self.att > 1.0 {
            self.att = 1.0;
            self.delta = 0.0;
            self.next_iter = 0;
            self.next_len = 0;
            self.next_pos[0] = -1;
        }
        if self.sanitizing {
            out = 0.0;
        }
        if self.att <= 0.0 {
            self.att = 0.000_000_000_000_1_f64 as f32;
            self.delta = (1.0 - self.att) / self.release_samples;
        }
        // Calf's `1 - att < 1e-13` denormalisation of `att` can never fire here: `att` is at
        // most 1 and the closest float below 1 is 6e-8 away.
        if self.delta != 0.0 && f64::from(self.delta.abs()) < 0.000_000_000_000_01 {
            self.delta = 0.0;
        }

        self.pos = out_pos;
        if self.sanitizing && out_pos == 0 {
            self.sanitizing = false;
        }
        self.asc_changed = false;
        denormal(out)
    }

    fn run(&mut self, buf: &mut [f32]) {
        for sample in buf.iter_mut() {
            let out = self.sample(*sample);
            // `std::max(out, -limit)` then `std::min(.., limit)`; nothing may exceed the limit.
            let out = if out < -self.limit { -self.limit } else { out };
            *sample = if self.limit < out { self.limit } else { out };
        }
    }
}

/// Runs `stage` unless the run holds a sample Calf refuses (`process_slice`: non-finite or
/// above 2^32; NaN and infinity both fail the comparison), then zeros it.
fn guarded(buf: &mut [f32], stage: impl FnOnce(&mut [f32])) {
    if buf.iter().fold(true, |ok, s| ok & (s.abs() <= 4_294_967_296.0)) {
        stage(buf);
    } else {
        buf.fill(0.0);
    }
}

/// Compressor, then (Studio Voice) de-esser and limiter, on one mono stream.
pub struct Voice {
    compressor: GainReduction,
    deesser: Deesser,
    limiter: Limiter,
    studio_voice: bool,
}

impl Voice {
    /// `None` when `rate` is too low for the limiter's lookahead.
    pub fn new(rate: u32) -> Option<Self> {
        (rate >= MIN_SAMPLE_RATE).then(|| Self {
            // Compressor: threshold 0.15, ratio 4, attack 10 ms, release 150 ms, makeup 2.5,
            // knee 4, RMS detection, stereo link "maximum".
            compressor: GainReduction::new(rate, 10.0, 150.0, 0.15, 4.0, 4.0, 2.5, false),
            deesser: Deesser::new(rate),
            limiter: Limiter::new(rate),
            studio_voice: true,
        })
    }

    /// Studio Voice off bypasses de-esser and limiter; switching it on starts them from silence.
    pub fn set_studio_voice(&mut self, on: bool) {
        if on && !self.studio_voice {
            self.deesser.reset();
            self.limiter.reset();
        }
        self.studio_voice = on;
    }

    /// LADSPA `activate` as Calf's LV2 wrapper runs it, also on a re-activation after
    /// `deactivate` (PipeWire does that when a node pauses and resumes): `set_sample_rate`
    /// reallocates the limiter's buffers and resets it, and each gain reduction takes one step
    /// on a silent sample. The envelopes and the de-esser's filters keep their state.
    pub fn activate(&mut self) {
        self.compressor.activate();
        self.deesser.compressor.activate();
        self.limiter.reset();
    }

    /// Processes one host run in place. Like Calf's `process_slice`, a run with a sample a
    /// stage refuses is silenced, so what counts as a run is the host's block.
    pub fn process(&mut self, buf: &mut [f32]) {
        guarded(buf, |buf| {
            for sample in buf.iter_mut() {
                *sample = self.compressor.process(*sample, *sample);
            }
        });
        if self.studio_voice {
            guarded(buf, |buf| self.deesser.run(buf));
            guarded(buf, |buf| self.limiter.run(buf));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2 s of deterministic material built from exact float arithmetic only (no libm), so every
    /// platform feeds the same samples: silence, quiet and medium voice, a loud passage (peak
    /// 1.96), a quiet voice with a sibilant burst, loud hiss, silence, and a mix.
    fn signal() -> Vec<f32> {
        let mut state = 12345u32;
        let mut noise = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let mut lowpassed = 0.0f32;
        let mut previous = 0.0f32;
        (0..96_000usize)
            .map(|n| {
                let white = noise();
                lowpassed += 0.1 * (white - lowpassed);
                let hiss = white - previous;
                previous = white;
                let saw = (n % 320) as f32 / 160.0 - 1.0;
                match n / 12_000 {
                    0 => 0.0,
                    1 => 0.03 * saw + 0.15 * lowpassed,
                    2 => 0.3 * saw + 0.6 * lowpassed,
                    3 => 1.2 * saw + lowpassed,
                    4 => 0.05 * saw + 0.45 * hiss,
                    5 => hiss,
                    6 => 0.0,
                    _ => 0.5 * saw + 0.3 * lowpassed + 0.3 * hiss,
                }
            })
            .collect()
    }

    fn render(studio_voice: bool, run_len: usize, input: &[f32]) -> Vec<f32> {
        let mut voice = Voice::new(48_000).unwrap();
        voice.set_studio_voice(studio_voice);
        let mut out = input.to_vec();
        for run in out.chunks_mut(run_len) {
            voice.process(run);
        }
        out
    }

    /// Output of the real Calf 0.90.9 Compressor (Studio Voice off) and Compressor -> Deesser ->
    /// Limiter (on), set up as `clearvoice.py` did and fed `signal()` in 256-sample runs through
    /// an offline lilv host with FTZ/DAZ set: (index, off, on). The port reproduces them to the
    /// last bit; the tolerance only leaves room for other libm builds.
    const CALF_SAMPLES: [(usize, f32, f32); 19] = [
        (900, 0.0, 4.581_370_4e-26),
        (15_100, -0.098_607_654, -0.103_876_8),
        (23_500, 0.002_901_428, -0.024_112_439),
        (31_700, -0.228_812_29, 0.529_951_4),
        (35_500, 0.220_789_14, 0.338_570_66),
        (41_300, -0.566_006_06, 0.680_385_6),
        (47_500, 0.017_437_626, -0.232_829_58),
        (48_900, 0.435_772_6, 0.215_847_6),
        (53_300, 0.357_609_3, -0.085_210_88),
        (59_500, -0.201_063_26, 0.001_131_441_4),
        (60_900, 0.054_628_67, -0.026_764_635),
        (65_300, -0.712_560_06, 0.033_724_89),
        (67_700, 0.774_860_9, 0.035_409_77),
        (71_500, -0.066_114_3, 0.060_022_39),
        (84_900, -0.384_155_7, -0.341_244_78),
        (87_100, -0.413_631_14, -0.485_303_26),
        (89_300, -0.208_422_8, 0.351_691_77),
        (91_700, 0.077_256_49, 0.074_105_13),
        (95_500, -0.319_452_29, -0.202_423_4),
    ];
    /// Sum of |output| per 12 000-sample segment from the same Calf run.
    const CALF_SEGMENT_SUMS: [(f64, f64); 8] = [
        (0.0, 0.0),
        (650.070_98, 632.862_4),
        (2_970.708_7, 2_893.884_3),
        (4_380.623_5, 4_143.399),
        (3_068.803_7, 875.389_9),
        (4_005.116, 1_037.543),
        (0.0, 2.222_952),
        (3_308.606_4, 2_665.053_7),
    ];

    #[test]
    fn matches_real_calf_output() {
        let input = signal();
        let off = render(false, 480, &input);
        let on = render(true, 480, &input);
        for (index, expected_off, expected_on) in CALF_SAMPLES {
            assert!(
                (off[index] - expected_off).abs() < 2e-6,
                "compressor only, sample {index}: {} vs Calf {expected_off}",
                off[index]
            );
            assert!(
                (on[index] - expected_on).abs() < 2e-6,
                "studio voice, sample {index}: {} vs Calf {expected_on}",
                on[index]
            );
        }
        for (segment, (expected_off, expected_on)) in CALF_SEGMENT_SUMS.into_iter().enumerate() {
            let sum = |out: &[f32]| {
                out[segment * 12_000..(segment + 1) * 12_000]
                    .iter()
                    .map(|s| f64::from(s.abs()))
                    .sum::<f64>()
            };
            assert!((sum(&off) - expected_off).abs() <= 1e-4 * expected_off.max(1.0), "segment {segment} off");
            assert!((sum(&on) - expected_on).abs() <= 1e-4 * expected_on.max(1.0), "segment {segment} on");
        }
        assert!(on.iter().all(|s| s.abs() <= 0.891_251));
        assert!(off.iter().any(|s| s.abs() > 1.0), "compressor alone must not limit");
    }

    /// Calf output for `signal()` in 500-sample runs with `deactivate` + `activate` of all three
    /// plugins before samples 40 000 (loud, compressor and limiter in gain reduction) and 74 000
    /// (silence): (index, off, on). The limiter restarts muted, the envelopes and filters carry on.
    const CALF_REACTIVATED: [(usize, f32, f32); 11] = [
        (40_010, -0.591_324_4, 4.581_370_4e-26),
        (40_030, -0.479_815_12, 4.581_370_4e-26),
        (40_500, 0.097_398_475, 0.001_959_604_2),
        (43_000, -0.091_826_93, -0.268_458_25),
        (47_000, 0.392_562_7, 0.400_609_2),
        (84_010, 0.089_589_45, 4.581_370_4e-26),
        (84_100, 0.116_264_14, 0.455_843_82),
        (84_300, 0.210_356_42, -0.158_749_56),
        (85_000, -0.027_973_225, 0.149_163_13),
        (90_000, -0.002_119_604, -0.192_861_63),
        (95_500, -0.319_452_29, -0.202_423_4),
    ];

    #[test]
    fn reactivation_matches_real_calf() {
        let input = signal();
        for studio_voice in [false, true] {
            let mut voice = Voice::new(48_000).unwrap();
            voice.set_studio_voice(studio_voice);
            let mut out = input.clone();
            for (index, run) in out.chunks_mut(500).enumerate() {
                if index * 500 == 40_000 || index * 500 == 74_000 {
                    voice.activate();
                }
                voice.process(run);
            }
            for (index, off, on) in CALF_REACTIVATED {
                let expected = if studio_voice { on } else { off };
                assert!(
                    (out[index] - expected).abs() < 2e-6,
                    "studio_voice={studio_voice} sample {index}: {} vs Calf {expected}",
                    out[index]
                );
            }
        }
    }

    #[test]
    fn output_does_not_depend_on_how_the_host_cuts_runs() {
        let input = signal();
        for studio_voice in [false, true] {
            let reference = render(studio_voice, 256, &input);
            for run_len in [1, 100, 480, 1000] {
                assert!(
                    render(studio_voice, run_len, &input) == reference,
                    "studio_voice={studio_voice} run_len={run_len}"
                );
            }
        }
    }

    #[test]
    fn refused_runs_are_silent_and_do_not_poison_the_stream() {
        let input = signal();
        // Compressor only: a refused run is exactly silent and leaves its state untouched.
        let mut clean = Voice::new(48_000).unwrap();
        let mut disturbed = Voice::new(48_000).unwrap();
        clean.set_studio_voice(false);
        disturbed.set_studio_voice(false);
        for (index, run) in input.chunks(480).enumerate() {
            let mut expected = run.to_vec();
            clean.process(&mut expected);
            if index % 37 == 5 {
                for bad in [f32::NAN, f32::INFINITY, -5.0e9] {
                    let mut refused = run.to_vec();
                    refused[17] = bad;
                    disturbed.process(&mut refused);
                    assert!(refused.iter().all(|s| *s == 0.0), "{bad}");
                }
            }
            let mut actual = run.to_vec();
            disturbed.process(&mut actual);
            assert!(actual == expected, "run {index}");
        }
        // Full chain: the later stages see silence for that run, but nothing bad gets out.
        let mut voice = Voice::new(48_000).unwrap();
        for (index, run) in input.chunks(480).enumerate() {
            let mut buf = run.to_vec();
            if index % 37 == 5 {
                buf[17] = f32::NAN;
            }
            voice.process(&mut buf);
            assert!(buf.iter().all(|s| s.abs() <= 0.891_251), "run {index}");
        }
    }

    #[test]
    fn studio_voice_comes_back_from_silence_without_replaying_old_audio() {
        let input = signal();
        let loud = &input[36_000..48_000];
        let mut voice = Voice::new(48_000).unwrap();
        let mut scratch = loud.to_vec();
        voice.process(&mut scratch);
        voice.set_studio_voice(false);
        scratch.copy_from_slice(loud);
        voice.process(&mut scratch);
        assert!(scratch.iter().any(|s| s.abs() > 0.9), "off: compressor only");
        voice.set_studio_voice(true);
        scratch.copy_from_slice(loud);
        voice.process(&mut scratch);
        // The limiter's first lookahead (24 samples at 48 kHz) is muted instead of holding the
        // audio from before the switch.
        assert!(scratch[..24].iter().all(|s| s.abs() < 1e-20));
        assert!(scratch[24..].iter().any(|s| s.abs() > 0.1));
    }

    #[test]
    fn rejects_rates_the_lookahead_cannot_hold() {
        assert!(Voice::new(7_999).is_none());
        assert!(Voice::new(44_100).is_some());
    }
}
