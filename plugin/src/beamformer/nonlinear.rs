//! WebRTC's `NonlinearBeamformer` for two microphones on the x axis aimed at broadside: the
//! covariance-model tables built at configuration time and the per-block mask estimation.
//!
//! # What it does
//!
//! The beamformer is a delay-and-sum beam followed by a Wiener-like post-filter (Kleijn, "A Robust
//! Nonlinear Beamforming Postprocessor"). For every frequency bin `f` it holds, for the two
//! microphones:
//!
//! * the steering vector `d` of the target direction (phase `exp(-j 2 pi f x_m cos(az) / c)`) and
//!   its normalized forms: `delay_sum` (unit 2-norm) and `normalized` (unit 1-norm, the
//!   delay-and-sum weights);
//! * the target covariance `d d^H`;
//! * two interferer covariances, for sources `away` radians either side of the target, each a
//!   balanced mix (0.95 / 0.05) of a point source and a diffuse field (`J0(2 pi f d / c)`,
//!   the cylindrical-isotropic coherence), normalized so their first element is 1.
//!
//! For each 256-point block it normalizes the bin vector `e` to unit length and measures how well
//! the target and each interferer model explain it (`e^H R e`, see [`quad_form`]), turning the
//! ratios into one mask per bin: `(1 - min(0.9999, rpsi/rmw)) / (1 - min(0.9999, rpsi/rxi))`,
//! the smaller of the two interferer masks. The raw masks are smoothed in time (0.2 / 0.8), the
//! unreliable bins are replaced by band means (below 200-400 Hz and above 50-75 % of the spatial
//! aliasing frequency `c / (d (1 + |cos az|))`), smoothed across frequency in both directions
//! (0.6 / 0.4), and applied to the delay-and-sum output, with a gain of 2 to compensate the
//! beam's attenuation. The mean of the high-frequency masks, ramped linearly over the chunk, is
//! applied in the time domain to the two upper bands of the 3-band split.
//!
//! The reference's target-presence estimate (`EstimateTargetPresence`, a quantile of the raw
//! masks) only feeds the AGC and does not touch the audio, so it is not ported.
//!
//! Matching the reference bit for bit also means matching its contraction: where GCC fused a
//! multiply-add (`mul_add`) or left a complex product unfused (`cmul_plain`) the port does the
//! same.

use std::sync::OnceLock;

use super::cmath::{self, C32, ZERO, abs, cmul, cmul_plain, cmul_re_im};
use super::fft::{BINS, N, PLANE, Spectrum};
use super::filterbank::BAND_LEN;
use super::simd::{self, LANES, V, hypot};
use super::stft::{self, Stft};

pub(crate) const MICS: usize = 2;

const SPEED_OF_SOUND: f32 = 343.0;
const MIN_AWAY_RADIANS: f32 = 0.2;
const AWAY_SLOPE: f32 = 0.008;
const BALANCE: f32 = 0.95;
const MASK_TIME_SMOOTH_ALPHA: f32 = 0.2;
const MASK_FREQUENCY_SMOOTH_ALPHA: f32 = 0.6;
const LOW_MEAN_START_HZ: usize = 200;
const LOW_MEAN_END_HZ: usize = 400;
const CUT_OFF_CONSTANT: f32 = 0.9999;
const COMPENSATION_GAIN: f32 = 2.0;
/// Sample rate of one band of the 3-band split.
const SAMPLE_RATE: usize = 16_000;
/// `target_direction`: `[1.5707963, 0, 1]`, azimuth only. The literal ClearVoice passes to WebRTC,
/// kept as written (not `FRAC_PI_2`) so that the tables stay bit-identical.
#[allow(clippy::approx_constant)]
const TARGET_ANGLE: f32 = 1.570_796_3;

type Vector = [C32; MICS];
type Matrix = [[C32; MICS]; MICS];

/// Everything the mask estimation needs for one frequency bin, contiguous.
#[derive(Clone, Copy, Default)]
struct Bin {
    delay_sum: Vector,
    normalized: Vector,
    target: Matrix,
    interferer: [Matrix; 2],
    /// `e^H target e` for the delay-and-sum weights, and the same for each interferer.
    rxiw: f32,
    rpsiw: [f32; 2],
}

type Plane = [f32; PLANE];

/// The tables of [`Bin`] as planes of 144 floats (zero padded), so that sixteen bins at a time
/// can be loaded as vectors.
struct Planes {
    /// `[mic][re, im]`.
    delay_sum: [[Plane; 2]; MICS],
    normalized: [[Plane; 2]; MICS],
    /// `[row][col][re, im]`.
    target: [[[Plane; 2]; MICS]; MICS],
    /// `[interferer][row][col][re, im]`.
    interferer: [[[[Plane; 2]; MICS]; MICS]; 2],
    rxiw: Plane,
    rpsiw: [Plane; 2],
}

impl Planes {
    fn new() -> Box<Self> {
        Box::new(Self {
            delay_sum: [[[0.0; PLANE]; 2]; MICS],
            normalized: [[[0.0; PLANE]; 2]; MICS],
            target: [[[[0.0; PLANE]; 2]; MICS]; MICS],
            interferer: [[[[[0.0; PLANE]; 2]; MICS]; MICS]; 2],
            rxiw: [0.0; PLANE],
            rpsiw: [[0.0; PLANE]; 2],
        })
    }

    /// Transposes `bins` into planes (the padding stays zero).
    fn fill(&mut self, bins: &[Bin; BINS]) {
        let p = self;
        for (f, bin) in bins.iter().enumerate() {
            for m in 0..MICS {
                p.delay_sum[m][0][f] = bin.delay_sum[m].re;
                p.delay_sum[m][1][f] = bin.delay_sum[m].im;
                p.normalized[m][0][f] = bin.normalized[m].re;
                p.normalized[m][1][f] = bin.normalized[m].im;
                for c in 0..MICS {
                    p.target[m][c][0][f] = bin.target[m][c].re;
                    p.target[m][c][1][f] = bin.target[m][c].im;
                    for j in 0..2 {
                        p.interferer[j][m][c][0][f] = bin.interferer[j][m][c].re;
                        p.interferer[j][m][c][1][f] = bin.interferer[j][m][c].im;
                    }
                }
            }
            p.rxiw[f] = bin.rxiw;
            p.rpsiw[0][f] = bin.rpsiw[0];
            p.rpsiw[1][f] = bin.rpsiw[1];
        }
    }
}

/// Largest input magnitude the vectorized block arithmetic is used for. Anything beyond (or
/// NaN) goes through the scalar path that keeps the reference's NaN handling; real audio
/// (|spectrum| < 3e7) is far inside.
const BOUNDED: f32 = 1.0e15;

fn bounded(spectrum: &Spectrum) -> bool {
    spectrum.re[..BINS]
        .iter()
        .chain(&spectrum.im[..BINS])
        .fold(true, |ok, v| ok & (v.abs() <= BOUNDED))
}

/// Whether glibc's `hypotf` is the formula [`simd::hypot`] uses, checked once per process.
fn vector_hypot_matches_libm() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(cmath::abs_formula_is_libm)
}

/// `Norm(mat, vec)` of the reference: `max(vec^H * mat * vec^T, 0)` for a row vector, with the
/// reference's loop order (`first = sum_j conj(v_j) * M[j][i]`, `second += first * v_i`) and
/// contraction. Only the real part is accumulated.
#[inline(always)]
fn quad_form(mat: &Matrix, v: &Vector) -> f32 {
    let mut second = 0.0f32;
    for i in 0..MICS {
        let mut first = ZERO;
        for j in 0..MICS {
            first = first.add(cmul(v[j].conj(), mat[j][i]));
        }
        second += cmul(first, v[i]).re;
    }
    if second < 0.0 { 0.0 } else { second }
}

/// `ConjugateDotProduct` as the reference's hot loop runs it (complex products unfused).
#[inline(always)]
fn conjugate_dot(lhs: &Vector, rhs: &Vector) -> C32 {
    let mut result = ZERO;
    for i in 0..MICS {
        result = result.add(cmul_plain(lhs[i].conj(), rhs[i]));
    }
    result
}

/// `std::min(a, b)`: `b < a ? b : a`.
#[inline(always)]
fn min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// Position and phase of the two microphones on the x axis.
struct Geometry {
    x: [f32; MICS],
}

/// `distance = cos(angle) * x + sin(angle) * y` and the phase shift
/// `-2 pi distance f / c` evaluated in double, as `PhaseAlignmentMasks` does.
fn phase_alignment(bin: usize, geometry: &Geometry, angle: f32) -> Vector {
    let freq_hz = (bin as f32 / N as f32) * SAMPLE_RATE as f32;
    let (_sin, cos) = cmath::sincos_f32(angle);
    let mut v = [ZERO; MICS];
    for (c, x) in geometry.x.iter().enumerate() {
        let distance = cos * x;
        let phase_shift =
            (-2.0f64 * std::f64::consts::PI * f64::from(distance) * f64::from(freq_hz)
                / f64::from(SPEED_OF_SOUND)) as f32;
        let (s, co) = cmath::sincos_f64(f64::from(phase_shift));
        v[c] = C32::new(co as f32, s as f32);
    }
    v
}

fn norm2(v: &Vector) -> f32 {
    let mut result = 0.0f32;
    for e in v {
        result += e.re.mul_add(e.re, e.im * e.im);
    }
    result.sqrt()
}

/// Spherical-coordinate dot product `a.x*b.x + a.y*b.y + a.z*b.z` with GCC's contraction.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

fn azimuth_to_point(azimuth: f32) -> [f32; 3] {
    let (s, c) = cmath::sincos_f32(azimuth);
    [c, s, 0.0]
}

/// Tables and mask state of the two-microphone beamformer: everything but the STFT.
struct Core {
    low_start: usize,
    low_end: usize,
    high_start: usize,
    high_end: usize,
    bins: Box<[Bin; BINS]>,
    planes: Box<Planes>,
    /// Raw masks of the last block (only `low_start..=high_end` is meaningful).
    new_mask: Plane,
    time_smooth_mask: [f32; BINS],
    /// Element [`BINS`] is always [`TARGET_ANGLE`]: with a high correction range ending at the
    /// last bin (spacings up to 32 mm) the reference's downward smoothing reads
    /// `final_mask_[129]`, which is the next member of the C++ object, `target_angle_radians_`.
    final_mask: Plane,
    high_pass_mask: f32,
    /// Use the vectorized block arithmetic when the input allows it.
    vectorize: bool,
}

impl Core {
    fn new(half: f32) -> Box<Self> {
        let mut this = Box::new(Self {
            low_start: 0,
            low_end: 0,
            high_start: 0,
            high_end: 0,
            bins: Box::new([Bin::default(); BINS]),
            planes: Planes::new(),
            new_mask: [0.0; PLANE],
            time_smooth_mask: [1.0; BINS],
            final_mask: [0.0; PLANE],
            high_pass_mask: 1.0,
            vectorize: true,
        });
        this.configure(half);
        this
    }

    /// Rebuilds the tables for microphones `2 * half` metres apart (symmetric about the origin)
    /// and resets the masks.
    fn configure(&mut self, half: f32) {
        self.new_mask = [0.0; PLANE];
        self.time_smooth_mask = [1.0; BINS];
        self.final_mask = [0.0; PLANE];
        self.final_mask[..BINS].fill(1.0);
        self.final_mask[BINS] = TARGET_ANGLE;
        self.high_pass_mask = 1.0;
        self.vectorize = vector_hypot_matches_libm();
        let geometry = Geometry { x: [-half, half] };

        // GetMinimumSpacing / away_radians_ (constructor).
        let dx = geometry.x[0] - geometry.x[1];
        let min_spacing = (dx * dx).sqrt();
        let pi = std::f32::consts::PI;
        let away = pi.min((MIN_AWAY_RADIANS).max(AWAY_SLOPE * pi / min_spacing));

        // Initialize(): low range, then AimAt(): high range.
        self.low_start = round(LOW_MEAN_START_HZ * N / SAMPLE_RATE);
        self.low_end = round(LOW_MEAN_END_HZ * N / SAMPLE_RATE);
        let aliasing_hz =
            SPEED_OF_SOUND / (min_spacing * (1.0 + cmath::cos_f32(TARGET_ANGLE).abs()));
        let nyquist = SAMPLE_RATE as f32 / 2.0;
        let high_start_hz = min(0.5 * aliasing_hz, nyquist);
        let high_end_hz = min(0.75 * aliasing_hz, nyquist);
        self.high_start = round_f(high_start_hz * N as f32 / SAMPLE_RATE as f32);
        self.high_end = round_f(high_end_hz * N as f32 / SAMPLE_RATE as f32);

        let interferer_angles = interferer_angles(&geometry, away);

        // InitDelaySumMasks, InitTargetCovMats.
        for f in 0..BINS {
            let mut mask = phase_alignment(f, &geometry, TARGET_ANGLE);
            let norm_factor = cmath::sqrt(conjugate_dot_init(&mask, &mask));
            let scale = cmath::recip_scale(1.0, norm_factor);
            for m in &mut mask {
                *m = cmul(*m, scale);
            }
            let bin = &mut self.bins[f];
            bin.delay_sum = mask;
            let mut normalized = mask;
            let mut sum_abs = 0.0f32;
            for m in &normalized {
                sum_abs += abs(*m);
            }
            let s = 1.0 / sum_abs;
            for m in &mut normalized {
                *m = m.scale(s);
            }
            bin.normalized = normalized;
            for i in 0..MICS {
                for j in 0..MICS {
                    bin.target[i][j] = cmul_plain(mask[i], mask[j].conj());
                }
            }
        }

        // InitDiffuseCovMats, InitInterfCovMats.
        for f in 0..BINS {
            let freq_hz = (f as f32 / N as f32) * SAMPLE_RATE as f32;
            let wave_number = (2.0 * std::f64::consts::PI * f64::from(freq_hz)
                / f64::from(SPEED_OF_SOUND)) as f32;
            let mut uniform = [[ZERO; MICS]; MICS];
            for i in 0..MICS {
                for j in 0..MICS {
                    uniform[i][j] = if wave_number > 0.0 {
                        let dx = geometry.x[i] - geometry.x[j];
                        let d = (dx * dx).sqrt();
                        C32::new(cmath::bessel_j0(wave_number * d), 0.0)
                    } else if i == j {
                        C32::new(1.0, 0.0)
                    } else {
                        ZERO
                    };
                }
            }
            let scale = cmath::recip_scale(1.0, uniform[0][0]);
            for row in &mut uniform {
                for e in row.iter_mut() {
                    *e = cmul(*e, scale).scale(1.0 - BALANCE);
                }
            }
            for (j, angle) in interferer_angles.iter().enumerate() {
                let mut v = phase_alignment(f, &geometry, *angle);
                let s = 1.0 / norm2(&v);
                for e in &mut v {
                    *e = e.scale(s);
                }
                let mut angled = [[ZERO; MICS]; MICS];
                for row in 0..MICS {
                    for col in 0..MICS {
                        angled[row][col] = ZERO.add(cmul_re_im(v[row], v[col].conj()));
                    }
                }
                let scale = cmath::recip_scale(1.0, angled[0][0]);
                for row in &mut angled {
                    for e in row.iter_mut() {
                        *e = cmul_plain(*e, scale).scale(BALANCE);
                    }
                }
                let bin = &mut self.bins[f];
                for row in 0..MICS {
                    for col in 0..MICS {
                        bin.interferer[j][row][col] = uniform[row][col].add(angled[row][col]);
                    }
                }
            }
        }

        // NormalizeCovMats.
        for bin in self.bins.iter_mut() {
            bin.rxiw = quad_form(&bin.target, &bin.delay_sum);
            for j in 0..2 {
                bin.rpsiw[j] = quad_form(&bin.interferer[j], &bin.delay_sum);
            }
        }
        self.planes.fill(&self.bins);
    }

    /// `ProcessAudioBlock`.
    #[inline(always)]
    fn process_block(&mut self, input: &[Spectrum; MICS], output: &mut Spectrum) {
        let vector = self.vectorize && input.iter().all(bounded);
        if vector {
            self.masks_vector(input);
        } else {
            self.masks_scalar(input);
        }
        self.apply_mask_time_smoothing();
        self.apply_low_frequency_correction();
        self.apply_high_frequency_correction();
        self.apply_mask_frequency_smoothing();
        if vector {
            self.apply_masks_vector(input, output);
        } else {
            self.apply_masks_scalar(input, output);
        }
    }

    /// The raw post-filter masks for bins `low_start..=high_end`, one bin at a time with the
    /// reference's NaN handling.
    #[inline(always)]
    fn masks_scalar(&mut self, input: &[Spectrum; MICS]) {
        for i in self.low_start..=self.high_end {
            let bin = &self.bins[i];
            let mut e: Vector = [
                C32::new(input[0].re[i], input[0].im[i]),
                C32::new(input[1].re[i], input[1].im[i]),
            ];
            // SumSquares, then normalize the column.
            let mut sum_squares = 0.0f32;
            for z in &e {
                let a = abs(*z);
                sum_squares += a * a;
            }
            let norm_factor = sum_squares.sqrt();
            if norm_factor != 0.0 {
                let s = 1.0 / norm_factor;
                for z in &mut e {
                    *z = z.scale(s);
                }
            }
            let rxim = quad_form(&bin.target, &e);
            let ratio_rxiw_rxim = if rxim > 0.0 { bin.rxiw / rxim } else { 0.0 };
            let rmw = abs(conjugate_dot(&bin.delay_sum, &e));
            let rmw_r = rmw * rmw;
            let mut mask =
                postfilter_mask(&bin.interferer[0], bin.rpsiw[0], ratio_rxiw_rxim, rmw_r, &e);
            let other =
                postfilter_mask(&bin.interferer[1], bin.rpsiw[1], ratio_rxiw_rxim, rmw_r, &e);
            if other < mask {
                mask = other;
            }
            self.new_mask[i] = mask;
        }
    }

    /// [`Self::masks_scalar`] sixteen bins at a time. The lanes past `high_end` compute from
    /// padding or neighbouring bins and are never read.
    #[inline(always)]
    fn masks_vector(&mut self, input: &[Spectrum; MICS]) {
        let p = &*self.planes;
        let zero = V::splat(0.0);
        let one = V::splat(1.0);
        let mut base = self.low_start;
        while base <= self.high_end {
            let mut e = [
                load(&input[0].re, &input[0].im, base),
                load(&input[1].re, &input[1].im, base),
            ];
            let (a0, a1) = (hypot(e[0].0, e[0].1), hypot(e[1].0, e[1].1));
            let sum_squares = (zero + a0 * a0) + a1 * a1;
            let norm_factor = sum_squares.sqrt();
            let scale = one / norm_factor;
            let nonzero = norm_factor.ne(zero);
            for z in &mut e {
                *z = (
                    nonzero.select(z.0 * scale, z.0),
                    nonzero.select(z.1 * scale, z.1),
                );
            }
            let target = load_matrix(&p.target, base);
            let rxim = quad_v(&target, &e);
            let ratio_rxiw_rxim = rxim.gt(zero).select(V::load(&p.rxiw, base) / rxim, zero);
            let ds = [
                load(&p.delay_sum[0][0], &p.delay_sum[0][1], base),
                load(&p.delay_sum[1][0], &p.delay_sum[1][1], base),
            ];
            let mut dot = (zero, zero);
            for m in 0..MICS {
                dot = add_v(dot, mul_plain_v(conj_v(ds[m]), e[m]));
            }
            let rmw = hypot(dot.0, dot.1);
            let rmw_r = rmw * rmw;
            let mask0 = postfilter_v(
                &load_matrix(&p.interferer[0], base),
                V::load(&p.rpsiw[0], base),
                ratio_rxiw_rxim,
                rmw_r,
                &e,
            );
            let mask1 = postfilter_v(
                &load_matrix(&p.interferer[1], base),
                V::load(&p.rpsiw[1], base),
                ratio_rxiw_rxim,
                rmw_r,
                &e,
            );
            mask1
                .lt(mask0)
                .select(mask1, mask0)
                .store(&mut self.new_mask, base);
            base += LANES;
        }
    }

    #[inline(always)]
    fn apply_mask_time_smoothing(&mut self) {
        const KEEP: f32 = 1.0 - MASK_TIME_SMOOTH_ALPHA;
        let range = self.low_start..=self.high_end;
        for (smooth, new) in self.time_smooth_mask[range.clone()]
            .iter_mut()
            .zip(&self.new_mask[range])
        {
            *smooth = new.mul_add(MASK_TIME_SMOOTH_ALPHA, KEEP * *smooth);
        }
    }

    #[inline(always)]
    fn mask_range_mean(&self, first: usize, last: usize) -> f32 {
        let mut sum = 0.0f32;
        for m in &self.time_smooth_mask[first..last] {
            sum += m;
        }
        sum / (last - first) as f32
    }

    #[inline(always)]
    fn apply_low_frequency_correction(&mut self) {
        let mean = self.mask_range_mean(self.low_start, self.low_end + 1);
        self.time_smooth_mask[..self.low_start].fill(mean);
    }

    #[inline(always)]
    fn apply_high_frequency_correction(&mut self) {
        self.high_pass_mask = self.mask_range_mean(self.high_start, self.high_end + 1);
        let mask = self.high_pass_mask;
        self.time_smooth_mask[self.high_end + 1..].fill(mask);
    }

    #[inline(always)]
    fn apply_mask_frequency_smoothing(&mut self) {
        const KEEP: f32 = 1.0 - MASK_FREQUENCY_SMOOTH_ALPHA;
        self.final_mask[..BINS].copy_from_slice(&self.time_smooth_mask);
        let f = &mut self.final_mask;
        // Both passes are first-order recurrences: the previous result is carried in a register.
        let mut previous = f[self.low_start - 1];
        for v in &mut f[self.low_start..BINS] {
            previous = v.mul_add(MASK_FREQUENCY_SMOOTH_ALPHA, KEEP * previous);
            *v = previous;
        }
        // Downward from `high_end + 1`, which is `final_mask_[129]` when `high_end` is the last
        // bin.
        let mut previous = f[self.high_end + 1];
        for v in f[..=self.high_end].iter_mut().rev() {
            previous = v.mul_add(MASK_FREQUENCY_SMOOTH_ALPHA, KEEP * previous);
            *v = previous;
        }
    }

    #[inline(always)]
    fn apply_masks_scalar(&self, input: &[Spectrum; MICS], output: &mut Spectrum) {
        for f in 0..BINS {
            let w = &self.bins[f].normalized;
            let mut acc = ZERO;
            for c in 0..MICS {
                acc = acc.add(cmul(C32::new(input[c].re[f], input[c].im[f]), w[c]));
            }
            let acc = acc.scale(COMPENSATION_GAIN * self.final_mask[f]);
            output.re[f] = acc.re;
            output.im[f] = acc.im;
        }
    }

    #[inline(always)]
    fn apply_masks_vector(&self, input: &[Spectrum; MICS], output: &mut Spectrum) {
        let p = &*self.planes;
        let zero = V::splat(0.0);
        for base in (0..BINS).step_by(LANES) {
            let mut acc = (zero, zero);
            for c in 0..MICS {
                let x = load(&input[c].re, &input[c].im, base);
                let w = load(&p.normalized[c][0], &p.normalized[c][1], base);
                acc = add_v(acc, mul_v(x, w));
            }
            let gain = V::splat(COMPENSATION_GAIN) * V::load(&self.final_mask, base);
            (acc.0 * gain).store(&mut output.re, base);
            (acc.1 * gain).store(&mut output.im, base);
        }
    }
}

/// The beamformer of one 10 ms frame stream: STFT plus mask estimation.
pub(crate) struct Nonlinear {
    stft: Stft<MICS>,
    core: Box<Core>,
}

impl Nonlinear {
    /// Microphones `2 * half` metres apart, aimed at broadside.
    pub fn new(half: f32) -> Self {
        Self {
            stft: Stft::new(stft::kaiser_bessel_derived()),
            core: Core::new(half),
        }
    }

    /// Rebuilds the tables for a new spacing and clears all state, like a new beamformer.
    pub fn configure(&mut self, half: f32) {
        self.stft.reset();
        self.core.configure(half);
    }

    /// `ProcessChunk`: `bands[channel][band]` of one 10 ms frame in, channel 0 out (in place).
    #[inline(always)]
    pub fn process_chunk(&mut self, bands: &mut [[[f32; BAND_LEN]; 3]; MICS]) {
        let old_high_pass_mask = self.core.high_pass_mask;
        let [ch0, ch1] = bands;
        let mut low = [0.0f32; BAND_LEN];
        let core = &mut *self.core;
        self.stft.process_chunk(
            [&ch0[0], &ch1[0]],
            &mut low,
            #[inline(always)]
            |spectra, out| core.process_block(spectra, out),
        );
        ch0[0] = low;
        let ramp_increment = (self.core.high_pass_mask - old_high_pass_mask) / BAND_LEN as f32;
        let mut smoothed = [0.0f32; BAND_LEN];
        let mut s = old_high_pass_mask;
        for v in &mut smoothed {
            s += ramp_increment;
            *v = s;
        }
        for band in &mut ch0[1..] {
            for (x, m) in band.iter_mut().zip(&smoothed) {
                *x *= m;
            }
        }
    }
}

#[cfg(test)]
impl Nonlinear {
    /// Window, correction ranges and per-bin tables, flattened in the order of the C++ debug
    /// dump used while porting.
    #[allow(dead_code)]
    pub(crate) fn dump_tables(&self) -> Vec<f32> {
        let mut o: Vec<f32> = self.stft.window().to_vec();
        let c = &self.core;
        o.extend([c.low_start, c.low_end, c.high_start, c.high_end].map(|v| v as f32));
        for bin in c.bins.iter() {
            let mut push = |z: &C32| o.extend([z.re, z.im]);
            bin.delay_sum.iter().for_each(&mut push);
            bin.normalized.iter().for_each(&mut push);
            bin.target.iter().flatten().for_each(&mut push);
            bin.interferer[0].iter().flatten().for_each(&mut push);
            bin.interferer[1].iter().flatten().for_each(&mut push);
            o.extend([bin.rxiw, bin.rpsiw[0], bin.rpsiw[1]]);
        }
        o
    }

    #[allow(dead_code)]
    pub(crate) fn set_vectorized(&mut self, on: bool) {
        self.core.vectorize = on && vector_hypot_matches_libm();
    }

    #[allow(dead_code)]
    pub(crate) fn dump_masks(&self, o: &mut Vec<f32>) {
        let c = &self.core;
        o.extend(&c.new_mask[..BINS]);
        o.extend(c.time_smooth_mask);
        o.extend(&c.final_mask[..BINS]);
        o.push(c.high_pass_mask);
    }
}

/// A complex number per lane: (real, imaginary).
type CV = (V, V);

#[inline(always)]
fn load(re: &Plane, im: &Plane, at: usize) -> CV {
    (V::load(re, at), V::load(im, at))
}

#[inline(always)]
fn load_matrix(m: &[[[Plane; 2]; MICS]; MICS], at: usize) -> [[CV; MICS]; MICS] {
    std::array::from_fn(|r| std::array::from_fn(|c| load(&m[r][c][0], &m[r][c][1], at)))
}

#[inline(always)]
fn conj_v(a: CV) -> CV {
    (a.0, -a.1)
}

#[inline(always)]
fn add_v(a: CV, b: CV) -> CV {
    (a.0 + b.0, a.1 + b.1)
}

/// [`cmul`] without the NaN fallback (the inputs are bounded).
#[inline(always)]
fn mul_v(a: CV, b: CV) -> CV {
    (a.0.mul_add(b.0, -(a.1 * b.1)), a.1.mul_add(b.0, a.0 * b.1))
}

/// [`cmul_plain`] without the NaN fallback.
#[inline(always)]
fn mul_plain_v(a: CV, b: CV) -> CV {
    (a.0 * b.0 - a.1 * b.1, a.1 * b.0 + a.0 * b.1)
}

/// [`quad_form`] on sixteen bins.
#[inline(always)]
fn quad_v(mat: &[[CV; MICS]; MICS], v: &[CV; MICS]) -> V {
    let zero = V::splat(0.0);
    let mut second = zero;
    for i in 0..MICS {
        let mut first = (zero, zero);
        for j in 0..MICS {
            first = add_v(first, mul_v(conj_v(v[j]), mat[j][i]));
        }
        second = second + mul_v(first, v[i]).0;
    }
    second.lt(zero).select(zero, second)
}

/// [`postfilter_mask`] on sixteen bins.
#[inline(always)]
fn postfilter_v(
    interferer: &[[CV; MICS]; MICS],
    rpsiw: V,
    ratio_rxiw_rxim: V,
    rmw_r: V,
    e: &[CV; MICS],
) -> V {
    let (zero, one, cut) = (V::splat(0.0), V::splat(1.0), V::splat(CUT_OFF_CONSTANT));
    let rpsim = quad_v(interferer, e);
    let ratio = rpsim.gt(zero).select(rpsiw / rpsim, zero);
    (one - simd::min(cut, ratio / rmw_r)) / (one - simd::min(cut, ratio / ratio_rxiw_rxim))
}

/// `CalculatePostfilterMask`.
#[inline(always)]
fn postfilter_mask(
    interferer: &Matrix,
    rpsiw: f32,
    ratio_rxiw_rxim: f32,
    rmw_r: f32,
    e: &Vector,
) -> f32 {
    let rpsim = quad_form(interferer, e);
    let ratio = if rpsim > 0.0 { rpsiw / rpsim } else { 0.0 };
    (1.0 - min(CUT_OFF_CONSTANT, ratio / rmw_r))
        / (1.0 - min(CUT_OFF_CONSTANT, ratio / ratio_rxiw_rxim))
}

/// `ConjugateDotProduct` as the reference's initialization runs it (fused complex products).
fn conjugate_dot_init(lhs: &Vector, rhs: &Vector) -> C32 {
    let mut result = ZERO;
    for i in 0..MICS {
        result = result.add(cmul(lhs[i].conj(), rhs[i]));
    }
    result
}

/// `Round(x)` of the reference for a size computed in integers.
fn round(x: usize) -> usize {
    round_f(x as f32)
}

fn round_f(x: f32) -> usize {
    (x + 0.5).floor() as usize
}

/// `InitInterfAngles`: the two interferer directions `away` either side of the target, rotated
/// by half a turn when they would fall behind the array.
fn interferer_angles(geometry: &Geometry, away: f32) -> [f32; 2] {
    let direction = [geometry.x[1] - geometry.x[0], 0.0, 0.0];
    let normal = [direction[1], -direction[0], 0.0];
    let target = azimuth_to_point(TARGET_ANGLE);
    let same_side =
        |angle: f32| dot3(normal, target) * dot3(normal, azimuth_to_point(angle)) >= 0.0;
    let clockwise = TARGET_ANGLE - away;
    let counterclockwise = TARGET_ANGLE + away;
    let a0 = if same_side(clockwise) {
        clockwise
    } else {
        (f64::from(clockwise) + std::f64::consts::PI) as f32
    };
    let a1 = if same_side(counterclockwise) {
        counterclockwise
    } else {
        (f64::from(counterclockwise) - std::f64::consts::PI) as f32
    };
    [a0, a1]
}
