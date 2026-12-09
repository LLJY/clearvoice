//! The deterministic stereo signal the WebRTC output was pinned on (see `tests` in `mod.rs`).
//!
//! Built from exact float arithmetic only (an integer generator, additions, multiplications by
//! constants; no libm), so every platform feeds the same samples.

/// Samples per segment (0.5 s at 48 kHz) and number of segments.
pub const SEGMENT: usize = 24_000;
pub const SEGMENTS: usize = 8;

/// 4 s of stereo, per 0.5 s segment: silence; a broadside source (identical in both channels);
/// an off-axis source (right channel 3 samples late, within the 7-sample travel time of 50 mm
/// at 48 kHz); independent diffuse noise; a loud broadside source (peak 1.8); a quiet mix
/// (about 1e-6); broadside + off-axis + diffuse noise; and full-scale clicks in silence.
pub fn signal() -> (Vec<f32>, Vec<f32>) {
    let mut state = 12345u32;
    let mut noise = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / 8_388_608.0 - 1.0
    };
    let mut lowpassed = 0.0f32;
    let total = SEGMENT * SEGMENTS;
    let (mut left, mut right) = (vec![0.0f32; total], vec![0.0f32; total]);
    // The off-axis source as heard by the left microphone, to be delayed for the right.
    let mut off_axis = vec![0.0f32; total];
    for n in 0..total {
        let white = noise();
        let other = noise();
        lowpassed += 0.1 * (white - lowpassed);
        let saw = (n % 320) as f32 / 160.0 - 1.0;
        let voice = 0.3 * saw + 0.6 * lowpassed;
        let far = 0.4 * ((n % 211) as f32 / 105.5 - 1.0) + 0.3 * lowpassed;
        off_axis[n] = far;
        let delayed = if n >= 3 { off_axis[n - 3] } else { 0.0 };
        let (l, r) = match n / SEGMENT {
            0 => (0.0, 0.0),
            1 => (voice, voice),
            2 => (far, delayed),
            3 => (0.2 * white, 0.2 * other),
            4 => {
                let loud = 1.2 * saw + lowpassed;
                (loud, loud)
            }
            5 => {
                let quiet = 1.0e-6 * (0.5 * saw + lowpassed);
                (quiet + 1.0e-7 * far, quiet + 1.0e-7 * delayed)
            }
            6 => (
                0.2 * voice + 0.15 * far + 0.03 * white,
                0.2 * voice + 0.15 * delayed + 0.03 * other,
            ),
            _ => (0.0, 0.0),
        };
        left[n] = l;
        right[n] = r;
    }
    // Clicks in the last segment: left at once, right two samples late.
    for click in (0..SEGMENT).step_by(6_000) {
        left[7 * SEGMENT + click] = 1.0;
        right[7 * SEGMENT + click + 2] = 1.0;
    }
    (left, right)
}
