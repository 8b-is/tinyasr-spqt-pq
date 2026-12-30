//! 256-byte `#![no_std]` zero-float streaming acoustic analyzer (`baye-ear-core`).

use crate::pitch;

pub const SAMPLE_RATE_HZ: u32 = 16_000;
pub const FRAME_SAMPLES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarFrame {
    /// DC-blocked RMS amplitude, saturated at 32767.
    pub rms_q15: u16,
    pub voiced: bool,
    /// Fundamental in Hz, or zero for unvoiced frames.
    pub pitch_hz: u16,
    /// Brightness proxy in Hz (200..=6000).
    pub centroid_hz: u16,
    /// Relative low/high power tilt (Q12, 4096 neutral).
    pub warmth_q12: u16,
    pub splash_x: u8,
    pub splash_y: u8,
    /// Zero at the room floor, saturated at 12000.
    pub splash_amp: i16,
}

pub struct EarAnalyzer {
    history: pitch::History,
    initialized: bool,
    last_input: i32,
    last_output: i32,
    low: i32,
    mid: i32,
    pitch_low: i32,
    floor: u16,
}

impl Default for EarAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl EarAnalyzer {
    pub const fn new() -> Self {
        Self {
            history: pitch::History::new(),
            initialized: false,
            last_input: 0,
            last_output: 0,
            low: 0,
            mid: 0,
            pitch_low: 0,
            floor: 32,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub const fn noise_floor_q15(&self) -> u16 {
        self.floor
    }

    pub fn process_frame(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> EarFrame {
        let mut window = [0; 2 * FRAME_SAMPLES];
        self.history.unpack(&mut window[..FRAME_SAMPLES]);
        if !self.initialized {
            self.last_input = i32::from(pcm[0]);
        }

        let (mut power, mut low_power, mut high_power) = (0u64, 0u64, 0u64);
        let mut crossings = 0u32;
        for (&input, sample) in pcm.iter().zip(&mut window[FRAME_SAMPLES..]) {
            let x = i32::from(input);
            let y = x - self.last_input + 127 * self.last_output / 128;
            crossings += u32::from((y < 0) != (self.last_output < 0));
            self.last_output = y;
            self.last_input = x;
            let y = y.clamp(-32768, 32767);
            self.low += (y - self.low) / 4;
            self.mid += (y - self.mid) / 2;
            self.pitch_low += (self.low - self.pitch_low) / 4;
            *sample = self.pitch_low as i16;
            power += u64::from(y.unsigned_abs().pow(2));
            low_power += u64::from(self.low.unsigned_abs().pow(2));
            high_power += u64::from((y - self.mid).unsigned_abs().pow(2));
        }
        let rms = (power / FRAME_SAMPLES as u64).isqrt().min(32767) as u16;
        let excess = rms.saturating_sub(self.floor.saturating_mul(2).max(80));
        let pitch_hz = if self.initialized && excess > 0 {
            pitch::estimate(&window)
        } else {
            0
        };
        self.history.pack(&window[FRAME_SAMPLES..]);
        self.initialized = true;
        if pitch_hz == 0 {
            let delta = i32::from(rms.min(4000)) - i32::from(self.floor);
            let step = if delta > 0 { (delta + 63) / 64 } else { (delta - 7) / 8 };
            self.floor = (i32::from(self.floor) + step) as u16;
        }

        let bands = low_power + high_power;
        let bright = (4096 * high_power).checked_div(bands).unwrap_or(2048) as u32;
        let warmth_q12 = (6144 - bright) as u16;
        let crossing_hz = crossings * SAMPLE_RATE_HZ / (2 * FRAME_SAMPLES as u32);
        let centroid_hz = if bands == 0 {
            200
        } else {
            (crossing_hz * 3 / 4 + bright * 3600 / 4096).clamp(200, 6000) as u16
        };
        let splash_x = if pitch_hz > 0 {
            u32::from(pitch_hz - 75) * 255 / 245
        } else {
            u32::from(centroid_hz - 200) * 255 / 5800
        } as u8;
        let splash_amp = excess.saturating_mul(2).min(12000) as i16;
        let splash_y =
            (u32::from(warmth_q12 - 2048) * 127 / 4096 + splash_amp as u32 * 128 / 12000) as u8;
        EarFrame {
            rms_q15: rms,
            voiced: pitch_hz != 0,
            pitch_hz,
            centroid_hz,
            warmth_q12,
            splash_x,
            splash_y,
            splash_amp,
        }
    }
}

const _: () = assert!(core::mem::size_of::<EarAnalyzer>() < 256);
