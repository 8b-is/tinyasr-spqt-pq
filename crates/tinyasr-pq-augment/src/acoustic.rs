//! Zero-float NoiseDetector, MarineSalience, QuantTern `qt:xx`, and PQ-VAD pre-gate.

use alloc::string::String;
use alloc::vec::Vec;

use crate::ear::{EarAnalyzer, EarFrame, FRAME_SAMPLES};
use crate::pq::{RationalPq, power_q30_to_deci_dbfs};

pub const DEFAULT_THRESHOLD_PQ: RationalPq = RationalPq { num: 33, den: 100 };

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Trit {
    Minus = -1,
    Zero = 0,
    Plus = 1,
}

impl Trit {
    pub const fn from_rational(x: RationalPq, threshold: RationalPq) -> Self {
        let t_num = (threshold.num.unsigned_abs() as i128) * (x.den as i128);
        let x_scaled = (x.num as i128) * (threshold.den as i128);
        if x_scaled >= t_num {
            Trit::Plus
        } else if x_scaled <= -t_num {
            Trit::Minus
        } else {
            Trit::Zero
        }
    }

    pub const fn code(self) -> u8 {
        ((self as i8 + 1) as u8) & 0b11
    }

    pub const fn from_code(code: u8) -> Self {
        match code & 0b11 {
            0b00 => Trit::Minus,
            0b01 => Trit::Zero,
            0b10 => Trit::Plus,
            _ => Trit::Zero,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VadPq {
    pub valence: RationalPq,
    pub arousal: RationalPq,
    pub dominance: RationalPq,
}

impl VadPq {
    pub const NEUTRAL: Self = Self {
        valence: RationalPq::ZERO,
        arousal: RationalPq::ZERO,
        dominance: RationalPq::ZERO,
    };

    pub const fn new(valence: RationalPq, arousal: RationalPq, dominance: RationalPq) -> Self {
        Self {
            valence: valence.clamp_unit(),
            arousal: arousal.clamp_unit(),
            dominance: dominance.clamp_unit(),
        }
    }

    pub const fn trits(&self, threshold: RationalPq) -> [Trit; 3] {
        [
            Trit::from_rational(self.valence, threshold),
            Trit::from_rational(self.arousal, threshold),
            Trit::from_rational(self.dominance, threshold),
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmotionCode {
    pub trits: Vec<Trit>,
    pub bytes: Vec<u8>,
    pub hex: String,
}

pub fn pack_trits(trits: &[Trit]) -> EmotionCode {
    let mut bytes = Vec::with_capacity(trits.len().div_ceil(4).max(1));
    if trits.is_empty() {
        bytes.push(0x55);
    } else {
        let mut i = 0;
        while i < trits.len() {
            let mut b = 0u8;
            for j in 0..4 {
                let t = trits.get(i + j).copied().unwrap_or(Trit::Zero);
                b |= t.code() << (2 * j as u8);
            }
            bytes.push(b);
            i += 4;
        }
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(3 + bytes.len() * 2);
    hex.push_str("qt:");
    for &b in &bytes {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0xF) as usize] as char);
    }
    EmotionCode {
        trits: trits.to_vec(),
        bytes,
        hex,
    }
}

pub fn encode_vad_pq(vad: VadPq, threshold: RationalPq) -> EmotionCode {
    pack_trits(&vad.trits(threshold))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NoiseClass {
    Silence = 0,
    Quiet = 1,
    Ambient = 2,
    Noisy = 3,
}

impl NoiseClass {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Quiet => "quiet",
            Self::Ambient => "ambient",
            Self::Noisy => "noisy",
        }
    }

    pub const fn classify_deci_dbfs(level_deci_dbfs: i32) -> Self {
        if level_deci_dbfs < -550 {
            Self::Silence
        } else if level_deci_dbfs < -350 {
            Self::Quiet
        } else if level_deci_dbfs < -180 {
            Self::Ambient
        } else {
            Self::Noisy
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoiseProfilePq {
    pub level_deci_dbfs: i32,
    pub peak_deci_dbfs: i32,
    pub zcr_pq: RationalPq,
    pub zcr_permille: u16,
    pub classification: NoiseClass,
}

impl NoiseProfilePq {
    pub const SILENCE: Self = Self {
        level_deci_dbfs: -800,
        peak_deci_dbfs: -800,
        zcr_pq: RationalPq::ZERO,
        zcr_permille: 0,
        classification: NoiseClass::Silence,
    };
}

pub struct NoiseDetector {
    pub smoothing_pct: u32,
    smoothed_power_q30: u64,
    peak_abs: u32,
    pub profile: NoiseProfilePq,
}

impl Default for NoiseDetector {
    fn default() -> Self {
        Self::new(25)
    }
}

impl NoiseDetector {
    pub const fn new(smoothing_pct: u32) -> Self {
        let s = if smoothing_pct > 100 { 100 } else { smoothing_pct };
        Self {
            smoothing_pct: s,
            smoothed_power_q30: 0,
            peak_abs: 0,
            profile: NoiseProfilePq::SILENCE,
        }
    }

    pub fn ingest_i16(&mut self, samples: &[i16]) -> NoiseProfilePq {
        if samples.is_empty() {
            return self.profile;
        }
        let mut sum_sq: u128 = 0;
        let mut crossings: u64 = 0;
        let mut prev_non_neg = samples[0] >= 0;
        let mut block_peak: u32 = 0;
        for &s in samples {
            let abs_s = (s as i32).unsigned_abs();
            if abs_s > block_peak {
                block_peak = abs_s;
            }
            sum_sq += (abs_s as u128) * (abs_s as u128);
            let cur_non_neg = s >= 0;
            if cur_non_neg != prev_non_neg {
                crossings += 1;
            }
            prev_non_neg = cur_non_neg;
        }
        let mean_power_q30 = (sum_sq / (samples.len() as u128)) as u64;
        let a = self.smoothing_pct as u64;
        self.smoothed_power_q30 = if self.smoothed_power_q30 == 0 {
            mean_power_q30
        } else {
            (a * mean_power_q30 + (100 - a) * self.smoothed_power_q30) / 100
        };
        if block_peak > self.peak_abs {
            self.peak_abs = block_peak;
        }
        let peak_power_q30 = (self.peak_abs as u64).saturating_mul(self.peak_abs as u64);
        let level_deci = power_q30_to_deci_dbfs(self.smoothed_power_q30);
        let peak_deci = power_q30_to_deci_dbfs(peak_power_q30);
        let (zcr_pq, zcr_permille) = if samples.len() > 1 {
            let denom = (samples.len() - 1) as u64;
            (
                RationalPq::new_unchecked(crossings as i64, denom),
                ((crossings * 1000) / denom).min(1000) as u16,
            )
        } else {
            (RationalPq::ZERO, 0)
        };
        self.profile = NoiseProfilePq {
            level_deci_dbfs: level_deci,
            peak_deci_dbfs: peak_deci,
            zcr_pq,
            zcr_permille,
            classification: NoiseClass::classify_deci_dbfs(level_deci),
        };
        self.profile
    }
}

pub struct MarineSalience {
    pub clip_threshold_i16: u32,
    pub alpha_pct: u32,
    prev_sample: i32,
    prev_prev_sample: i32,
    sample_index: u64,
    last_peak_index: Option<u64>,
    pub ema_amp_i16: u32,
    pub ema_period_q8: u32,
}

impl Default for MarineSalience {
    fn default() -> Self {
        Self::new(66, 10)
    }
}

impl MarineSalience {
    pub const fn new(clip_threshold_i16: u32, alpha_pct: u32) -> Self {
        Self {
            clip_threshold_i16,
            alpha_pct,
            prev_sample: 0,
            prev_prev_sample: 0,
            sample_index: 0,
            last_peak_index: None,
            ema_amp_i16: 0,
            ema_period_q8: 0,
        }
    }

    pub fn ingest_i16(&mut self, samples: &[i16], sample_rate: u32) -> (u16, RationalPq) {
        if samples.is_empty() || sample_rate == 0 {
            return (0, RationalPq::ZERO);
        }
        let min_period = (sample_rate / 640).max(1) as u64;
        let max_period = ((sample_rate / 50) as u64).max(min_period + 1);
        let a = self.alpha_pct;
        let mut total_sal: u64 = 0;

        for &s in samples {
            let cur = s as i32;
            let abs_s = cur.unsigned_abs();
            let mut sal: u64 = 0;
            if abs_s >= self.clip_threshold_i16 {
                sal = ((abs_s as u64) * 100) / 32_768;
                let is_max = self.prev_prev_sample < self.prev_sample && self.prev_sample > cur;
                if is_max && self.sample_index > 0 {
                    let cur_peak = self.sample_index - 1;
                    if let Some(prev_peak) = self.last_peak_index {
                        let period = cur_peak.saturating_sub(prev_peak);
                        if period >= min_period && period <= max_period {
                            let amp = self.prev_sample.unsigned_abs();
                            let period_q8 = (period as u32) << 8;
                            if self.ema_period_q8 == 0 {
                                self.ema_amp_i16 = amp;
                                self.ema_period_q8 = period_q8;
                            } else {
                                self.ema_amp_i16 = (a * amp + (100 - a) * self.ema_amp_i16) / 100;
                                self.ema_period_q8 = (a * period_q8 + (100 - a) * self.ema_period_q8) / 100;
                            }
                            let jp = period_q8.abs_diff(self.ema_period_q8);
                            let ja = (amp.abs_diff(self.ema_amp_i16) * 256) / 32_768;
                            let jitter_perm = 256_000_u64 / ((256 + jp + ja).max(256) as u64);
                            let amp_perm = ((abs_s as u64) * 400) / 32_768;
                            sal = amp_perm + (jitter_perm * 600) / 1000;
                            self.last_peak_index = Some(cur_peak);
                        } else if period > max_period {
                            self.last_peak_index = Some(cur_peak);
                            self.ema_amp_i16 = 0;
                            self.ema_period_q8 = 0;
                        }
                    } else {
                        self.last_peak_index = Some(cur_peak);
                    }
                }
            }
            self.prev_prev_sample = self.prev_sample;
            self.prev_sample = cur;
            self.sample_index += 1;
            total_sal += sal.min(1000);
        }
        let mean_perm = (total_sal / (samples.len() as u64)).min(1000) as u16;
        (mean_perm, RationalPq::new_unchecked(mean_perm as i64, 1000))
    }
}

/// Pure-integer acoustic prosody & `QuantTern` emotion summary over a speech window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentProsody {
    pub pitch_hz: u16,
    pub warmth_q12: u16,
    pub centroid_hz: u16,
    pub rms_q15: u16,
    pub salience_permille: u16,
    pub noise_class: NoiseClass,
    pub vad_pq: VadPq,
    pub emotion: EmotionCode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VadTick {
    pub active_frame: bool,
    pub gate_open: bool,
    pub ear: EarFrame,
    pub noise: NoiseProfilePq,
    pub salience_permille: u16,
}

/// Zero-float `PQ-VAD` pre-gate & acoustic prosody channel (`16 kHz` `256`-sample / `16 ms` frames).
pub struct PqAcousticPipeline {
    pub ear: EarAnalyzer,
    pub noise: NoiseDetector,
    pub marine: MarineSalience,
    pub hangover_frames: u16,
    hangover_left: u16,
    pub total_frames: u64,
    pub active_frames: u64,
}

impl Default for PqAcousticPipeline {
    fn default() -> Self {
        Self::new(20) // 20 * 16ms = 320ms hangover
    }
}

impl PqAcousticPipeline {
    pub const fn new(hangover_frames: u16) -> Self {
        Self {
            ear: EarAnalyzer::new(),
            noise: NoiseDetector::new(25),
            marine: MarineSalience::new(66, 10),
            hangover_frames,
            hangover_left: 0,
            total_frames: 0,
            active_frames: 0,
        }
    }

    pub fn step_frame(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> VadTick {
        let ear = self.ear.process_frame(pcm);
        let noise = self.noise.ingest_i16(pcm);
        let (salience_permille, _) = self.marine.ingest_i16(pcm, 16_000);

        // Pure integer speech/voicing trigger: harmonic voiced pitch OR clear broadband speech
        // energy above adaptive noise floor with non-silence level (catches fricatives too!).
        let active_frame = ear.voiced
            || (ear.splash_amp > 120 && salience_permille >= 35)
            || (noise.level_deci_dbfs > -480 && ear.splash_amp > 220);

        if active_frame {
            self.hangover_left = self.hangover_frames;
        } else if self.hangover_left > 0 {
            self.hangover_left -= 1;
        }
        let gate_open = active_frame || self.hangover_left > 0;
        self.total_frames += 1;
        if gate_open {
            self.active_frames += 1;
        }
        VadTick {
            active_frame,
            gate_open,
            ear,
            noise,
            salience_permille,
        }
    }

    /// Analyze a slice of `i16` PCM (16 kHz) and emit kept speech mask (per 256-sample frame)
    /// plus exact zero-float `SegmentProsody` + `QuantTern` `qt:xx` emotion tag.
    pub fn analyze_window(&mut self, pcm: &[i16]) -> (Vec<bool>, SegmentProsody) {
        let n_frames = pcm.len() / FRAME_SAMPLES;
        let mut gate_mask = Vec::with_capacity(n_frames);
        let mut pitch_sum = 0_u64;
        let mut pitch_cnt = 0_u64;
        let mut warmth_sum = 0_u64;
        let mut cent_sum = 0_u64;
        let mut rms_sum = 0_u64;
        let mut sal_sum = 0_u64;
        let mut active_cnt = 0_u64;
        let mut last_noise = self.noise.profile;
        let mut last_active_noise: Option<NoiseProfilePq> = None;

        for arr in pcm.as_chunks::<FRAME_SAMPLES>().0 {
            let tick = self.step_frame(arr);
            gate_mask.push(tick.gate_open);
            last_noise = tick.noise;
            if tick.gate_open {
                last_active_noise = Some(tick.noise);
                active_cnt += 1;
                warmth_sum += tick.ear.warmth_q12 as u64;
                cent_sum += tick.ear.centroid_hz as u64;
                rms_sum += tick.ear.rms_q15 as u64;
                sal_sum += tick.salience_permille as u64;
                if tick.ear.voiced && tick.ear.pitch_hz > 0 {
                    pitch_sum += tick.ear.pitch_hz as u64;
                    pitch_cnt += 1;
                }
            }
        }

        let avg_pitch = pitch_sum.checked_div(pitch_cnt).unwrap_or(0) as u16;
        let denom = active_cnt.max(1);
        let avg_warmth = if active_cnt > 0 { (warmth_sum / denom) as u16 } else { 4096 };
        let avg_cent = if active_cnt > 0 { (cent_sum / denom) as u16 } else { 200 };
        let avg_rms = if active_cnt > 0 { (rms_sum / denom) as u16 } else { 0 };
        let avg_sal = if active_cnt > 0 { (sal_sum / denom) as u16 } else { 0 };

        let ref_noise = last_active_noise.unwrap_or(last_noise);
        let loudness_perm = ((ref_noise.level_deci_dbfs + 800).clamp(0, 800) * 1000 / 800) as i64;
        let zcr_perm = ref_noise.zcr_permille as i64;
        let sal_norm_perm = ((avg_sal as i64) * 4).clamp(0, 1000);
        let v_perm = ((sal_norm_perm * 1400 - zcr_perm * 1200 + 200_000) / 1000).clamp(-1000, 1000);
        let a_perm = (loudness_perm * 2 - 1000).clamp(-1000, 1000);
        let peak_norm_perm = ((ref_noise.peak_deci_dbfs + 400).clamp(-400, 400) * 1000 / 400) as i64;
        let d_perm = ((sal_norm_perm * 1500 + peak_norm_perm * 500 - 300_000) / 1000).clamp(-1000, 1000);

        let vad_pq = VadPq::new(
            RationalPq::new_unchecked(v_perm, 1000),
            RationalPq::new_unchecked(a_perm, 1000),
            RationalPq::new_unchecked(d_perm, 1000),
        );
        let emotion = encode_vad_pq(vad_pq, DEFAULT_THRESHOLD_PQ);

        (
            gate_mask,
            SegmentProsody {
                pitch_hz: avg_pitch,
                warmth_q12: avg_warmth,
                centroid_hz: avg_cent,
                rms_q15: avg_rms,
                salience_permille: avg_sal,
                noise_class: ref_noise.classification,
                vad_pq,
                emotion,
            },
        )
    }
}
