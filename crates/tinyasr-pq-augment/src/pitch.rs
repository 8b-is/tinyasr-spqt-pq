//! AMDF pitch estimator for `EarAnalyzer` (from `baye-ear-core`).

use crate::ear::{FRAME_SAMPLES, SAMPLE_RATE_HZ};

pub(crate) struct History {
    bytes: [u8; FRAME_SAMPLES * 3 / 4],
    shift: u32,
}

impl History {
    pub const fn new() -> Self {
        Self {
            bytes: [0; FRAME_SAMPLES * 3 / 4],
            shift: 0,
        }
    }

    pub fn pack(&mut self, samples: &[i16]) {
        let peak = samples.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        self.shift = (16 - peak.saturating_sub(1).leading_zeros()).saturating_sub(5);
        let half_step = (1i32 << self.shift) / 2;
        for (out, group) in self.bytes.as_chunks_mut::<3>().0.iter_mut().zip(samples.as_chunks::<4>().0) {
            let mut bits = 0u32;
            for (i, &sample) in group.iter().enumerate() {
                let mantissa = ((i32::from(sample) + half_step) >> self.shift).clamp(-32, 31);
                bits |= (u32::from(mantissa as u16) & 63) << (6 * i);
            }
            out.copy_from_slice(&bits.to_le_bytes()[..3]);
        }
    }

    pub fn unpack(&self, samples: &mut [i16]) {
        for (group, bytes) in samples.as_chunks_mut::<4>().0.iter_mut().zip(self.bytes.as_chunks::<3>().0) {
            let mut bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
            for sample in group {
                let mantissa = ((bits as i16) << 10) >> 10;
                *sample = mantissa << self.shift;
                bits >>= 6;
            }
        }
    }
}

pub(crate) fn estimate(window: &[i16; 2 * FRAME_SAMPLES]) -> u16 {
    const LAST: usize = 213;
    let current = &window[FRAME_SAMPLES..];
    let mut sum = 0u32;
    let mut previous = 4096;
    for lag in 1..=LAST {
        let delayed = &window[FRAME_SAMPLES - lag..2 * FRAME_SAMPLES - lag];
        let difference: u32 = current
            .iter()
            .zip(delayed)
            .map(|(&a, &b)| u32::from(a.abs_diff(b)))
            .sum();
        sum += difference;
        let score = (u64::from(difference) * lag as u64 * 4096 / u64::from(sum.max(1))) as u32;
        if lag > 50 && previous < 819 && score >= previous && sum != 0 {
            return ((SAMPLE_RATE_HZ + (lag as u32 - 1) / 2) / (lag as u32 - 1)) as u16;
        }
        if lag == LAST && score < 819 && sum != 0 {
            return 75;
        }
        previous = score;
    }
    0
}
