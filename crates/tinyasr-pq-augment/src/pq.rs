//! Exact reduced `p/q` rationals, verified `g8t.is` CRC32/isqrt/log2 kernels,
//! exact half-even integer rounding, and integer dB/cosine metrics.

/// Reduced rational `num / den` with strictly positive `den > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RationalPq {
    pub num: i64,
    pub den: u64,
}

impl RationalPq {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };
    pub const NEG_ONE: Self = Self { num: -1, den: 1 };

    pub const fn new_unchecked(num: i64, den: u64) -> Self {
        if den == 0 {
            return Self::ZERO;
        }
        if num == 0 {
            return Self::ZERO;
        }
        let g = gcd_u64(num.unsigned_abs(), den);
        Self {
            num: num / (g as i64),
            den: den / g,
        }
    }

    pub fn new(num: i64, den: i64) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (n, d) = if den < 0 {
            (num.checked_neg()?, den.checked_neg()? as u64)
        } else {
            (num, den as u64)
        };
        Some(Self::new_unchecked(n, d))
    }

    pub const fn clamp_unit(self) -> Self {
        let d = self.den as i64;
        if self.num > d {
            Self::ONE
        } else if self.num < -d {
            Self::NEG_ONE
        } else {
            self
        }
    }

    pub fn to_q16(self) -> i32 {
        let scaled = (self.num as i128 * 65_536_i128) / (self.den as i128);
        scaled.clamp(i32::MIN as i128, i32::MAX as i128) as i32
    }
}

pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

/// Hardware-verified `g8t.is` crown capsule `crc32`
/// (`id: 075e67d06ade2f4d8c620e43d169fa82`, `evidence_level: sample_and_boundary80`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    const TABLE: [[u32; 256]; 4] = {
        let mut t = [[0u32; 256]; 4];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if (c & 1) != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                k += 1;
            }
            t[0][i] = c;
            i += 1;
        }
        let mut s = 1usize;
        while s < 4 {
            let mut j = 0usize;
            while j < 256 {
                let prev = t[s - 1][j];
                t[s][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
                j += 1;
            }
            s += 1;
        }
        t
    };
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    let n = data.len();
    while i + 4 <= n {
        let w = crc ^ u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        crc = TABLE[3][(w & 0xFF) as usize]
            ^ TABLE[2][((w >> 8) & 0xFF) as usize]
            ^ TABLE[1][((w >> 16) & 0xFF) as usize]
            ^ TABLE[0][(w >> 24) as usize];
        i += 4;
    }
    while i < n {
        crc = (crc >> 8) ^ TABLE[0][((crc ^ data[i] as u32) & 0xFF) as usize];
        i += 1;
    }
    !crc
}

/// Hardware-verified `g8t.is` crown capsule `log2_q5_u64`
/// (`id: 2da3790ba6a364d2e18ed496729c339c`, `evidence_level: sample_and_boundary80`).
#[inline]
pub fn log2_q5_u64(n: u64) -> i32 {
    if n == 0 {
        return 0;
    }
    let lz = n.leading_zeros() as i32;
    let int_bits = 63 - lz;
    let shift = 64 - lz - 1 - 5;
    let frac: i32 = if shift >= 0 {
        ((n >> shift) & 0x1F) as i32
    } else {
        ((n << (-shift)) & 0x1F) as i32
    };
    int_bits * 32 + frac
}

/// Hardware-verified `g8t.is` crown capsule `fast_isqrt_u32`
/// (`id: 528f05555b124561d585ae9cb9351587`, `evidence_level: sample_and_boundary80`).
pub const fn fast_isqrt_u32(n: u32) -> u32 {
    if n < 2 {
        return n;
    }
    let shift = (32 - n.leading_zeros()) >> 1;
    let mut x = 1u32 << shift;
    x = (x + n / x) >> 1;
    x = (x + n / x) >> 1;
    x
}

/// `val / 2^shift` rounded to nearest, ties to even (`pqasm-core::arith`).
pub const fn round_half_even_shift_i128(val: i128, shift: u32) -> i128 {
    if shift == 0 {
        return val;
    }
    if shift >= 128 {
        return 0;
    }
    let floor = val >> shift;
    let mask = if shift == 127 { i128::MAX } else { (1_i128 << shift) - 1 };
    let rem = val & mask;
    let half = 1_i128 << (shift - 1);
    if rem > half || (rem == half && (floor & 1) != 0) {
        floor + 1
    } else {
        floor
    }
}

/// Integer `10 * log10(signal / noise)` in tenths of dB (`-960..=960`).
pub fn snr_energy_db_x10(signal_energy: u128, noise_energy: u128) -> i32 {
    if signal_energy == 0 && noise_energy == 0 {
        return 0;
    }
    if noise_energy == 0 {
        return 960;
    }
    if signal_energy == 0 {
        return -960;
    }
    let ls = log2_u128_q8(signal_energy);
    let ln = log2_u128_q8(noise_energy);
    let diff_q8 = ls - ln;
    let db_x10 = ((diff_q8 as i64) * 30_103) / 256_000;
    db_x10.clamp(-960, 960) as i32
}

fn log2_u128_q8(v: u128) -> i32 {
    const FRAC_Q8: [i32; 17] = [
        0, 22, 43, 64, 82, 100, 117, 134, 150, 165, 179, 193, 207, 220, 232, 244, 256,
    ];
    let msb = 127 - v.leading_zeros() as i32;
    let frac = if msb >= 4 {
        ((v >> (msb - 4)) & 0xF) as usize
    } else {
        ((v << (4 - msb)) & 0xF) as usize
    };
    (msb << 8) + FRAC_Q8[frac]
}

/// Integer `10 * log10(power_q30 / 2^30)` in tenths of dBFS (`-800 ..= 0`).
pub const fn power_q30_to_deci_dbfs(power_q30: u64) -> i32 {
    if power_q30 == 0 {
        return -800;
    }
    const FULL_SCALE_Q30: u64 = 1u64 << 30;
    if power_q30 >= FULL_SCALE_Q30 {
        return 0;
    }
    let lz = power_q30.leading_zeros();
    let bit_pos = 63u32.saturating_sub(lz);
    let shift = bit_pos.saturating_sub(3);
    let mant_idx = ((power_q30 >> shift) & 0x7) as usize;
    const MANT_CENTI_DB: [i32; 8] = [0, 51, 97, 138, 176, 211, 243, 273];
    let steps_below_30 = (30i32 - bit_pos as i32) * 1000;
    let centi_db = -((steps_below_30 * 301) / 1000) + MANT_CENTI_DB[mant_idx];
    let deci_db = centi_db / 10;
    if deci_db < -800 {
        -800
    } else if deci_db > 0 {
        0
    } else {
        deci_db
    }
}

/// Integer cosine similarity in Q15 (`32768 = 1.0000`).
pub fn cosine_q15(a: &[i32], b: &[i32]) -> i32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0;
    }
    let mut dot: i128 = 0;
    let mut na: u128 = 0;
    let mut nb: u128 = 0;
    for i in 0..n {
        let av = a[i] as i128;
        let bv = b[i] as i128;
        dot += av * bv;
        na += (av * av) as u128;
        nb += (bv * bv) as u128;
    }
    let denom = na.isqrt().saturating_mul(nb.isqrt());
    if denom == 0 {
        return 0;
    }
    let scaled = (dot * 32_768_i128) / (denom as i128);
    scaled.clamp(-32_768, 32_768) as i32
}
