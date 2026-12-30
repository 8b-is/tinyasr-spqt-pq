//! Base-243 SPQT codec (`5 trits/byte`, `1.60 bpw`), Q24 Lloyd-Max balanced-ternary
//! quantizer, and zero-float IEEE-754 `u32` bit decoders/encoders.

use crate::pq::round_half_even_shift_i128;

pub const BASE243: usize = 243;
pub const Q24_SHIFT: u32 = 24;
pub const Q24_ONE: i32 = 1 << Q24_SHIFT;
pub const Q16_SHIFT: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpqtError {
    IllegalPackedByte(u8),
    IllegalTrit(i8),
    LengthMismatch { expected: usize, got: usize },
}

/// Compile-time 1,215-byte L1-resident unpack LUT (`0..=242 -> [5 trits]`).
pub const SPQT_LUT: [[i8; 5]; 243] = {
    let mut lut = [[0_i8; 5]; 243];
    let mut b = 0;
    while b < 243 {
        let mut v = b;
        let mut k = 0;
        while k < 5 {
            lut[b][k] = (v % 3) as i8 - 1;
            v /= 3;
            k += 1;
        }
        b += 1;
    }
    lut
};

/// Unpack 5 trits from a Base-243 byte (`0..=242`), rejecting `243..=255`.
/// Matches `g8t.is` exhaustive capsule `unpack_5_trits_base243` (`07eff900be76`).
#[inline]
pub const fn unpack243(byte: u8) -> Result<[i8; 5], SpqtError> {
    if byte as usize >= BASE243 {
        return Err(SpqtError::IllegalPackedByte(byte));
    }
    Ok(SPQT_LUT[byte as usize])
}

#[inline]
pub const fn mulhi16_u8(v: u8, m: u16) -> u16 {
    let vu = v as u16;
    (vu * (m >> 8) + ((vu * (m & 0xFF)) >> 8)) >> 8
}

/// Branchless 16-bit reciprocal-multiply Base-243 unpack (`pqasm-core::mulhi16`).
#[inline]
pub const fn unpack_base243_mulhi16(byte: u8) -> Result<[i8; 5], SpqtError> {
    if byte as usize >= BASE243 {
        return Err(SpqtError::IllegalPackedByte(byte));
    }
    let p = byte as u16;
    let q1 = mulhi16_u8(byte, 21_846);
    let q2 = mulhi16_u8(byte, 7_282);
    let q3 = mulhi16_u8(byte, 2_428);
    let q4 = mulhi16_u8(byte, 810);
    Ok([
        (p - 3 * q1) as i8 - 1,
        (q1 - 3 * q2) as i8 - 1,
        (q2 - 3 * q3) as i8 - 1,
        (q3 - 3 * q4) as i8 - 1,
        q4 as i8 - 1,
    ])
}

/// Pack 5 balanced trits `{-1, 0, +1}` into Base-243 (`0..=242`).
/// Matches `g8t.is` capsule `pack_5_trits_base243` (`a32f83726652`).
#[inline]
pub const fn pack243(trits: [i8; 5]) -> Result<u8, SpqtError> {
    let mut acc: u16 = 0;
    let mut pow3: u16 = 1;
    let mut k = 0;
    while k < 5 {
        let t = trits[k];
        if t < -1 || t > 1 {
            return Err(SpqtError::IllegalTrit(t));
        }
        acc += ((t + 1) as u16) * pow3;
        pow3 *= 3;
        k += 1;
    }
    Ok(acc as u8)
}

/// Branchless 5-lane ternary dot product (`g8t.is` `ee7844d114d4`).
#[inline]
pub const fn dot5_base243_i64(packed5: u8, a: [i64; 5]) -> Result<i64, SpqtError> {
    if packed5 as usize >= BASE243 {
        return Err(SpqtError::IllegalPackedByte(packed5));
    }
    let p = packed5 as u32;
    let q1 = ((p * 171) >> 9) as i64;
    let q2 = ((p * 911) >> 13) as i64;
    let q3 = ((p * 607) >> 14) as i64;
    let q4 = ((p * 405) >> 15) as i64;
    let p64 = p as i64;
    let t = [
        p64 - 3 * q1 - 1,
        q1 - 3 * q2 - 1,
        q2 - 3 * q3 - 1,
        q3 - 3 * q4 - 1,
        q4 - 1,
    ];
    Ok(t[0]
        .wrapping_mul(a[0])
        .wrapping_add(t[1].wrapping_mul(a[1]))
        .wrapping_add(t[2].wrapping_mul(a[2]))
        .wrapping_add(t[3].wrapping_mul(a[3]))
        .wrapping_add(t[4].wrapping_mul(a[4])))
}

pub const fn spqt_packed_len(n_trits: usize) -> usize {
    n_trits.div_ceil(5)
}

pub fn pack243_slice(trits: &[i8], out: &mut [u8]) -> Result<(), SpqtError> {
    let expected = spqt_packed_len(trits.len());
    if out.len() != expected {
        return Err(SpqtError::LengthMismatch {
            expected,
            got: out.len(),
        });
    }
    for (chunk, dst) in trits.chunks(5).zip(out.iter_mut()) {
        let mut five = [0_i8; 5];
        five[..chunk.len()].copy_from_slice(chunk);
        *dst = pack243(five)?;
    }
    Ok(())
}

pub fn unpack243_slice(packed: &[u8], trits_out: &mut [i8]) -> Result<(), SpqtError> {
    let expected = packed.len().div_ceil(1);
    let _ = expected;
    let mut out_idx = 0;
    for &b in packed {
        let five = unpack243(b)?;
        let rem = trits_out.len().saturating_sub(out_idx);
        if rem == 0 {
            break;
        }
        let take = rem.min(5);
        trits_out[out_idx..out_idx + take].copy_from_slice(&five[..take]);
        out_idx += take;
    }
    Ok(())
}

/// 2-step Lloyd-Max balanced-ternary quantizer in Q24 (`1.0 = 2^24`).
/// Returns positive group scale `alpha_q24`.
pub fn quantize_group_lloyd_max_q24(weights_q24: &[i32], trits_out: &mut [i8]) -> i32 {
    let n = weights_q24.len().min(trits_out.len());
    if n == 0 {
        return 0;
    }
    let mut sum_abs: u128 = 0;
    for &w in &weights_q24[..n] {
        sum_abs += (w as i64).unsigned_abs() as u128;
    }
    let mean_abs = (sum_abs / n as u128) as i64;
    if mean_abs == 0 {
        for slot in &mut trits_out[..n] {
            *slot = 0;
        }
        return 0;
    }
    let mut tau = (mean_abs * 68) / 100;
    let mut alpha = mean_abs;
    for _ in 0..4 {
        let mut active_sum: u128 = 0;
        let mut active_cnt: u128 = 0;
        for &w in &weights_q24[..n] {
            let aw = (w as i64).unsigned_abs() as i64;
            if aw > tau {
                active_sum += aw as u128;
                active_cnt += 1;
            }
        }
        alpha = active_sum
            .checked_div(active_cnt)
            .map_or(mean_abs, |v| v as i64);
        tau = alpha / 2;
    }
    for i in 0..n {
        let w = weights_q24[i] as i64;
        trits_out[i] = if w.abs() > tau {
            if w > 0 { 1 } else { -1 }
        } else {
            0
        };
    }
    alpha.clamp(0, i32::MAX as i64) as i32
}

/// Pure-integer IEEE-754 binary32 bit pattern -> exact `Q24` (`v * 2^24`), zero FPU.
pub const fn decode_f32_bits_to_q24(bits: u32) -> i32 {
    let sign = (bits >> 31) != 0;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp_raw == 0 || exp_raw == 255 {
        return 0;
    }
    let mant = (1_i128 << 23) | (frac as i128);
    // value = mant * 2^(exp_raw - 127 - 23); * 2^24 => shift = exp_raw - 126.
    let shift = exp_raw - 126;
    let mag: i128 = if shift >= 0 {
        if shift >= 40 {
            i32::MAX as i128
        } else {
            mant << (shift as u32)
        }
    } else {
        round_half_even_shift_i128(mant, (-shift) as u32)
    };
    let clamped = if mag > i32::MAX as i128 {
        i32::MAX as i64
    } else {
        mag as i64
    };
    if sign { (-clamped) as i32 } else { clamped as i32 }
}

/// Pure-integer `Q24` -> IEEE-754 binary32 bit pattern (`u32`) with round-to-nearest-even.
pub const fn encode_q24_to_f32_bits(val: i32) -> u32 {
    if val == 0 {
        return 0;
    }
    let sign = if val < 0 { 1_u32 << 31 } else { 0 };
    let mag = val.unsigned_abs() as u64;
    let msb = 63 - mag.leading_zeros() as i32;
    let mut exp = msb + 103; // msb - 24 + 127
    let mut mant: u64 = if msb <= 23 {
        mag << (23 - msb)
    } else {
        let s = (msb - 23) as u32;
        let floor = mag >> s;
        let rem = mag & ((1_u64 << s) - 1);
        let half = 1_u64 << (s - 1);
        let rounded = if rem > half || (rem == half && (floor & 1) != 0) {
            floor + 1
        } else {
            floor
        };
        if rounded >= (1_u64 << 24) {
            exp += 1;
            rounded >> 1
        } else {
            rounded
        }
    };
    mant &= 0x7F_FFFF;
    if exp >= 255 {
        return sign | (0xFF << 23);
    }
    if exp <= 0 {
        return 0;
    }
    sign | ((exp as u32) << 23) | (mant as u32)
}

/// Pure-integer boundary conversion: IEEE-754 `f32` audio sample bits in `[-1.0, 1.0]` -> `i16`.
pub const fn decode_f32_bits_to_i16_pcm(bits: u32) -> i16 {
    let q24 = decode_f32_bits_to_q24(bits);
    let scaled = round_half_even_shift_i128((q24 as i128) * 32_768_i128, Q24_SHIFT);
    if scaled > 32_767 {
        32_767
    } else if scaled < -32_768 {
        -32_768
    } else {
        scaled as i16
    }
}

/// Pure-integer boundary conversion: `i16` PCM sample -> IEEE-754 `f32` bits in `[-1.0, 1.0]`.
pub const fn encode_i16_pcm_to_f32_bits(sample: i16) -> u32 {
    // sample / 32768 in Q24 = sample * (2^24 / 2^15) = sample << 9
    encode_q24_to_f32_bits((sample as i32) << 9)
}
