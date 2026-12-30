//! `PQTA01` Container Format: CRC32-verified Base-243 SPQT weight archive for TinyASR.
//!
//! Zero floats: stores non-linear tensors as raw IEEE-754 `u32` bit patterns and linear
//! tensors as 1-plane (`1.60 bpw`) or 2-plane residual (`3.20 bpw`) Base-243 SPQT with
//! Q24 integer scales (`1.0 = 2^24`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::fracture::audit_weight_fracture_q24;
use crate::pq::{crc32_ieee, round_half_even_shift_i128, snr_energy_db_x10};
use crate::spqt::{
    Q24_SHIFT, SPQT_LUT, encode_q24_to_f32_bits, pack243_slice, quantize_group_lloyd_max_q24,
    spqt_packed_len, unpack243,
};

pub const PQTA_MAGIC: &[u8; 6] = b"PQTA01";
pub const PQTA_HEADER_BYTES: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PqtaMode {
    Spqt1Plane = 1,
    Phoenix2Plane = 2,
    FractureAdaptive = 3,
}

impl PqtaMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Spqt1Plane),
            2 => Some(Self::Phoenix2Plane),
            3 => Some(Self::FractureAdaptive),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorKind {
    RawF32Bits = 0,
    Spqt1PlaneQ24 = 1,
    Spqt2PlaneQ24 = 2,
    Int8PerRowQ24 = 3,
}

impl TensorKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::RawF32Bits),
            1 => Some(Self::Spqt1PlaneQ24),
            2 => Some(Self::Spqt2PlaneQ24),
            3 => Some(Self::Int8PerRowQ24),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpqtPlaneQ24 {
    pub scales_q24: Vec<i32>,
    pub packed: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PqtaPayload {
    RawF32Bits(Vec<u32>),
    SpqtQ24 {
        group_size: u32,
        planes: Vec<SpqtPlaneQ24>,
    },
    Int8PerRowQ24 {
        scales_q24: Vec<i32>,
        codes: Vec<i8>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqtaTensor {
    pub name: String,
    pub dims: Vec<u32>,
    pub kind: TensorKind,
    pub fracture_score_q15: u16,
    pub snr_db_x10: i16,
    pub payload: PqtaPayload,
}

impl PqtaTensor {
    pub fn numel(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    /// Encode a Q24 tensor into 1-plane or 2-plane residual Base-243 SPQT.
    pub fn quantize_q24(
        name: String,
        dims: Vec<u32>,
        weights_q24: &[i32],
        group_size: usize,
        force_planes: Option<u8>,
    ) -> Self {
        let g = group_size.clamp(16, 256);
        let audit = audit_weight_fracture_q24(weights_q24, g);
        let n_planes = force_planes.unwrap_or(audit.recommended_planes).clamp(1, 2);
        let n = weights_q24.len();
        let mut residual = weights_q24.to_vec();
        let mut planes = Vec::with_capacity(n_planes as usize);
        let mut trits = vec![0_i8; n];

        for _ in 0..n_planes {
            let mut scales_q24 = Vec::with_capacity(n.div_ceil(g));
            for (gi, chunk) in residual.chunks_mut(g).enumerate() {
                let off = gi * g;
                let alpha = quantize_group_lloyd_max_q24(chunk, &mut trits[off..off + chunk.len()]);
                scales_q24.push(alpha);
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = slot.saturating_sub((trits[off + i] as i32).saturating_mul(alpha));
                }
            }
            let mut packed = vec![0_u8; spqt_packed_len(n)];
            let _ = pack243_slice(&trits, &mut packed);
            planes.push(SpqtPlaneQ24 { scales_q24, packed });
        }

        let mut sig_e: u128 = 0;
        let mut err_e: u128 = 0;
        for (&w, &r) in weights_q24.iter().zip(residual.iter()) {
            sig_e += (w as i64 * w as i64) as u128;
            err_e += (r as i64 * r as i64) as u128;
        }
        let snr = snr_energy_db_x10(sig_e, err_e).clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        Self {
            name,
            dims,
            kind: if n_planes == 1 {
                TensorKind::Spqt1PlaneQ24
            } else {
                TensorKind::Spqt2PlaneQ24
            },
            fracture_score_q15: audit.fracture_score_q15,
            snr_db_x10: snr,
            payload: PqtaPayload::SpqtQ24 {
                group_size: g as u32,
                planes,
            },
        }
    }

    /// Reconstruct approximate Q24 weights (exact `s0*T0 + s1*T1`).
    pub fn dequantize_q24(&self) -> Vec<i32> {
        let n = self.numel();
        match &self.payload {
            PqtaPayload::RawF32Bits(bits) => bits
                .iter()
                .map(|&b| crate::spqt::decode_f32_bits_to_q24(b))
                .collect(),
            PqtaPayload::Int8PerRowQ24 { scales_q24, codes } => {
                let rows = self.dims.first().copied().unwrap_or(1).max(1) as usize;
                let cols = n / rows;
                let mut out = vec![0_i32; n];
                for (r, &s) in scales_q24.iter().enumerate().take(rows) {
                    let off = r * cols;
                    for c in 0..cols {
                        out[off + c] = (codes[off + c] as i32).saturating_mul(s);
                    }
                }
                out
            }
            PqtaPayload::SpqtQ24 { group_size, planes } => {
                let g = *group_size as usize;
                let mut out = vec![0_i32; n];
                for plane in planes {
                    for (gi, &scale) in plane.scales_q24.iter().enumerate() {
                        let start = gi * g;
                        let end = (start + g).min(n);
                        let mut k = start;
                        while k < end {
                            let b = plane.packed[k / 5];
                            let sub = k % 5;
                            let five = SPQT_LUT[b.min(242) as usize];
                            let take = (5 - sub).min(end - k);
                            for j in 0..take {
                                let t = five[sub + j] as i32;
                                out[k + j] = out[k + j].saturating_add(t.saturating_mul(scale));
                            }
                            k += take;
                        }
                    }
                }
                out
            }
        }
    }

    /// Reconstruct IEEE-754 `f32` bit patterns (`u32`) with zero FPU instructions.
    pub fn dequantize_f32_bits(&self) -> Vec<u32> {
        match &self.payload {
            PqtaPayload::RawF32Bits(bits) => bits.clone(),
            PqtaPayload::SpqtQ24 { .. } | PqtaPayload::Int8PerRowQ24 { .. } => self
                .dequantize_q24()
                .into_iter()
                .map(encode_q24_to_f32_bits)
                .collect(),
        }
    }

    /// Pure-integer ternary matvec (`Q15 -> Q15`) directly from Base-243 packed bytes.
    pub fn matvec_q15(&self, x_q15: &[i32]) -> Option<Vec<i32>> {
        if self.dims.len() != 2 {
            return None;
        }
        let rows = self.dims[0] as usize;
        let cols = self.dims[1] as usize;
        if x_q15.len() != cols {
            return None;
        }
        let PqtaPayload::SpqtQ24 { group_size, planes } = &self.payload else {
            return None;
        };
        let g = *group_size as usize;
        let mut out = vec![0_i32; rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let row_off = r * cols;
            let mut acc: i128 = 0;
            for plane in planes {
                let mut c = 0;
                while c < cols {
                    let g_idx = (row_off + c) / g;
                    let g_end = (((g_idx + 1) * g) - row_off).min(cols);
                    let mut group_sum: i64 = 0;
                    let mut k = c;
                    while k < g_end {
                        let abs_k = row_off + k;
                        let five = SPQT_LUT[plane.packed[abs_k / 5].min(242) as usize];
                        let sub = abs_k % 5;
                        let take = (5 - sub).min(g_end - k);
                        for j in 0..take {
                            let t = five[sub + j];
                            if t == 1 {
                                group_sum += x_q15[k + j] as i64;
                            } else if t == -1 {
                                group_sum -= x_q15[k + j] as i64;
                            }
                        }
                        k += take;
                    }
                    acc += (group_sum as i128) * (plane.scales_q24[g_idx] as i128);
                    c = g_end;
                }
            }
            let shifted = round_half_even_shift_i128(acc, Q24_SHIFT);
            *dst = shifted.clamp(i32::MIN as i128, i32::MAX as i128) as i32;
        }
        Some(out)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqtaArchive {
    pub mode: PqtaMode,
    pub group_size: u32,
    pub vocab_size: u32,
    pub n_langs: u32,
    pub tensors: Vec<PqtaTensor>,
}

impl PqtaArchive {
    pub fn encode(&self) -> Vec<u8> {
        let mut body = Vec::new();
        for t in &self.tensors {
            let nb = t.name.as_bytes();
            body.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            body.extend_from_slice(nb);
            body.push(t.kind as u8);
            body.push(t.dims.len() as u8);
            for &d in &t.dims {
                body.extend_from_slice(&d.to_le_bytes());
            }
            let mut tpayload = Vec::new();
            let (gs, np) = match &t.payload {
                PqtaPayload::RawF32Bits(bits) => {
                    for &w in bits {
                        tpayload.extend_from_slice(&w.to_le_bytes());
                    }
                    (0_u32, 0_u8)
                }
                PqtaPayload::SpqtQ24 { group_size, planes } => {
                    for p in planes {
                        for &s in &p.scales_q24 {
                            tpayload.extend_from_slice(&s.to_le_bytes());
                        }
                        tpayload.extend_from_slice(&p.packed);
                    }
                    (*group_size, planes.len() as u8)
                }
                PqtaPayload::Int8PerRowQ24 { scales_q24, codes } => {
                    for &s in scales_q24 {
                        tpayload.extend_from_slice(&s.to_le_bytes());
                    }
                    for &c in codes {
                        tpayload.push(c as u8);
                    }
                    let cols = (t.numel() / t.dims.first().copied().unwrap_or(1).max(1) as usize) as u32;
                    (cols, 1_u8)
                }
            };
            body.extend_from_slice(&gs.to_le_bytes());
            body.push(np);
            body.extend_from_slice(&t.fracture_score_q15.to_le_bytes());
            body.extend_from_slice(&t.snr_db_x10.to_le_bytes());
            body.extend_from_slice(&(tpayload.len() as u32).to_le_bytes());
            body.extend_from_slice(&crc32_ieee(&tpayload).to_le_bytes());
            body.extend_from_slice(&tpayload);
        }

        let mut hdr = [0_u8; PQTA_HEADER_BYTES];
        hdr[0..6].copy_from_slice(PQTA_MAGIC);
        hdr[6] = 1; // version
        hdr[7] = self.mode as u8;
        let fields = [
            self.tensors.len() as u32,
            self.group_size,
            self.vocab_size,
            self.n_langs,
            0_u32, // flags
            crc32_ieee(&body),
            0_u32,
            0_u32,
            0_u32,
        ];
        for (i, v) in fields.iter().enumerate() {
            hdr[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let hcrc = crc32_ieee(&hdr[0..44]);
        hdr[44..48].copy_from_slice(&hcrc.to_le_bytes());

        let mut out = Vec::with_capacity(PQTA_HEADER_BYTES + body.len());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&body);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let hdr = bytes.get(..PQTA_HEADER_BYTES).ok_or("pqta: truncated header")?;
        if hdr.get(..6) != Some(PQTA_MAGIC.as_slice()) {
            return Err("pqta: bad magic");
        }
        let u32_at = |buf: &[u8], off: usize| -> Result<u32, &'static str> {
            let s = buf.get(off..off + 4).ok_or("pqta: eof")?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        if crc32_ieee(&hdr[..44]) != u32_at(hdr, 44)? {
            return Err("pqta: header crc mismatch");
        }
        if hdr[6] != 1 {
            return Err("pqta: unsupported version");
        }
        let mode = PqtaMode::from_u8(hdr[7]).ok_or("pqta: bad mode")?;
        let n_tensors = u32_at(hdr, 8)? as usize;
        let group_size = u32_at(hdr, 12)?;
        let vocab_size = u32_at(hdr, 16)?;
        let n_langs = u32_at(hdr, 20)?;
        let body_crc = u32_at(hdr, 28)?;
        let body = bytes.get(PQTA_HEADER_BYTES..).ok_or("pqta: missing body")?;
        if crc32_ieee(body) != body_crc {
            return Err("pqta: body crc mismatch");
        }

        let mut pos = 0usize;
        let mut tensors = Vec::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let nlen_b = body.get(pos..pos + 2).ok_or("pqta: truncated name len")?;
            let nlen = u16::from_le_bytes([nlen_b[0], nlen_b[1]]) as usize;
            pos += 2;
            let name_b = body.get(pos..pos + nlen).ok_or("pqta: truncated name")?;
            let name = String::from_utf8(name_b.to_vec()).map_err(|_| "pqta: bad utf8")?;
            pos += nlen;
            let kind = TensorKind::from_u8(*body.get(pos).ok_or("pqta: eof kind")?)
                .ok_or("pqta: bad kind")?;
            let ndim = *body.get(pos + 1).ok_or("pqta: eof ndim")? as usize;
            pos += 2;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(u32_at(body, pos)?);
                pos += 4;
            }
            let gs = u32_at(body, pos)?;
            let np = *body.get(pos + 4).ok_or("pqta: eof np")? as usize;
            let fscore_b = body.get(pos + 5..pos + 7).ok_or("pqta: eof fscore")?;
            let fracture_score_q15 = u16::from_le_bytes([fscore_b[0], fscore_b[1]]);
            let snr_b = body.get(pos + 7..pos + 9).ok_or("pqta: eof snr")?;
            let snr_db_x10 = i16::from_le_bytes([snr_b[0], snr_b[1]]);
            let plen = u32_at(body, pos + 9)? as usize;
            let pcrc = u32_at(body, pos + 13)?;
            pos += 17;
            let tpayload = body.get(pos..pos + plen).ok_or("pqta: truncated tensor payload")?;
            pos += plen;
            if crc32_ieee(tpayload) != pcrc {
                return Err("pqta: tensor payload crc mismatch");
            }
            let numel: usize = dims.iter().map(|&d| d as usize).product();
            let payload = match kind {
                TensorKind::RawF32Bits => {
                    if plen != numel * 4 {
                        return Err("pqta: f32 len mismatch");
                    }
                    let mut bits = Vec::with_capacity(numel);
                    for c in tpayload.as_chunks::<4>().0 {
                        bits.push(u32::from_le_bytes(*c));
                    }
                    PqtaPayload::RawF32Bits(bits)
                }
                TensorKind::Spqt1PlaneQ24 | TensorKind::Spqt2PlaneQ24 => {
                    let expected_planes = if kind == TensorKind::Spqt1PlaneQ24 { 1 } else { 2 };
                    if np != expected_planes || !(16..=256).contains(&gs) {
                        return Err("pqta: invalid spqt plane metadata");
                    }
                    let n_scales = numel.div_ceil(gs as usize);
                    let n_packed = spqt_packed_len(numel);
                    let per_plane = n_scales * 4 + n_packed;
                    if plen != per_plane * np {
                        return Err("pqta: spqt payload len mismatch");
                    }
                    let mut planes = Vec::with_capacity(np);
                    for chunk in tpayload.chunks_exact(per_plane) {
                        let (sb, pb) = chunk.split_at(n_scales * 4);
                        for &code in pb {
                            if unpack243(code).is_err() {
                                return Err("pqta: illegal base-243 byte (>= 243)");
                            }
                        }
                        let mut scales_q24 = Vec::with_capacity(n_scales);
                        for s in sb.as_chunks::<4>().0 {
                            scales_q24.push(i32::from_le_bytes(*s));
                        }
                        planes.push(SpqtPlaneQ24 {
                            scales_q24,
                            packed: pb.to_vec(),
                        });
                    }
                    PqtaPayload::SpqtQ24 {
                        group_size: gs,
                        planes,
                    }
                }
                TensorKind::Int8PerRowQ24 => {
                    let rows = dims.first().copied().unwrap_or(1).max(1) as usize;
                    let scales_len = rows * 4;
                    if plen != scales_len + numel {
                        return Err("pqta: int8 payload len mismatch");
                    }
                    let (sb, cb) = tpayload.split_at(scales_len);
                    let mut scales_q24 = Vec::with_capacity(rows);
                    for s in sb.as_chunks::<4>().0 {
                        scales_q24.push(i32::from_le_bytes(*s));
                    }
                    let codes = cb.iter().map(|&b| b as i8).collect();
                    PqtaPayload::Int8PerRowQ24 { scales_q24, codes }
                }
            };
            tensors.push(PqtaTensor {
                name,
                dims,
                kind,
                fracture_score_q15,
                snr_db_x10,
                payload,
            });
        }
        if pos != body.len() {
            return Err("pqta: trailing bytes");
        }
        Ok(Self {
            mode,
            group_size,
            vocab_size,
            n_langs,
            tensors,
        })
    }
}
