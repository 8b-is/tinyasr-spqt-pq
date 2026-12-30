//! Pure-Rust Zero-Float (`FP_OPS = 0`) Augmentation Layer for `TelegramMessenger/TinyASR`.
//!
//! Combines:
//! - `PQ-VAD`: Zero-float adaptive noise gate (`EarAnalyzer` + `NoiseDetector` + `MarineSalience`)
//! - `QuantTern`: Exact `p/q` acoustic prosody & `qt:xx` ternary emotional state channel
//! - `PQTA01`: CRC32-verified Base-243 SPQT (`1P-SPQT` & `2P-Phoenix-2`) weight container & loader
//! - `FractureAudit`: Heavy-tailed weight outlier auditor (`1-plane` vs `2-plane`)

#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod acoustic;
pub mod ear;
pub mod fracture;
mod pitch;
pub mod pq;
pub mod pqta;
pub mod spqt;

pub use acoustic::{
    DEFAULT_THRESHOLD_PQ, EmotionCode, MarineSalience, NoiseClass, NoiseDetector, NoiseProfilePq,
    PqAcousticPipeline, SegmentProsody, Trit, VadPq, VadTick, encode_vad_pq, pack_trits,
};
pub use ear::{EarAnalyzer, EarFrame, FRAME_SAMPLES, SAMPLE_RATE_HZ};
pub use fracture::{FractureAudit, FractureVerdict, audit_weight_fracture_q24};
pub use pq::{RationalPq, cosine_q15, crc32_ieee, fast_isqrt_u32, log2_q5_u64, snr_energy_db_x10};
pub use pqta::{PqtaArchive, PqtaMode, PqtaPayload, PqtaTensor, SpqtPlaneQ24, TensorKind};
pub use spqt::{
    BASE243, Q24_ONE, Q24_SHIFT, SPQT_LUT, SpqtError, decode_f32_bits_to_i16_pcm,
    decode_f32_bits_to_q24, dot5_base243_i64, encode_i16_pcm_to_f32_bits, encode_q24_to_f32_bits,
    pack243, pack243_slice, quantize_group_lloyd_max_q24, spqt_packed_len,
    unpack_base243_mulhi16, unpack243, unpack243_slice,
};
