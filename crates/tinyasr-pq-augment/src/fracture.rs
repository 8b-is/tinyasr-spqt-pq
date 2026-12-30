//! Phoenix-derived Zero-Float Weight Fracture Auditor (`pqtrn-core::fracture` Q24).

use crate::pq::snr_energy_db_x10;
use crate::spqt::quantize_group_lloyd_max_q24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FractureVerdict {
    CleanSinglePlane,
    ModerateOutliers,
    SevereFracture,
}

impl FractureVerdict {
    pub const fn label(self) -> &'static str {
        match self {
            Self::CleanSinglePlane => "CLEAN (1-PLANE 1.60 BPW)",
            Self::ModerateOutliers => "OUTLIER FRACTURE (2-PLANE PHOENIX-2)",
            Self::SevereFracture => "SEVERE FRACTURE (2-PLANE + P/Q HEAL)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FractureAudit {
    pub peak_to_mean_x10: i32,
    pub snr_1plane_db_x10: i32,
    pub outlier_permille: u16,
    pub fracture_score_q15: u16,
    pub verdict: FractureVerdict,
    pub recommended_planes: u8,
}

/// Audit a Q24 weight slice in chunks of `group_size` (`16..=256`).
pub fn audit_weight_fracture_q24(weights_q24: &[i32], group_size: usize) -> FractureAudit {
    if weights_q24.is_empty() {
        return FractureAudit {
            peak_to_mean_x10: 0,
            snr_1plane_db_x10: 960,
            outlier_permille: 0,
            fracture_score_q15: 0,
            verdict: FractureVerdict::CleanSinglePlane,
            recommended_planes: 1,
        };
    }
    let g = group_size.clamp(16, 256);
    let mut sum_abs: u128 = 0;
    let mut peak_abs: u64 = 0;
    for &w in weights_q24 {
        let a = (w as i64).unsigned_abs();
        sum_abs += a as u128;
        if a > peak_abs {
            peak_abs = a;
        }
    }
    let mean_abs = (sum_abs / weights_q24.len() as u128).max(1) as u64;
    let peak_to_mean_x10 = ((peak_abs as u128 * 10) / (mean_abs as u128)).min(9_999) as i32;

    let mut sig_energy: u128 = 0;
    let mut err_energy: u128 = 0;
    let mut severe_outliers: u64 = 0;
    let mut trits_buf = [0_i8; 256];

    for chunk in weights_q24.chunks(g) {
        let alpha = quantize_group_lloyd_max_q24(chunk, &mut trits_buf[..chunk.len()]) as i64;
        let out_thresh = (alpha * 2).max(1);
        for (i, &w) in chunk.iter().enumerate() {
            let wi = w as i64;
            let recon = (trits_buf[i] as i64) * alpha;
            let diff = wi - recon;
            sig_energy += (wi * wi) as u128;
            err_energy += (diff * diff) as u128;
            if diff.abs() > out_thresh {
                severe_outliers += 1;
            }
        }
    }

    let snr_1plane_db_x10 = snr_energy_db_x10(sig_energy, err_energy);
    let outlier_permille =
        ((severe_outliers as u128 * 1_000) / (weights_q24.len() as u128)).min(1_000) as u16;

    let base_peak_x10 = if weights_q24.len() >= 100_000 { 85 } else { 58 };
    let kurtosis_pen = ((peak_to_mean_x10 - base_peak_x10).clamp(0, 120) * 16_000) / 120;
    let snr_pen = ((65 - snr_1plane_db_x10).clamp(0, 60) * 12_000) / 60;
    let density_pen = ((outlier_permille as i32).min(100) * 4_767) / 100;
    let fracture_score_q15 = (kurtosis_pen + snr_pen + density_pen).clamp(0, 32_767) as u16;

    let mod_peak = if weights_q24.len() >= 100_000 { 110 } else { 62 };
    let sev_peak = if weights_q24.len() >= 100_000 { 160 } else { 90 };
    let (verdict, recommended_planes) =
        if fracture_score_q15 >= 14_000 || snr_1plane_db_x10 < 48 || peak_to_mean_x10 >= sev_peak {
            (FractureVerdict::SevereFracture, 2)
        } else if fracture_score_q15 >= 6_500
            || snr_1plane_db_x10 < 58
            || peak_to_mean_x10 >= mod_peak
            || outlier_permille >= 15
        {
            (FractureVerdict::ModerateOutliers, 2)
        } else {
            (FractureVerdict::CleanSinglePlane, 1)
        };

    FractureAudit {
        peak_to_mean_x10,
        snr_1plane_db_x10,
        outlier_permille,
        fracture_score_q15,
        verdict,
        recommended_planes,
    }
}
