#![deny(clippy::float_arithmetic)]
#![forbid(unsafe_code)]

use tinyasr_pq_augment::{
    EarAnalyzer, FRAME_SAMPLES, FractureVerdict, NoiseClass, PqAcousticPipeline, PqtaArchive,
    PqtaMode, PqtaPayload, PqtaTensor, Q24_ONE, SAMPLE_RATE_HZ, TensorKind,
    audit_weight_fracture_q24, cosine_q15, crc32_ieee, decode_f32_bits_to_i16_pcm,
    decode_f32_bits_to_q24, dot5_base243_i64, encode_i16_pcm_to_f32_bits, encode_q24_to_f32_bits,
    fast_isqrt_u32, log2_q5_u64, pack243, pack243_slice, snr_energy_db_x10,
    unpack_base243_mulhi16, unpack243, unpack243_slice,
};

#[test]
fn g8t_capsules_exhaustive_base243_and_crc32_and_isqrt() {
    // 1. Exhaustive 256-byte Base-243 pack/unpack & mulhi16 equivalence
    for b in 0..=242_u8 {
        let lut = unpack243(b).expect("valid byte");
        let mulhi = unpack_base243_mulhi16(b).expect("valid byte");
        assert_eq!(lut, mulhi, "byte {b}");
        assert_eq!(pack243(lut).unwrap(), b, "roundtrip byte {b}");
        let acts = [3_i64, -7, 11, 5, -2];
        let dot = dot5_base243_i64(b, acts).unwrap();
        let expected: i64 = lut.iter().zip(acts).map(|(&t, a)| (t as i64) * a).sum();
        assert_eq!(dot, expected, "dot5 byte {b}");
    }
    for bad in 243..=255_u8 {
        assert!(unpack243(bad).is_err());
        assert!(unpack_base243_mulhi16(bad).is_err());
        assert!(dot5_base243_i64(bad, [1; 5]).is_err());
    }

    // 2. IEEE CRC32 standard test vector "123456789" -> 0xCBF43926
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    // 3. log2_q5_u64 anchor values
    assert_eq!(log2_q5_u64(1), 0);
    assert_eq!(log2_q5_u64(2), 32);
    assert_eq!(log2_q5_u64(16), 128);
    assert_eq!(log2_q5_u64(32), 160);

    // 4. fast_isqrt_u32 sanity on small/large boundaries
    assert_eq!(fast_isqrt_u32(0), 0);
    assert_eq!(fast_isqrt_u32(1), 1);
    assert_eq!(fast_isqrt_u32(144), 12);
    assert!((fast_isqrt_u32(1_000_000) as i32 - 1000).abs() <= 1);
}

#[test]
fn q24_and_f32_bit_codec_zero_float_exactness() {
    // 1.0 -> 0x3F80_0000 -> Q24_ONE -> 0x3F80_0000
    assert_eq!(decode_f32_bits_to_q24(0x3F80_0000), Q24_ONE);
    assert_eq!(encode_q24_to_f32_bits(Q24_ONE), 0x3F80_0000);
    // -0.5 -> 0xBF00_0000
    assert_eq!(decode_f32_bits_to_q24(0xBF00_0000), -(Q24_ONE / 2));
    assert_eq!(encode_q24_to_f32_bits(-(Q24_ONE / 2)), 0xBF00_0000);
    // +12.25 -> 0x4144_0000
    assert_eq!(decode_f32_bits_to_q24(0x4144_0000), 12 * Q24_ONE + Q24_ONE / 4);
    assert_eq!(encode_q24_to_f32_bits(12 * Q24_ONE + Q24_ONE / 4), 0x4144_0000);
    // Boundary i16 PCM <-> f32 bits roundtrip
    for s in [-32768_i16, -16384, -123, 0, 123, 16384, 32767] {
        let bits = encode_i16_pcm_to_f32_bits(s);
        let back = decode_f32_bits_to_i16_pcm(bits);
        assert_eq!(back, s, "pcm {s}");
    }
}

#[test]
fn pqta01_roundtrip_crc_rejection_and_matvec() {
    let (rows, cols) = (16_usize, 64_usize);
    let mut w_q24 = vec![0_i32; rows * cols];
    let mut rng = 0xDEAD_BEEF_1234_5678_u64;
    for (i, slot) in w_q24.iter_mut().enumerate() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        *slot = (((rng & 0xFFFF) as i32) - 32_768) * 128;
        if i % 31 == 0 {
            *slot *= 14; // inject outlier fracture
        }
    }
    let audit = audit_weight_fracture_q24(&w_q24, 64);
    assert_ne!(audit.verdict, FractureVerdict::CleanSinglePlane);
    assert_eq!(audit.recommended_planes, 2);

    let t1 = PqtaTensor::quantize_q24("w1".into(), vec![rows as u32, cols as u32], &w_q24, 64, Some(1));
    let t2 = PqtaTensor::quantize_q24("w2".into(), vec![rows as u32, cols as u32], &w_q24, 64, Some(2));
    assert!(
        t2.snr_db_x10 > t1.snr_db_x10 + 15,
        "expected 2-plane SNR gain: snr1={} snr2={}",
        t1.snr_db_x10,
        t2.snr_db_x10
    );

    let raw = PqtaTensor {
        name: "bias".into(),
        dims: vec![4],
        kind: TensorKind::RawF32Bits,
        fracture_score_q15: 0,
        snr_db_x10: 960,
        payload: PqtaPayload::RawF32Bits(vec![0x3F80_0000, 0, 0xBF80_0000, 0x4000_0000]),
    };

    let int8_t = PqtaTensor {
        name: "emb".into(),
        dims: vec![2, 3],
        kind: TensorKind::Int8PerRowQ24,
        fracture_score_q15: 0,
        snr_db_x10: 420,
        payload: PqtaPayload::Int8PerRowQ24 {
            scales_q24: vec![Q24_ONE / 128, Q24_ONE / 64],
            codes: vec![-127, 0, 127, -64, 32, 64],
        },
    };
    assert_eq!(int8_t.dequantize_q24().len(), 6);
    assert_eq!(int8_t.dequantize_f32_bits().len(), 6);

    let archive = PqtaArchive {
        mode: PqtaMode::Phoenix2Plane,
        group_size: 64,
        vocab_size: 4128,
        n_langs: 4,
        tensors: vec![t2.clone(), raw, int8_t],
    };
    let bytes = archive.encode();
    let decoded = PqtaArchive::decode(&bytes).expect("valid pqta01");
    assert_eq!(decoded, archive);

    // Flip 1 bit in body -> must fail CRC
    let mut bad = bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 1;
    assert!(PqtaArchive::decode(&bad).is_err());

    // Zero-float matvec accuracy vs dense Q24 oracle
    let x_q15: Vec<i32> = (0..cols).map(|i| ((i as i32) * 313) - 9000).collect();
    let y_dense: Vec<i32> = (0..rows)
        .map(|r| {
            let acc: i128 = (0..cols)
                .map(|c| (w_q24[r * cols + c] as i128) * (x_q15[c] as i128))
                .sum();
            (acc >> 24) as i32
        })
        .collect();
    let y_p1 = t1.matvec_q15(&x_q15).unwrap();
    let y_p2 = t2.matvec_q15(&x_q15).unwrap();
    assert!(cosine_q15(&y_dense, &y_p2) > cosine_q15(&y_dense, &y_p1));
    assert!(cosine_q15(&y_dense, &y_p2) > 31_000);
}

#[test]
fn pq_vad_and_prosody_silence_vs_voiced_speech() {
    let mut pipe = PqAcousticPipeline::new(10);
    // 1. 40 frames (640ms) of silence -> gate stays closed
    let silence = [0_i16; FRAME_SAMPLES];
    for _ in 0..40 {
        let tick = pipe.step_frame(&silence);
        assert!(!tick.gate_open);
        assert_eq!(tick.noise.classification, NoiseClass::Silence);
    }

    // 2. Glottal pulse train at 140 Hz -> voiced pitch detected, gate opens, qt:xx emitted
    let mut phase = 0_u32;
    let mut voiced_pcm = Vec::with_capacity(FRAME_SAMPLES * 32);
    for _ in 0..(FRAME_SAMPLES * 32) {
        phase = (phase + 140) % SAMPLE_RATE_HZ;
        let flow = match phase {
            p @ 0..6400 => 2 * p,
            p @ 6400..8000 => 8 * (8000 - p),
            _ => 0,
        };
        voiced_pcm.push((flow as i32 - 3200) as i16);
    }
    let (mask, prosody) = pipe.analyze_window(&voiced_pcm);
    assert!(mask.iter().filter(|&&b| b).count() >= 25);
    assert!(prosody.pitch_hz.abs_diff(140) <= 6, "pitch={}", prosody.pitch_hz);
    assert!(prosody.emotion.hex.starts_with("qt:"));
    assert!(prosody.rms_q15 > 1000);
    let _ = (EarAnalyzer::new(), pack243_slice, unpack243_slice, snr_energy_db_x10);
}
