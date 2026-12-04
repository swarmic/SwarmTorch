use super::*;

fn tamper(bytes: &mut [u8]) {
    bytes[0] ^= 0xFF;
}

#[test]
fn signature_verification_succeeds_for_valid_keypair() {
    let seed = [1u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test payload";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    assert!(
        MessageAuth::verify(pair.public_key(), version, msg_type, seq, ts, payload, &sig).is_ok()
    );
}

#[test]
fn signature_verification_fails_for_tampered_payload() {
    let seed = [2u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test payload";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let mut bad_payload = *payload;
    tamper(&mut bad_payload);

    let result = MessageAuth::verify(
        pair.public_key(),
        version,
        msg_type,
        seq,
        ts,
        &bad_payload,
        &sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn signature_verification_fails_for_wrong_key() {
    let seed1 = [3u8; 32];
    let pair1 = KeyPair::from_seed(seed1).expect("non-zero seed");
    let auth1 = MessageAuth::new(pair1);

    let seed2 = [4u8; 32];
    let pair2 = KeyPair::from_seed(seed2).expect("non-zero seed");

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test payload";

    let sig = auth1.sign(version, msg_type, seq, ts, payload);

    let result = MessageAuth::verify(
        pair2.public_key(),
        version,
        msg_type,
        seq,
        ts,
        payload,
        &sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn signature_is_deterministic_for_fixed_seed_and_message() {
    let seed = [5u8; 32];
    let pair1 = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth1 = MessageAuth::new(pair1);

    let pair2 = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth2 = MessageAuth::new(pair2);

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"variable payload";

    let sig1 = auth1.sign(version, msg_type, seq, ts, payload);
    let sig2 = auth2.sign(version, msg_type, seq, ts, payload);

    assert_eq!(sig1.0, sig2.0);
}

#[test]
fn verification_fails_on_modified_sequence() {
    let seed = [6u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let result = MessageAuth::verify(
        pair.public_key(),
        version,
        msg_type,
        seq + 1,
        ts,
        payload,
        &sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn verification_fails_on_modified_timestamp() {
    let seed = [7u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let result = MessageAuth::verify(
        pair.public_key(),
        version,
        msg_type,
        seq,
        ts + 1,
        payload,
        &sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn verification_fails_on_modified_sender() {
    let seed = [8u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let mut wrong_public = *pair.public_key();
    tamper(&mut wrong_public);

    let result = MessageAuth::verify(&wrong_public, version, msg_type, seq, ts, payload, &sig);
    assert!(result.is_err());
}

#[test]
fn verification_fails_on_modified_message_type() {
    let seed = [9u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let result = MessageAuth::verify(
        pair.public_key(),
        version,
        msg_type + 1,
        seq,
        ts,
        payload,
        &sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn verification_fails_on_modified_version() {
    let seed = [10u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair.clone());

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";

    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let result = MessageAuth::verify(pair.public_key(), (1, 1), msg_type, seq, ts, payload, &sig);
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn verification_fails_on_invalid_public_key_bytes() {
    let seed = [11u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");
    let auth = MessageAuth::new(pair);

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";
    let sig = auth.sign(version, msg_type, seq, ts, payload);

    let invalid_key = [0xFFu8; 32];
    let result = MessageAuth::verify(&invalid_key, version, msg_type, seq, ts, payload, &sig);
    assert!(matches!(
        result,
        Err(CryptoError::InvalidPublicKey) | Err(CryptoError::VerificationFailed)
    ));
}

#[test]
fn invalid_signature_encoding_rejected() {
    let seed = [12u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");

    let version = (0, 1);
    let msg_type = 1;
    let seq = 100;
    let ts = 1234567890;
    let payload = b"test";
    let bad_sig = Signature([0xFF; 64]);

    let result = MessageAuth::verify(
        pair.public_key(),
        version,
        msg_type,
        seq,
        ts,
        payload,
        &bad_sig,
    );
    assert_eq!(result, Err(CryptoError::VerificationFailed));
}

#[test]
fn envelope_v1_and_session_handshake_bind_all_scope_fields() {
    let sender = KeyPair::from_seed([21u8; 32]).unwrap();
    let receiver = KeyPair::from_seed([22u8; 32]).unwrap();
    let auth = MessageAuth::new(sender.clone());

    let ctx = EnvelopeContextV1 {
        version: (0, 2),
        swarm_instance_id: [0xA5; 16],
        session_epoch: 3,
        round_id: 17,
        message_type: 1,
        sequence: 9,
        timestamp: 1_700_000_100,
    };
    let payload = b"scoped gradient update";
    let sig_v1 = auth.sign_v1(&ctx, payload);
    assert!(MessageAuth::verify_v1(sender.public_key(), &ctx, payload, &sig_v1).is_ok());

    // Tampering with swarm_instance_id, session_epoch, or round_id must fail verification.
    let mut wrong_swarm = ctx;
    wrong_swarm.swarm_instance_id = [0x5A; 16];
    assert_eq!(
        MessageAuth::verify_v1(sender.public_key(), &wrong_swarm, payload, &sig_v1),
        Err(CryptoError::VerificationFailed)
    );

    let mut wrong_epoch = ctx;
    wrong_epoch.session_epoch = 4;
    assert_eq!(
        MessageAuth::verify_v1(sender.public_key(), &wrong_epoch, payload, &sig_v1),
        Err(CryptoError::VerificationFailed)
    );

    // Session handshake challenge signing and verification.
    let challenge = SessionHandshakeChallenge {
        swarm_instance_id: [0xA5; 16],
        receiver_peer: receiver.peer_id(),
        sender_peer: sender.peer_id(),
        requested_epoch: 4,
        initial_sequence: 1,
        challenge_nonce: [0x77; 32],
        issued_at_secs: 1_700_000_200,
    };
    let hs_sig = auth.sign_session_handshake(&challenge);
    assert!(
        MessageAuth::verify_session_handshake(sender.public_key(), &challenge, &hs_sig).is_ok()
    );

    // Replaying with modified nonce must fail.
    let mut bad_challenge = challenge;
    bad_challenge.challenge_nonce[0] ^= 0x01;
    assert_eq!(
        MessageAuth::verify_session_handshake(sender.public_key(), &bad_challenge, &hs_sig),
        Err(CryptoError::VerificationFailed)
    );
}

#[test]
fn h01_peer_id_matches_from_public_key() {
    let seed = [42u8; 32];
    let pair = KeyPair::from_seed(seed).expect("non-zero seed");

    let via_method = pair.peer_id();
    let via_factory = PeerId::from_public_key(pair.public_key());

    assert_eq!(
        via_method, via_factory,
        "KeyPair::peer_id() must agree with PeerId::from_public_key()"
    );
    assert_ne!(
        *via_method.as_bytes(),
        *pair.public_key(),
        "PeerId must be a SHA-256 hash of the public key, not the raw key"
    );
}

#[test]
fn from_seed_rejects_zero_seed() {
    let result = KeyPair::from_seed([0u8; 32]);
    assert!(
        matches!(result, Err(CryptoError::AllZeroSeed)),
        "from_seed must reject all-zero seed"
    );
}

#[test]
fn from_seed_accepts_nonzero_seed() {
    let result = KeyPair::from_seed([1u8; 32]);
    assert!(result.is_ok());
}

#[test]
fn sqrt_f32_precision_within_1e6_relative_error() {
    let test_values: &[f32] = &[
        0.001, 0.01, 0.1, 1.0, 2.0, 4.0, 9.0, 16.0, 100.0, 1000.0, 1e6, 1e-6, 1e10, 1e-10, 1e20,
        1e-20, 1e30, 1e-30,
    ];
    for &x in test_values {
        let ours = sqrt_f32(x);
        let soft = crate::num::sqrt_f64_soft(x as f64) as f32;
        let rel_err = ((ours - soft) / soft).abs();
        assert!(
            rel_err < 1e-6,
            "sqrt_f32({}) = {} vs soft {} (relative error {})",
            x,
            ours,
            soft,
            rel_err
        );
    }
}

#[test]
fn gradient_validator_rejects_f32_norm_sq_overflow_without_nan_bypass() {
    // Regression test for F-01: two finite coordinates of 2e19 have norm_sq = 8e38 > f32::MAX
    // (~3.4028e38) and true L2 norm ~2.8284e19.
    // Casting norm_sq to f32 before sqrt previously produced +Inf -> NaN under no_std,
    // bypassing `norm > max_gradient_norm`.
    let validator = GradientValidator {
        max_coordinate_value: f32::MAX,
        max_gradient_norm: 2.5e19,
    };
    let gradients = [2e19_f32, 2e19_f32];
    let err = validator
        .validate(&gradients)
        .expect_err("norm ~2.828e19 > 2.5e19 must be rejected without NaN bypass");
    assert!(matches!(err, GradientValidationError::NormTooLarge { .. }));

    // Conversely, when max_gradient_norm = 3.0e19 (> 2.8284e19), evaluating sqrt in f64
    // avoids premature f32 overflow of norm_sq = 8e38.
    let permissive = GradientValidator {
        max_coordinate_value: f32::MAX,
        max_gradient_norm: 3.0e19,
    };
    assert!(permissive.validate(&gradients).is_ok());
}

#[test]
fn derive_session_id_v1_rejects_zero_nonce_and_matches_pinned_vector() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver = PeerId::new([0x44u8; 32]);
    let sender = PeerId::new([0x55u8; 32]);
    let epoch = 7u64;

    assert_eq!(
        derive_session_id_v1(
            &swarm_id,
            &run_id,
            &policy_digest,
            &receiver,
            &sender,
            epoch,
            &[0u8; 32]
        ),
        Err(CryptoError::VerificationFailed)
    );

    let nonce = [0x66u8; 32];
    let sid = derive_session_id_v1(
        &swarm_id,
        &run_id,
        &policy_digest,
        &receiver,
        &sender,
        epoch,
        &nonce,
    )
    .expect("non-zero nonce must derive session id");

    // Pinned SHA-256 preimage equivalence vector for cross-platform determinism (`ST-03`).
    let expected = sha256_slices(&[
        b"swarmtorch.session.id.v1",
        &swarm_id,
        &run_id,
        &policy_digest,
        receiver.as_bytes(),
        sender.as_bytes(),
        &7u64.to_le_bytes(),
        &nonce,
    ]);
    assert_eq!(sid, expected);
    assert_eq!(
        sid,
        [
            0xbf, 0x97, 0xcd, 0xfc, 0x4c, 0xfa, 0x2d, 0x6c, 0x80, 0x11, 0x37, 0xea, 0xe4, 0xef,
            0x3a, 0x3f, 0xcf, 0x12, 0xd9, 0x78, 0x28, 0x82, 0xec, 0x56, 0xbb, 0x86, 0xd1, 0x83,
            0xf6, 0x33, 0x2a, 0x95,
        ]
    );
}

#[test]
fn envelope_v2_and_handshake_v2_bind_run_policy_and_session_id() {
    let sender = KeyPair::from_seed([0x21; 32]).unwrap();
    let receiver = KeyPair::from_seed([0x22; 32]).unwrap();
    let auth = MessageAuth::new(sender.clone());

    let challenge = SessionHandshakeChallengeV2 {
        swarm_instance_id: [0xA5; 16],
        run_id: [0xB6; 16],
        policy_digest: [0xC7; 32],
        receiver_peer: receiver.peer_id(),
        sender_peer: sender.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x77; 32],
        issued_at_secs: 1_700_000_000,
    };
    let session_id = challenge.derive_session_id().unwrap();
    let hs_sig = auth.sign_session_handshake_v2(&challenge).unwrap();
    assert_eq!(
        MessageAuth::verify_session_handshake_v2(sender.public_key(), &challenge, &hs_sig),
        Ok(session_id)
    );

    let mut bad_run = challenge;
    bad_run.run_id[0] ^= 0x01;
    assert_eq!(
        MessageAuth::verify_session_handshake_v2(sender.public_key(), &bad_run, &hs_sig),
        Err(CryptoError::VerificationFailed)
    );

    let ctx = EnvelopeContextV2 {
        version: (0, 3),
        swarm_instance_id: challenge.swarm_instance_id,
        run_id: challenge.run_id,
        session_epoch: challenge.requested_epoch,
        session_id,
        round_id: 4,
        message_type: 1,
        sequence: 12,
        timestamp: 1_700_000_010,
    };
    let payload = b"v2 session-bound payload";
    let sig_v2 = auth.sign_v2(&ctx, payload);
    assert!(MessageAuth::verify_v2(sender.public_key(), &ctx, payload, &sig_v2).is_ok());

    let mut wrong_session = ctx;
    wrong_session.session_id[31] ^= 0x80;
    assert_eq!(
        MessageAuth::verify_v2(sender.public_key(), &wrong_session, payload, &sig_v2),
        Err(CryptoError::VerificationFailed)
    );

    let mut wrong_run = ctx;
    wrong_run.run_id[0] ^= 0x01;
    assert_eq!(
        MessageAuth::verify_v2(sender.public_key(), &wrong_run, payload, &sig_v2),
        Err(CryptoError::VerificationFailed)
    );
}

#[test]
fn sha256_counter_drbg_is_deterministic_domain_separated_and_bounded() {
    let seed = [0x42u8; 32];
    let domain = b"swarmtorch.test.domain.a";
    let mut a = Sha256CounterDrbgV1::new(domain, seed, 10, 2);
    let mut a2 = Sha256CounterDrbgV1::new(domain, seed, 10, 2);
    let mut diff_domain = Sha256CounterDrbgV1::new(b"swarmtorch.test.domain.b", seed, 10, 2);
    let mut diff_param_a = Sha256CounterDrbgV1::new(domain, seed, 11, 2);
    let mut diff_param_b = Sha256CounterDrbgV1::new(domain, seed, 10, 3);

    // Independent SHA-256 known-answer test across block counter = 0 and counter = 1 (16 words).
    for counter in 0u64..2 {
        let mut h = Sha256::new();
        h.update(domain);
        h.update(seed);
        h.update(10u64.to_le_bytes());
        h.update(2u64.to_le_bytes());
        h.update(counter.to_le_bytes());
        let expected_block = h.finalize();
        for chunk in expected_block.chunks_exact(4) {
            let expected_word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let wa = a.next_u32();
            assert_eq!(wa, expected_word);
            assert_eq!(wa, a2.next_u32());
            assert_ne!(wa, diff_domain.next_u32());
            assert_ne!(wa, diff_param_a.next_u32());
            assert_ne!(wa, diff_param_b.next_u32());
        }
    }

    // Verify next_u64() little-endian word composition against two next_u32() draws.
    let mut u64_drbg = Sha256CounterDrbgV1::new(domain, seed, 7, 9);
    let mut u32_drbg = Sha256CounterDrbgV1::new(domain, seed, 7, 9);
    for _ in 0..8 {
        let lo = u32_drbg.next_u32() as u64;
        let hi = u32_drbg.next_u32() as u64;
        assert_eq!(u64_drbg.next_u64(), lo | (hi << 32));
    }

    // Verify uniform_u32_inclusive(u32::MAX) consumes 1 draw with threshold == 0.
    let mut max_inc_drbg = Sha256CounterDrbgV1::new(domain, seed, 1, 1);
    let mut raw_drbg = Sha256CounterDrbgV1::new(domain, seed, 1, 1);
    for _ in 0..16 {
        assert_eq!(
            max_inc_drbg.uniform_u32_inclusive(u32::MAX),
            raw_drbg.next_u32()
        );
    }

    // Regression test for Lemire 32-bit threshold (2^32 % s, NOT 2^64 % s):
    // For bound = 2^32 - 65535 = 4_294_901_761, true threshold is 65_535 (~1.000015 draws/sample),
    // whereas buggy 2^64 % s = 4_294_836_225 spun ~32,768 draws/sample.
    let mut large_bound_drbg = Sha256CounterDrbgV1::new(domain, seed, 99, 100);
    let large_bound: u32 = 4_294_901_761;
    for _ in 0..16 {
        let v = large_bound_drbg.uniform_u32_bounded(large_bound);
        assert!(v < large_bound);
    }
    assert!(
        large_bound_drbg.counter <= 4,
        "Lemire 32-bit rejection should consume ~2 blocks (<=4) for 16 draws, consumed {} blocks",
        large_bound_drbg.counter
    );

    assert_eq!(a.uniform_u32_bounded(1), 0);
    assert_eq!(a.uniform_u32_inclusive(0), 0);
    for _ in 0..128 {
        assert!(a.uniform_u32_bounded(7) < 7);
        assert!(a.uniform_u32_inclusive(7) <= 7);
        let u = a.next_f64_unit_half_open();
        assert!(u.is_finite() && (0.0..1.0).contains(&u));
        let s = a.next_f64_signed_unit();
        assert!(s.is_finite() && (-1.0..1.0).contains(&s));
    }
}

#[test]
#[should_panic(expected = "uniform_u32_bounded requires bound >= 1")]
fn sha256_counter_drbg_rejects_zero_bound() {
    let mut drbg = Sha256CounterDrbgV1::new(b"swarmtorch.test.zero", [0x22; 32], 0, 0);
    let _ = drbg.uniform_u32_bounded(0);
}

#[test]
fn sha256_counter_drbg_lemire_bound_7_and_u128_uniformity_match_exact_arithmetic_oracle() {
    // Independent arithmetic oracle for 32-bit Lemire rejection on bound = 7:
    // 2^32 = 4_294_967_296 = 613_566_756 * 7 + 4 => exact threshold is 4 (NOT 2^64 % 7 = 2).
    let s: u64 = 7;
    let exact_threshold: u64 = (1u64 << 32) % s;
    assert_eq!(exact_threshold, 4);

    // Count exact accepted 32-bit inputs per output bucket r in 0..7 under Lemire mapping:
    // An input x in [0, 2^32) maps to output r = floor(x * 7 / 2^32) with low 32 bits l = (x * 7) mod 2^32.
    // For each bucket r, x * 7 lies in [r * 2^32, (r + 1) * 2^32), and x is accepted iff l >= threshold.
    let mut bucket_counts = [0u64; 7];
    for (r, slot) in bucket_counts.iter_mut().enumerate() {
        let low = (r as u64) * (1u64 << 32) + exact_threshold;
        let high_excl = ((r as u64) + 1) * (1u64 << 32);
        // Count integers x such that low <= 7*x < high_excl.
        let x_min = low.div_ceil(s);
        let x_max_excl = high_excl.div_ceil(s);
        *slot = x_max_excl - x_min;
    }
    assert_eq!(bucket_counts, [613_566_756; 7]);

    // Verify Sha256CounterDrbgV1::uniform_u32_bounded(7) matches the exact Lemire rejection oracle
    // word-for-word against raw next_u32() draws (including rejecting any draw where l < 4).
    let seed = [0x5A; 32];
    let domain = b"swarmtorch.test.lemire.oracle";
    let mut bounded_drbg = Sha256CounterDrbgV1::new(domain, seed, 7, 0);
    let mut raw_drbg = Sha256CounterDrbgV1::new(domain, seed, 7, 0);
    for _ in 0..256 {
        let expected = loop {
            let x = raw_drbg.next_u32() as u64;
            let m = x * s;
            if (m as u32 as u64) >= exact_threshold {
                break (m >> 32) as u32;
            }
        };
        assert_eq!(bounded_drbg.uniform_u32_bounded(7), expected);
    }

    // Verify uniform_u128_bounded exact rejection oracle against raw next_u128() draws.
    let bound_128: u128 = 7;
    let threshold_128 = bound_128.wrapping_neg() % bound_128;
    // 2^128 mod 7 = (2^3)^42 * 2^2 mod 7 = 1 * 4 = 4.
    assert_eq!(threshold_128, 4);
    let mut bounded_128 = Sha256CounterDrbgV1::new(domain, seed, 128, 7);
    let mut raw_128 = Sha256CounterDrbgV1::new(domain, seed, 128, 7);
    assert_eq!(bounded_128.uniform_u128_bounded(1), 0);
    for _ in 0..64 {
        let expected = loop {
            let x = raw_128.next_u128();
            if x >= threshold_128 {
                break x % bound_128;
            }
        };
        assert_eq!(bounded_128.uniform_u128_bounded(bound_128), expected);
    }
}

#[test]
#[should_panic(expected = "uniform_u128_bounded requires bound >= 1")]
fn sha256_counter_drbg_rejects_zero_u128_bound() {
    let mut drbg = Sha256CounterDrbgV1::new(b"swarmtorch.test.zero128", [0x22; 32], 0, 0);
    let _ = drbg.uniform_u128_bounded(0);
}

#[test]
fn sha256_counter_drbg_u128_boundaries_and_rejection_paths_match_exact_oracle() {
    let seed = [0xA5; 32];
    let domain = b"swarmtorch.test.u128.boundaries";

    // 1. Verify next_u128() little-endian composition against next_u64() and four next_u32()
    // words, both block-aligned and shifted by one u32 to exercise block-straddling reads.
    let mut u128_aligned = Sha256CounterDrbgV1::new(domain, seed, 1, 2);
    let mut u64_aligned = Sha256CounterDrbgV1::new(domain, seed, 1, 2);
    let mut u32_aligned = Sha256CounterDrbgV1::new(domain, seed, 1, 2);
    for _ in 0..8 {
        let lo64 = u64_aligned.next_u64() as u128;
        let hi64 = u64_aligned.next_u64() as u128;
        let w0 = u32_aligned.next_u32() as u128;
        let w1 = u32_aligned.next_u32() as u128;
        let w2 = u32_aligned.next_u32() as u128;
        let w3 = u32_aligned.next_u32() as u128;
        let got = u128_aligned.next_u128();
        assert_eq!(got, lo64 | (hi64 << 64));
        assert_eq!(got, w0 | (w1 << 32) | (w2 << 64) | (w3 << 96));
    }
    let _ = u128_aligned.next_u32();
    let _ = u64_aligned.next_u32();
    for _ in 0..4 {
        let expected = (u64_aligned.next_u64() as u128) | ((u64_aligned.next_u64() as u128) << 64);
        assert_eq!(u128_aligned.next_u128(), expected);
    }

    // 2. bound == 1 returns 0 without advancing DRBG state.
    let mut one_drbg = Sha256CounterDrbgV1::new(domain, seed, 2, 1);
    assert_eq!(one_drbg.uniform_u128_bounded(1), 0);
    assert_eq!(one_drbg.counter, 0);
    assert_eq!(one_drbg.offset, 32);

    // 3. Power-of-two bounds (2^k) have threshold == 0 and consume exactly 1 draw (x & (2^k - 1)).
    for shift in [1u32, 7, 32, 64, 127] {
        let bound = 1u128 << shift;
        assert_eq!(bound.wrapping_neg() % bound, 0);
        let mut bounded = Sha256CounterDrbgV1::new(domain, seed, 3, shift as u64);
        let mut raw = Sha256CounterDrbgV1::new(domain, seed, 3, shift as u64);
        for _ in 0..16 {
            assert_eq!(
                bounded.uniform_u128_bounded(bound),
                raw.next_u128() & (bound - 1)
            );
        }
        assert_eq!(bounded.counter, raw.counter);
        assert_eq!(bounded.offset, raw.offset);
    }

    // 4. bound == u128::MAX has threshold == 1: rejects x == 0, maps x == u128::MAX -> 0,
    // and preserves x in 1..=(u128::MAX - 1).
    assert_eq!(u128::MAX.wrapping_neg() % u128::MAX, 1);
    let mut max_bounded = Sha256CounterDrbgV1::new(domain, seed, 4, 0);
    let mut max_raw = Sha256CounterDrbgV1::new(domain, seed, 4, 0);
    for _ in 0..32 {
        let expected = loop {
            let x = max_raw.next_u128();
            if x >= 1 {
                break x % u128::MAX;
            }
        };
        let got = max_bounded.uniform_u128_bounded(u128::MAX);
        assert!(got < u128::MAX);
        assert_eq!(got, expected);
    }
    let mut synth_max = Sha256CounterDrbgV1::new(domain, seed, 4, 1);
    synth_max.counter = 1;
    synth_max.offset = 0;
    synth_max.block[0..16].copy_from_slice(&0u128.to_le_bytes()); // rejected (< 1)
    synth_max.block[16..32].copy_from_slice(&u128::MAX.to_le_bytes()); // accepted -> 0
    assert_eq!(synth_max.uniform_u128_bounded(u128::MAX), 0);
    assert_eq!(synth_max.offset, 32);
    assert_eq!(synth_max.counter, 1);

    synth_max.offset = 0;
    synth_max.block[0..16].copy_from_slice(&1u128.to_le_bytes());
    synth_max.block[16..32].copy_from_slice(&(u128::MAX - 1).to_le_bytes());
    assert_eq!(synth_max.uniform_u128_bounded(u128::MAX), 1);
    assert_eq!(synth_max.uniform_u128_bounded(u128::MAX), u128::MAX - 1);

    // 5. Worst-case rejection bound (2^127 + 1, threshold = 2^127 - 1, ~50% rejection rate)
    // exercises the rejection loop live and verifies exact threshold boundary (threshold - 1 rejected,
    // threshold accepted).
    let worst_bound = (1u128 << 127) + 1;
    let worst_threshold = (1u128 << 127) - 1;
    assert_eq!(worst_bound.wrapping_neg() % worst_bound, worst_threshold);
    let mut worst_bounded = Sha256CounterDrbgV1::new(domain, seed, 5, 0);
    let mut worst_raw = Sha256CounterDrbgV1::new(domain, seed, 5, 0);
    let mut rejections = 0usize;
    for _ in 0..64 {
        let expected = loop {
            let x = worst_raw.next_u128();
            if x >= worst_threshold {
                break x % worst_bound;
            }
            rejections += 1;
        };
        assert_eq!(worst_bounded.uniform_u128_bounded(worst_bound), expected);
    }
    assert!(
        rejections > 0,
        "worst-case bound 2^127 + 1 must exercise u128 rejection branch"
    );
    let mut synth_thresh = Sha256CounterDrbgV1::new(domain, seed, 5, 1);
    synth_thresh.counter = 1;
    synth_thresh.offset = 0;
    synth_thresh.block[0..16].copy_from_slice(&(worst_threshold - 1).to_le_bytes()); // rejected
    synth_thresh.block[16..32].copy_from_slice(&worst_threshold.to_le_bytes()); // accepted
    assert_eq!(
        synth_thresh.uniform_u128_bounded(worst_bound),
        worst_threshold
    );
    assert_eq!(synth_thresh.offset, 32);

    // 6. Synthetic exact Lemire bound = 7 rejection boundary on uniform_u32_bounded(7):
    // All four inputs with l = (x * 7) mod 2^32 in {0, 1, 2, 3} (including l = 2 and l = 3 that
    // the buggy 2^64 % 7 = 2 threshold would have accepted) MUST be rejected, and l = 4 accepted.
    let mut synth_lemire = Sha256CounterDrbgV1::new(domain, seed, 6, 0);
    synth_lemire.counter = 1;
    synth_lemire.offset = 0;
    let crafted_u32s: [u32; 5] = [
        0,             // 0 * 7 = 0 * 2^32 + 0  (l = 0 < 4 -> reject)
        3_067_833_783, // * 7 = 5 * 2^32 + 1    (l = 1 < 4 -> reject)
        1_840_700_270, // * 7 = 3 * 2^32 + 2    (l = 2 < 4 -> reject; buggy threshold=2 accepted!)
        613_566_757,   // * 7 = 1 * 2^32 + 3    (l = 3 < 4 -> reject; buggy threshold=2 accepted!)
        3_681_400_540, // * 7 = 6 * 2^32 + 4    (l = 4 >= 4 -> accept -> bucket 6)
    ];
    for (i, word) in crafted_u32s.iter().enumerate() {
        synth_lemire.block[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    assert_eq!(synth_lemire.uniform_u32_bounded(7), 6);
    assert_eq!(synth_lemire.offset, 20);
}

#[test]
#[should_panic(expected = "Sha256CounterDrbgV1 64-bit block counter overflow")]
fn sha256_counter_drbg_panics_instead_of_wrapping_on_counter_overflow() {
    let mut drbg = Sha256CounterDrbgV1::new(b"swarmtorch.test.overflow", [0x11; 32], 0, 0);
    drbg.counter = u64::MAX;
    let _ = drbg.next_u32();
}

#[test]
fn gradient_validator_fails_closed_on_nan_and_negative_thresholds() {
    for bad in [
        GradientValidator {
            max_gradient_norm: f32::NAN,
            max_coordinate_value: 10.0,
        },
        GradientValidator {
            max_gradient_norm: 10.0,
            max_coordinate_value: f32::NAN,
        },
        GradientValidator {
            max_gradient_norm: -1.0,
            max_coordinate_value: 10.0,
        },
        GradientValidator {
            max_gradient_norm: 10.0,
            max_coordinate_value: f32::INFINITY,
        },
    ] {
        assert_eq!(
            bad.validate(&[0.0, 0.1]),
            Err(GradientValidationError::InvalidThreshold)
        );
    }
}

fn decode_hex_bytes<const N: usize>(hex: &str) -> [u8; N] {
    assert_eq!(hex.len(), N * 2);
    let bytes = hex.as_bytes();
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        let hi = match bytes[2 * i] {
            b'0'..=b'9' => bytes[2 * i] - b'0',
            b'a'..=b'f' => bytes[2 * i] - b'a' + 10,
            _ => panic!("invalid hex digit"),
        };
        let lo = match bytes[2 * i + 1] {
            b'0'..=b'9' => bytes[2 * i + 1] - b'0',
            b'a'..=b'f' => bytes[2 * i + 1] - b'a' + 10,
            _ => panic!("invalid hex digit"),
        };
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    out
}

/// Golden pre-migration compatibility test (`ADR-0026`):
/// Every hex vector below was captured verbatim from commit `29f4b7ef` running
/// `ed25519-dalek 2.1.1` + `curve25519-dalek 4.1.3`. Under `ed25519-dalek 3.0.0` +
/// `curve25519-dalek 5.1.0`, SwarmTorch MUST derive the identical public key, `PeerId`,
/// and `session_id`, strictly verify every pre-migration signature, reproduce identical
/// deterministic RFC 8032 signature bytes, expose `Signature::to_dalek()` cleanly, and
/// reject 1-bit tampering.
#[test]
fn dalek3_verifies_and_reproduces_29f4b7ef_pre_migration_golden_vectors() {
    let expected_pk: [u8; 32] =
        decode_hex_bytes("29e5833a915a6429a4e3a7948475c338ef436eb82be89c92f059704403db9d55");
    let expected_peer_id: [u8; 32] =
        decode_hex_bytes("a1d577350a959ecd921460e0ed89bd14c1d88583028bb71b7088885da5b55105");
    let expected_session_id: [u8; 32] =
        decode_hex_bytes("45c4285a9da6cac4f281ef1553517e0c4e6bd476ffbe466d8410f88c40fe7ee9");
    let golden_sig_v0 = Signature::from_bytes(decode_hex_bytes(
        "21a190e4b3638e263a6aa3a1876a39819203f6bb9cbc66d9e605005fefa9a76665d3f528bf5ddc231bab0884c6b2b9ff930d6199b4b25adb2b6f65665a283f09",
    ));
    let golden_sig_v1 = Signature::from_bytes(decode_hex_bytes(
        "16f5f5d7d789d3dfc6c135f81497c6a98db8db5367c8b1a425e68893dedb332dc310785be58bd89cfc6827f814a47f4493454e465eedcf1ba03c222f284cf700",
    ));
    let golden_sig_v2 = Signature::from_bytes(decode_hex_bytes(
        "4025391e42a5cea83f292b9b37694f329436bd33badbc768ad9d094103610fcc46b4eb01c0fa0aaad6be3fe57f5feb8eea986ce27274928d28e194580bc9ca0c",
    ));
    let golden_sig_hs_v2 = Signature::from_bytes(decode_hex_bytes(
        "3ac3c8d3461673a10418837feee5a1918650a0c2b36a70e8725752f708b8ad9efe4df43798eb670e0848d8cc65c7678f2caf1ac88c7b48ba0ee1d2a531c4450a",
    ));

    let kp = KeyPair::from_seed([0xA5u8; 32]).expect("non-zero seed");
    assert_eq!(kp.public_key(), &expected_pk);
    assert_eq!(kp.peer_id().as_bytes(), &expected_peer_id);

    let auth = MessageAuth::new(kp.clone());
    let swarm_id = [0x11u8; 16];
    let run_id_bytes = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let payload = b"swarmtorch-29f4b7ef-pre-dalek3-golden-payload";

    // v0 envelope
    assert!(MessageAuth::verify(
        &expected_pk,
        (0, 1),
        7,
        42,
        1_700_000_000,
        payload,
        &golden_sig_v0
    )
    .is_ok());
    assert_eq!(
        auth.sign((0, 1), 7, 42, 1_700_000_000, payload),
        golden_sig_v0
    );

    // v1 envelope
    let ctx_v1 = EnvelopeContextV1 {
        version: (0, 2),
        swarm_instance_id: swarm_id,
        session_epoch: 1,
        round_id: 3,
        message_type: 7,
        sequence: 42,
        timestamp: 1_700_000_000,
    };
    assert!(MessageAuth::verify_v1(&expected_pk, &ctx_v1, payload, &golden_sig_v1).is_ok());
    assert_eq!(auth.sign_v1(&ctx_v1, payload), golden_sig_v1);

    // session handshake v2
    let recv_peer = KeyPair::from_seed([0x5Au8; 32]).unwrap().peer_id();
    let challenge_v2 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id: run_id_bytes,
        policy_digest,
        receiver_peer: recv_peer,
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 1,
        receiver_nonce: [0x77u8; 32],
        issued_at_secs: 1_700_000_000,
    };
    let session_id = challenge_v2.derive_session_id().unwrap();
    assert_eq!(session_id, expected_session_id);
    assert!(MessageAuth::verify_session_handshake_v2(
        &expected_pk,
        &challenge_v2,
        &golden_sig_hs_v2
    )
    .is_ok());
    assert_eq!(
        auth.sign_session_handshake_v2(&challenge_v2).unwrap(),
        golden_sig_hs_v2
    );

    // v2 envelope
    let ctx_v2 = EnvelopeContextV2 {
        version: (0, 3),
        swarm_instance_id: swarm_id,
        run_id: run_id_bytes,
        session_epoch: 1,
        session_id,
        round_id: 3,
        message_type: 7,
        sequence: 42,
        timestamp: 1_700_000_000,
    };
    assert!(MessageAuth::verify_v2(&expected_pk, &ctx_v2, payload, &golden_sig_v2).is_ok());
    assert_eq!(auth.sign_v2(&ctx_v2, payload), golden_sig_v2);

    // Signature::to_dalek() exposes ed25519-dalek 3.x Signature with identical bytes
    let dalek_sig: ed25519_dalek::Signature = golden_sig_v2.to_dalek().unwrap();
    assert_eq!(&dalek_sig.to_bytes(), golden_sig_v2.as_bytes());

    // Strict tamper rejection on pre-migration signatures
    let mut bad_sig_bytes = *golden_sig_v2.as_bytes();
    bad_sig_bytes[63] ^= 0x01;
    assert_eq!(
        MessageAuth::verify_v2(
            &expected_pk,
            &ctx_v2,
            payload,
            &Signature::from_bytes(bad_sig_bytes),
        ),
        Err(CryptoError::VerificationFailed)
    );
}
