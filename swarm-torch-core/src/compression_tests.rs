use super::*;
use alloc::collections::BTreeSet;
use alloc::vec;

fn topk_reference_sparse(gradients: &[f32], k_ratio: f32) -> (Vec<u32>, Vec<u8>) {
    let raw = (gradients.len() as f64) * (k_ratio as f64);
    let mut k = raw as usize;
    if (k as f64) < raw {
        k = k.saturating_add(1);
    }
    let k = k.max(1).min(gradients.len());

    let mut indexed: Vec<(usize, f32)> =
        gradients.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed.sort_by(topk_priority_cmp);
    indexed.truncate(k);
    indexed.sort_unstable_by_key(|(idx, _)| *idx);

    (
        indexed.iter().map(|(i, _)| *i as u32).collect(),
        indexed.iter().flat_map(|(_, v)| v.to_le_bytes()).collect(),
    )
}

#[test]
fn decompress_rejects_sparse_index_value_mismatch() {
    let compressed = CompressedGradient {
        method: CompressionMethod::TopK { k_ratio: 0.5 },
        shape: vec![2],
        num_elements: 2,
        data: CompressedData::Sparse {
            indices: vec![0, 1],
            values: vec![1, 0, 0, 0],
        },
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::InvalidData
    );
}

#[test]
fn decompress_sparse_returns_error_for_out_of_bounds_indices() {
    let compressed = CompressedGradient {
        method: CompressionMethod::TopK { k_ratio: 0.5 },
        shape: vec![2],
        num_elements: 2,
        data: CompressedData::Sparse {
            indices: vec![0, 99],
            values: vec![1, 0, 0, 0, 2, 0, 0, 0],
        },
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::IndexOutOfBounds
    );
}

#[test]
fn decompress_sparse_rejects_unsorted_or_duplicate_indices() {
    let dup = CompressedGradient {
        method: CompressionMethod::TopK { k_ratio: 0.5 },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Sparse {
            indices: vec![1, 1],
            values: vec![0, 0, 128, 63, 0, 0, 0, 64],
        },
    };
    assert_eq!(
        dup.decompress().unwrap_err(),
        CompressionError::UnsortedOrDuplicateIndices
    );

    let unsorted = CompressedGradient {
        method: CompressionMethod::TopK { k_ratio: 0.5 },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Sparse {
            indices: vec![2, 1],
            values: vec![0, 0, 128, 63, 0, 0, 0, 64],
        },
    };
    assert_eq!(
        unsorted.decompress().unwrap_err(),
        CompressionError::UnsortedOrDuplicateIndices
    );
}

#[test]
fn decompress_enforces_pre_allocation_limit_and_shape_product() {
    let huge = CompressedGradient {
        method: CompressionMethod::None,
        shape: vec![usize::MAX],
        num_elements: usize::MAX,
        data: CompressedData::Dense(vec![]),
    };
    assert_eq!(
        huge.decompress().unwrap_err(),
        CompressionError::ResourceLimitExceeded
    );

    let shape_mismatch = CompressedGradient {
        method: CompressionMethod::None,
        shape: vec![2, 3],
        num_elements: 4,
        data: CompressedData::Dense(vec![0; 16]),
    };
    assert_eq!(
        shape_mismatch.decompress().unwrap_err(),
        CompressionError::ShapeMismatch
    );
}

#[test]
fn compress_and_decompress_reject_non_finite_values() {
    assert_eq!(
        CompressedGradient::compress(&[1.0, f32::NAN], CompressionMethod::None).unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(
        CompressedGradient::compress(
            &[1.0, f32::INFINITY],
            CompressionMethod::TopK { k_ratio: 0.5 }
        )
        .unwrap_err(),
        CompressionError::NonFiniteValue
    );

    let mut nan_bytes = Vec::new();
    nan_bytes.extend_from_slice(&1.0f32.to_le_bytes());
    nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    let crafted = CompressedGradient {
        method: CompressionMethod::None,
        shape: vec![2],
        num_elements: 2,
        data: CompressedData::Dense(nan_bytes),
    };
    assert_eq!(
        crafted.decompress().unwrap_err(),
        CompressionError::NonFiniteValue
    );
}

#[test]
fn decompress_rejects_misaligned_dense_data() {
    let compressed = CompressedGradient {
        method: CompressionMethod::None,
        shape: vec![2],
        num_elements: 2,
        data: CompressedData::Dense(vec![1, 0, 0, 0, 2, 0, 0]),
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::InvalidData
    );
}

#[test]
fn compression_ratio_is_well_defined_for_empty_input() {
    let compressed = CompressedGradient::compress(&[], CompressionMethod::None).unwrap();
    assert_eq!(compressed.compression_ratio(), 1.0);
}

#[test]
fn try_usize_to_u32_rejects_overflow() {
    assert_eq!(try_usize_to_u32(0), Ok(0));
    assert_eq!(try_usize_to_u32(u32::MAX as usize), Ok(u32::MAX));
    assert_eq!(
        try_usize_to_u32((u32::MAX as usize) + 1),
        Err(CompressionError::IndexOverflow)
    );
}

#[test]
fn decompress_rejects_unmatched_method_data() {
    let compressed = CompressedGradient {
        method: CompressionMethod::TopK { k_ratio: 0.5 },
        shape: vec![2],
        num_elements: 2,
        data: CompressedData::Dense(vec![1, 0, 0, 0, 2, 0, 0, 0]),
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::InvalidData
    );
}

#[test]
fn compress_random_sparse_returns_unsupported() {
    let gradients = vec![1.0, 2.0, 3.0];
    let result = CompressedGradient::compress(
        &gradients,
        CompressionMethod::RandomSparse { p: 0.5, seed: 42 },
    );
    assert_eq!(result.unwrap_err(), CompressionError::UnsupportedMethod);
}

#[test]
fn compress_topk_quantized_returns_unsupported() {
    let gradients = vec![1.0, 2.0, 3.0];
    let result = CompressedGradient::compress(
        &gradients,
        CompressionMethod::TopKQuantized {
            k_ratio: 0.5,
            scale: 1.0,
        },
    );
    assert_eq!(result.unwrap_err(), CompressionError::UnsupportedMethod);
}

#[test]
fn decompress_sparse_random_sparse_returns_unsupported() {
    let compressed = CompressedGradient {
        method: CompressionMethod::RandomSparse { p: 0.5, seed: 42 },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Sparse {
            indices: vec![0, 1],
            values: vec![0, 0, 128, 63, 0, 0, 0, 64],
        },
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::UnsupportedMethod,
        "sparse data with RandomSparse method must be rejected on decompress"
    );
}

#[test]
fn decompress_sparse_topk_quantized_returns_unsupported() {
    let compressed = CompressedGradient {
        method: CompressionMethod::TopKQuantized {
            k_ratio: 0.5,
            scale: 1.0,
        },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Sparse {
            indices: vec![0, 1],
            values: vec![0, 0, 128, 63, 0, 0, 0, 64],
        },
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::UnsupportedMethod,
        "sparse data with TopKQuantized method must be rejected on decompress"
    );
}

#[test]
fn compress_quantized_rejects_zero_scale() {
    let data = vec![1.0f32; 4];
    let result = CompressedGradient::compress(&data, CompressionMethod::Quantized { scale: 0.0 });
    assert_eq!(result.unwrap_err(), CompressionError::InvalidScale);
}

#[test]
fn compress_quantized_rejects_nan_scale() {
    let data = vec![1.0f32; 4];
    let result =
        CompressedGradient::compress(&data, CompressionMethod::Quantized { scale: f32::NAN });
    assert_eq!(result.unwrap_err(), CompressionError::InvalidScale);
}

#[test]
fn compress_quantized_rejects_negative_scale() {
    let data = vec![1.0f32; 4];
    let result = CompressedGradient::compress(&data, CompressionMethod::Quantized { scale: -1.0 });
    assert_eq!(result.unwrap_err(), CompressionError::InvalidScale);
}

#[test]
fn compress_quantized_rejects_infinity_scale() {
    let data = vec![1.0f32; 4];
    let result = CompressedGradient::compress(
        &data,
        CompressionMethod::Quantized {
            scale: f32::INFINITY,
        },
    );
    assert_eq!(result.unwrap_err(), CompressionError::InvalidScale);
}

#[test]
fn compress_quantized_rejects_overflowing_scale() {
    let data = vec![1.0f32; 4];
    let result = CompressedGradient::compress(
        &data,
        CompressionMethod::Quantized {
            scale: f32::MAX * 0.5, // 128 * scale overflows f32::MAX
        },
    );
    assert_eq!(result.unwrap_err(), CompressionError::InvalidScale);
}

#[test]
fn decompress_quantized_rejects_zero_scale_crafted() {
    let compressed = CompressedGradient {
        method: CompressionMethod::Quantized { scale: 0.0 },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Dense(vec![10, 20, 30, 40]),
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::InvalidScale,
        "decompress must reject zero scale (crafted payload)"
    );
}

#[test]
fn decompress_quantized_rejects_nan_scale_crafted() {
    let compressed = CompressedGradient {
        method: CompressionMethod::Quantized { scale: f32::NAN },
        shape: vec![4],
        num_elements: 4,
        data: CompressedData::Dense(vec![10, 20, 30, 40]),
    };
    assert_eq!(
        compressed.decompress().unwrap_err(),
        CompressionError::InvalidScale,
        "decompress must reject NaN scale (crafted payload)"
    );
}

#[test]
fn topk_selection_matches_sort_semantics() {
    let gradients = vec![
        1.0, -3.0, 3.0, 0.2, -0.2, 8.0, -8.0, 5.0, -5.0, 0.0, -1.5, 1.5,
    ];
    let k_ratio = 0.25;
    let compressed =
        CompressedGradient::compress(&gradients, CompressionMethod::TopK { k_ratio }).unwrap();
    let (expected_indices, expected_values) = topk_reference_sparse(&gradients, k_ratio);

    match compressed.data {
        CompressedData::Sparse { indices, values } => {
            assert_eq!(indices, expected_indices);
            assert_eq!(values, expected_values);
        }
        _ => panic!("expected sparse data for TopK"),
    }
}

#[test]
fn topk_selection_deterministic_with_ties() {
    let gradients = vec![2.0, -2.0, 2.0, -2.0, 1.0, -1.0, 1.0, -1.0];
    let method = CompressionMethod::TopK { k_ratio: 0.5 };

    let a = CompressedGradient::compress(&gradients, method.clone()).unwrap();
    let b = CompressedGradient::compress(&gradients, method).unwrap();

    match (&a.data, &b.data) {
        (
            CompressedData::Sparse {
                indices: a_i,
                values: a_v,
            },
            CompressedData::Sparse {
                indices: b_i,
                values: b_v,
            },
        ) => {
            assert_eq!(a_i, b_i);
            assert_eq!(a_v, b_v);
            let uniq: BTreeSet<u32> = a_i.iter().copied().collect();
            assert_eq!(uniq.len(), a_i.len());
        }
        _ => panic!("expected sparse TopK outputs"),
    }
}

#[test]
fn topk_selection_matches_sort_semantics_across_shapes() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let sizes = [1usize, 2, 3, 7, 16, 33, 127];
    let ratios = [0.01f32, 0.1, 0.25, 0.5, 0.9, 1.0];

    for len in sizes {
        let mut gradients = Vec::with_capacity(len);
        for i in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((state >> 16) as u32) as f32 / (u32::MAX as f32);
            let sign = if (i & 1) == 0 { 1.0 } else { -1.0 };
            gradients.push(sign * (x - 0.5) * 10.0);
        }

        for k_ratio in ratios {
            let compressed =
                CompressedGradient::compress(&gradients, CompressionMethod::TopK { k_ratio })
                    .expect("topk compression should succeed");
            let (expected_indices, expected_values) = topk_reference_sparse(&gradients, k_ratio);
            match compressed.data {
                CompressedData::Sparse { indices, values } => {
                    assert_eq!(indices, expected_indices, "len={len} k_ratio={k_ratio}");
                    assert_eq!(values, expected_values, "len={len} k_ratio={k_ratio}");
                }
                _ => panic!("expected sparse data for TopK"),
            }
        }
    }
}

#[test]
fn classic_residual_accumulates_error_and_preserves_state_on_failure() {
    let mut ef = ClassicResidualCompressor::new(2, CompressionMethod::TopK { k_ratio: 0.5 })
        .expect("valid residual compressor");

    // Step 1: [10.0, 4.0] -> Top-1 selects index 0 (10.0), residual becomes [0.0, 4.0].
    let c1 = ef.compress_step(&[10.0, 4.0]).unwrap();
    assert_eq!(c1.decompress().unwrap(), vec![10.0, 0.0]);
    assert_eq!(ef.residual(), &[0.0, 4.0]);

    // Non-finite input must fail without mutating residual [0.0, 4.0].
    assert_eq!(
        ef.compress_step(&[f32::NAN, 1.0]).unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(ef.residual(), &[0.0, 4.0]);

    // Step 2: [1.0, 4.0] + residual [0.0, 4.0] = [1.0, 8.0] -> Top-1 selects index 1 (8.0),
    // residual becomes [1.0, 0.0].
    let c2 = ef.compress_step(&[1.0, 4.0]).unwrap();
    assert_eq!(c2.decompress().unwrap(), vec![0.0, 8.0]);
    assert_eq!(ef.residual(), &[1.0, 0.0]);
}

#[test]
fn ef21_sender_and_receiver_stay_synchronized_and_reject_dropped_step() {
    let mut sender = Ef21SenderState::new(3, CompressionMethod::TopK { k_ratio: 0.34 }).unwrap();
    let mut receiver = Ef21ReceiverState::new(3).unwrap();

    let (seq0, delta0) = sender.step(&[6.0, 2.0, 1.0]).unwrap();
    assert_eq!(seq0, 0);
    let rec0 = receiver.apply_step(seq0, &delta0).unwrap();
    assert_eq!(rec0, sender.estimate());

    let (seq1, delta1) = sender.step(&[6.0, 5.0, 1.0]).unwrap();
    assert_eq!(seq1, 1);

    // Out-of-order / dropped packet (passing sequence 2 when receiver expects 1) must fail closed.
    assert_eq!(
        receiver.apply_step(2, &delta1).unwrap_err(),
        CompressionError::InvalidData
    );
    assert_eq!(receiver.expected_sequence(), 1);

    // Applying the expected sequence 1 succeeds and restores exact sender/receiver agreement.
    let rec1 = receiver.apply_step(seq1, &delta1).unwrap();
    assert_eq!(rec1, sender.estimate());
}

#[test]
fn sample_shared_indices_v1_is_o_k_space_strictly_ascending_and_unbiased() {
    let seed = [0x7Au8; 32];
    // Test at max allowed dimension d = 16,777,216 with k = 64:
    // Floyd's algorithm allocates only a 64-entry BTreeSet rather than a 64 MiB Vec<u32>.
    let d_large = DEFAULT_MAX_COMPRESSION_ELEMENTS;
    let k_small = 64usize;
    let idx_a = sample_shared_indices_v1(d_large, k_small, &seed).unwrap();
    let idx_b = sample_shared_indices_v1(d_large, k_small, &seed).unwrap();
    assert_eq!(idx_a.len(), k_small);
    assert_eq!(idx_a, idx_b);
    for w in idx_a.windows(2) {
        assert!(
            w[0] < w[1],
            "indices must be strictly ascending without duplicates"
        );
    }
    assert!(idx_a.iter().all(|&i| (i as usize) < d_large));

    // Uniform coverage check across d = 16, k = 4 over 800 distinct seeds.
    let mut counts = [0usize; 16];
    for s in 0..800u32 {
        let mut seed_s = [0u8; 32];
        seed_s[..4].copy_from_slice(&s.to_le_bytes());
        let subset = sample_shared_indices_v1(16, 4, &seed_s).unwrap();
        assert_eq!(subset.len(), 4);
        for idx in subset {
            counts[idx as usize] += 1;
        }
    }
    // Expected count per coordinate is 800 * (4 / 16) = 200.
    for &c in &counts {
        assert!(
            (150..=250).contains(&c),
            "coordinate selection count {c} outside uniform window [150, 250]"
        );
    }
}

#[test]
fn pre_seed_merkle_commitment_and_residual_compressor_prevent_adaptive_tampering() {
    let mut comp = SharedSeedResidualCompressor::new(10, 3).unwrap();
    let g1 = [1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -0.0];

    let (u1, comm1) = comp.prepare_pre_seed_vector(&g1).unwrap();
    // Canonicalization check: -0.0 and +0.0 produce identical Merkle root.
    let mut g1_pos_zero = g1;
    g1_pos_zero[9] = 0.0;
    let comm1_pos = PreSeedVectorCommitmentV1::commit(&g1_pos_zero).unwrap();
    assert_eq!(comm1.merkle_root, comm1_pos.merkle_root);

    let seed1 = [0x11u8; 32];
    let (payload1, openings1) = comp.finalize_with_seed(&u1, &comm1, seed1).unwrap();
    assert!(verify_shared_seed_openings_v1(&comm1, &payload1, &openings1).is_ok());

    // Residual + decompressed payload must reconstruct u1 exactly.
    let decompressed1 = payload1.decompress().unwrap();
    for i in 0..10 {
        let reconstructed = decompressed1[i] + comp.residual()[i];
        assert!((reconstructed - u1[i]).abs() < 1e-6);
    }

    // Tampering with a proof index, raw_value, or sibling hash must fail closed.
    let mut bad_openings = openings1.clone();
    bad_openings.proofs[0].raw_value += 0.01;
    assert_eq!(
        verify_shared_seed_openings_v1(&comm1, &payload1, &bad_openings).unwrap_err(),
        CompressionError::CommitmentVerificationFailed
    );

    let mut bad_sibling = openings1.clone();
    bad_sibling.proofs[0].siblings[0][0] ^= 0x01;
    assert_eq!(
        verify_shared_seed_openings_v1(&comm1, &payload1, &bad_sibling).unwrap_err(),
        CompressionError::CommitmentVerificationFailed
    );
}

#[test]
fn sparse_round_context_verifier_and_bandwidth_report_enforce_common_support() {
    use crate::traits::PeerId;
    let p1 = PeerId::new([1u8; 32]);
    let p2 = PeerId::new([2u8; 32]);
    let roster = [p1, p2].into_iter().collect();

    let ctx = SparseRoundContextV1 {
        swarm_instance_id: [0x10; 16],
        run_id: [0x20; 16],
        round_id: 7,
        base_checkpoint_digest: [0x30; 32],
        frozen_roster: roster,
        original_len: 10,
        sparsity_k: 4,
        scaling: SharedSeedScalingProfile::UnscaledProjectionV1,
        sampler_version: SHARED_SEED_SAMPLER_VERSION_V1,
    };
    let ctx_digest = ctx.context_digest().unwrap();

    let u1 = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let u2 = [
        -1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, -10.0,
    ];
    let c1 = PreSeedVectorCommitmentV1::commit(&u1).unwrap();
    let c2 = PreSeedVectorCommitmentV1::commit(&u2).unwrap();

    // Order-invariant transcript root over sorted PeerIds
    let root_a = compute_commitments_root_v1(&ctx_digest, &[(p1, c1), (p2, c2)]).unwrap();
    let root_b = compute_commitments_root_v1(&ctx_digest, &[(p2, c2), (p1, c1)]).unwrap();
    assert_eq!(root_a, root_b);
    assert_eq!(
        compute_commitments_root_v1(&ctx_digest, &[(p1, c1), (p1, c1)]).unwrap_err(),
        CompressionError::InvalidData
    );

    let beacon = [0x99u8; 32];
    let shared_seed = derive_context_bound_round_seed_v1(&ctx_digest, &root_a, &beacon);
    let verifier = SharedSeedCoordinateVerifier::try_new(ctx, root_a, shared_seed).unwrap();

    let (payload1, openings1) = c1
        .open_for_seed(
            &u1,
            4,
            shared_seed,
            SharedSeedScalingProfile::UnscaledProjectionV1,
        )
        .unwrap();
    let msg1 = SharedSeedOpeningMessageV1 {
        context_digest: ctx_digest,
        commitments_root: root_a,
        shared_round_seed: shared_seed,
        payload: payload1,
        openings: openings1.clone(),
    };
    assert!(verifier.verify_opening_message(&c1, &msg1).is_ok());

    // Per-sender seed divergence must fail closed.
    let rogue_seed = [0xAAu8; 32];
    let (rogue_payload, rogue_openings) = c2
        .open_for_seed(
            &u2,
            4,
            rogue_seed,
            SharedSeedScalingProfile::UnscaledProjectionV1,
        )
        .unwrap();
    let rogue_msg = SharedSeedOpeningMessageV1 {
        context_digest: ctx_digest,
        commitments_root: root_a,
        shared_round_seed: rogue_seed,
        payload: rogue_payload,
        openings: rogue_openings,
    };
    assert_eq!(
        verifier
            .verify_opening_message(&c2, &rogue_msg)
            .unwrap_err(),
        CompressionError::CommitmentVerificationFailed
    );

    // Honest bandwidth reporting accounts for Merkle proof overhead + framing alongside 4*k values.
    let p1_bytes = SharedSeedCommitmentMessageV1 {
        context_digest: ctx_digest,
        commitment: c1,
    }
    .to_bytes()
    .unwrap();
    let p2_bytes = msg1.to_bytes().unwrap();
    let mut report = SharedSeedBandwidthReportV1::new(10, 4);
    report.record_peer_delivery(p1_bytes.len(), p2_bytes.len(), &openings1);
    assert_eq!(report.peer_count, 1);
    assert_eq!(report.raw_dense_bytes_total, 40);
    assert_eq!(report.projected_values_bytes_total, 16);
    assert!(report.merkle_proof_bytes_total > report.projected_values_bytes_total);
    assert_eq!(
        report.projected_values_bytes_total
            + report.merkle_proof_bytes_total
            + report.envelope_and_framing_bytes_total,
        report.total_two_phase_wire_bytes
    );
}

#[test]
fn wave17b3b_classic_residual_atomic_on_error_and_single_build_commit_and_open() {
    let mut comp =
        ClassicResidualCompressor::new(4, CompressionMethod::TopK { k_ratio: 0.5 }).unwrap();
    let _ = comp.compress_step(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let snapshot = comp.residual().to_vec();
    assert_eq!(
        comp.compress_step(&[1.0, f32::NAN, 1.0, 1.0]).unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(comp.residual(), snapshot.as_slice());

    let vec = alloc::vec![0.25f32, -0.5, 1.5, -2.0, 0.75, 0.0, -1.25, 3.0];
    let seed = [0x42u8; 32];
    let (c1, p1, o1) = PreSeedVectorCommitmentV1::commit_and_open(
        &vec,
        3,
        seed,
        SharedSeedScalingProfile::UnscaledProjectionV1,
    )
    .unwrap();
    let c2 = PreSeedVectorCommitmentV1::commit(&vec).unwrap();
    let (p2, o2) = c2
        .open_for_seed(
            &vec,
            3,
            seed,
            SharedSeedScalingProfile::UnscaledProjectionV1,
        )
        .unwrap();
    assert_eq!(c1, c2);
    assert_eq!(p1, p2);
    assert_eq!(o1, o2);
    assert!(verify_shared_seed_openings_v1(&c1, &p1, &o1).is_ok());

    // Verify `SharedSeedResidualCompressor::finalize_with_seed` rejects non-finite `pre_seed_u`
    // without mutating internal residual state (`L-1` / `M-05`).
    let mut ss_comp = SharedSeedResidualCompressor::new(4, 2).unwrap();
    let (pre_seed_u, comm_ss) = ss_comp
        .prepare_pre_seed_vector(&[1.0, 2.0, 3.0, 4.0])
        .unwrap();
    let ss_res_before = ss_comp.residual().to_vec();
    let mut bad_u = pre_seed_u;
    bad_u[1] = f32::INFINITY;
    assert_eq!(
        ss_comp
            .finalize_with_seed(&bad_u, &comm_ss, seed)
            .unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(ss_comp.residual(), ss_res_before.as_slice());

    // Exercise `ClassicResidualCompressor` atomic residual preservation on non-finite overflow
    // (`u = g + r` overflows `f32::MAX` after a non-zero quantized residual accumulates) and `NaN`.
    let mut q_comp =
        ClassicResidualCompressor::new(2, CompressionMethod::Quantized { scale: 2.0e36 }).unwrap();
    let _ = q_comp.compress_step(&[1.5e36, -1.5e36]).unwrap();
    let q_snapshot = q_comp.residual().to_vec();
    assert_eq!(q_snapshot, vec![1.5e36, -1.5e36]);
    assert_eq!(
        q_comp.compress_step(&[f32::MAX, -f32::MAX]).unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(q_comp.residual(), q_snapshot.as_slice());
    assert_eq!(
        q_comp.compress_step(&[f32::NAN, 0.0]).unwrap_err(),
        CompressionError::NonFiniteValue
    );
    assert_eq!(q_comp.residual(), q_snapshot.as_slice());
}
