use super::*;
use crate::crypto::{KeyPair, MessageAuth, SessionHandshakeChallenge, SessionHandshakeChallengeV2};
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

fn make_peer(id: u8) -> PeerId {
    PeerId::new([id; 32])
}

fn new_genesis_guard() -> ReplayProtection {
    ReplayProtection::new().with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap)
}

#[test]
fn validate_accepts_first_message_from_peer_under_genesis_bootstrap() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    assert!(guard.validate(&peer, 1, now, now).is_ok());
}

#[test]
fn try_with_config_rejects_zero_capacity() {
    let result = ReplayProtection::try_with_config(0, 60);
    assert!(matches!(result, Err(ReplayConfigError::ZeroCapacity)));
}

#[test]
fn try_with_config_accepts_valid_capacity() {
    let result = ReplayProtection::try_with_config(32, 60);
    assert!(result.is_ok());
}

#[test]
fn validate_accepts_monotonic_sequence() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    assert!(guard.validate(&peer, 1, now, now).is_ok());
    assert!(guard.validate(&peer, 2, now, now).is_ok());
    assert!(guard.validate(&peer, 3, now, now).is_ok());
    assert!(guard.validate(&peer, 100, now, now).is_ok());
}

#[test]
fn validate_rejects_duplicate_sequence() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    assert!(guard.validate(&peer, 1, now, now).is_ok());

    let result = guard.validate(&peer, 1, now, now);
    assert_eq!(result, Err(ReplayError::Replay { peer, seq: 1 }));
}

#[test]
fn validate_rejects_retrograde_sequence() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    assert!(guard.validate(&peer, 100, now, now).is_ok());

    let result = guard.validate(&peer, 50, now, now);
    assert_eq!(
        result,
        Err(ReplayError::TooOld {
            peer,
            seq: 50,
            last_seen: 100,
        })
    );
}

#[test]
fn validate_accepts_out_of_order_within_window() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    assert!(guard.validate(&peer, 20, now, now).is_ok());
    assert!(guard.validate(&peer, 10, now, now).is_ok());
    assert!(guard.validate(&peer, 5, now, now).is_ok());
}

#[test]
fn sequence_window_check_no_overflow_at_u64_max() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(42);
    let now = 1000;

    let near_max = u64::MAX - 5;
    assert!(guard.validate(&peer, near_max, now, now).is_ok());
    assert!(guard.validate(&peer, u64::MAX - 3, now, now).is_ok());
    assert!(guard.validate(&peer, u64::MAX, now, now).is_ok());

    let old_seq = near_max.saturating_sub(20);
    let result = guard.validate(&peer, old_seq, now, now);
    assert!(matches!(result, Err(ReplayError::TooOld { .. })));
}

#[test]
fn validate_rejects_timestamp_too_old() {
    let guard = ReplayProtection::try_with_config(100, 60).unwrap();
    let now = 1000;
    let old_ts = now - 100;

    let result = guard.check_timestamp_only(old_ts, now);
    assert_eq!(
        result,
        Err(ReplayError::Expired {
            ts: old_ts,
            now,
            window: 60,
        })
    );
}

#[test]
fn validate_rejects_timestamp_too_new() {
    let guard = ReplayProtection::try_with_config(100, 60).unwrap();
    let now = 1000;
    let future_ts = now + 100;

    let result = guard.check_timestamp_only(future_ts, now);
    assert_eq!(
        result,
        Err(ReplayError::Expired {
            ts: future_ts,
            now,
            window: 60,
        })
    );
}

#[test]
fn validate_accepts_timestamp_within_skew_window() {
    let guard = ReplayProtection::try_with_config(100, 60).unwrap();
    let now = 1000;

    assert!(guard.check_timestamp_only(now - 50, now).is_ok());
    assert!(guard.check_timestamp_only(now, now).is_ok());
    assert!(guard.check_timestamp_only(now + 50, now).is_ok());
    assert!(guard.check_timestamp_only(now - 60, now).is_ok());
    assert!(guard.check_timestamp_only(now + 60, now).is_ok());
}

#[test]
fn expiry_indexed_reclamation_prevents_in_window_eviction_and_reclaims_after_window() {
    let mut guard = ReplayProtection::try_with_config(10, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let now = 1000;

    // Fill cache with 10 peers at t = 1000 (expires_at = 1060).
    for i in 1..=10 {
        let peer = make_peer(i);
        assert!(guard.validate(&peer, 1, now, now).is_ok());
    }
    assert_eq!(guard.cache_size(), 10);

    // 11th peer while all 10 peers are still active in-window MUST NOT evict peer_1!
    let peer_11 = make_peer(11);
    assert_eq!(
        guard.validate(&peer_11, 1, now, now),
        Err(ReplayError::CacheFull { capacity: 10 })
    );
    assert_eq!(guard.cache_size(), 10);

    // Peer 1 is still protected against in-window replay at t = 1000!
    let peer_1 = make_peer(1);
    assert_eq!(
        guard.validate(&peer_1, 1, now, now),
        Err(ReplayError::Replay {
            peer: peer_1,
            seq: 1
        })
    );

    // Once current_time advances past t_max + A (1061 > 1000 + 60), expired records are reclaimed.
    let after_window = 1061;
    assert!(guard
        .validate(&peer_11, 1, after_window, after_window)
        .is_ok());
    assert_eq!(guard.cache_size(), 1);

    // Replaying peer_1's old message (ts = 1000) at now = 1061 fails the stateless timestamp check!
    assert_eq!(
        guard.validate(&peer_1, 1, now, after_window),
        Err(ReplayError::Expired {
            ts: now,
            now: after_window,
            window: 60
        })
    );
}

#[test]
fn cohort_allowlist_rejects_unauthorized_peer_without_state_mutation() {
    let peer_allowed = make_peer(1);
    let peer_blocked = make_peer(2);
    let allowlist = CohortAllowlist::from_peers([peer_allowed]);
    let mut guard = new_genesis_guard().with_cohort_allowlist(allowlist);

    assert!(guard.validate(&peer_allowed, 1, 1000, 1000).is_ok());
    assert_eq!(guard.cache_size(), 1);

    assert_eq!(
        guard.validate(&peer_blocked, 1, 1000, 1000),
        Err(ReplayError::UnauthorizedPeer { peer: peer_blocked })
    );
    assert_eq!(guard.cache_size(), 1);
}

#[test]
fn epoch_recovery_requires_signed_receiver_challenge_handshake() {
    let swarm_id = [0x11u8; 16];
    let sender_kp = KeyPair::from_seed([31u8; 32]).unwrap();
    let receiver_kp = KeyPair::from_seed([32u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();
    let mut guard = new_genesis_guard();
    let now = 2000;

    // Epoch 1 established at seq = 10.
    let key_e1 = ReplayRecordKey::new(swarm_id, sender_peer, 1);
    assert!(guard.validate_scoped(&key_e1, 10, now, now).is_ok());

    // Sender crashes and attempts to jump to epoch 2 at seq = 1 without handshake -> RecoveryRequired.
    let key_e2 = ReplayRecordKey::new(swarm_id, sender_peer, 2);
    assert_eq!(
        guard.validate_scoped(&key_e2, 1, now, now),
        Err(ReplayError::RecoveryRequired {
            peer: sender_peer,
            current_epoch: 1,
            requested_epoch: 2,
        })
    );

    // Receiver issues a 256-bit challenge nonce for epoch 2.
    let challenge = SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 2,
        initial_sequence: 1,
        challenge_nonce: [0x99; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge(challenge).unwrap();

    // Sender signs the challenge under swarmtorch.session.handshake.v1.
    let sig = sender_auth.sign_session_handshake(&challenge);
    let recovered_key = guard
        .complete_recovery_handshake(swarm_id, sender_kp.public_key(), &sig, now)
        .unwrap();
    assert_eq!(recovered_key, key_e2);

    // Replaying the same handshake signature fails because the challenge was consumed.
    assert_eq!(
        guard.complete_recovery_handshake(swarm_id, sender_kp.public_key(), &sig, now),
        Err(ReplayError::HandshakeVerificationFailed)
    );

    // Stale epoch 1 is now rejected as StaleSessionEpoch, while epoch 2 seq = 2 succeeds!
    assert_eq!(
        guard.validate_scoped(&key_e1, 11, now, now),
        Err(ReplayError::StaleSessionEpoch {
            peer: sender_peer,
            current_epoch: 2,
            received_epoch: 1,
        })
    );
    assert!(guard.validate_scoped(&key_e2, 2, now, now).is_ok());
}

#[test]
fn peer_state_isolation() {
    let mut guard = new_genesis_guard();
    let peer_a = make_peer(1);
    let peer_b = make_peer(2);
    let now = 1000;

    assert!(guard.validate(&peer_a, 10, now, now).is_ok());
    assert!(guard.validate(&peer_b, 5, now, now).is_ok());

    assert!(guard.validate(&peer_a, 10, now, now).is_err());
    assert!(guard.validate(&peer_b, 10, now, now).is_ok());
}

#[test]
fn sequence_window_prunes_correctly() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);
    let now = 1000;

    for seq in 1..=20 {
        assert!(guard.validate(&peer, seq, now, now).is_ok());
    }

    assert!(guard.validate(&peer, 100, now, now).is_ok());

    let result = guard.validate(&peer, 50, now, now);
    assert_eq!(
        result,
        Err(ReplayError::TooOld {
            peer,
            seq: 50,
            last_seen: 100,
        })
    );
}

#[test]
fn deterministic_btreeset_ordering() {
    let mut state = PeerReplayState::new(1, 1000, DEFAULT_MAX_CLOCK_SKEW_SECS);
    let peer = make_peer(1);

    assert!(state
        .validate_and_update(5, peer, DEFAULT_SEQUENCE_TOLERANCE_WINDOW)
        .is_ok());
    assert!(state
        .validate_and_update(3, peer, DEFAULT_SEQUENCE_TOLERANCE_WINDOW)
        .is_ok());
    assert!(state
        .validate_and_update(4, peer, DEFAULT_SEQUENCE_TOLERANCE_WINDOW)
        .is_ok());
    assert!(state
        .validate_and_update(2, peer, DEFAULT_SEQUENCE_TOLERANCE_WINDOW)
        .is_ok());

    let sequences: Vec<u64> = state.recent_sequences.iter().copied().collect();
    assert_eq!(sequences, vec![1, 2, 3, 4, 5]);
}

#[test]
fn check_timestamp_only_does_not_mutate_state() {
    let guard = ReplayProtection::new();
    let now = 1000;

    assert!(guard.check_timestamp_only(now, now).is_ok());
    assert!(guard.check_timestamp_only(now, now).is_ok());
    assert!(guard.check_timestamp_only(now - 30, now).is_ok());
    assert_eq!(guard.cache_size(), 0);
}

#[test]
fn validate_sequence_mutates_state() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(1);

    assert!(guard.validate_sequence(&peer, 1).is_ok());
    assert_eq!(guard.cache_size(), 1);

    assert!(guard.validate_sequence(&peer, 1).is_err());
}

#[test]
fn display_error_formats_correctly() {
    let peer = make_peer(1);

    let expired = ReplayError::Expired {
        ts: 900,
        now: 1000,
        window: 60,
    };
    assert_eq!(
        format!("{}", expired),
        "timestamp expired: ts=900, now=1000, window=60s"
    );

    let replay = ReplayError::Replay { peer, seq: 42 };
    assert!(format!("{}", replay).contains("replay detected"));
    assert!(format!("{}", replay).contains("seq=42"));

    let too_old = ReplayError::TooOld {
        peer,
        seq: 10,
        last_seen: 100,
    };
    assert!(format!("{}", too_old).contains("sequence too old"));
    assert!(format!("{}", too_old).contains("seq=10"));
    assert!(format!("{}", too_old).contains("last_seen=100"));
}

#[test]
fn c01_boundary_sequence_rejected_on_second_submission() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(99);
    let now = 1000;

    let n: u64 = 100;
    assert!(guard.validate(&peer, n, now, now).is_ok());

    let boundary_seq = n - DEFAULT_SEQUENCE_TOLERANCE_WINDOW as u64;

    let result = guard.validate(&peer, boundary_seq, now, now);
    assert_eq!(
        result,
        Err(ReplayError::TooOld {
            peer,
            seq: boundary_seq,
            last_seen: n,
        }),
        "boundary sequence must be rejected as TooOld"
    );
}

#[test]
fn c01_sequence_inside_window_still_accepted() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(98);
    let now = 1000;

    let n: u64 = 100;
    assert!(guard.validate(&peer, n, now, now).is_ok());

    let inside_seq = n - DEFAULT_SEQUENCE_TOLERANCE_WINDOW as u64 + 1;
    assert!(
        guard.validate(&peer, inside_seq, now, now).is_ok(),
        "sequence one inside the window must be accepted"
    );

    let result = guard.validate(&peer, inside_seq, now, now);
    assert_eq!(
        result,
        Err(ReplayError::Replay {
            peer,
            seq: inside_seq,
        }),
        "duplicate of accepted sequence must be Replay"
    );
}

#[test]
fn configurable_tolerance_window_smaller_rejects_further_out_of_order() {
    let mut guard = ReplayProtection::try_with_tolerance_window(100, 60, 4)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let peer = make_peer(200);
    let now = 1000;

    assert!(guard.validate(&peer, 50, now, now).is_ok());
    assert!(guard.validate(&peer, 47, now, now).is_ok());

    let result = guard.validate(&peer, 45, now, now);
    assert_eq!(
        result,
        Err(ReplayError::TooOld {
            peer,
            seq: 45,
            last_seen: 50,
        })
    );
}

#[test]
fn configurable_tolerance_window_zero_enforces_strict_monotonic() {
    let mut guard = ReplayProtection::try_with_tolerance_window(100, 60, 0)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let peer = make_peer(201);
    let now = 1000;

    assert!(guard.validate(&peer, 10, now, now).is_ok());

    let result = guard.validate(&peer, 10, now, now);
    assert!(
        result.is_err(),
        "duplicate at zero tolerance must be rejected"
    );

    let result = guard.validate(&peer, 9, now, now);
    assert_eq!(
        result,
        Err(ReplayError::TooOld {
            peer,
            seq: 9,
            last_seen: 10,
        })
    );

    assert!(guard.validate(&peer, 11, now, now).is_ok());
}

#[test]
fn tolerance_window_too_large_rejected() {
    let result = ReplayProtection::try_with_tolerance_window(100, 60, 257);
    assert_eq!(
        result.unwrap_err(),
        ReplayConfigError::ToleranceWindowTooLarge {
            window: 257,
            max: MAX_SEQUENCE_TOLERANCE_WINDOW,
        }
    );

    assert!(ReplayProtection::try_with_tolerance_window(100, 60, 256).is_ok());
}

#[test]
fn default_startup_policy_requires_session_handshake_before_delivery() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let sender_kp = KeyPair::from_seed([41u8; 32]).unwrap();
    let receiver_kp = KeyPair::from_seed([42u8; 32]).unwrap();
    let sender_peer = sender_kp.peer_id();
    let mut guard = ReplayProtection::new();
    assert_eq!(
        guard.startup_policy(),
        ReplayStartupPolicyV1::RequireSessionHandshake
    );

    let now = 2_000;
    let fake_sid = [0x99u8; 32];
    let v1_key = ReplayRecordKey::new(swarm_id, sender_peer, 1);
    assert_eq!(
        guard.validate_scoped(&v1_key, 1, now, now),
        Err(ReplayError::RecoveryRequired {
            peer: sender_peer,
            current_epoch: 0,
            requested_epoch: 1,
        })
    );

    let v2_key_unestablished = ReplayRecordKeyV2::new(swarm_id, run_id, sender_peer, 1, fake_sid);
    assert_eq!(
        guard.validate_session_v2_at(&v2_key_unestablished, 1, now, now),
        Err(ReplayError::RecoveryRequired {
            peer: sender_peer,
            current_epoch: 0,
            requested_epoch: 1,
        })
    );

    // Register & complete v2 handshake -> peer is now admitted for its bound session_id only.
    let challenge = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x55u8; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge_v2(challenge).unwrap();
    let hs_sig = MessageAuth::new(sender_kp.clone())
        .sign_session_handshake_v2(&challenge)
        .unwrap();
    let active_key = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &hs_sig, now)
        .unwrap();

    assert_eq!(
        guard.validate_session_v2_at(&v2_key_unestablished, 1, now, now),
        Err(ReplayError::SessionIdMismatch { peer: sender_peer })
    );
    assert!(guard
        .validate_session_v2_at(&active_key, 1, now, now)
        .is_ok());
}

#[test]
fn crash_restart_invalidates_prior_session_id_even_within_same_wall_clock_second() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let sender_kp = KeyPair::from_seed([43u8; 32]).unwrap();
    let receiver_kp = KeyPair::from_seed([44u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();
    let now = 5_000;

    let mut pre_crash_guard = ReplayProtection::new();
    let challenge_1 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0xAAu8; 32],
        issued_at_secs: now,
    };
    pre_crash_guard
        .register_recovery_challenge_v2(challenge_1)
        .unwrap();
    let sig_1 = sender_auth.sign_session_handshake_v2(&challenge_1).unwrap();
    let key_1 = pre_crash_guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig_1, now)
        .unwrap();
    assert!(pre_crash_guard
        .validate_session_v2_at(&key_1, 1, now, now)
        .is_ok());

    // Process crashes and restarts in the SAME wall-clock second (`now = 5_000`) with empty replay state.
    let mut restarted_guard = ReplayProtection::new().with_timestamp_floor(now);
    assert_eq!(
        restarted_guard.validate_session_v2_at(&key_1, 1, now, now),
        Err(ReplayError::RecoveryRequired {
            peer: sender_peer,
            current_epoch: 0,
            requested_epoch: 1,
        })
    );

    // Receiver issues a fresh 256-bit nonce (`0xBB`) even at same epoch=1 and same second `now = 5_000`.
    let challenge_2 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0xBBu8; 32],
        issued_at_secs: now,
    };
    restarted_guard
        .register_recovery_challenge_v2(challenge_2)
        .unwrap();
    let sig_2 = sender_auth.sign_session_handshake_v2(&challenge_2).unwrap();
    let key_2 = restarted_guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig_2, now)
        .unwrap();
    assert_ne!(key_1.session_id, key_2.session_id);

    // Pre-crash captured delivery carrying old `session_id` MUST still fail closed at same wall-clock second.
    assert_eq!(
        restarted_guard.validate_session_v2_at(&key_1, 1, now, now),
        Err(ReplayError::SessionIdMismatch { peer: sender_peer })
    );
    assert!(restarted_guard
        .validate_session_v2_at(&key_2, 1, now, now)
        .is_ok());
}

#[test]
fn atomic_handshake_preserves_challenge_and_prior_epoch_on_cache_full_or_bad_sig() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([50u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([51u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([52u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([53u8; 32]).unwrap();
    let mut guard = ReplayProtection::try_with_config(2, 60).unwrap();

    // Fill cache to capacity=2 at t=1000 (`expires_at=1060`).
    for (idx, kp) in [&kp1, &kp2].iter().enumerate() {
        let ch = SessionHandshakeChallengeV2 {
            swarm_instance_id: swarm_id,
            run_id,
            policy_digest,
            receiver_peer: receiver_kp.peer_id(),
            sender_peer: kp.peer_id(),
            requested_epoch: 1,
            initial_sequence: 0,
            receiver_nonce: [(idx as u8) + 1; 32],
            issued_at_secs: 1000,
        };
        guard.register_recovery_challenge_v2(ch).unwrap();
        let sig = MessageAuth::new((*kp).clone())
            .sign_session_handshake_v2(&ch)
            .unwrap();
        guard
            .complete_recovery_handshake_v2(swarm_id, run_id, kp.public_key(), &sig, 1000)
            .unwrap();
    }
    assert_eq!(guard.cache_size(), 2);

    // New peer 3 registers challenge at t=1050; completion at t=1050 MUST fail closed with CacheFull
    // AND preserve pending challenge without mutating peers 1 & 2.
    let ch3 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp3.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x77u8; 32],
        issued_at_secs: 1050,
    };
    guard.register_recovery_challenge_v2(ch3).unwrap();
    let sig3 = MessageAuth::new(kp3.clone())
        .sign_session_handshake_v2(&ch3)
        .unwrap();
    assert_eq!(
        guard.complete_recovery_handshake_v2(swarm_id, run_id, kp3.public_key(), &sig3, 1050),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
    assert_eq!(guard.pending_challenge_count(), 1);
    assert_eq!(guard.cache_size(), 2);

    // Existing peer 1 rotating epoch 1->2 while full MUST preserve prior epoch if signature is wrong...
    let ch1_rot = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp1.peer_id(),
        requested_epoch: 2,
        initial_sequence: 0,
        receiver_nonce: [0x88u8; 32],
        issued_at_secs: 1050,
    };
    guard.register_recovery_challenge_v2(ch1_rot).unwrap();
    let wrong_sig = MessageAuth::new(kp2.clone())
        .sign_session_handshake_v2(&ch1_rot)
        .unwrap();
    assert_eq!(
        guard.complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &wrong_sig, 1050),
        Err(ReplayError::HandshakeVerificationFailed)
    );
    // Peer 1's prior epoch 1 remains active!
    assert_eq!(
        guard
            .active_v2_session(swarm_id, run_id, &kp1.peer_id())
            .map(|(ep, _)| ep),
        Some(1)
    );
    // ...and succeeds atomically once peer 1 presents the valid signature because its superseded slot frees!
    let good_sig1 = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch1_rot)
        .unwrap();
    let rotated_key1 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &good_sig1, 1050)
        .unwrap();
    assert_eq!(rotated_key1.session_epoch, 2);

    // At t=1061 peer 2 (last active t=1000, expires_at=1060) expired, so peer 3 can now complete its
    // previously preserved challenge ch3 without re-registration!
    let key3 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp3.public_key(), &sig3, 1061)
        .unwrap();
    assert_eq!(key3.peer, kp3.peer_id());
    assert_eq!(guard.pending_challenge_count(), 0);
}

#[test]
fn pending_challenges_table_is_bounded_and_fails_closed() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([60u8; 32]).unwrap();
    assert_eq!(
        ReplayProtection::try_with_config(8, 60)
            .unwrap()
            .try_with_max_pending_challenges(0)
            .unwrap_err(),
        ReplayConfigError::ZeroPendingChallengesCapacity
    );

    let mut guard = ReplayProtection::try_with_config(8, 60)
        .unwrap()
        .try_with_max_pending_challenges(2)
        .unwrap();
    let kp1 = KeyPair::from_seed([61u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([62u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([63u8; 32]).unwrap();

    let mk = |kp: &KeyPair, nonce_byte: u8| SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce_byte; 32],
        issued_at_secs: 1000,
    };

    guard.register_recovery_challenge_v2(mk(&kp1, 1)).unwrap();
    guard.register_recovery_challenge_v2(mk(&kp2, 2)).unwrap();
    // Refreshing existing pending key succeeds; new 3rd key fails closed with PendingChallengesFull.
    guard.register_recovery_challenge_v2(mk(&kp1, 11)).unwrap();
    assert_eq!(
        guard.register_recovery_challenge_v2(mk(&kp3, 3)),
        Err(ReplayError::PendingChallengesFull { capacity: 2 })
    );
    assert_eq!(guard.pending_challenge_count(), 2);
}

#[test]
fn timestamp_floor_and_readonly_preflight_enforce_bounds_without_mutation() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([70u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([71u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let mut guard = ReplayProtection::try_with_config(8, 60)
        .unwrap()
        .with_timestamp_floor(2_000);

    let ch = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: sender_kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x12u8; 32],
        issued_at_secs: 2_000,
    };
    guard.register_recovery_challenge_v2(ch).unwrap();
    let hs_sig = sender_auth.sign_session_handshake_v2(&ch).unwrap();
    let key = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &hs_sig, 2_000)
        .unwrap();

    // Timestamp 1999 is within 60s skew of now=2000, but MUST fail TimestampBelowFloor.
    assert_eq!(
        guard
            .check_v2_admission_readonly(&key, 1, 1_999, 2_000)
            .unwrap_err(),
        ReplayError::TimestampBelowFloor {
            ts: 1_999,
            floor: 2_000,
        }
    );

    // Read-only preflight at ts=2000 succeeds and does NOT advance sequence state.
    let prepared = guard
        .check_v2_admission_readonly(&key, 1, 2_000, 2_000)
        .unwrap();
    let _ = prepared;
    let prepared_again = guard
        .check_v2_admission_readonly(&key, 1, 2_000, 2_000)
        .unwrap();
    guard.commit_prepared_admission(prepared_again).unwrap();

    // Replaying sequence 1 after commit fails.
    assert_eq!(
        guard
            .check_v2_admission_readonly(&key, 1, 2_000, 2_000)
            .unwrap_err(),
        ReplayError::Replay {
            peer: sender_kp.peer_id(),
            seq: 1,
        }
    );
}

#[test]
fn active_session_rejects_sequence_rollback_and_replay_after_idle_window_expiry() {
    let swarm_id = [0x44u8; 16];
    let run_id = [0x55u8; 16];
    let policy_digest = [0x66u8; 32];
    let receiver_kp = KeyPair::from_seed([80u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([81u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();
    let mut guard = ReplayProtection::try_with_config(8, 60).unwrap();

    let ch = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 10,
        receiver_nonce: [0xABu8; 32],
        issued_at_secs: 1_000,
    };
    guard.register_recovery_challenge_v2(ch).unwrap();
    let hs_sig = sender_auth.sign_session_handshake_v2(&ch).unwrap();
    let v2_key = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &hs_sig, 1_000)
        .unwrap();
    assert!(guard
        .validate_session_v2_at(&v2_key, 50, 1_000, 1_000)
        .is_ok());

    // Advance past idle expiry (`1_100 > 1_060`) BEFORE `reclaim_expired` runs:
    assert_eq!(
        guard
            .check_v2_admission_readonly(&v2_key, 50, 1_100, 1_100)
            .unwrap_err(),
        ReplayError::Replay {
            peer: sender_peer,
            seq: 50,
        }
    );
    assert_eq!(
        guard
            .check_v2_admission_readonly(&v2_key, 12, 1_100, 1_100)
            .unwrap_err(),
        ReplayError::TooOld {
            peer: sender_peer,
            seq: 12,
            last_seen: 50,
        }
    );

    // Explicitly reclaim expired sliding-window records (`cache_size() == 0`), while session remains active:
    assert_eq!(guard.reclaim_expired(1_100), 1);
    assert_eq!(guard.cache_size(), 0);

    // Sequence rollback or duplicate at fresh timestamp `1_100` MUST STILL fail closed!
    assert_eq!(
        guard.validate_session_v2_at(&v2_key, 50, 1_100, 1_100),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: 50,
        })
    );
    assert_eq!(
        guard.validate_session_v2_at(&v2_key, 1, 1_100, 1_100),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: 1,
            last_seen: 50,
        })
    );
    assert_eq!(guard.cache_size(), 0);

    // Monotonically advancing sequence `51 > 50` in the same session succeeds cleanly:
    assert!(guard
        .validate_session_v2_at(&v2_key, 51, 1_100, 1_100)
        .is_ok());
    assert_eq!(guard.cache_size(), 1);
}

#[test]
fn session_map_prunes_at_current_time_and_validate_sequence_scoped_at_checks_timestamp() {
    let mut guard = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p1 = make_peer(1);
    let p2 = make_peer(2);
    let p3 = make_peer(3);

    assert!(guard.validate(&p1, 10, 1_000, 1_000).is_ok());
    assert!(guard.validate(&p2, 20, 1_000, 1_000).is_ok());

    // At current_time=1_061, p1 and p2 have expired (`expires_at = 1_060 < 1_061`).
    // p3 sends a valid message with packet timestamp=1_005 (`1_061 - 1_005 = 56 <= 60`).
    // Pruning uses `current_time = 1_061` (not packet timestamp `1_005`), so p3 succeeds
    // and `peer_epochs` stays bounded at `capacity = 2`.
    assert!(guard.validate(&p3, 1, 1_005, 1_061).is_ok());
    assert_eq!(guard.cache_size(), 1);

    // `validate_sequence_scoped_at` enforces `check_timestamp_only(timestamp, current_time)`:
    let key_p3 = ReplayRecordKey::default_for_peer(p3);
    assert_eq!(
        guard.validate_sequence_scoped_at(&key_p3, 2, 900, 1_061),
        Err(ReplayError::Expired {
            ts: 900,
            now: 1_061,
            window: 60,
        })
    );
}

#[test]
fn expired_pending_challenges_are_purged_lazily_and_by_reclaim_with_v1_v2_parity() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([80u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([81u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([82u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([83u8; 32]).unwrap();
    let kp4 = KeyPair::from_seed([84u8; 32]).unwrap();
    let mut guard = ReplayProtection::try_with_config(8, 60)
        .unwrap()
        .try_with_max_pending_challenges(2)
        .unwrap();

    let v1 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 1,
        challenge_nonce: [nonce; 32],
        issued_at_secs,
    };
    let v2 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce; 32],
        issued_at_secs,
    };

    // Stalled handshakes (one v1, one v2) fill the shared table at t=1000.
    let stale_v1 = v1(&kp1, 1, 1_000);
    guard.register_recovery_challenge(stale_v1).unwrap();
    guard
        .register_recovery_challenge_v2(v2(&kp2, 2, 1_000))
        .unwrap();

    // Within the skew window (inclusive boundary: 1060 - 1000 == 60) the table still fails closed.
    for t in [1_030u32, 1_060] {
        assert_eq!(
            guard.register_recovery_challenge_v2(v2(&kp3, 3, t)),
            Err(ReplayError::PendingChallengesFull { capacity: 2 })
        );
        assert_eq!(
            guard.register_recovery_challenge(v1(&kp3, 3, t)),
            Err(ReplayError::PendingChallengesFull { capacity: 2 })
        );
        assert_eq!(guard.pending_challenge_count(), 2);
    }

    // One second past the window, the lazy purge evicts both stalled challenges before admission.
    let fresh = v2(&kp3, 4, 1_061);
    guard.register_recovery_challenge_v2(fresh).unwrap();
    assert_eq!(guard.pending_challenge_count(), 1);

    // The purged stale v1 challenge can no longer be completed, even with a valid signature.
    let stale_sig = MessageAuth::new(kp1.clone()).sign_session_handshake(&stale_v1);
    assert_eq!(
        guard.complete_recovery_handshake(swarm_id, kp1.public_key(), &stale_sig, 1_061),
        Err(ReplayError::HandshakeVerificationFailed)
    );

    // The legitimate fresh handshake still completes.
    let fresh_sig = MessageAuth::new(kp3.clone())
        .sign_session_handshake_v2(&fresh)
        .unwrap();
    let key3 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp3.public_key(), &fresh_sig, 1_061)
        .unwrap();
    assert_eq!(key3.peer, kp3.peer_id());
    assert_eq!(guard.pending_challenge_count(), 0);

    // `reclaim_expired` purges expired challenges as well, but keeps counting records only.
    guard
        .register_recovery_challenge(v1(&kp4, 5, 1_100))
        .unwrap();
    // A future-dated challenge (relative to the reclaim clock) is not considered expired.
    guard
        .register_recovery_challenge_v2(v2(&kp1, 6, 5_000))
        .unwrap();
    assert_eq!(guard.pending_challenge_count(), 2);
    assert_eq!(guard.reclaim_expired(1_200), 1, "only kp3's replay record");
    assert_eq!(guard.pending_challenge_count(), 1);
    assert_eq!(guard.purge_expired_challenges(1_200), 0);
    assert_eq!(guard.purge_expired_challenges(5_061), 1);
    assert_eq!(guard.pending_challenge_count(), 0);
}

#[test]
fn pending_challenges_below_timestamp_floor_are_rejected_and_upgraded_floors_purge_them() {
    let receiver_kp = KeyPair::from_seed([90u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([91u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([92u8; 32]).unwrap();
    let mk_v1 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallenge {
        swarm_instance_id: [0x11u8; 16],
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 1,
        challenge_nonce: [nonce; 32],
        issued_at_secs,
    };
    let mk_v2 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
        swarm_instance_id: [0x11u8; 16],
        run_id: [0x22u8; 16],
        policy_digest: [0x33u8; 32],
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce; 32],
        issued_at_secs,
    };

    // Fail-fast rejection when a floor is already configured (v1 + v2 parity).
    let mut floored = ReplayProtection::try_with_config(8, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap()
        .with_timestamp_floor(2_000);
    assert_eq!(
        floored.register_recovery_challenge(mk_v1(&kp1, 1, 1_990)),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_990,
            floor: 2_000,
        })
    );
    assert_eq!(
        floored.register_recovery_challenge_v2(mk_v2(&kp1, 1, 1_999)),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_999,
            floor: 2_000,
        })
    );
    assert_eq!(floored.pending_challenge_count(), 0);

    // Chaining `with_timestamp_floor` after pre-existing challenges were registered still purges
    // them lazily so they cannot pin capacity.
    let mut guard = ReplayProtection::try_with_config(8, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();
    guard
        .register_recovery_challenge(mk_v1(&kp1, 1, 1_990))
        .unwrap();
    let mut upgraded = guard.with_timestamp_floor(2_000);
    upgraded
        .register_recovery_challenge(mk_v1(&kp2, 2, 2_000))
        .unwrap();
    assert_eq!(upgraded.pending_challenge_count(), 1);
    assert_eq!(upgraded.purge_expired_challenges(2_000), 0);
}

#[test]
fn pending_challenge_expiry_handles_u32_max_zero_skew_cross_version_v2_to_v1_and_future_window() {
    let swarm_id = [0x11u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([95u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([96u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([97u8; 32]).unwrap();

    let mk_v1 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 1,
        challenge_nonce: [nonce; 32],
        issued_at_secs,
    };
    let mk_v2 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce; 32],
        issued_at_secs,
    };

    // 1. u32::MAX wrap safety: `issued_at = u32::MAX - 60`, `skew = 60`, `now = u32::MAX` is on the
    //    inclusive boundary (not expired) and completes cleanly without u32 overflow.
    let mut near_max = ReplayProtection::try_with_config(4, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();
    let ch_near_max = mk_v2(&kp1, 1, u32::MAX - 60);
    near_max
        .register_recovery_challenge_v2(ch_near_max)
        .unwrap();
    assert_eq!(near_max.purge_expired_challenges(u32::MAX), 0);
    assert_eq!(
        near_max.register_recovery_challenge(mk_v1(&kp2, 2, u32::MAX)),
        Err(ReplayError::PendingChallengesFull { capacity: 1 })
    );
    let sig_near_max = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch_near_max)
        .unwrap();
    assert!(near_max
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &sig_near_max, u32::MAX)
        .is_ok());

    // 2. skew = u32::MAX vs skew = u32::MAX - 1 across full u32 range [0, u32::MAX].
    let mut max_skew = ReplayProtection::try_with_config(4, u32::MAX).unwrap();
    max_skew
        .register_recovery_challenge(mk_v1(&kp1, 3, 0))
        .unwrap();
    assert_eq!(max_skew.reclaim_expired(u32::MAX), 0);
    assert_eq!(max_skew.pending_challenge_count(), 1);

    let mut almost_max_skew = ReplayProtection::try_with_config(4, u32::MAX - 1).unwrap();
    almost_max_skew
        .register_recovery_challenge(mk_v1(&kp1, 4, 0))
        .unwrap();
    assert_eq!(almost_max_skew.purge_expired_challenges(u32::MAX - 1), 0);
    assert_eq!(almost_max_skew.purge_expired_challenges(u32::MAX), 1);

    // 3. Zero clock skew: exact equality retained, +1s evicted; also proves v2 -> v1 lazy eviction.
    let mut zero_skew = ReplayProtection::try_with_config(4, 0)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();
    zero_skew
        .register_recovery_challenge_v2(mk_v2(&kp1, 5, 1_000))
        .unwrap();
    assert_eq!(
        zero_skew.register_recovery_challenge(mk_v1(&kp2, 6, 1_000)),
        Err(ReplayError::PendingChallengesFull { capacity: 1 })
    );
    zero_skew
        .register_recovery_challenge(mk_v1(&kp2, 7, 1_001))
        .unwrap();
    assert_eq!(zero_skew.pending_challenge_count(), 1);

    // 4. `set_timestamp_floor` over pre-existing future-dated v2 challenge purges it lazily;
    //    meanwhile without a floor bump, a future-dated challenge survives `reclaim_expired`
    //    and succeeds once `now` reaches `issued_at - skew`.
    let mut future_guard = ReplayProtection::try_with_config(4, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();
    let future_v2 = mk_v2(&kp1, 8, 5_000);
    future_guard
        .register_recovery_challenge_v2(future_v2)
        .unwrap();
    assert_eq!(future_guard.reclaim_expired(1_000), 0);
    assert_eq!(future_guard.pending_challenge_count(), 1);
    let future_sig = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&future_v2)
        .unwrap();
    assert!(future_guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &future_sig, 4_940)
        .is_ok());

    let mut floor_v2 = ReplayProtection::try_with_config(4, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();
    floor_v2
        .register_recovery_challenge_v2(mk_v2(&kp1, 9, 5_000))
        .unwrap();
    floor_v2.set_timestamp_floor(Some(5_001));
    assert_eq!(floor_v2.reclaim_expired(1_000), 0);
    assert_eq!(floor_v2.pending_challenge_count(), 0);

    // 5. v1/v2 sibling parity: requested_epoch == 0 fails closed with HandshakeVerificationFailed.
    let mut epoch_zero_v1 = mk_v1(&kp1, 10, 5_100);
    epoch_zero_v1.requested_epoch = 0;
    assert_eq!(
        floor_v2.register_recovery_challenge(epoch_zero_v1),
        Err(ReplayError::HandshakeVerificationFailed)
    );
    let mut epoch_zero_v2 = mk_v2(&kp1, 10, 5_100);
    epoch_zero_v2.requested_epoch = 0;
    assert_eq!(
        floor_v2.register_recovery_challenge_v2(epoch_zero_v2),
        Err(ReplayError::HandshakeVerificationFailed)
    );
}

#[test]
fn aud_c01_seq_zero_cannot_be_replayed_after_higher_sequences_within_window() {
    let mut guard = new_genesis_guard();
    let peer = make_peer(101);
    let now = 10_000;

    // 1. Accept seq == 0, then advance seq == 1..=15: seq == 0 MUST remain in recent_sequences
    //    and fail closed with Replay (never evicted while still inside window [0, 15]).
    assert!(guard.validate(&peer, 0, now, now).is_ok());
    for seq in 1..=15 {
        assert!(guard.validate(&peer, seq, now, now).is_ok());
        assert_eq!(
            guard.validate(&peer, 0, now, now),
            Err(ReplayError::Replay { peer, seq: 0 }),
            "seq=0 must remain rejected as Replay when last_sequence={seq}"
        );
    }

    // 2. Advancing to seq == 16 shifts min_window to 1; seq == 0 now fails as TooOld.
    assert!(guard.validate(&peer, 16, now, now).is_ok());
    assert_eq!(
        guard.validate(&peer, 0, now, now),
        Err(ReplayError::TooOld {
            peer,
            seq: 0,
            last_seen: 16,
        })
    );

    // 3. Out-of-order arrival: seq == 1 first, then seq == 0 once, then seq == 0 replayed -> Replay.
    let peer_ooo = make_peer(102);
    assert!(guard.validate(&peer_ooo, 1, now, now).is_ok());
    assert!(guard.validate(&peer_ooo, 0, now, now).is_ok());
    assert_eq!(
        guard.validate(&peer_ooo, 0, now, now),
        Err(ReplayError::Replay {
            peer: peer_ooo,
            seq: 0,
        })
    );

    // 4. V2 session handshake with initial_sequence = 0: seq == 0 is reserved by handshake and
    //    remains Replay even after seq == 1..=15 are accepted.
    let swarm_id = [0xA1u8; 16];
    let run_id = [0xB2u8; 16];
    let policy_digest = [0xC3u8; 32];
    let receiver_kp = KeyPair::from_seed([103u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([104u8; 32]).unwrap();
    let mut v2_guard = ReplayProtection::new();
    let ch = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: sender_kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0xD4u8; 32],
        issued_at_secs: now,
    };
    v2_guard.register_recovery_challenge_v2(ch).unwrap();
    let sig = MessageAuth::new(sender_kp.clone())
        .sign_session_handshake_v2(&ch)
        .unwrap();
    let v2_key = v2_guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig, now)
        .unwrap();
    assert_eq!(
        v2_guard.validate_session_v2_at(&v2_key, 0, now, now),
        Err(ReplayError::Replay {
            peer: sender_kp.peer_id(),
            seq: 0,
        })
    );
    assert!(v2_guard
        .validate_session_v2_at(&v2_key, 1, now, now)
        .is_ok());
    assert_eq!(
        v2_guard.validate_session_v2_at(&v2_key, 0, now, now),
        Err(ReplayError::Replay {
            peer: sender_kp.peer_id(),
            seq: 0,
        })
    );
}

#[test]
fn aud_c01_nonzero_initial_sequence_floor_enforced_across_v1_and_v2() {
    let swarm_id = [0x21u8; 16];
    let run_id = [0x22u8; 16];
    let policy_digest = [0x23u8; 32];
    let receiver_kp = KeyPair::from_seed([110u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([111u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();
    let now = 20_000;

    let mut guard = ReplayProtection::new();

    // V1 handshake reserving initial_sequence = 10.
    let ch_v1 = SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 10,
        challenge_nonce: [0x41u8; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge(ch_v1).unwrap();
    let sig_v1 = sender_auth.sign_session_handshake(&ch_v1);
    let key_v1 = guard
        .complete_recovery_handshake(swarm_id, sender_kp.public_key(), &sig_v1, now)
        .unwrap();

    for below in [0u64, 5, 9] {
        assert_eq!(
            guard.validate_scoped(&key_v1, below, now, now),
            Err(ReplayError::TooOld {
                peer: sender_peer,
                seq: below,
                last_seen: 10,
            })
        );
    }
    assert_eq!(
        guard.validate_scoped(&key_v1, 10, now, now),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: 10,
        })
    );
    assert!(guard.validate_scoped(&key_v1, 15, now, now).is_ok());
    assert!(guard.validate_scoped(&key_v1, 11, now, now).is_ok());
    assert_eq!(
        guard.validate_scoped(&key_v1, 9, now, now),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: 9,
            last_seen: 15,
        })
    );

    // V2 handshake reserving initial_sequence = 10.
    let ch_v2 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 10,
        receiver_nonce: [0x42u8; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge_v2(ch_v2).unwrap();
    let sig_v2 = sender_auth.sign_session_handshake_v2(&ch_v2).unwrap();
    let key_v2 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig_v2, now)
        .unwrap();

    for below in [0u64, 5, 9] {
        assert_eq!(
            guard.validate_session_v2_at(&key_v2, below, now, now),
            Err(ReplayError::TooOld {
                peer: sender_peer,
                seq: below,
                last_seen: 10,
            })
        );
    }
    assert_eq!(
        guard.validate_session_v2_at(&key_v2, 10, now, now),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: 10,
        })
    );
    assert!(guard.validate_session_v2_at(&key_v2, 15, now, now).is_ok());
    assert!(guard.validate_session_v2_at(&key_v2, 11, now, now).is_ok());
    assert_eq!(
        guard.validate_session_v2_at(&key_v2, 9, now, now),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: 9,
            last_seen: 15,
        })
    );
}

#[test]
fn aud_c01_tolerance_window_zero_retains_last_sequence_and_handles_seq_zero() {
    let mut guard = ReplayProtection::try_with_tolerance_window(16, 60, 0)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let peer = make_peer(115);
    let now = 1_000;

    assert!(guard.validate(&peer, 0, now, now).is_ok());
    assert_eq!(
        guard.validate(&peer, 0, now, now),
        Err(ReplayError::Replay { peer, seq: 0 })
    );
    assert!(guard.validate(&peer, 1, now, now).is_ok());
    assert_eq!(
        guard.validate(&peer, 1, now, now),
        Err(ReplayError::Replay { peer, seq: 1 })
    );
    assert_eq!(
        guard.validate(&peer, 0, now, now),
        Err(ReplayError::TooOld {
            peer,
            seq: 0,
            last_seen: 1,
        })
    );
    assert!(guard.validate(&peer, u64::MAX, now, now).is_ok());
    assert_eq!(
        guard.validate(&peer, u64::MAX, now, now),
        Err(ReplayError::Replay {
            peer,
            seq: u64::MAX,
        })
    );
    assert_eq!(
        guard.validate(&peer, u64::MAX - 1, now, now),
        Err(ReplayError::TooOld {
            peer,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        })
    );
}

#[test]
fn aud_c01_u64_max_accepts_unseen_in_window_once_and_recovers_via_epoch_rotation() {
    let swarm_id = [0x31u8; 16];
    let run_id = [0x32u8; 16];
    let policy_digest = [0x33u8; 32];
    let receiver_kp = KeyPair::from_seed([120u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([121u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();
    let now = 30_000;

    let mut guard = ReplayProtection::new();
    let ch1 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x51u8; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge_v2(ch1).unwrap();
    let sig1 = sender_auth.sign_session_handshake_v2(&ch1).unwrap();
    let key1 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig1, now)
        .unwrap();

    // Jump straight to u64::MAX; unseen sequences inside [u64::MAX - 15, u64::MAX - 1] must be
    // accepted once (not falsely rejected by saturating_add overflow), then rejected as Replay.
    assert!(guard
        .validate_session_v2_at(&key1, u64::MAX, now, now)
        .is_ok());
    assert!(guard
        .validate_session_v2_at(&key1, u64::MAX - 1, now, now)
        .is_ok());
    assert_eq!(
        guard.validate_session_v2_at(&key1, u64::MAX - 1, now, now),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: u64::MAX - 1,
        })
    );
    assert!(guard
        .validate_session_v2_at(&key1, u64::MAX - 15, now, now)
        .is_ok());
    assert_eq!(
        guard.validate_session_v2_at(&key1, u64::MAX - 15, now, now),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: u64::MAX - 15,
        })
    );
    assert_eq!(
        guard.validate_session_v2_at(&key1, u64::MAX - 16, now, now),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: u64::MAX - 16,
            last_seen: u64::MAX,
        })
    );

    // After idle expiry at u64::MAX, the epoch is exhausted until a recovery handshake advances epoch.
    assert_eq!(guard.reclaim_expired(now + 100), 1);
    assert_eq!(
        guard.validate_session_v2_at(&key1, u64::MAX, now + 100, now + 100),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: u64::MAX,
        })
    );
    assert_eq!(
        guard.validate_session_v2_at(&key1, u64::MAX - 1, now + 100, now + 100),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        })
    );

    let ch2 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 2,
        initial_sequence: 0,
        receiver_nonce: [0x52u8; 32],
        issued_at_secs: now + 100,
    };
    guard.register_recovery_challenge_v2(ch2).unwrap();
    let sig2 = sender_auth.sign_session_handshake_v2(&ch2).unwrap();
    let key2 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig2, now + 100)
        .unwrap();
    assert!(guard
        .validate_session_v2_at(&key2, 1, now + 100, now + 100)
        .is_ok());
}

#[test]
fn aud_c01_post_expiry_rematerialization_enforces_high_water_floor() {
    let swarm_id = [0x61u8; 16];
    let run_id = [0x62u8; 16];
    let policy_digest = [0x63u8; 32];
    let receiver_kp = KeyPair::from_seed([125u8; 32]).unwrap();
    let sender_kp = KeyPair::from_seed([126u8; 32]).unwrap();
    let sender_auth = MessageAuth::new(sender_kp.clone());
    let sender_peer = sender_kp.peer_id();

    let mut guard = ReplayProtection::try_with_config(8, 60).unwrap();
    let ch = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer,
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [0x64u8; 32],
        issued_at_secs: 1_000,
    };
    guard.register_recovery_challenge_v2(ch).unwrap();
    let sig = sender_auth.sign_session_handshake_v2(&ch).unwrap();
    let key = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, sender_kp.public_key(), &sig, 1_000)
        .unwrap();
    assert!(guard.validate_session_v2_at(&key, 50, 1_000, 1_000).is_ok());

    // Idle expiry reclaims sliding-window state while keeping high_water_seq = 50.
    assert_eq!(guard.reclaim_expired(1_100), 1);

    // Re-materializing on seq = 55 must set min_allowed_sequence = 51 so pre-expiry sequences
    // <= 50 cannot slip back into the fresh sliding window [55 - 15 = 40, 55].
    assert!(guard.validate_session_v2_at(&key, 55, 1_100, 1_100).is_ok());
    assert_eq!(
        guard.validate_session_v2_at(&key, 50, 1_100, 1_100),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: 50,
            last_seen: 55,
        })
    );
    assert_eq!(
        guard.validate_session_v2_at(&key, 45, 1_100, 1_100),
        Err(ReplayError::TooOld {
            peer: sender_peer,
            seq: 45,
            last_seen: 55,
        })
    );
    // Out-of-order post-expiry sequence 52 (> 50) succeeds once, then fails as Replay.
    assert!(guard.validate_session_v2_at(&key, 52, 1_100, 1_100).is_ok());
    assert_eq!(
        guard.validate_session_v2_at(&key, 52, 1_100, 1_100),
        Err(ReplayError::Replay {
            peer: sender_peer,
            seq: 52,
        })
    );
}

#[test]
fn aud_c01_clock_step_back_preserves_active_sessions_and_blocks_evicted_window_revival() {
    let swarm_id = [0x71u8; 16];
    let run_id = [0x72u8; 16];
    let policy_digest = [0x73u8; 32];
    let receiver_kp = KeyPair::from_seed([130u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([131u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([132u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([133u8; 32]).unwrap();
    let mut guard = ReplayProtection::try_with_config(2, 60).unwrap();

    let mk_v2 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce; 32],
        issued_at_secs,
    };

    let ch1 = mk_v2(&kp1, 1, 1_000);
    guard.register_recovery_challenge_v2(ch1).unwrap();
    let sig1 = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch1)
        .unwrap();
    let key1 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &sig1, 1_000)
        .unwrap();
    assert!(guard
        .validate_session_v2_at(&key1, 50, 1_000, 1_000)
        .is_ok());

    let ch2 = mk_v2(&kp2, 2, 1_000);
    guard.register_recovery_challenge_v2(ch2).unwrap();
    let sig2 = MessageAuth::new(kp2.clone())
        .sign_session_handshake_v2(&ch2)
        .unwrap();
    let key2 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp2.public_key(), &sig2, 1_000)
        .unwrap();
    assert!(guard
        .validate_session_v2_at(&key2, 20, 1_000, 1_000)
        .is_ok());

    // Clock steps forward to 1_070 and reclaims both sliding-window records (`expires_at = 1_060`).
    assert_eq!(guard.reclaim_expired(1_070), 2);
    assert_eq!(guard.cache_size(), 0);

    // Wall clock steps backward to 1_050 (within kp1/kp2's original `expires_at = 1_060`).
    // A 3rd peer MUST NOT evict kp1 or kp2 from `active_sessions_v2` because `1_060 >= 1_050`.
    let ch3 = mk_v2(&kp3, 3, 1_050);
    guard.register_recovery_challenge_v2(ch3).unwrap();
    let sig3 = MessageAuth::new(kp3.clone())
        .sign_session_handshake_v2(&ch3)
        .unwrap();
    assert_eq!(
        guard.complete_recovery_handshake_v2(swarm_id, run_id, kp3.public_key(), &sig3, 1_050),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
    assert!(guard
        .active_v2_session(swarm_id, run_id, &kp1.peer_id())
        .is_some());
    assert!(guard
        .active_v2_session(swarm_id, run_id, &kp2.peer_id())
        .is_some());

    // Replaying an evicted-window timestamp (ts=1_000) at stepped-back now=1_050 fails closed.
    assert_eq!(
        guard.validate_session_v2_at(&key1, 51, 1_000, 1_050),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_000,
            floor: 1_001,
        })
    );

    // Fresh post-eviction timestamp (ts=1_050 > 1_000) with monotonic seq=51 succeeds cleanly.
    assert!(guard
        .validate_session_v2_at(&key1, 51, 1_050, 1_050)
        .is_ok());

    // Sibling check on v1 GenesisRosterBootstrap: an evicted peer's old packet cannot be revived
    // by stepping the wall clock backward.
    let mut v1_guard = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p1 = make_peer(134);
    let p2 = make_peer(135);
    let p3 = make_peer(136);
    assert!(v1_guard.validate(&p1, 1, 1_000, 1_000).is_ok());
    assert!(v1_guard.validate(&p2, 1, 1_000, 1_000).is_ok());
    assert_eq!(v1_guard.reclaim_expired(1_070), 2);
    // Prune p1 from peer_epochs at 1_070 when p3 arrives.
    assert!(v1_guard.validate(&p3, 1, 1_070, 1_070).is_ok());
    // Clock steps back to 1_050; replaying evicted p1's ts=1_000 packet MUST fail closed!
    assert_eq!(
        v1_guard.validate(&p1, 1, 1_000, 1_050),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_000,
            floor: 1_001,
        })
    );
}

#[test]
fn aud_c01_window_boundaries_for_w1_w2_and_w256_zero_gap_and_u64_max() {
    let now = 5_000;

    // 1. W == 1: strictly monotonic window `[last, last]`, retaining `last` (including 0 and u64::MAX).
    let mut g1 = ReplayProtection::try_with_tolerance_window(8, 60, 1)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p1 = make_peer(140);
    assert!(g1.validate(&p1, 0, now, now).is_ok());
    assert_eq!(
        g1.validate(&p1, 0, now, now),
        Err(ReplayError::Replay { peer: p1, seq: 0 })
    );
    assert!(g1.validate(&p1, 1, now, now).is_ok());
    assert_eq!(
        g1.validate(&p1, 0, now, now),
        Err(ReplayError::TooOld {
            peer: p1,
            seq: 0,
            last_seen: 1,
        })
    );
    assert_eq!(
        g1.validate(&p1, 1, now, now),
        Err(ReplayError::Replay { peer: p1, seq: 1 })
    );
    assert!(g1.validate(&p1, u64::MAX, now, now).is_ok());
    assert_eq!(
        g1.validate(&p1, u64::MAX, now, now),
        Err(ReplayError::Replay {
            peer: p1,
            seq: u64::MAX,
        })
    );
    assert_eq!(
        g1.validate(&p1, u64::MAX - 1, now, now),
        Err(ReplayError::TooOld {
            peer: p1,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        })
    );

    // 2. W == 2: closed 2-element window `[last - 1, last]`.
    let mut g2 = ReplayProtection::try_with_tolerance_window(8, 60, 2)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p2 = make_peer(141);
    assert!(g2.validate(&p2, 0, now, now).is_ok());
    assert!(g2.validate(&p2, 1, now, now).is_ok());
    assert_eq!(
        g2.validate(&p2, 0, now, now),
        Err(ReplayError::Replay { peer: p2, seq: 0 })
    );
    assert!(g2.validate(&p2, 2, now, now).is_ok());
    assert_eq!(
        g2.validate(&p2, 0, now, now),
        Err(ReplayError::TooOld {
            peer: p2,
            seq: 0,
            last_seen: 2,
        })
    );
    assert!(g2.validate(&p2, 10, now, now).is_ok());
    assert!(g2.validate(&p2, 9, now, now).is_ok());
    assert_eq!(
        g2.validate(&p2, 9, now, now),
        Err(ReplayError::Replay { peer: p2, seq: 9 })
    );
    assert_eq!(
        g2.validate(&p2, 8, now, now),
        Err(ReplayError::TooOld {
            peer: p2,
            seq: 8,
            last_seen: 10,
        })
    );

    // 3. W == 256 (`MAX_SEQUENCE_TOLERANCE_WINDOW`): zero-gap across `[0, 255]`, shift at 256,
    //    and exact boundary at `[u64::MAX - 255, u64::MAX]`.
    let mut g256 =
        ReplayProtection::try_with_tolerance_window(8, 60, MAX_SEQUENCE_TOLERANCE_WINDOW)
            .unwrap()
            .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p256 = make_peer(142);
    assert!(g256.validate(&p256, 0, now, now).is_ok());
    assert!(g256.validate(&p256, 255, now, now).is_ok());
    assert_eq!(
        g256.validate(&p256, 0, now, now),
        Err(ReplayError::Replay { peer: p256, seq: 0 })
    );
    assert!(g256.validate(&p256, 256, now, now).is_ok());
    assert_eq!(
        g256.validate(&p256, 0, now, now),
        Err(ReplayError::TooOld {
            peer: p256,
            seq: 0,
            last_seen: 256,
        })
    );
    assert!(g256.validate(&p256, 1, now, now).is_ok());
    assert_eq!(
        g256.validate(&p256, 1, now, now),
        Err(ReplayError::Replay { peer: p256, seq: 1 })
    );
    assert!(g256.validate(&p256, u64::MAX, now, now).is_ok());
    assert!(g256.validate(&p256, u64::MAX - 255, now, now).is_ok());
    assert_eq!(
        g256.validate(&p256, u64::MAX - 255, now, now),
        Err(ReplayError::Replay {
            peer: p256,
            seq: u64::MAX - 255,
        })
    );
    assert_eq!(
        g256.validate(&p256, u64::MAX - 256, now, now),
        Err(ReplayError::TooOld {
            peer: p256,
            seq: u64::MAX - 256,
            last_seen: u64::MAX,
        })
    );
}

#[test]
fn aud_c01_v1_and_v2_readonly_and_commit_parity_for_floors_and_u64_max_initial_sequence() {
    let swarm_id = [0x81u8; 16];
    let run_id = [0x82u8; 16];
    let policy_digest = [0x83u8; 32];
    let receiver_kp = KeyPair::from_seed([145u8; 32]).unwrap();
    let kp_floor = KeyPair::from_seed([146u8; 32]).unwrap();
    let kp_max = KeyPair::from_seed([147u8; 32]).unwrap();
    let auth_floor = MessageAuth::new(kp_floor.clone());
    let auth_max = MessageAuth::new(kp_max.clone());
    let peer_floor = kp_floor.peer_id();
    let peer_max = kp_max.peer_id();
    let now = 2_000;

    let mut guard = ReplayProtection::try_with_config(8, 60).unwrap();

    // 1. V1 post-expiry re-materialization enforces `high_water_seq + 1` floor symmetrically in
    //    BOTH readonly preflight (`check_v1_admission_readonly`) and commit (`commit_prepared_admission`),
    //    matching v2 parity.
    let ch_v1 = SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: peer_floor,
        requested_epoch: 1,
        initial_sequence: 10,
        challenge_nonce: [0x1Au8; 32],
        issued_at_secs: now,
    };
    guard.register_recovery_challenge(ch_v1).unwrap();
    let sig_v1 = auth_floor.sign_session_handshake(&ch_v1);
    let key_v1 = guard
        .complete_recovery_handshake(swarm_id, kp_floor.public_key(), &sig_v1, now)
        .unwrap();

    // Readonly preflight enforces handshake `initial_sequence` floor without mutating state.
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_v1, 9, now, now)
            .unwrap_err(),
        ReplayError::TooOld {
            peer: peer_floor,
            seq: 9,
            last_seen: 10,
        }
    );
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_v1, 10, now, now)
            .unwrap_err(),
        ReplayError::Replay {
            peer: peer_floor,
            seq: 10,
        }
    );
    let prep_50 = guard
        .check_v1_admission_readonly(&key_v1, 50, now, now)
        .unwrap();
    guard.commit_prepared_admission(prep_50).unwrap();

    // Expire and reclaim sliding-window record, keeping active v1 session `high_water_seq = 50`.
    assert_eq!(guard.reclaim_expired(now + 100), 1);

    // Re-materialize via readonly + commit at seq = 55 (`min_allowed_sequence = 51`).
    let prep_55 = guard
        .check_v1_admission_readonly(&key_v1, 55, now + 100, now + 100)
        .unwrap();
    guard.commit_prepared_admission(prep_55).unwrap();
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_v1, 50, now + 100, now + 100)
            .unwrap_err(),
        ReplayError::TooOld {
            peer: peer_floor,
            seq: 50,
            last_seen: 55,
        }
    );
    assert_eq!(
        guard.validate_scoped(&key_v1, 45, now + 100, now + 100),
        Err(ReplayError::TooOld {
            peer: peer_floor,
            seq: 45,
            last_seen: 55,
        })
    );
    let prep_51 = guard
        .check_v1_admission_readonly(&key_v1, 51, now + 100, now + 100)
        .unwrap();
    guard.commit_prepared_admission(prep_51).unwrap();
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_v1, 51, now + 100, now + 100)
            .unwrap_err(),
        ReplayError::Replay {
            peer: peer_floor,
            seq: 51,
        }
    );

    // Boundary: post-expiry re-materialization from `high_water_seq = u64::MAX - 1` on `u64::MAX`.
    assert!(guard
        .validate_scoped(&key_v1, u64::MAX - 1, now + 100, now + 100)
        .is_ok());
    assert_eq!(guard.reclaim_expired(now + 200), 1);
    assert!(guard
        .validate_scoped(&key_v1, u64::MAX, now + 200, now + 200)
        .is_ok());
    assert_eq!(
        guard.validate_scoped(&key_v1, u64::MAX - 1, now + 200, now + 200),
        Err(ReplayError::TooOld {
            peer: peer_floor,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        })
    );
    assert_eq!(
        guard.validate_scoped(&key_v1, u64::MAX, now + 200, now + 200),
        Err(ReplayError::Replay {
            peer: peer_floor,
            seq: u64::MAX,
        })
    );

    // 2. Handshake with `initial_sequence == u64::MAX` in BOTH v1 and v2 fails closed cleanly
    //    (zero overflow, all sequences rejected) and recovers via epoch rotation.
    let t_max = now + 200;
    let ch_max_v1 = SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: peer_max,
        requested_epoch: 1,
        initial_sequence: u64::MAX,
        challenge_nonce: [0x2Bu8; 32],
        issued_at_secs: t_max,
    };
    guard.register_recovery_challenge(ch_max_v1).unwrap();
    let sig_max_v1 = auth_max.sign_session_handshake(&ch_max_v1);
    let key_max_v1 = guard
        .complete_recovery_handshake(swarm_id, kp_max.public_key(), &sig_max_v1, t_max)
        .unwrap();
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_max_v1, u64::MAX, t_max, t_max)
            .unwrap_err(),
        ReplayError::Replay {
            peer: peer_max,
            seq: u64::MAX,
        }
    );
    assert_eq!(
        guard
            .check_v1_admission_readonly(&key_max_v1, u64::MAX - 1, t_max, t_max)
            .unwrap_err(),
        ReplayError::TooOld {
            peer: peer_max,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        }
    );

    let ch_max_v2 = SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: peer_max,
        requested_epoch: 1,
        initial_sequence: u64::MAX,
        receiver_nonce: [0x3Cu8; 32],
        issued_at_secs: t_max,
    };
    guard.register_recovery_challenge_v2(ch_max_v2).unwrap();
    let sig_max_v2 = auth_max.sign_session_handshake_v2(&ch_max_v2).unwrap();
    let key_max_v2 = guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp_max.public_key(), &sig_max_v2, t_max)
        .unwrap();
    assert_eq!(
        guard
            .check_v2_admission_readonly(&key_max_v2, u64::MAX, t_max, t_max)
            .unwrap_err(),
        ReplayError::Replay {
            peer: peer_max,
            seq: u64::MAX,
        }
    );
    assert_eq!(
        guard
            .check_v2_admission_readonly(&key_max_v2, u64::MAX - 1, t_max, t_max)
            .unwrap_err(),
        ReplayError::TooOld {
            peer: peer_max,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        }
    );

    // After idle expiry, `initial_sequence == u64::MAX` stays exhausted until epoch rotation.
    assert!(guard.reclaim_expired(t_max + 100) >= 2);
    assert_eq!(
        guard.validate_scoped(&key_max_v1, u64::MAX, t_max + 100, t_max + 100),
        Err(ReplayError::Replay {
            peer: peer_max,
            seq: u64::MAX,
        })
    );
    assert_eq!(
        guard.validate_session_v2_at(&key_max_v2, u64::MAX - 1, t_max + 100, t_max + 100),
        Err(ReplayError::TooOld {
            peer: peer_max,
            seq: u64::MAX - 1,
            last_seen: u64::MAX,
        })
    );
}

#[test]
fn aud_c01_u32_max_eviction_validate_sequence_and_v1_session_step_back_boundaries() {
    // 1. `u32::MAX` inclusive boundary & zero-skew rollback floor.
    let mut g_max = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p_keep = make_peer(150);
    let p_evict = make_peer(151);
    assert!(g_max
        .validate(&p_keep, 1, u32::MAX - 60, u32::MAX - 60)
        .is_ok());
    assert!(g_max
        .validate(&p_evict, 1, u32::MAX - 61, u32::MAX - 61)
        .is_ok());
    // At `now = u32::MAX`, `p_keep.expires_at == u32::MAX` (retained), while `p_evict` expires.
    assert_eq!(g_max.reclaim_expired(u32::MAX), 1);
    assert_eq!(g_max.cache_size(), 1);
    assert_eq!(
        g_max.check_timestamp_only(u32::MAX - 61, u32::MAX - 10),
        Err(ReplayError::TimestampBelowFloor {
            ts: u32::MAX - 61,
            floor: u32::MAX - 60,
        })
    );
    assert!(g_max
        .check_timestamp_only(u32::MAX - 60, u32::MAX - 10)
        .is_ok());

    let mut g_zero = ReplayProtection::try_with_config(2, 0)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    assert!(g_zero
        .validate(&p_evict, 1, u32::MAX - 1, u32::MAX - 1)
        .is_ok());
    assert_eq!(g_zero.reclaim_expired(u32::MAX), 1);
    assert_eq!(
        g_zero.validate(&p_evict, 2, u32::MAX - 1, u32::MAX - 1),
        Err(ReplayError::TimestampBelowFloor {
            ts: u32::MAX - 1,
            floor: u32::MAX,
        })
    );
    assert!(g_zero.validate(&p_keep, 1, u32::MAX, u32::MAX).is_ok());

    // 2. `validate_sequence` (ts=0, now=0) cannot bypass `evicted_max_timestamp_seen`, even when
    //    the evicted record had `max_timestamp_seen == 0`.
    let mut g_seq = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let p_zero = make_peer(152);
    assert!(g_seq.validate_sequence(&p_zero, 1).is_ok());
    assert_eq!(g_seq.reclaim_expired(61), 1);
    assert_eq!(
        g_seq.validate_sequence(&p_zero, 2),
        Err(ReplayError::TimestampBelowFloor { ts: 0, floor: 1 })
    );

    // 3. V1 session table (`peer_epochs`) parity: never pruned at exact `exp == cutoff_u64` or
    //    after clock step-back (`exp >= now`).
    let swarm_id = [0x91u8; 16];
    let receiver_kp = KeyPair::from_seed([153u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([154u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([155u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([156u8; 32]).unwrap();
    let mut g_v1 = ReplayProtection::try_with_config(2, 60).unwrap();

    let mk_v1 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        challenge_nonce: [nonce; 32],
        issued_at_secs,
    };
    for (idx, kp) in [&kp1, &kp2].iter().enumerate() {
        let ch = mk_v1(kp, (idx as u8) + 1, 1_000);
        g_v1.register_recovery_challenge(ch).unwrap();
        let sig = MessageAuth::new((*kp).clone()).sign_session_handshake(&ch);
        g_v1.complete_recovery_handshake(swarm_id, kp.public_key(), &sig, 1_000)
            .unwrap();
    }
    assert_eq!(g_v1.reclaim_expired(1_070), 2);
    // Step clock back to exact boundary `1_060` (`exp == cutoff_u64`): kp3 MUST fail with CacheFull.
    let ch3 = mk_v1(&kp3, 3, 1_060);
    g_v1.register_recovery_challenge(ch3).unwrap();
    let sig3 = MessageAuth::new(kp3.clone()).sign_session_handshake(&ch3);
    assert_eq!(
        g_v1.complete_recovery_handshake(swarm_id, kp3.public_key(), &sig3, 1_060),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
    // One second past expiry (`1_061`), kp3 completes and prunes one expired v1 session.
    assert!(g_v1
        .complete_recovery_handshake(swarm_id, kp3.public_key(), &sig3, 1_061)
        .is_ok());

    // 4. Clock step-back BEFORE `reclaim_expired` runs (dropped readonly preflight at 1_070):
    //    records stay intact when wall clock returns to 1_050; replay fails closed and no active
    //    peer is evicted.
    let mut g_pre = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let pa = make_peer(157);
    let pb = make_peer(158);
    let pc = make_peer(159);
    assert!(g_pre.validate(&pa, 50, 1_000, 1_000).is_ok());
    assert!(g_pre.validate(&pb, 20, 1_000, 1_000).is_ok());
    let key_pa = ReplayRecordKey::default_for_peer(pa);
    let key_pc = ReplayRecordKey::default_for_peer(pc);
    let dropped_prep = g_pre
        .check_v1_admission_readonly(&key_pc, 1, 1_070, 1_070)
        .unwrap();
    let _ = dropped_prep;
    assert_eq!(g_pre.cache_size(), 2);
    assert_eq!(
        g_pre.validate_scoped(&key_pa, 50, 1_000, 1_050),
        Err(ReplayError::Replay { peer: pa, seq: 50 })
    );
    assert_eq!(
        g_pre.validate_scoped(&key_pc, 1, 1_050, 1_050),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
}

#[test]
fn aud_c01_pending_challenge_registration_and_purge_enforce_eviction_rollback_floor() {
    let swarm_id = [0xA1u8; 16];
    let run_id = [0xA2u8; 16];
    let policy_digest = [0xA3u8; 32];
    let receiver_kp = KeyPair::from_seed([160u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([161u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([162u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([163u8; 32]).unwrap();
    let mut guard = ReplayProtection::try_with_config(4, 60)
        .unwrap()
        .try_with_max_pending_challenges(1)
        .unwrap();

    let mk_v1 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        challenge_nonce: [nonce; 32],
        issued_at_secs,
    };
    let mk_v2 = |kp: &KeyPair, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
        swarm_instance_id: swarm_id,
        run_id,
        policy_digest,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp.peer_id(),
        requested_epoch: 1,
        initial_sequence: 0,
        receiver_nonce: [nonce; 32],
        issued_at_secs,
    };

    // Establish kp1 at t=1_000, then reclaim at t=1_070 -> `evicted_max_timestamp_seen = Some(1_000)`.
    let ch1 = mk_v2(&kp1, 1, 1_000);
    guard.register_recovery_challenge_v2(ch1).unwrap();
    let sig1 = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch1)
        .unwrap();
    guard
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &sig1, 1_000)
        .unwrap();
    assert_eq!(guard.reclaim_expired(1_070), 1);

    // Wall clock steps back to `1_000`: BOTH v1 and v2 challenge registration MUST fail closed
    // with TimestampBelowFloor instead of admitting uncompletable zombie challenges into the
    // bounded `pending_challenges` table (which would otherwise block fresh challenges at t=1_050).
    assert_eq!(
        guard.register_recovery_challenge(mk_v1(&kp2, 2, 1_000)),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_000,
            floor: 1_001,
        })
    );
    assert_eq!(
        guard.register_recovery_challenge_v2(mk_v2(&kp2, 3, 1_000)),
        Err(ReplayError::TimestampBelowFloor {
            ts: 1_000,
            floor: 1_001,
        })
    );
    assert_eq!(guard.pending_challenge_count(), 0);

    // A fresh challenge above the eviction rollback floor succeeds immediately at t=1_050.
    guard
        .register_recovery_challenge_v2(mk_v2(&kp3, 4, 1_050))
        .unwrap();
    assert_eq!(guard.pending_challenge_count(), 1);
}

#[test]
fn aud_c01_epoch_rotation_preserves_prior_expiry_and_blocks_skewed_replay_revival() {
    let swarm_id = [0xB1u8; 16];
    let run_id = [0xB2u8; 16];
    let policy_digest = [0xB3u8; 32];
    let receiver_kp = KeyPair::from_seed([170u8; 32]).unwrap();
    let kp1 = KeyPair::from_seed([171u8; 32]).unwrap();
    let kp2 = KeyPair::from_seed([172u8; 32]).unwrap();
    let kp3 = KeyPair::from_seed([173u8; 32]).unwrap();

    // 1. V1 GenesisRosterBootstrap on a STRICTLY MONOTONIC forward clock:
    //    kp1 accepts a valid future-skewed epoch-1 packet (ts=1_050, now=1_000 -> exp=1_110),
    //    then rotates to epoch 2 at now=1_001. Rotating MUST NOT shrink kp1's expiry to 1_061
    //    and permit premature eviction + exact replay of the epoch-1 packet at now=1_063!
    let mut g_v1 = ReplayProtection::try_with_config(2, 60)
        .unwrap()
        .with_startup_policy(ReplayStartupPolicyV1::GenesisRosterBootstrap);
    let key1_e1 = ReplayRecordKey::new(swarm_id, kp1.peer_id(), 1);
    let key2_e0 = ReplayRecordKey::new(swarm_id, kp2.peer_id(), 0);
    let key3_e0 = ReplayRecordKey::new(swarm_id, kp3.peer_id(), 0);

    assert!(g_v1.validate_scoped(&key1_e1, 5, 1_050, 1_000).is_ok());
    assert!(g_v1.validate_scoped(&key2_e0, 1, 1_002, 1_001).is_ok());

    let rot_v1 = SessionHandshakeChallenge {
        swarm_instance_id: swarm_id,
        receiver_peer: receiver_kp.peer_id(),
        sender_peer: kp1.peer_id(),
        requested_epoch: 2,
        initial_sequence: 0,
        challenge_nonce: [0x4Au8; 32],
        issued_at_secs: 1_001,
    };
    g_v1.register_recovery_challenge(rot_v1).unwrap();
    let rot_sig_v1 = MessageAuth::new(kp1.clone()).sign_session_handshake(&rot_v1);
    g_v1.complete_recovery_handshake(swarm_id, kp1.public_key(), &rot_sig_v1, 1_001)
        .unwrap();

    // At now=1_062, kp2 is still active (exp=1_062) and kp1's prior window runs until 1_110:
    // kp3 MUST fail with CacheFull instead of evicting kp1!
    assert_eq!(
        g_v1.validate_scoped(&key3_e0, 1, 1_062, 1_062),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
    // At now=1_063, kp2 expires so kp3 fits, while kp1 remains protected against epoch-1 replay.
    assert!(g_v1.validate_scoped(&key3_e0, 1, 1_063, 1_063).is_ok());
    assert_eq!(
        g_v1.validate_scoped(&key1_e1, 5, 1_050, 1_063),
        Err(ReplayError::StaleSessionEpoch {
            peer: kp1.peer_id(),
            current_epoch: 2,
            received_epoch: 1,
        })
    );

    // 2. V2 RequireSessionHandshake parity: rotating epoch 1->2 at now=1_001 after seeing ts=1_050
    //    MUST preserve kp1's expiry floor (1_110) so kp3 cannot evict kp1 at now=1_062.
    let mut g_v2 = ReplayProtection::try_with_config(2, 60).unwrap();
    let mk_v2 =
        |kp: &KeyPair, epoch: u64, nonce: u8, issued_at_secs: u32| SessionHandshakeChallengeV2 {
            swarm_instance_id: swarm_id,
            run_id,
            policy_digest,
            receiver_peer: receiver_kp.peer_id(),
            sender_peer: kp.peer_id(),
            requested_epoch: epoch,
            initial_sequence: 0,
            receiver_nonce: [nonce; 32],
            issued_at_secs,
        };
    let ch1_e1 = mk_v2(&kp1, 1, 1, 1_000);
    g_v2.register_recovery_challenge_v2(ch1_e1).unwrap();
    let sig1_e1 = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch1_e1)
        .unwrap();
    let v2_key1_e1 = g_v2
        .complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &sig1_e1, 1_000)
        .unwrap();
    assert!(g_v2
        .validate_session_v2_at(&v2_key1_e1, 5, 1_050, 1_000)
        .is_ok());

    let ch2_e1 = mk_v2(&kp2, 1, 2, 1_002);
    g_v2.register_recovery_challenge_v2(ch2_e1).unwrap();
    let sig2_e1 = MessageAuth::new(kp2.clone())
        .sign_session_handshake_v2(&ch2_e1)
        .unwrap();
    g_v2.complete_recovery_handshake_v2(swarm_id, run_id, kp2.public_key(), &sig2_e1, 1_002)
        .unwrap();

    let ch1_e2 = mk_v2(&kp1, 2, 3, 1_001);
    g_v2.register_recovery_challenge_v2(ch1_e2).unwrap();
    let sig1_e2 = MessageAuth::new(kp1.clone())
        .sign_session_handshake_v2(&ch1_e2)
        .unwrap();
    g_v2.complete_recovery_handshake_v2(swarm_id, run_id, kp1.public_key(), &sig1_e2, 1_001)
        .unwrap();

    let ch3_e1 = mk_v2(&kp3, 1, 4, 1_062);
    g_v2.register_recovery_challenge_v2(ch3_e1).unwrap();
    let sig3_e1 = MessageAuth::new(kp3.clone())
        .sign_session_handshake_v2(&ch3_e1)
        .unwrap();
    assert_eq!(
        g_v2.complete_recovery_handshake_v2(swarm_id, run_id, kp3.public_key(), &sig3_e1, 1_062),
        Err(ReplayError::CacheFull { capacity: 2 })
    );
    assert_eq!(
        g_v2.active_v2_session(swarm_id, run_id, &kp1.peer_id())
            .map(|(ep, _)| ep),
        Some(2)
    );
}
