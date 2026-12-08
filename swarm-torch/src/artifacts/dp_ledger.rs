//! Rényi Differential Privacy (`RDP`) durable pre-release ledger (`ADR-0023` §4.2, `W12-03`, `ST-02`, `Wave 16B`, `Wave 17B-2`).
//!
//! Supports two strictly segregated, non-mixable run classifications:
//! - [`EXPERIMENTAL_DP_CLASSIFICATION_V1`] (`guarantees_differential_privacy = false`):
//!   hypothetical RDP budget tracking only (no noise injection claimed).
//! - [`VERIFIED_DP_CLASSIFICATION_V1`] (`guarantees_differential_privacy = true`):
//!   certified `DpFedAvgV1` mechanism rounds backed by a sealed
//!   [`swarm_torch_core::dp::VerifiedDpMechanismRoundV1`] proof token with OS CSPRNG provenance.
//!
//! ## Wave 17B-2 Exact Canonical Replay Contract (Amendment C)
//! - All new durable writes emit native [`DpLedgerEntryV2`] (`schema_version = "swarmtorch.dp_ledger.v2"`)
//!   bound to [`CanonicalDpProfileIdentityV2`] using canonical lowercase little-endian IEEE-754 hex
//!   encodings (zero float drift, canonical `+0.0`, nonfinite rejected) and
//!   [`DP_NUMERICAL_CONTRACT_VERSION_V2`].
//! - Every native V2 ledger entry MUST bit-exactly match `StepUpper_v` -> `AddUpper_v` -> `ConvertUpper_v`
//!   in exact fold order from its authenticated event descriptor (zero float tolerances; 1-ULP
//!   tamper, `0.0` steps, profile drift, unknown contract versions, and conflicting duplicate
//!   `receipt_id`/`attempt_id` values all fail closed).
//! - Legacy `swarmtorch.dp_ledger.v1` ledgers remain readable for read-only inspection
//!   ([`DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat`]) and support explicit conservative
//!   componentwise-max migration ([`migrate_legacy_v1_dp_ledger_to_v2`]) that preserves provenance
//!   and blocks further evaluation if exhaustion is detected.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use swarm_torch_core::crypto::{sha256_slices, CryptoError, PrivacyAccountantHook};
use swarm_torch_core::dp::{
    compute_discrete_sigma_z_v1, convert_rdp_to_approx_dp_v1,
    verified_dp_adjacency_subsampling_supported_v1, DpAdjacencyV1, DpConversionFormulaV1,
    DpMechanismProfileV1, DpUnitV1, PrivacyAccountingClassificationV1, RdpAccountantV1,
    VerifiedDpMechanismRoundV1, DP_DISCRETE_LATTICE_RADIUS_V1, RDP_GRID_LEN,
};
use swarm_torch_core::dp_enclosure::{
    compose_rdp_schedules_upper_v2, compute_round_rdp_schedule_enclosure_v2,
    convert_rdp_to_approx_dp_enclosure_v2, decode_f32_canonical_le_hex,
    decode_f64_canonical_le_hex, encode_f32_canonical_le_hex, encode_f64_canonical_le_hex,
    validate_dp_numerical_contract_version_v2, DpApproxConversionV2, DP_MAX_CHARGED_ATTEMPTS_V2,
    DP_MAX_SIGMA_EFF_V2, DP_MAX_SUBSAMPLING_Q_V2, DP_MAX_TARGET_DELTA_V2, DP_MIN_SIGMA_EFF_V2,
    DP_MIN_SUBSAMPLING_Q_V2, DP_MIN_TARGET_DELTA_V2, DP_NUMERICAL_CONTRACT_VERSION_V2,
};
use swarm_torch_core::observe::RunId;

use super::bundle::{ManifestV1, RunArtifactBundle};
use super::io::{
    append_ndjson_confined, decode_hex_exact, hex_lower, open_confined_regular_read,
    parse_ndjson_slice_bounded, read_bytes_bounded_from_file, DurabilityPolicyV1, MAX_NDJSON_LINES,
    MAX_NDJSON_LINE_BYTES, MAX_SINGLE_ARTIFACT_BYTES,
};

/// Canonical relative path of the durable DP release ledger inside a run bundle.
pub const DP_LEDGER_REL_PATH: &str = "dp/ledger.ndjson";

/// Legacy schema identifier for historical `v1` DP ledger entries (read-only compatibility + migration).
pub const DP_LEDGER_SCHEMA_V1: &str = "swarmtorch.dp_ledger.v1";

/// Canonical native schema identifier for Wave 17B-2 bit-exact DP ledger entries.
pub const DP_LEDGER_SCHEMA_V2: &str = "swarmtorch.dp_ledger.v2";

/// Version identifier for the certified discrete-Gaussian mechanism bound contract.
pub const DP_MECHANISM_BOUND_VERSION_V1: &str = "swarmtorch.dp.mechanism.v1";

/// Version identifier for the fixed 16-order Rényi grid (`RDP_ALPHA_GRID_V1`).
pub const DP_ORDER_GRID_VERSION_V1: &str = "swarmtorch.dp.rdp_grid.v1";

/// Version identifier for outward composition (`AddUpper_v`).
pub const DP_COMPOSITION_VERSION_V2: &str = "swarmtorch.dp.add_upper.v2";

/// Version identifier for outward RDP-to-approximate-DP conversion (`ConvertUpper_v`).
pub const DP_CONVERSION_VERSION_V2: &str = "swarmtorch.dp.convert_upper.v2";

/// Explicit accounting classification string emitted for experimental budget-only ledgers (`ST-02`).
pub const EXPERIMENTAL_DP_CLASSIFICATION_V1: &str = "experimental_hypothetical_budget_only";

/// Explicit accounting classification string emitted for certified `DpFedAvgV1` ledgers (`ST-02`, `Wave 16B`).
pub const VERIFIED_DP_CLASSIFICATION_V1: &str = "verified_mechanism_protected";

/// Canonical human-readable scope and observer-model notice shared across report and MCP inspector
/// consumers (`AUD-H02`, `Wave 17B-2`).
pub fn dp_mechanism_notice_v1(guarantees_dp: bool) -> &'static str {
    if guarantees_dp {
        "Certified DpFedAvgV1 mechanism protected: exact integer-lattice L2 clipping (B=65536), exact i128 summation, Canonne-Kamath-Steinke (2020) Discrete Gaussian noise, and Poisson(q) cohort subsampling under the trusted central coordinator model (protecting against external bundle observers)."
    } else {
        "Experimental hypothetical RDP budget accounting only: no calibrated differential privacy noise injection is claimed for this run."
    }
}

fn default_accounting_classification() -> String {
    EXPERIMENTAL_DP_CLASSIFICATION_V1.to_string()
}

/// Canonical bit-exact profile identity binding mechanism, numerical contract, grid, composition,
/// conversion, privacy unit/adjacency, exact hex parameters, discrete lattice parameters, and
/// budget policy (`Wave 17B-2`, Amendment C).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalDpProfileIdentityV2 {
    /// Mechanism bound version (`"swarmtorch.dp.mechanism.v1"`).
    pub mechanism_bound_version: String,
    /// Outward-enclosure numerical contract version (`"swarmtorch.dp.numerical.v2"`).
    pub numerical_contract_version: String,
    /// Fixed Rényi order grid version (`"swarmtorch.dp.rdp_grid.v1"`).
    pub order_grid_version: String,
    /// Outward composition version (`"swarmtorch.dp.add_upper.v2"`).
    pub composition_version: String,
    /// Outward conversion version (`"swarmtorch.dp.convert_upper.v2"`).
    pub conversion_version: String,
    /// Explicit accounting classification (`"verified_mechanism_protected"` or `"experimental_hypothetical_budget_only"`).
    pub accounting_classification: String,
    /// Whether genuine certified `DpFedAvgV1` Differential Privacy protection is claimed.
    pub guarantees_differential_privacy: bool,
    /// Privacy unit (`ClientLevel` or `ExampleLevel`).
    pub unit: DpUnitV1,
    /// Adjacency relation (`AddRemoveOne` or `ReplaceOne`).
    pub adjacency: DpAdjacencyV1,
    /// RDP-to-DP conversion formula (`Mironov2017` or `Balle2020Tight`).
    pub conversion_formula: DpConversionFormulaV1,
    /// Exact canonical 8-char lowercase LE IEEE-754 hex of `clipping_radius_tau`.
    pub clipping_radius_tau_hex: String,
    /// Exact canonical 8-char lowercase LE IEEE-754 hex of `noise_multiplier`.
    pub noise_multiplier_hex: String,
    /// Exact canonical 16-char lowercase LE IEEE-754 hex of `target_delta`.
    pub target_delta_hex: String,
    /// Exact canonical 16-char lowercase LE IEEE-754 hex of `max_epsilon` (budget policy).
    pub max_epsilon_hex: String,
    /// Integer lattice clipping radius $B$ for certified runs (`Some(65536)`), `None` for experimental.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lattice_clip_radius_b: Option<u64>,
    /// Certified integer discrete Gaussian scale $\sigma_{\mathbb{Z}}$ (`Some(...)` when certified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discrete_sigma_z: Option<u64>,
    /// Deterministic SHA-256 hex digest over all canonical fields above.
    pub profile_digest_sha256: String,
}

impl CanonicalDpProfileIdentityV2 {
    /// Construct and sign-digest a canonical profile identity from a validated [`DpMechanismProfileV1`].
    pub fn from_profile(profile: DpMechanismProfileV1) -> Result<Self, CryptoError> {
        profile.validate()?;
        let (accounting_classification, guarantees_differential_privacy, lattice_b, discrete_sz) =
            match profile.classification {
                PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly => (
                    EXPERIMENTAL_DP_CLASSIFICATION_V1.to_string(),
                    false,
                    None,
                    None,
                ),
                PrivacyAccountingClassificationV1::VerifiedMechanismProtected => {
                    if profile.unit != DpUnitV1::ClientLevel {
                        return Err(CryptoError::InvalidPrivacyParameter);
                    }
                    let sz = compute_discrete_sigma_z_v1(profile.noise_multiplier)?;
                    (
                        VERIFIED_DP_CLASSIFICATION_V1.to_string(),
                        true,
                        Some(DP_DISCRETE_LATTICE_RADIUS_V1),
                        Some(sz),
                    )
                }
            };

        let mut id = Self {
            mechanism_bound_version: DP_MECHANISM_BOUND_VERSION_V1.to_string(),
            numerical_contract_version: DP_NUMERICAL_CONTRACT_VERSION_V2.to_string(),
            order_grid_version: DP_ORDER_GRID_VERSION_V1.to_string(),
            composition_version: DP_COMPOSITION_VERSION_V2.to_string(),
            conversion_version: DP_CONVERSION_VERSION_V2.to_string(),
            accounting_classification,
            guarantees_differential_privacy,
            unit: profile.unit,
            adjacency: profile.adjacency,
            conversion_formula: profile.conversion_formula,
            clipping_radius_tau_hex: encode_f32_canonical_le_hex(profile.clipping_radius_tau)?,
            noise_multiplier_hex: encode_f32_canonical_le_hex(profile.noise_multiplier)?,
            target_delta_hex: encode_f64_canonical_le_hex(profile.target_delta)?,
            max_epsilon_hex: encode_f64_canonical_le_hex(profile.max_epsilon)?,
            lattice_clip_radius_b: lattice_b,
            discrete_sigma_z: discrete_sz,
            profile_digest_sha256: String::new(),
        };
        id.profile_digest_sha256 = id.compute_canonical_digest_hex();
        Ok(id)
    }

    fn compute_canonical_digest_hex(&self) -> String {
        let unit_tag: &[u8] = match self.unit {
            DpUnitV1::ClientLevel => b"client_level",
            DpUnitV1::ExampleLevel => b"example_level",
        };
        let adj_tag: &[u8] = match self.adjacency {
            DpAdjacencyV1::AddRemoveOne => b"add_remove_one",
            DpAdjacencyV1::ReplaceOne => b"replace_one",
        };
        let conv_tag: &[u8] = match self.conversion_formula {
            DpConversionFormulaV1::Mironov2017 => b"mironov_2017",
            DpConversionFormulaV1::Balle2020Tight => b"balle_2020_tight",
        };
        let gdp_byte = [u8::from(self.guarantees_differential_privacy)];
        let lb_present = [u8::from(self.lattice_clip_radius_b.is_some())];
        let lb_bytes = self.lattice_clip_radius_b.unwrap_or(0).to_le_bytes();
        let sz_present = [u8::from(self.discrete_sigma_z.is_some())];
        let sz_bytes = self.discrete_sigma_z.unwrap_or(0).to_le_bytes();

        let digest = sha256_slices(&[
            b"swarmtorch.dp.profile_identity.v2\0",
            self.mechanism_bound_version.as_bytes(),
            b"\0",
            self.numerical_contract_version.as_bytes(),
            b"\0",
            self.order_grid_version.as_bytes(),
            b"\0",
            self.composition_version.as_bytes(),
            b"\0",
            self.conversion_version.as_bytes(),
            b"\0",
            self.accounting_classification.as_bytes(),
            b"\0",
            &gdp_byte,
            unit_tag,
            b"\0",
            adj_tag,
            b"\0",
            conv_tag,
            b"\0",
            self.clipping_radius_tau_hex.as_bytes(),
            b"\0",
            self.noise_multiplier_hex.as_bytes(),
            b"\0",
            self.target_delta_hex.as_bytes(),
            b"\0",
            self.max_epsilon_hex.as_bytes(),
            b"\0",
            &lb_present,
            &lb_bytes,
            &sz_present,
            &sz_bytes,
        ]);
        hex_lower(&digest)
    }

    /// Validate all version tags, hex encodings, certified lattice bounds, and the canonical digest,
    /// returning the exact decoded [`DpMechanismProfileV1`].
    pub fn validate_and_decode(&self) -> io::Result<DpMechanismProfileV1> {
        if validate_dp_numerical_contract_version_v2(&self.numerical_contract_version).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "unsupported privacy numerical contract version '{}'",
                    self.numerical_contract_version
                ),
            ));
        }
        if self.mechanism_bound_version != DP_MECHANISM_BOUND_VERSION_V1
            || self.order_grid_version != DP_ORDER_GRID_VERSION_V1
            || self.composition_version != DP_COMPOSITION_VERSION_V2
            || self.conversion_version != DP_CONVERSION_VERSION_V2
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "unsupported DP profile contract component version",
            ));
        }

        let classification = match (
            self.guarantees_differential_privacy,
            self.accounting_classification.as_str(),
        ) {
            (false, EXPERIMENTAL_DP_CLASSIFICATION_V1) => {
                PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly
            }
            (true, VERIFIED_DP_CLASSIFICATION_V1) => {
                PrivacyAccountingClassificationV1::VerifiedMechanismProtected
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid DP accounting classification / guarantees_differential_privacy pair",
                ));
            }
        };

        let clipping_radius_tau = decode_f32_canonical_le_hex(&self.clipping_radius_tau_hex)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid canonical clipping_radius_tau_hex",
                )
            })?;
        let noise_multiplier =
            decode_f32_canonical_le_hex(&self.noise_multiplier_hex).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid canonical noise_multiplier_hex",
                )
            })?;
        let target_delta = decode_f64_canonical_le_hex(&self.target_delta_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical target_delta_hex",
            )
        })?;
        let max_epsilon = decode_f64_canonical_le_hex(&self.max_epsilon_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical max_epsilon_hex",
            )
        })?;

        let profile = DpMechanismProfileV1 {
            unit: self.unit,
            adjacency: self.adjacency,
            clipping_radius_tau,
            noise_multiplier,
            target_delta,
            max_epsilon,
            conversion_formula: self.conversion_formula,
            classification,
        };
        let canonical = Self::from_profile(profile).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "DP profile parameters violate frozen Wave 17B-1 domain or certified constraints",
            )
        })?;

        decode_hex_exact::<32>(&self.profile_digest_sha256)?;
        if self != &canonical {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CanonicalDpProfileIdentityV2 fields or profile_digest_sha256 mismatch canonical profile",
            ));
        }

        Ok(profile)
    }
}

/// Provenance attached to a conservative componentwise-max legacy `v1 -> v2` migration anchor
/// (`Wave 17B-2`, Amendment C).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyDpMigrationProvenanceV1 {
    /// Original schema migrated from (`"swarmtorch.dp_ledger.v1"`).
    pub source_schema_version: String,
    /// SHA-256 hex digest of the exact raw legacy `dp/ledger.ndjson` bytes migrated.
    pub source_ledger_sha256: String,
    /// Number of legacy entries collapsed into this conservative baseline (`>= 1`).
    pub legacy_entry_count: u64,
    /// Exact canonical LE IEEE-754 hex of the legacy V1 last recorded cumulative RDP vector.
    pub v1_last_cumulative_rdp_orders_hex: Vec<String>,
    /// Exact canonical LE IEEE-754 hex of the exact outward V2 replay over all legacy steps.
    pub replayed_v2_cumulative_rdp_orders_hex: Vec<String>,
    /// True iff the conservative componentwise-max baseline already exceeded `max_epsilon` or `T_max`
    /// at migration time (blocks all subsequent evaluation/admission while remaining inspectable).
    pub budget_exhausted_at_migration: bool,
}

/// One durable Wave 17B-2 native bit-exact DP accounting record in `dp/ledger.ndjson`
/// (`schema_version = "swarmtorch.dp_ledger.v2"`, `ADR-0023` §4.2, Amendment C).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpLedgerEntryV2 {
    /// Schema marker (`"swarmtorch.dp_ledger.v2"`).
    pub schema_version: String,
    /// Deterministic 64-char hex idempotency receipt key.
    pub receipt_id: String,
    /// Unique 64-char hex attempt identifier (prevents conflicting duplicate attempt payloads).
    pub attempt_id: String,
    /// Round identifier (synchronous round or sequential async step).
    pub round_id: u64,
    /// Parent checkpoint SHA-256 hex digest active when the debit occurred.
    pub parent_digest_hex: String,
    /// Canonical bit-exact profile identity invariant across the entire run.
    pub profile_identity: CanonicalDpProfileIdentityV2,
    /// Exact canonical 16-char LE IEEE-754 hex of per-attempt subsampling rate $q$.
    pub subsampling_rate_q_hex: String,
    /// Exact canonical 8-char LE IEEE-754 hex of per-step clipping radius $\tau$.
    pub step_clipping_radius_tau_hex: String,
    /// Exact canonical 16-char LE IEEE-754 hex of `StepUpper_v(d_t, alpha_i)` (16 orders).
    pub step_rdp_orders_hex: Vec<String>,
    /// Exact canonical 16-char LE IEEE-754 hex of `AddUpper_v(C_{t-1}, r_t)` (16 orders).
    pub cumulative_rdp_orders_hex: Vec<String>,
    /// Exact canonical 16-char LE IEEE-754 hex of `ConvertUpper_v(C_t, delta, formula).epsilon_upper`.
    pub converted_epsilon_hex: String,
    /// Deterministic grid index in `0..RDP_GRID_LEN` achieving `converted_epsilon_hex`.
    pub optimal_order_index: usize,
    /// Exact canonical 16-char LE IEEE-754 hex of `RDP_ALPHA_GRID_V1[optimal_order_index]`.
    pub optimal_alpha_hex: String,
    /// Monotonic count of charged attempts/rounds (`1..=DP_MAX_CHARGED_ATTEMPTS_V2`).
    pub committed_rounds: u64,
    /// Unix nanosecond timestamp when the debit was sealed.
    pub ts_unix_ns: u64,
    /// Whether this charged entry represents a crash-abandoned attempt (counts toward spend & $T_{\max}$).
    #[serde(default)]
    pub abandoned_attempt: bool,
    /// Present only on the initial anchor entry produced by [`migrate_legacy_v1_dp_ledger_to_v2`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_migration_provenance: Option<LegacyDpMigrationProvenanceV1>,
}

impl DpLedgerEntryV2 {
    /// Decode `cumulative_rdp_orders_hex` into exact `[f64; RDP_GRID_LEN]`.
    pub fn cumulative_rdp_orders_f64(&self) -> io::Result<[f64; RDP_GRID_LEN]> {
        decode_hex_order_vec(&self.cumulative_rdp_orders_hex, "cumulative_rdp_orders_hex")
    }

    /// Decode `step_rdp_orders_hex` into exact `[f64; RDP_GRID_LEN]`.
    pub fn step_rdp_orders_f64(&self) -> io::Result<[f64; RDP_GRID_LEN]> {
        decode_hex_order_vec(&self.step_rdp_orders_hex, "step_rdp_orders_hex")
    }

    /// Decode exact `converted_epsilon_hex`.
    pub fn converted_epsilon_f64(&self) -> io::Result<f64> {
        decode_f64_canonical_le_hex(&self.converted_epsilon_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical converted_epsilon_hex",
            )
        })
    }

    /// Decode exact `optimal_alpha_hex`.
    pub fn optimal_alpha_f64(&self) -> io::Result<f64> {
        decode_f64_canonical_le_hex(&self.optimal_alpha_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical optimal_alpha_hex",
            )
        })
    }

    /// Decode exact `subsampling_rate_q_hex`.
    pub fn subsampling_rate_q_f64(&self) -> io::Result<f64> {
        decode_f64_canonical_le_hex(&self.subsampling_rate_q_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical subsampling_rate_q_hex",
            )
        })
    }

    /// Project a validated V2 entry into the read-only [`DpLedgerEntryV1`] view shape.
    pub fn to_v1_projection(&self) -> io::Result<DpLedgerEntryV1> {
        let profile = self.profile_identity.validate_and_decode()?;
        let step_tau =
            decode_f32_canonical_le_hex(&self.step_clipping_radius_tau_hex).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid canonical step_clipping_radius_tau_hex",
                )
            })?;
        Ok(DpLedgerEntryV1 {
            schema_version: self.schema_version.clone(),
            receipt_id: self.receipt_id.clone(),
            round_id: self.round_id,
            parent_digest_hex: self.parent_digest_hex.clone(),
            cumulative_rdp_orders: self.cumulative_rdp_orders_f64()?.to_vec(),
            converted_epsilon: self.converted_epsilon_f64()?,
            optimal_alpha: self.optimal_alpha_f64()?,
            target_delta: profile.target_delta,
            subsampling_rate_q: self.subsampling_rate_q_f64()?,
            clipping_radius_tau: step_tau,
            noise_multiplier: profile.noise_multiplier,
            unit: profile.unit,
            adjacency: profile.adjacency,
            conversion_formula: profile.conversion_formula,
            committed_rounds: self.committed_rounds,
            ts_unix_ns: self.ts_unix_ns,
            guarantees_differential_privacy: self.profile_identity.guarantees_differential_privacy,
            accounting_classification: self.profile_identity.accounting_classification.clone(),
        })
    }
}

/// Replay verification mode established for a validated `dp/ledger.ndjson` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DpLedgerReplayModeV1 {
    /// Every entry verified bit-for-bit via `StepUpper_v -> AddUpper_v -> ConvertUpper_v`.
    ExactCanonicalV2,
    /// Migrated conservatively from legacy V1 via componentwise-max anchor, with subsequent entries
    /// verified bit-for-bit.
    ExactCanonicalV2FromLegacyMigration,
    /// Unmigrated legacy `swarmtorch.dp_ledger.v1` ledger inspected read-only.
    LegacyV1ReadOnlyCompat,
}

/// Complete validated replay result for a `dp/ledger.ndjson` byte slice (`Wave 17B-2`).
#[derive(Debug, Clone)]
pub struct ValidatedDpLedgerV2 {
    /// Exact replay mode achieved.
    pub replay_mode: DpLedgerReplayModeV1,
    /// Numerical contract version bound to a non-empty V2 ledger (`None` for empty or legacy V1 ledgers).
    pub numerical_contract_version: Option<String>,
    /// Canonical profile identity (present for non-empty V2 ledgers).
    pub profile_identity: Option<CanonicalDpProfileIdentityV2>,
    /// Validated native V2 entries (empty for legacy V1 or empty ledgers).
    pub entries_v2: Vec<DpLedgerEntryV2>,
    /// Read-only projection view (`DpLedgerEntryV1`) for compatibility consumers.
    pub entries_v1_view: Vec<DpLedgerEntryV1>,
    /// Conservative cumulative 16-order RDP upper bound (exact for V2; componentwise-max outward
    /// replay `max(v1_last, replayed_v2)` for legacy V1; `None` when empty).
    pub conservative_cumulative_rdp_orders: Option<[f64; RDP_GRID_LEN]>,
    /// Conservative converted $\varepsilon^U(\delta)$ from `conservative_cumulative_rdp_orders`
    /// (`None` when empty).
    pub conservative_converted_epsilon: Option<f64>,
    /// Optimal Rényi order $\alpha^*$ corresponding to `conservative_converted_epsilon` (`None` when empty).
    pub conservative_optimal_alpha: Option<f64>,
    /// True iff a legacy migration detected budget exhaustion at the migration baseline.
    pub budget_exhausted_at_migration: bool,
    /// Number of charged entries marked `abandoned_attempt == true`.
    pub abandoned_attempt_count: u64,
}

impl ValidatedDpLedgerV2 {
    /// Canonical empty validated ledger state (0 entries; no replay metadata claimed).
    pub fn empty() -> Self {
        Self {
            replay_mode: DpLedgerReplayModeV1::ExactCanonicalV2,
            numerical_contract_version: None,
            profile_identity: None,
            entries_v2: Vec::new(),
            entries_v1_view: Vec::new(),
            conservative_cumulative_rdp_orders: None,
            conservative_converted_epsilon: None,
            conservative_optimal_alpha: None,
            budget_exhausted_at_migration: false,
            abandoned_attempt_count: 0,
        }
    }
}

/// One legacy/projection DP accounting record (`swarmtorch.dp_ledger.v1` compatibility shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpLedgerEntryV1 {
    /// Schema marker (`"swarmtorch.dp_ledger.v1"` on legacy disk files, or `"swarmtorch.dp_ledger.v2"` on projections).
    pub schema_version: String,
    /// Deterministic idempotency receipt key preventing duplicate debits across retries.
    pub receipt_id: String,
    /// Round identifier (for synchronous rounds) or sequential commit round (for async steps).
    pub round_id: u64,
    /// Parent checkpoint SHA-256 hex digest active when the debit occurred.
    pub parent_digest_hex: String,
    /// Cumulative 16-order Rényi divergence array $\sum_t \rho_t(\alpha)$ AFTER this debit.
    pub cumulative_rdp_orders: Vec<f64>,
    /// Tightest converted $\varepsilon(\delta)$ after this debit.
    pub converted_epsilon: f64,
    /// Optimal Rényi order $\alpha^*$ minimizing $\varepsilon(\delta)$.
    pub optimal_alpha: f64,
    /// Configured failure probability $\delta$.
    pub target_delta: f64,
    /// Round subsampling rate $q \in (0, 1]$.
    pub subsampling_rate_q: f64,
    /// Applied $\ell_2$ clipping threshold $\tau$.
    pub clipping_radius_tau: f32,
    /// Gaussian noise multiplier $\sigma$.
    pub noise_multiplier: f32,
    /// Privacy unit (`ClientLevel` or `ExampleLevel`).
    pub unit: DpUnitV1,
    /// Adjacency relation (`AddRemoveOne` or `ReplaceOne`).
    pub adjacency: DpAdjacencyV1,
    /// RDP-to-DP conversion formula (`Mironov2017` or `Balle2020Tight`).
    pub conversion_formula: DpConversionFormulaV1,
    /// Monotonic count of debited rounds (`>= 1`).
    pub committed_rounds: u64,
    /// Monotonic Unix nanosecond timestamp when the pre-release debit was sealed.
    pub ts_unix_ns: u64,
    /// Whether genuine certified `DpFedAvgV1` Differential Privacy protection was executed
    /// (`true` only for [`VERIFIED_DP_CLASSIFICATION_V1`]; `false` for [`EXPERIMENTAL_DP_CLASSIFICATION_V1`]).
    #[serde(default)]
    pub guarantees_differential_privacy: bool,
    /// Explicit accounting classification (`"verified_mechanism_protected"` or `"experimental_hypothetical_budget_only"`).
    #[serde(default = "default_accounting_classification")]
    pub accounting_classification: String,
}

#[derive(Debug, Deserialize)]
struct SchemaVersionPeek {
    schema_version: String,
}

fn encode_order_vec_hex(orders: &[f64; RDP_GRID_LEN]) -> Result<Vec<String>, CryptoError> {
    let mut out = Vec::with_capacity(RDP_GRID_LEN);
    for &v in orders {
        out.push(encode_f64_canonical_le_hex(v)?);
    }
    Ok(out)
}

fn decode_hex_order_vec(hexes: &[String], label: &str) -> io::Result<[f64; RDP_GRID_LEN]> {
    if hexes.len() != RDP_GRID_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label} must have exactly {RDP_GRID_LEN} entries"),
        ));
    }
    let mut out = [0.0f64; RDP_GRID_LEN];
    for (i, h) in hexes.iter().enumerate() {
        let val = decode_f64_canonical_le_hex(h).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid canonical float hex in {label}[{i}]"),
            )
        })?;
        if val.is_sign_negative() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("negative value in {label}[{i}]"),
            ));
        }
        out[i] = val;
    }
    Ok(out)
}

/// Derive a deterministic 64-char hex idempotency `receipt_id` for a DP debit step.
pub fn derive_dp_receipt_id(
    run_id: RunId,
    round_id: u64,
    parent_digest_hex: &str,
    committed_rounds_before: u64,
) -> String {
    let digest = sha256_slices(&[
        b"swarmtorch.dp.receipt.v1",
        run_id.as_bytes(),
        &round_id.to_le_bytes(),
        parent_digest_hex.as_bytes(),
        &committed_rounds_before.to_le_bytes(),
    ]);
    hex_lower(&digest)
}

/// Derive a deterministic 64-char hex idempotency `receipt_id` scoped to a specific DP `attempt_id`
/// (`Amendment D`, `Wave 17B-3`).
pub fn derive_dp_attempt_receipt_id(
    run_id: RunId,
    round_id: u64,
    parent_digest_hex: &str,
    attempt_id: &str,
    committed_rounds_before: u64,
) -> String {
    let digest = sha256_slices(&[
        b"swarmtorch.dp.attempt_receipt.v2",
        run_id.as_bytes(),
        &round_id.to_le_bytes(),
        parent_digest_hex.as_bytes(),
        attempt_id.as_bytes(),
        &committed_rounds_before.to_le_bytes(),
    ]);
    hex_lower(&digest)
}

/// Separate pre-execution privacy expenditure authorization record derived strictly from an
/// approved mechanism descriptor and conservative outward RDP cost (`Amendment D` §1, `Wave 17B-3`).
///
/// Decouples budget authorization/expenditure (needed at `AttemptSampled` under `ChargeAtSampling`
/// or at `DebitDurable` evaluation claim, and retained on `SpentAbandoned` crashes) from
/// [`DpExecutionAttestationV1`] (minted only after actual mechanism execution completes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpDebitAuthorizationV1 {
    /// 64-char lowercase hex privacy domain identifier shared across lineages consuming the same
    /// protected population.
    pub privacy_domain_id_hex: String,
    /// Bound training run identifier.
    pub run_id: RunId,
    /// Target training round identifier.
    pub round_id: u64,
    /// Unique 64-char lowercase hex attempt identifier.
    pub attempt_id: String,
    /// Deterministic 64-char lowercase hex ledger idempotency receipt key.
    pub receipt_id: String,
    /// Parent checkpoint SHA-256 hex digest active when this attempt was authorized.
    pub parent_digest_hex: String,
    /// Canonical bit-exact profile identity invariant across the privacy domain.
    pub profile_identity: CanonicalDpProfileIdentityV2,
    /// Exact canonical 16-char LE IEEE-754 hex of per-attempt subsampling rate $q$.
    pub subsampling_rate_q_hex: String,
    /// Exact canonical 8-char LE IEEE-754 hex of per-step clipping radius $\tau$.
    pub step_clipping_radius_tau_hex: String,
    /// Exact canonical 16-char LE IEEE-754 hex of `StepUpper_v(d_t, alpha_i)` (16 orders).
    pub step_rdp_orders_hex: Vec<String>,
    /// Exact canonical 16-char LE IEEE-754 hex of `AddUpper_v(C_{t-1}, r_t)` (16 orders).
    pub cumulative_rdp_orders_hex: Vec<String>,
    /// Exact canonical 16-char LE IEEE-754 hex of `ConvertUpper_v(C_t, delta, formula).epsilon_upper`.
    pub converted_epsilon_hex: String,
    /// Deterministic grid index in `0..RDP_GRID_LEN` achieving `converted_epsilon_hex`.
    pub optimal_order_index: usize,
    /// Exact canonical 16-char LE IEEE-754 hex of `RDP_ALPHA_GRID_V1[optimal_order_index]`.
    pub optimal_alpha_hex: String,
    /// Monotonic charged attempt count AFTER this debit (`1..=DP_MAX_CHARGED_ATTEMPTS_V2`).
    pub committed_rounds: u64,
    /// Monotonic privacy-domain spend sequence (separate from model generation per Global Invariant II).
    pub spend_sequence: u64,
    /// Unix nanosecond timestamp when this debit authorization was sealed.
    pub ts_unix_ns: u64,
    /// True iff this permanent charge belongs to a crash-abandoned attempt (`SpentAbandoned`).
    #[serde(default)]
    pub abandoned_attempt: bool,
}

impl DpDebitAuthorizationV1 {
    /// Derive and validate a conservative outward-enclosure debit authorization from the approved
    /// profile and prior cumulative RDP vector, without requiring a completed mechanism output.
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        privacy_domain_id_hex: String,
        run_id: RunId,
        round_id: u64,
        attempt_id: String,
        parent_digest_hex: &str,
        profile: DpMechanismProfileV1,
        step_tau: f32,
        subsampling_rate_q: f64,
        prev_cumulative_orders: &[f64; RDP_GRID_LEN],
        committed_rounds_before: u64,
        spend_sequence: u64,
        ts_unix_ns: u64,
        abandoned_attempt: bool,
    ) -> Result<Self, CryptoError> {
        if decode_hex_exact::<32>(&privacy_domain_id_hex).is_err()
            || decode_hex_exact::<32>(&attempt_id).is_err()
            || decode_hex_exact::<32>(parent_digest_hex).is_err()
            || spend_sequence == 0
        {
            return Err(CryptoError::InvalidPrivacyParameter);
        }
        let next_committed_rounds = committed_rounds_before
            .checked_add(1)
            .filter(|&n| n <= DP_MAX_CHARGED_ATTEMPTS_V2)
            .ok_or(CryptoError::PrivacyBudgetExhausted)?;
        let receipt_id = derive_dp_attempt_receipt_id(
            run_id,
            round_id,
            parent_digest_hex,
            &attempt_id,
            committed_rounds_before,
        );
        let entry = build_native_v2_entry(
            profile,
            receipt_id.clone(),
            attempt_id.clone(),
            round_id,
            parent_digest_hex,
            step_tau,
            subsampling_rate_q,
            prev_cumulative_orders,
            next_committed_rounds,
            ts_unix_ns,
            abandoned_attempt,
        )?;
        Ok(Self {
            privacy_domain_id_hex,
            run_id,
            round_id,
            attempt_id,
            receipt_id,
            parent_digest_hex: entry.parent_digest_hex,
            profile_identity: entry.profile_identity,
            subsampling_rate_q_hex: entry.subsampling_rate_q_hex,
            step_clipping_radius_tau_hex: entry.step_clipping_radius_tau_hex,
            step_rdp_orders_hex: entry.step_rdp_orders_hex,
            cumulative_rdp_orders_hex: entry.cumulative_rdp_orders_hex,
            converted_epsilon_hex: entry.converted_epsilon_hex,
            optimal_order_index: entry.optimal_order_index,
            optimal_alpha_hex: entry.optimal_alpha_hex,
            committed_rounds: entry.committed_rounds,
            spend_sequence,
            ts_unix_ns,
            abandoned_attempt,
        })
    }

    /// Project this authorization into the sanitized public [`DpLedgerEntryV2`] representation
    /// (never leaking private cohort membership, participant counts, or raw client updates).
    pub fn to_ledger_entry_v2(&self, abandoned_override: Option<bool>) -> DpLedgerEntryV2 {
        DpLedgerEntryV2 {
            schema_version: DP_LEDGER_SCHEMA_V2.to_string(),
            receipt_id: self.receipt_id.clone(),
            attempt_id: self.attempt_id.clone(),
            round_id: self.round_id,
            parent_digest_hex: self.parent_digest_hex.clone(),
            profile_identity: self.profile_identity.clone(),
            subsampling_rate_q_hex: self.subsampling_rate_q_hex.clone(),
            step_clipping_radius_tau_hex: self.step_clipping_radius_tau_hex.clone(),
            step_rdp_orders_hex: self.step_rdp_orders_hex.clone(),
            cumulative_rdp_orders_hex: self.cumulative_rdp_orders_hex.clone(),
            converted_epsilon_hex: self.converted_epsilon_hex.clone(),
            optimal_order_index: self.optimal_order_index,
            optimal_alpha_hex: self.optimal_alpha_hex.clone(),
            committed_rounds: self.committed_rounds,
            ts_unix_ns: self.ts_unix_ns,
            abandoned_attempt: abandoned_override.unwrap_or(self.abandoned_attempt),
            legacy_migration_provenance: None,
        }
    }
}

/// Completed-execution mechanism attestation bound strictly to the actual sanitized output of a
/// certified [`VerifiedDpMechanismRoundV1`] proof (`Amendment D` §1, `Wave 17B-3`).
///
/// Deliberately omits private sampling cohort commitments, realized participant counts, and
/// clipped counts so it remains safe across the trusted-coordinator observer boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DpExecutionAttestationV1 {
    /// Attempt identifier bound to the matching [`DpDebitAuthorizationV1`].
    pub attempt_id: String,
    /// Bound training run identifier.
    pub run_id: RunId,
    /// Bound round identifier.
    pub round_id: u64,
    /// Parent checkpoint SHA-256 hex digest.
    pub parent_digest_hex: String,
    /// Canonical `CanonicalDpProfileIdentityV2::profile_digest_sha256`.
    pub profile_digest_sha256: String,
    /// Exact canonical 16-char LE IEEE-754 hex of enforced subsampling rate $q$.
    pub subsampling_rate_q_hex: String,
    /// SHA-256 hex commitment to the emitted sanitized `f32` mean update vector.
    pub sanitized_output_digest_sha256_hex: String,
    /// One-way SHA-256 hex commitment to the round noise seed.
    pub noise_seed_commitment_sha256_hex: String,
    /// Integer lattice clipping radius $B$.
    pub discrete_lattice_radius_b: u64,
    /// Integer Discrete Gaussian scale parameter $\sigma_{\mathbb{Z}}$.
    pub discrete_sigma_z: u64,
    /// True iff both sampling and Discrete Gaussian noise used production-certified entropy.
    pub is_production_certified_entropy: bool,
}

impl DpExecutionAttestationV1 {
    /// Mint a completed-execution attestation exclusively from a sealed [`VerifiedDpMechanismRoundV1`].
    pub fn from_verified_proof(
        attempt_id: String,
        proof: &VerifiedDpMechanismRoundV1,
    ) -> Result<Self, CryptoError> {
        if decode_hex_exact::<32>(&attempt_id).is_err() || !proof.is_production_certified_entropy()
        {
            return Err(CryptoError::InvalidPrivacyParameter);
        }
        let profile_identity = CanonicalDpProfileIdentityV2::from_profile(*proof.profile())?;
        if !profile_identity.guarantees_differential_privacy {
            return Err(CryptoError::InvalidPrivacyParameter);
        }
        Ok(Self {
            attempt_id,
            run_id: RunId::from_bytes(*proof.run_id_bytes()),
            round_id: proof.round_id(),
            parent_digest_hex: hex_lower(proof.parent_digest_bytes()),
            profile_digest_sha256: profile_identity.profile_digest_sha256,
            subsampling_rate_q_hex: encode_f64_canonical_le_hex(proof.subsampling_rate_q())?,
            sanitized_output_digest_sha256_hex: hex_lower(proof.sanitized_output_digest_sha256()),
            noise_seed_commitment_sha256_hex: hex_lower(proof.noise_seed_commitment_sha256()),
            discrete_lattice_radius_b: proof.discrete_lattice_radius_b(),
            discrete_sigma_z: proof.discrete_sigma_z(),
            is_production_certified_entropy: proof.is_production_certified_entropy(),
        })
    }

    /// Verify that this completed-execution attestation matches `auth` across every binding field.
    pub fn validate_against_authorization(
        &self,
        auth: &DpDebitAuthorizationV1,
    ) -> Result<(), CryptoError> {
        if !self.is_production_certified_entropy
            || self.attempt_id != auth.attempt_id
            || self.run_id != auth.run_id
            || self.round_id != auth.round_id
            || self.parent_digest_hex != auth.parent_digest_hex
            || self.profile_digest_sha256 != auth.profile_identity.profile_digest_sha256
            || self.subsampling_rate_q_hex != auth.subsampling_rate_q_hex
            || auth.profile_identity.lattice_clip_radius_b != Some(self.discrete_lattice_radius_b)
            || auth.profile_identity.discrete_sigma_z != Some(self.discrete_sigma_z)
            || decode_hex_exact::<32>(&self.sanitized_output_digest_sha256_hex).is_err()
            || decode_hex_exact::<32>(&self.noise_seed_commitment_sha256_hex).is_err()
        {
            return Err(CryptoError::InvalidPrivacyParameter);
        }
        Ok(())
    }
}

fn validate_single_v2_entry_against_prev(
    prev_cumulative: &[f64; RDP_GRID_LEN],
    prev_entry: Option<&DpLedgerEntryV2>,
    entry: &DpLedgerEntryV2,
) -> io::Result<([f64; RDP_GRID_LEN], DpMechanismProfileV1)> {
    if entry.schema_version != DP_LEDGER_SCHEMA_V2 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "unsupported DP ledger schema_version '{}'",
                entry.schema_version
            ),
        ));
    }
    decode_hex_exact::<32>(&entry.receipt_id)?;
    decode_hex_exact::<32>(&entry.attempt_id)?;
    decode_hex_exact::<32>(&entry.parent_digest_hex)?;

    let profile = entry.profile_identity.validate_and_decode()?;
    if entry.committed_rounds == 0 || entry.committed_rounds > DP_MAX_CHARGED_ATTEMPTS_V2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson committed_rounds out of frozen Wave 17B-1 domain [1, 2^32]",
        ));
    }
    if entry.optimal_order_index >= RDP_GRID_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson optimal_order_index out of grid bounds",
        ));
    }

    let q = entry.subsampling_rate_q_f64()?;
    let step_tau =
        decode_f32_canonical_le_hex(&entry.step_clipping_radius_tau_hex).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid canonical step_clipping_radius_tau_hex",
            )
        })?;
    if !step_tau.is_finite() || step_tau <= 0.0 || step_tau > profile.clipping_radius_tau {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson step_clipping_radius_tau must be finite and in (0, profile.clipping_radius_tau]",
        ));
    }
    if entry.profile_identity.guarantees_differential_privacy {
        if entry.step_clipping_radius_tau_hex != entry.profile_identity.clipping_radius_tau_hex {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "certified dp/ledger.ndjson step_clipping_radius_tau drifted from canonical profile",
            ));
        }
        if !verified_dp_adjacency_subsampling_supported_v1(profile.adjacency, q) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "certified dp/ledger.ndjson (adjacency, q) pair is unsupported",
            ));
        }
    }

    let step_orders = entry.step_rdp_orders_f64()?;
    let cum_orders = entry.cumulative_rdp_orders_f64()?;
    if step_orders.iter().all(|&v| v == 0.0) || cum_orders.iter().all(|&v| v == 0.0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson zero step or cumulative RDP vector rejected",
        ));
    }

    // Recompute exact StepUpper_v from authenticated (q, sigma_eff) with ZERO float tolerance.
    let expected_step =
        compute_round_rdp_schedule_enclosure_v2(q, profile.effective_noise_multiplier()).map_err(
            |_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson step parameters failed outward-enclosure computation",
                )
            },
        )?;
    let expected_step_hex = encode_order_vec_hex(&expected_step.orders).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "failed to encode expected step RDP vector",
        )
    })?;
    if entry.step_rdp_orders_hex != expected_step_hex {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson step_rdp_orders_hex does not bit-exactly match StepUpper_v",
        ));
    }

    // Handle initial conservative legacy V1 migration anchor vs normal native V2 fold step.
    let expected_cum = match (prev_entry, &entry.legacy_migration_provenance) {
        (None, Some(mig)) => {
            if mig.source_schema_version != DP_LEDGER_SCHEMA_V1
                || mig.legacy_entry_count == 0
                || mig.legacy_entry_count != entry.committed_rounds
                || entry.abandoned_attempt
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "malformed legacy migration provenance in dp/ledger.ndjson",
                ));
            }
            decode_hex_exact::<32>(&mig.source_ledger_sha256)?;
            let v1_last = decode_hex_order_vec(
                &mig.v1_last_cumulative_rdp_orders_hex,
                "v1_last_cumulative_rdp_orders_hex",
            )?;
            let rep_v2 = decode_hex_order_vec(
                &mig.replayed_v2_cumulative_rdp_orders_hex,
                "replayed_v2_cumulative_rdp_orders_hex",
            )?;
            if v1_last.iter().all(|&v| v == 0.0) || rep_v2.iter().all(|&v| v == 0.0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy migration provenance contains all-zero cumulative orders",
                ));
            }
            if mig.legacy_entry_count == 1 {
                if mig.replayed_v2_cumulative_rdp_orders_hex != expected_step_hex {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "1-entry legacy migration anchor replayed_v2 does not bit-exactly match StepUpper_v",
                    ));
                }
            } else {
                for (&rep_val, &step_val) in rep_v2.iter().zip(expected_step.orders.iter()) {
                    if rep_val <= step_val {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "multi-entry legacy migration anchor replayed_v2 does not strictly exceed StepUpper_v",
                        ));
                    }
                }
            }
            let mut max_cum = [0.0f64; RDP_GRID_LEN];
            for i in 0..RDP_GRID_LEN {
                max_cum[i] = if v1_last[i] >= rep_v2[i] {
                    v1_last[i]
                } else {
                    rep_v2[i]
                };
            }
            max_cum
        }
        (Some(_), Some(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "legacy_migration_provenance is permitted only on the first entry of a migrated ledger",
            ));
        }
        (None, None) => {
            if entry.committed_rounds != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "first native dp/ledger.ndjson entry must have committed_rounds == 1, got {}",
                        entry.committed_rounds
                    ),
                ));
            }
            compose_rdp_schedules_upper_v2(prev_cumulative, &expected_step.orders).map_err(
                |_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "dp/ledger.ndjson AddUpper_v composition failed",
                    )
                },
            )?
        }
        (Some(prev), None) => {
            if prev
                .legacy_migration_provenance
                .as_ref()
                .is_some_and(|m| m.budget_exhausted_at_migration)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson cannot continue after an exhausted legacy migration anchor",
                ));
            }
            let expected_rounds = prev.committed_rounds.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson committed_rounds overflow",
                )
            })?;
            if entry.committed_rounds != expected_rounds {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "non-monotonic committed_rounds in dp/ledger.ndjson: expected {expected_rounds}, got {}",
                        entry.committed_rounds
                    ),
                ));
            }
            // ZERO float tolerance: profile_identity must match bit-for-bit across all entries.
            if entry.profile_identity != prev.profile_identity {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson CanonicalDpProfileIdentityV2 mutated mid-run",
                ));
            }
            compose_rdp_schedules_upper_v2(prev_cumulative, &expected_step.orders).map_err(
                |_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "dp/ledger.ndjson AddUpper_v composition failed",
                    )
                },
            )?
        }
    };

    let expected_cum_hex = encode_order_vec_hex(&expected_cum).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "failed to encode expected cumulative RDP vector",
        )
    })?;
    if entry.cumulative_rdp_orders_hex != expected_cum_hex {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson cumulative_rdp_orders_hex does not bit-exactly match AddUpper_v replay",
        ));
    }

    // Recompute exact ConvertUpper_v with ZERO float tolerance (legitimate epsilon == 0.0 allowed).
    let expected_conv = convert_rdp_to_approx_dp_enclosure_v2(
        &expected_cum,
        profile.target_delta,
        profile.conversion_formula,
    )
    .map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson cumulative_rdp_orders failed ConvertUpper_v",
        )
    })?;
    let expected_eps_hex =
        encode_f64_canonical_le_hex(expected_conv.epsilon_upper).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "failed to encode expected converted_epsilon_hex",
            )
        })?;
    let expected_alpha_hex =
        encode_f64_canonical_le_hex(expected_conv.optimal_alpha).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "failed to encode expected optimal_alpha_hex",
            )
        })?;
    if entry.converted_epsilon_hex != expected_eps_hex
        || entry.optimal_order_index != expected_conv.optimal_order_index
        || entry.optimal_alpha_hex != expected_alpha_hex
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson converted_epsilon or optimal_alpha does not bit-exactly match ConvertUpper_v",
        ));
    }

    // Enforce budget policy consistency.
    if let Some(ref mig) = entry.legacy_migration_provenance {
        let actually_exhausted = expected_conv.epsilon_upper > profile.max_epsilon
            || entry.committed_rounds >= DP_MAX_CHARGED_ATTEMPTS_V2;
        if mig.budget_exhausted_at_migration != actually_exhausted {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "legacy migration anchor budget_exhausted_at_migration flag disagrees with replayed budget",
            ));
        }
    } else if expected_conv.epsilon_upper > profile.max_epsilon {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "native dp/ledger.ndjson entry exceeds profile max_epsilon budget policy",
        ));
    }

    Ok((expected_cum, profile))
}

fn legacy_effective_noise_multiplier(entry: &DpLedgerEntryV1) -> f64 {
    match entry.adjacency {
        DpAdjacencyV1::AddRemoveOne => entry.noise_multiplier as f64,
        DpAdjacencyV1::ReplaceOne => (entry.noise_multiplier as f64) * 0.5,
    }
}

struct ConservativeLegacyV1Replay {
    replayed_v2_cum: [f64; RDP_GRID_LEN],
    v1_last_cum: [f64; RDP_GRID_LEN],
    conservative_max_cum: [f64; RDP_GRID_LEN],
    conservative_conv: DpApproxConversionV2,
    last_step_orders: [f64; RDP_GRID_LEN],
}

/// Canonical conservative legacy V1 replay shared across read-only validation, V1->V2 migration,
/// and accountant reconstruction (`AUD-H03`, `Wave 17B-2`).
fn compute_conservative_legacy_v1_replay(
    entries: &[DpLedgerEntryV1],
) -> io::Result<ConservativeLegacyV1Replay> {
    let last = entries.last().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "legacy v1 replay requires non-empty entries",
        )
    })?;
    let sigma_eff = legacy_effective_noise_multiplier(last);
    let mut replayed_v2_cum = [0.0f64; RDP_GRID_LEN];
    let mut last_step_orders = [0.0f64; RDP_GRID_LEN];
    for entry in entries {
        let step = compute_round_rdp_schedule_enclosure_v2(entry.subsampling_rate_q, sigma_eff)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy v1 dp/ledger.ndjson entry outside frozen outward-enclosure domain",
                )
            })?;
        replayed_v2_cum =
            compose_rdp_schedules_upper_v2(&replayed_v2_cum, &step.orders).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy v1 dp/ledger.ndjson outward composition overflow",
                )
            })?;
        last_step_orders = step.orders;
    }

    let mut v1_last_cum = [0.0f64; RDP_GRID_LEN];
    v1_last_cum.copy_from_slice(&last.cumulative_rdp_orders);

    let mut conservative_max_cum = [0.0f64; RDP_GRID_LEN];
    for i in 0..RDP_GRID_LEN {
        conservative_max_cum[i] = if v1_last_cum[i] >= replayed_v2_cum[i] {
            v1_last_cum[i]
        } else {
            replayed_v2_cum[i]
        };
    }

    let conservative_conv = convert_rdp_to_approx_dp_enclosure_v2(
        &conservative_max_cum,
        last.target_delta,
        last.conversion_formula,
    )
    .map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "legacy v1 dp/ledger.ndjson conservative replay failed ConvertUpper_v",
        )
    })?;

    Ok(ConservativeLegacyV1Replay {
        replayed_v2_cum,
        v1_last_cum,
        conservative_max_cum,
        conservative_conv,
        last_step_orders,
    })
}

fn validate_single_legacy_v1_entry(entry: &DpLedgerEntryV1) -> io::Result<()> {
    let valid_classification = match (
        entry.guarantees_differential_privacy,
        entry.accounting_classification.as_str(),
    ) {
        (false, EXPERIMENTAL_DP_CLASSIFICATION_V1) => true,
        (true, VERIFIED_DP_CLASSIFICATION_V1) => {
            entry.unit == DpUnitV1::ClientLevel
                && compute_discrete_sigma_z_v1(entry.noise_multiplier).is_ok()
                && verified_dp_adjacency_subsampling_supported_v1(
                    entry.adjacency,
                    entry.subsampling_rate_q,
                )
        }
        _ => false,
    };

    let sigma_eff = legacy_effective_noise_multiplier(entry);
    if entry.schema_version != DP_LEDGER_SCHEMA_V1
        || entry.cumulative_rdp_orders.len() != RDP_GRID_LEN
        || !valid_classification
        || entry.committed_rounds == 0
        || entry.committed_rounds > DP_MAX_CHARGED_ATTEMPTS_V2
        || entry
            .cumulative_rdp_orders
            .iter()
            .any(|v| !v.is_finite() || v.is_sign_negative())
        || entry.cumulative_rdp_orders.iter().all(|&v| v == 0.0)
        || !entry.converted_epsilon.is_finite()
        || entry.converted_epsilon < 0.0
        || !entry.optimal_alpha.is_finite()
        || entry.optimal_alpha <= 1.0
        || !entry.target_delta.is_finite()
        || !(DP_MIN_TARGET_DELTA_V2..=DP_MAX_TARGET_DELTA_V2).contains(&entry.target_delta)
        || !entry.subsampling_rate_q.is_finite()
        || !(DP_MIN_SUBSAMPLING_Q_V2..=DP_MAX_SUBSAMPLING_Q_V2).contains(&entry.subsampling_rate_q)
        || !entry.clipping_radius_tau.is_finite()
        || entry.clipping_radius_tau <= 0.0
        || !entry.noise_multiplier.is_finite()
        || entry.noise_multiplier <= 0.0
        || !sigma_eff.is_finite()
        || !(DP_MIN_SIGMA_EFF_V2..=DP_MAX_SIGMA_EFF_V2).contains(&sigma_eff)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed or unsupported legacy v1 dp/ledger.ndjson entry",
        ));
    }
    decode_hex_exact::<32>(&entry.receipt_id)?;
    decode_hex_exact::<32>(&entry.parent_digest_hex)?;

    let mut orders = [0.0f64; RDP_GRID_LEN];
    orders.copy_from_slice(&entry.cumulative_rdp_orders);
    let (expected_eps, expected_alpha) =
        convert_rdp_to_approx_dp_v1(&orders, entry.target_delta, entry.conversion_formula)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson cumulative_rdp_orders failed RDP conversion",
                )
            })?;
    let eps_tol = 1e-9 * expected_eps.abs().max(1.0);
    if (entry.converted_epsilon - expected_eps).abs() > eps_tol
        || (entry.optimal_alpha - expected_alpha).abs() > 1e-9
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "legacy dp/ledger.ndjson converted_epsilon or optimal_alpha disagrees with cumulative_rdp_orders",
        ));
    }
    Ok(())
}

fn validate_legacy_v1_transition(
    prev: Option<&DpLedgerEntryV1>,
    entry: &DpLedgerEntryV1,
) -> io::Result<()> {
    match prev {
        None => {
            if entry.committed_rounds != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "first legacy dp/ledger.ndjson entry must have committed_rounds == 1, got {}",
                        entry.committed_rounds
                    ),
                ));
            }
        }
        Some(prev) => {
            let expected_rounds = prev.committed_rounds.checked_add(1).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson committed_rounds overflow",
                )
            })?;
            if entry.committed_rounds != expected_rounds {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "non-monotonic committed_rounds in legacy dp/ledger.ndjson: expected {expected_rounds}, got {}",
                        entry.committed_rounds
                    ),
                ));
            }
            if entry.guarantees_differential_privacy != prev.guarantees_differential_privacy
                || entry.accounting_classification != prev.accounting_classification
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson mixed privacy classifications within the same run",
                ));
            }
            if entry.unit != prev.unit
                || entry.adjacency != prev.adjacency
                || entry.conversion_formula != prev.conversion_formula
                || entry.target_delta.to_bits() != prev.target_delta.to_bits()
                || entry.noise_multiplier.to_bits() != prev.noise_multiplier.to_bits()
                || (entry.guarantees_differential_privacy
                    && entry.clipping_radius_tau.to_bits() != prev.clipping_radius_tau.to_bits())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson profile mutated mid-run",
                ));
            }
            if prev
                .cumulative_rdp_orders
                .iter()
                .zip(entry.cumulative_rdp_orders.iter())
                .any(|(a, b)| *b < *a)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson cumulative_rdp_orders decreased across entries",
                ));
            }
        }
    }
    Ok(())
}

/// Parse, replay, and strictly validate bounded `dp/ledger.ndjson` bytes (`Wave 17B-2`, Amendment C).
///
/// - Native `swarmtorch.dp_ledger.v2` ledgers undergo **bit-exact** `StepUpper_v -> AddUpper_v ->
///   ConvertUpper_v` verification with zero float tolerances.
/// - Legacy `swarmtorch.dp_ledger.v1` ledgers are validated for read-only inspection and tagged
///   [`DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat`].
/// - Mixing V1 and V2 schemas within one ledger fails closed; unknown schema or numerical contract
///   versions return `io::ErrorKind::Unsupported`.
pub fn parse_and_validate_dp_ledger_v2_slice(bytes: &[u8]) -> io::Result<ValidatedDpLedgerV2> {
    let peeks: Vec<SchemaVersionPeek> =
        parse_ndjson_slice_bounded(bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
    let Some(first) = peeks.first() else {
        return Ok(ValidatedDpLedgerV2::empty());
    };

    match first.schema_version.as_str() {
        DP_LEDGER_SCHEMA_V2 => {
            if peeks
                .iter()
                .any(|p| p.schema_version != DP_LEDGER_SCHEMA_V2)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson mixes schema versions within the same ledger",
                ));
            }
            let entries_v2: Vec<DpLedgerEntryV2> =
                parse_ndjson_slice_bounded(bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            let mut seen_receipts = BTreeSet::new();
            let mut seen_attempts = BTreeSet::new();
            let mut running_cum = [0.0f64; RDP_GRID_LEN];
            let mut v1_view = Vec::with_capacity(entries_v2.len());
            let mut abandoned_count = 0u64;

            for (idx, entry) in entries_v2.iter().enumerate() {
                let prev = idx.checked_sub(1).and_then(|p| entries_v2.get(p));
                let (next_cum, _) =
                    validate_single_v2_entry_against_prev(&running_cum, prev, entry)?;
                if !seen_receipts.insert(entry.receipt_id.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate receipt_id in dp/ledger.ndjson",
                    ));
                }
                if !seen_attempts.insert(entry.attempt_id.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate attempt_id in dp/ledger.ndjson",
                    ));
                }
                if entry.abandoned_attempt {
                    abandoned_count = abandoned_count.checked_add(1).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "dp/ledger.ndjson abandoned_attempt_count overflow",
                        )
                    })?;
                }
                running_cum = next_cum;
                v1_view.push(entry.to_v1_projection()?);
            }

            let first_entry = &entries_v2[0];
            let last_entry = entries_v2.last().expect("checked non-empty");
            let (replay_mode, budget_exhausted_at_migration) =
                match &first_entry.legacy_migration_provenance {
                    Some(mig) => (
                        DpLedgerReplayModeV1::ExactCanonicalV2FromLegacyMigration,
                        mig.budget_exhausted_at_migration,
                    ),
                    None => (DpLedgerReplayModeV1::ExactCanonicalV2, false),
                };

            Ok(ValidatedDpLedgerV2 {
                replay_mode,
                numerical_contract_version: Some(
                    first_entry
                        .profile_identity
                        .numerical_contract_version
                        .clone(),
                ),
                profile_identity: Some(first_entry.profile_identity.clone()),
                conservative_cumulative_rdp_orders: Some(running_cum),
                conservative_converted_epsilon: Some(last_entry.converted_epsilon_f64()?),
                conservative_optimal_alpha: Some(last_entry.optimal_alpha_f64()?),
                entries_v2,
                entries_v1_view: v1_view,
                budget_exhausted_at_migration,
                abandoned_attempt_count: abandoned_count,
            })
        }
        DP_LEDGER_SCHEMA_V1 => {
            if peeks
                .iter()
                .any(|p| p.schema_version != DP_LEDGER_SCHEMA_V1)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson mixes schema versions within the same ledger",
                ));
            }
            let entries: Vec<DpLedgerEntryV1> =
                parse_ndjson_slice_bounded(bytes, MAX_NDJSON_LINE_BYTES, MAX_NDJSON_LINES)?;
            let mut seen_receipts = BTreeSet::new();
            for (idx, entry) in entries.iter().enumerate() {
                validate_single_legacy_v1_entry(entry)?;
                if !seen_receipts.insert(entry.receipt_id.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate receipt_id in legacy dp/ledger.ndjson",
                    ));
                }
                let prev = idx.checked_sub(1).and_then(|p| entries.get(p));
                validate_legacy_v1_transition(prev, entry)?;
            }
            let replay = compute_conservative_legacy_v1_replay(&entries)?;
            Ok(ValidatedDpLedgerV2 {
                replay_mode: DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat,
                numerical_contract_version: None,
                profile_identity: None,
                entries_v2: Vec::new(),
                entries_v1_view: entries,
                conservative_cumulative_rdp_orders: Some(replay.conservative_max_cum),
                conservative_converted_epsilon: Some(replay.conservative_conv.epsilon_upper),
                conservative_optimal_alpha: Some(replay.conservative_conv.optimal_alpha),
                budget_exhausted_at_migration: false,
                abandoned_attempt_count: 0,
            })
        }
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported dp/ledger.ndjson schema_version '{other}'"),
        )),
    }
}

/// Parse and structurally validate bounded `dp/ledger.ndjson` bytes, returning the compatibility
/// [`DpLedgerEntryV1`] view (backed by full bit-exact V2 replay for native V2 ledgers).
pub fn parse_and_validate_dp_ledger_slice(bytes: &[u8]) -> io::Result<Vec<DpLedgerEntryV1>> {
    Ok(parse_and_validate_dp_ledger_v2_slice(bytes)?.entries_v1_view)
}

/// Read and strictly validate `run_dir/dp/ledger.ndjson` into [`ValidatedDpLedgerV2`].
///
/// Returns an empty [`ValidatedDpLedgerV2`] when no ledger exists yet; fails closed on symlinks.
pub fn read_validated_dp_ledger_v2(run_dir: &Path) -> io::Result<ValidatedDpLedgerV2> {
    let (file, meta_len, path) =
        match open_confined_regular_read(run_dir, Path::new(DP_LEDGER_REL_PATH), None) {
            Ok(opened) => opened,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(ValidatedDpLedgerV2::empty());
            }
            Err(e) => return Err(e),
        };
    let bytes = read_bytes_bounded_from_file(file, meta_len, &path, MAX_SINGLE_ARTIFACT_BYTES)?;
    parse_and_validate_dp_ledger_v2_slice(&bytes)
}

/// Read native [`DpLedgerEntryV2`] records from `run_dir/dp/ledger.ndjson`.
///
/// Fails closed if the file on disk is an unmigrated legacy V1 ledger.
pub fn read_dp_ledger_entries_v2(run_dir: &Path) -> io::Result<Vec<DpLedgerEntryV2>> {
    let validated = read_validated_dp_ledger_v2(run_dir)?;
    if validated.replay_mode == DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "dp/ledger.ndjson is legacy v1; migrate with migrate_legacy_v1_dp_ledger_to_v2 first",
        ));
    }
    Ok(validated.entries_v2)
}

/// Read all persisted DP ledger records in the compatibility [`DpLedgerEntryV1`] view shape.
///
/// Returns `Ok(Vec::new())` when no ledger has been created yet; fails closed on symlinks.
pub fn read_dp_ledger_entries(run_dir: &Path) -> io::Result<Vec<DpLedgerEntryV1>> {
    Ok(read_validated_dp_ledger_v2(run_dir)?.entries_v1_view)
}

/// Compute a conservative componentwise-max legacy `v1 -> v2` migration anchor entry from raw
/// legacy `swarmtorch.dp_ledger.v1` bytes (`Wave 17B-2`, Amendment C).
///
/// - Replays every legacy step `(q_t, sigma_eff)` in exact order via `StepUpper_v -> AddUpper_v`.
/// - Takes the conservative componentwise maximum `max(v1_last[i], replayed_v2[i])` so migrated
///   spend is guaranteed $\ge$ both the exact outward bound and the historical recorded value.
/// - Records full provenance (source SHA-256, legacy entry count, both cumulative vectors, and
///   whether exhaustion was detected). If exhausted, the resulting anchor blocks all further
///   admission/evaluation while remaining inspectable.
pub fn migrate_legacy_v1_dp_ledger_to_v2(
    legacy_bytes: &[u8],
    profile: DpMechanismProfileV1,
    ts_unix_ns: u64,
) -> Result<DpLedgerEntryV2, CryptoErrorOrIo> {
    let profile_identity =
        CanonicalDpProfileIdentityV2::from_profile(profile).map_err(CryptoErrorOrIo::Crypto)?;
    let validated =
        parse_and_validate_dp_ledger_v2_slice(legacy_bytes).map_err(map_ledger_io_err)?;
    if validated.replay_mode != DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat
        || validated.entries_v1_view.is_empty()
    {
        return Err(CryptoErrorOrIo::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "migrate_legacy_v1_dp_ledger_to_v2 requires a non-empty legacy v1 ledger",
        )));
    }

    let entries = &validated.entries_v1_view;
    let first = &entries[0];
    let expect_verified =
        profile.classification == PrivacyAccountingClassificationV1::VerifiedMechanismProtected;
    let expected_cls = if expect_verified {
        VERIFIED_DP_CLASSIFICATION_V1
    } else {
        EXPERIMENTAL_DP_CLASSIFICATION_V1
    };
    if first.guarantees_differential_privacy != expect_verified
        || first.accounting_classification != expected_cls
        || first.unit != profile.unit
        || first.adjacency != profile.adjacency
        || first.conversion_formula != profile.conversion_formula
        || first.target_delta.to_bits() != profile.target_delta.to_bits()
        || first.noise_multiplier.to_bits() != profile.noise_multiplier.to_bits()
        || (expect_verified
            && first.clipping_radius_tau.to_bits() != profile.clipping_radius_tau.to_bits())
    {
        return Err(CryptoErrorOrIo::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "legacy v1 ledger profile does not bit-exactly match target DpMechanismProfileV1",
        )));
    }

    for entry in entries {
        if entry.clipping_radius_tau > profile.clipping_radius_tau {
            return Err(CryptoErrorOrIo::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
        if expect_verified
            && !verified_dp_adjacency_subsampling_supported_v1(
                profile.adjacency,
                entry.subsampling_rate_q,
            )
        {
            return Err(CryptoErrorOrIo::Crypto(
                CryptoError::InvalidPrivacyParameter,
            ));
        }
    }

    let replay = compute_conservative_legacy_v1_replay(entries).map_err(map_ledger_io_err)?;
    let last = entries.last().expect("checked non-empty");
    let budget_exhausted_at_migration = replay.conservative_conv.epsilon_upper
        > profile.max_epsilon
        || last.committed_rounds >= DP_MAX_CHARGED_ATTEMPTS_V2;
    let source_ledger_sha256 = hex_lower(&Sha256::digest(legacy_bytes));

    let anchor = DpLedgerEntryV2 {
        schema_version: DP_LEDGER_SCHEMA_V2.to_string(),
        receipt_id: last.receipt_id.clone(),
        attempt_id: last.receipt_id.clone(),
        round_id: last.round_id,
        parent_digest_hex: last.parent_digest_hex.clone(),
        profile_identity,
        subsampling_rate_q_hex: encode_f64_canonical_le_hex(last.subsampling_rate_q)
            .map_err(CryptoErrorOrIo::Crypto)?,
        step_clipping_radius_tau_hex: encode_f32_canonical_le_hex(last.clipping_radius_tau)
            .map_err(CryptoErrorOrIo::Crypto)?,
        step_rdp_orders_hex: encode_order_vec_hex(&replay.last_step_orders)
            .map_err(CryptoErrorOrIo::Crypto)?,
        cumulative_rdp_orders_hex: encode_order_vec_hex(&replay.conservative_max_cum)
            .map_err(CryptoErrorOrIo::Crypto)?,
        converted_epsilon_hex: encode_f64_canonical_le_hex(replay.conservative_conv.epsilon_upper)
            .map_err(CryptoErrorOrIo::Crypto)?,
        optimal_order_index: replay.conservative_conv.optimal_order_index,
        optimal_alpha_hex: encode_f64_canonical_le_hex(replay.conservative_conv.optimal_alpha)
            .map_err(CryptoErrorOrIo::Crypto)?,
        committed_rounds: last.committed_rounds,
        ts_unix_ns,
        abandoned_attempt: false,
        legacy_migration_provenance: Some(LegacyDpMigrationProvenanceV1 {
            source_schema_version: DP_LEDGER_SCHEMA_V1.to_string(),
            source_ledger_sha256,
            legacy_entry_count: entries.len() as u64,
            v1_last_cumulative_rdp_orders_hex: encode_order_vec_hex(&replay.v1_last_cum)
                .map_err(CryptoErrorOrIo::Crypto)?,
            replayed_v2_cumulative_rdp_orders_hex: encode_order_vec_hex(&replay.replayed_v2_cum)
                .map_err(CryptoErrorOrIo::Crypto)?,
            budget_exhausted_at_migration,
        }),
    };

    // Self-check through the exact V2 validator before returning.
    let _ = validate_single_v2_entry_against_prev(&[0.0; RDP_GRID_LEN], None, &anchor)
        .map_err(map_ledger_io_err)?;
    Ok(anchor)
}

/// Durably append a native [`DpLedgerEntryV2`] pre-release DP debit record to
/// `run_dir/dp/ledger.ndjson` (`sync_all()` + parent dir sync).
///
/// - Rejects unsupported `schema_version` or `numerical_contract_version` before idempotency scan.
/// - If `entry.receipt_id` or `entry.attempt_id` already exists:
///   - Returns `Ok(false)` idempotently iff EVERY canonical field matches bit-for-bit.
///   - Fails closed with `InvalidData` on ANY conflicting payload field (Amendment C Case 8).
/// - Validates bit-exact `StepUpper_v -> AddUpper_v -> ConvertUpper_v` transition before syncing.
pub fn append_dp_release_record_v2_durable(
    run_dir: &Path,
    entry: &DpLedgerEntryV2,
) -> io::Result<bool> {
    if entry.schema_version != DP_LEDGER_SCHEMA_V2 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "unsupported DP ledger schema_version '{}'",
                entry.schema_version
            ),
        ));
    }
    let _ = entry.profile_identity.validate_and_decode()?;

    let existing = read_validated_dp_ledger_v2(run_dir)?;
    if existing.replay_mode == DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cannot append V2 entry onto unmigrated legacy v1 dp/ledger.ndjson",
        ));
    }

    if let Some(prev) = existing
        .entries_v2
        .iter()
        .find(|e| e.receipt_id == entry.receipt_id || e.attempt_id == entry.attempt_id)
    {
        if prev.schema_version != entry.schema_version
            || prev.receipt_id != entry.receipt_id
            || prev.attempt_id != entry.attempt_id
            || prev.round_id != entry.round_id
            || prev.committed_rounds != entry.committed_rounds
            || prev.parent_digest_hex != entry.parent_digest_hex
            || prev.profile_identity != entry.profile_identity
            || prev.subsampling_rate_q_hex != entry.subsampling_rate_q_hex
            || prev.step_clipping_radius_tau_hex != entry.step_clipping_radius_tau_hex
            || prev.step_rdp_orders_hex != entry.step_rdp_orders_hex
            || prev.cumulative_rdp_orders_hex != entry.cumulative_rdp_orders_hex
            || prev.converted_epsilon_hex != entry.converted_epsilon_hex
            || prev.optimal_order_index != entry.optimal_order_index
            || prev.optimal_alpha_hex != entry.optimal_alpha_hex
            || prev.abandoned_attempt != entry.abandoned_attempt
            || prev.legacy_migration_provenance != entry.legacy_migration_provenance
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "conflicting duplicate receipt_id or attempt_id in dp/ledger.ndjson",
            ));
        }
        return Ok(false);
    }

    let prev_cum = match existing.entries_v2.last() {
        Some(last) => last.cumulative_rdp_orders_f64()?,
        None => [0.0f64; RDP_GRID_LEN],
    };
    validate_single_v2_entry_against_prev(&prev_cum, existing.entries_v2.last(), entry)?;
    append_ndjson_confined(
        run_dir,
        Path::new(DP_LEDGER_REL_PATH),
        entry,
        DurabilityPolicyV1::SyncEachAppend,
    )?;
    Ok(true)
}

/// Legacy V1 append entrypoint retained strictly for backwards compatibility (`append_dp_release_record_v2_durable`
/// is the canonical writer). Fails closed if the target ledger already contains native V2 entries.
#[deprecated(
    note = "legacy v1 ledger write; use append_dp_release_record_v2_durable for native bit-exact V2 entries"
)]
pub fn append_dp_release_record_durable(
    run_dir: &Path,
    entry: &DpLedgerEntryV1,
) -> io::Result<bool> {
    validate_single_legacy_v1_entry(entry).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid or unsupported legacy DpLedgerEntryV1 payload: {e}"),
        )
    })?;
    let existing = read_validated_dp_ledger_v2(run_dir)?;
    if !existing.entries_v2.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cannot append legacy v1 entry onto native v2 dp/ledger.ndjson",
        ));
    }
    if let Some(prev) = existing
        .entries_v1_view
        .iter()
        .find(|e| e.receipt_id == entry.receipt_id)
    {
        let orders_match = prev.cumulative_rdp_orders.len() == entry.cumulative_rdp_orders.len()
            && prev
                .cumulative_rdp_orders
                .iter()
                .zip(entry.cumulative_rdp_orders.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if prev.round_id != entry.round_id
            || prev.committed_rounds != entry.committed_rounds
            || prev.parent_digest_hex != entry.parent_digest_hex
            || prev.guarantees_differential_privacy != entry.guarantees_differential_privacy
            || prev.accounting_classification != entry.accounting_classification
            || prev.unit != entry.unit
            || prev.adjacency != entry.adjacency
            || prev.conversion_formula != entry.conversion_formula
            || prev.target_delta.to_bits() != entry.target_delta.to_bits()
            || prev.subsampling_rate_q.to_bits() != entry.subsampling_rate_q.to_bits()
            || prev.clipping_radius_tau.to_bits() != entry.clipping_radius_tau.to_bits()
            || prev.noise_multiplier.to_bits() != entry.noise_multiplier.to_bits()
            || !orders_match
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "conflicting duplicate receipt_id in legacy dp/ledger.ndjson",
            ));
        }
        return Ok(false);
    }
    validate_legacy_v1_transition(existing.entries_v1_view.last(), entry)?;
    append_ndjson_confined(
        run_dir,
        Path::new(DP_LEDGER_REL_PATH),
        entry,
        DurabilityPolicyV1::SyncEachAppend,
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn build_native_v2_entry(
    profile: DpMechanismProfileV1,
    receipt_id: String,
    attempt_id: String,
    round_id: u64,
    parent_digest_hex: &str,
    step_tau: f32,
    subsampling_rate_q: f64,
    prev_orders: &[f64; RDP_GRID_LEN],
    committed_rounds: u64,
    ts_unix_ns: u64,
    abandoned_attempt: bool,
) -> Result<DpLedgerEntryV2, CryptoError> {
    let profile_identity = CanonicalDpProfileIdentityV2::from_profile(profile)?;
    if !step_tau.is_finite() || step_tau <= 0.0 || step_tau > profile.clipping_radius_tau {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    if profile_identity.guarantees_differential_privacy
        && step_tau.to_bits() != profile.clipping_radius_tau.to_bits()
    {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let step = compute_round_rdp_schedule_enclosure_v2(
        subsampling_rate_q,
        profile.effective_noise_multiplier(),
    )?;
    let next_cum = compose_rdp_schedules_upper_v2(prev_orders, &step.orders)?;
    let conv = convert_rdp_to_approx_dp_enclosure_v2(
        &next_cum,
        profile.target_delta,
        profile.conversion_formula,
    )?;
    if conv.epsilon_upper > profile.max_epsilon || committed_rounds > DP_MAX_CHARGED_ATTEMPTS_V2 {
        return Err(CryptoError::PrivacyBudgetExhausted);
    }
    Ok(DpLedgerEntryV2 {
        schema_version: DP_LEDGER_SCHEMA_V2.to_string(),
        receipt_id,
        attempt_id,
        round_id,
        parent_digest_hex: parent_digest_hex.to_string(),
        profile_identity,
        subsampling_rate_q_hex: encode_f64_canonical_le_hex(subsampling_rate_q)?,
        step_clipping_radius_tau_hex: encode_f32_canonical_le_hex(step_tau)?,
        step_rdp_orders_hex: encode_order_vec_hex(&step.orders)?,
        cumulative_rdp_orders_hex: encode_order_vec_hex(&next_cum)?,
        converted_epsilon_hex: encode_f64_canonical_le_hex(conv.epsilon_upper)?,
        optimal_order_index: conv.optimal_order_index,
        optimal_alpha_hex: encode_f64_canonical_le_hex(conv.optimal_alpha)?,
        committed_rounds,
        ts_unix_ns,
        abandoned_attempt,
        legacy_migration_provenance: None,
    })
}

/// Preview, durably debit in `dp/ledger.ndjson` (native [`DpLedgerEntryV2`]), and advance
/// `accountant` BEFORE releasing a model update or checkpoint (`ADR-0023` §4.2, `Wave 17B-2`).
#[allow(clippy::too_many_arguments)]
pub fn pre_release_debit_dp_accountant(
    run_dir: &Path,
    run_id: RunId,
    round_id: u64,
    parent_digest_hex: &str,
    accountant: &mut RdpAccountantV1,
    tau: f32,
    subsampling_rate_q: f64,
    ts_unix_ns: u64,
) -> Result<(bool, DpLedgerEntryV2), CryptoErrorOrIo> {
    let profile = *accountant.profile();
    if profile.classification
        != PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly
        || accountant.guarantees_differential_privacy()
    {
        return Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter,
        ));
    }
    let _ = accountant
        .preview_clipped_round(tau, subsampling_rate_q)
        .map_err(CryptoErrorOrIo::Crypto)?;

    let committed_before = accountant.committed_rounds();
    let next_committed_rounds = committed_before
        .checked_add(1)
        .filter(|&n| n <= DP_MAX_CHARGED_ATTEMPTS_V2)
        .ok_or(CryptoErrorOrIo::Crypto(CryptoError::PrivacyBudgetExhausted))?;
    let receipt_id = derive_dp_receipt_id(run_id, round_id, parent_digest_hex, committed_before);
    let entry = build_native_v2_entry(
        profile,
        receipt_id.clone(),
        receipt_id,
        round_id,
        parent_digest_hex,
        tau,
        subsampling_rate_q,
        accountant.cumulative_rdp_orders(),
        next_committed_rounds,
        ts_unix_ns,
        false,
    )
    .map_err(CryptoErrorOrIo::Crypto)?;

    let newly_appended =
        append_dp_release_record_v2_durable(run_dir, &entry).map_err(map_ledger_io_err)?;

    // Advance in-memory accountant only after durable disk sync succeeds.
    accountant
        .record_clipped_round(tau, subsampling_rate_q)
        .map_err(CryptoErrorOrIo::Crypto)?;

    Ok((newly_appended, entry))
}

/// Preview, durably debit in `dp/ledger.ndjson` (native [`DpLedgerEntryV2`] with
/// `guarantees_differential_privacy = true`), and advance a certified [`RdpAccountantV1`] using
/// a sealed [`VerifiedDpMechanismRoundV1`] proof BEFORE releasing a sanitized checkpoint
/// (`ADR-0023` §4.2, `ST-02`, `Wave 16B`, `Wave 17B-2`).
///
/// Never writes `sampled_cohort_digest_sha256`, `participant_count`, or `clipped_count` to disk.
#[allow(clippy::too_many_arguments)]
pub fn pre_release_debit_verified_dp_accountant(
    run_dir: &Path,
    run_id: RunId,
    round_id: u64,
    parent_digest_hex: &str,
    accountant: &mut RdpAccountantV1,
    proof: &VerifiedDpMechanismRoundV1,
    ts_unix_ns: u64,
) -> Result<(bool, DpLedgerEntryV2), CryptoErrorOrIo> {
    let profile = *accountant.profile();
    if profile.classification != PrivacyAccountingClassificationV1::VerifiedMechanismProtected
        || profile.unit != DpUnitV1::ClientLevel
        || !accountant.guarantees_differential_privacy()
        || !proof.is_production_certified_entropy()
    {
        return Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter,
        ));
    }
    let parent_digest_bytes =
        decode_hex_exact::<32>(parent_digest_hex).map_err(CryptoErrorOrIo::Io)?;
    if proof.run_id_bytes() != run_id.as_bytes()
        || proof.round_id() != round_id
        || proof.parent_digest_bytes() != &parent_digest_bytes
        || proof.profile() != &profile
    {
        return Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter,
        ));
    }

    let _ = accountant
        .preview_verified_mechanism_round(proof)
        .map_err(CryptoErrorOrIo::Crypto)?;

    let committed_before = accountant.committed_rounds();
    let next_committed_rounds = committed_before
        .checked_add(1)
        .filter(|&n| n <= DP_MAX_CHARGED_ATTEMPTS_V2)
        .ok_or(CryptoErrorOrIo::Crypto(CryptoError::PrivacyBudgetExhausted))?;
    let receipt_id = derive_dp_receipt_id(run_id, round_id, parent_digest_hex, committed_before);
    let entry = build_native_v2_entry(
        profile,
        receipt_id.clone(),
        receipt_id,
        round_id,
        parent_digest_hex,
        profile.clipping_radius_tau,
        proof.subsampling_rate_q(),
        accountant.cumulative_rdp_orders(),
        next_committed_rounds,
        ts_unix_ns,
        false,
    )
    .map_err(CryptoErrorOrIo::Crypto)?;

    let newly_appended =
        append_dp_release_record_v2_durable(run_dir, &entry).map_err(map_ledger_io_err)?;

    // Advance in-memory accountant only after durable disk sync succeeds (avoiding double-advance
    // if an idempotent retry hit an already-synced entry).
    if newly_appended || entry.committed_rounds > accountant.committed_rounds() {
        accountant
            .record_verified_mechanism_round(proof)
            .map_err(CryptoErrorOrIo::Crypto)?;
    }

    Ok((newly_appended, entry))
}

/// Project an authenticated [`DpDebitAuthorizationV1`] idempotently into the sanitized public
/// `run_dir/dp/ledger.ndjson` projection (`Amendment D`, `Wave 17B-3`).
///
/// Validates bit-exact outward-enclosure replay via [`append_dp_release_record_v2_durable`],
/// returns `Ok(false)` when an identical record for `attempt_id` is already present, and fails
/// closed on any conflicting duplicate payload.
pub fn project_dp_debit_authorization_v2_durable(
    run_dir: &Path,
    auth: &DpDebitAuthorizationV1,
    abandoned_override: Option<bool>,
) -> io::Result<bool> {
    let entry = auth.to_ledger_entry_v2(abandoned_override);
    append_dp_release_record_v2_durable(run_dir, &entry)
}

/// Preview, durably debit in `dp/ledger.ndjson` under an explicit `attempt_id`, mint a completed
/// [`DpExecutionAttestationV1`], and advance `accountant` (`Amendment D`, `Wave 17B-3`).
#[allow(clippy::too_many_arguments)]
pub fn pre_release_debit_verified_dp_accountant_for_attempt(
    run_dir: &Path,
    privacy_domain_id_hex: String,
    run_id: RunId,
    round_id: u64,
    attempt_id: String,
    parent_digest_hex: &str,
    spend_sequence: u64,
    accountant: &mut RdpAccountantV1,
    proof: &VerifiedDpMechanismRoundV1,
    ts_unix_ns: u64,
) -> Result<(bool, DpDebitAuthorizationV1, DpExecutionAttestationV1), CryptoErrorOrIo> {
    let profile = *accountant.profile();
    if profile.classification != PrivacyAccountingClassificationV1::VerifiedMechanismProtected
        || profile.unit != DpUnitV1::ClientLevel
        || !accountant.guarantees_differential_privacy()
        || !proof.is_production_certified_entropy()
    {
        return Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter,
        ));
    }
    let parent_digest_bytes =
        decode_hex_exact::<32>(parent_digest_hex).map_err(CryptoErrorOrIo::Io)?;
    if proof.run_id_bytes() != run_id.as_bytes()
        || proof.round_id() != round_id
        || proof.parent_digest_bytes() != &parent_digest_bytes
        || proof.profile() != &profile
    {
        return Err(CryptoErrorOrIo::Crypto(
            CryptoError::InvalidPrivacyParameter,
        ));
    }
    let _ = accountant
        .preview_verified_mechanism_round(proof)
        .map_err(CryptoErrorOrIo::Crypto)?;

    let auth = DpDebitAuthorizationV1::derive(
        privacy_domain_id_hex,
        run_id,
        round_id,
        attempt_id.clone(),
        parent_digest_hex,
        profile,
        profile.clipping_radius_tau,
        proof.subsampling_rate_q(),
        accountant.cumulative_rdp_orders(),
        accountant.committed_rounds(),
        spend_sequence,
        ts_unix_ns,
        false,
    )
    .map_err(CryptoErrorOrIo::Crypto)?;
    let attestation = DpExecutionAttestationV1::from_verified_proof(attempt_id, proof)
        .map_err(CryptoErrorOrIo::Crypto)?;
    attestation
        .validate_against_authorization(&auth)
        .map_err(CryptoErrorOrIo::Crypto)?;

    let newly_appended = project_dp_debit_authorization_v2_durable(run_dir, &auth, Some(false))
        .map_err(map_ledger_io_err)?;
    if newly_appended || auth.committed_rounds > accountant.committed_rounds() {
        accountant
            .record_verified_mechanism_round(proof)
            .map_err(CryptoErrorOrIo::Crypto)?;
    }

    Ok((newly_appended, auth, attestation))
}

/// Durably record permanent privacy expenditure for a crash-abandoned attempt (`SpentAbandoned`,
/// `abandoned_attempt = true`) into `run_dir/dp/ledger.ndjson` and advance `accountant`
/// (`Amendment C` Case 10, `Amendment D`, `Wave 17B-3`).
#[allow(clippy::too_many_arguments)]
pub fn pre_release_debit_abandoned_dp_attempt_v2(
    run_dir: &Path,
    privacy_domain_id_hex: String,
    run_id: RunId,
    round_id: u64,
    attempt_id: String,
    parent_digest_hex: &str,
    spend_sequence: u64,
    accountant: &mut RdpAccountantV1,
    subsampling_rate_q: f64,
    ts_unix_ns: u64,
) -> Result<(bool, DpDebitAuthorizationV1), CryptoErrorOrIo> {
    let profile = *accountant.profile();
    let _ = accountant
        .preview_clipped_round(profile.clipping_radius_tau, subsampling_rate_q)
        .map_err(CryptoErrorOrIo::Crypto)?;
    let auth = DpDebitAuthorizationV1::derive(
        privacy_domain_id_hex,
        run_id,
        round_id,
        attempt_id,
        parent_digest_hex,
        profile,
        profile.clipping_radius_tau,
        subsampling_rate_q,
        accountant.cumulative_rdp_orders(),
        accountant.committed_rounds(),
        spend_sequence,
        ts_unix_ns,
        true,
    )
    .map_err(CryptoErrorOrIo::Crypto)?;
    let newly_appended = project_dp_debit_authorization_v2_durable(run_dir, &auth, Some(true))
        .map_err(map_ledger_io_err)?;
    if newly_appended || auth.committed_rounds > accountant.committed_rounds() {
        accountant
            .record_abandoned_attempt_spend_v2(subsampling_rate_q)
            .map_err(CryptoErrorOrIo::Crypto)?;
    }
    Ok((newly_appended, auth))
}

fn map_ledger_io_err(err: io::Error) -> CryptoErrorOrIo {
    if err.kind() == io::ErrorKind::Unsupported {
        CryptoErrorOrIo::Crypto(CryptoError::UnsupportedPrivacyContractVersion)
    } else {
        CryptoErrorOrIo::Io(err)
    }
}

fn reconstruct_dp_accountant_from_validated(
    validated: &ValidatedDpLedgerV2,
    profile: DpMechanismProfileV1,
) -> Result<RdpAccountantV1, CryptoErrorOrIo> {
    let expected_identity =
        CanonicalDpProfileIdentityV2::from_profile(profile).map_err(CryptoErrorOrIo::Crypto)?;
    let expect_verified = expected_identity.guarantees_differential_privacy;

    if validated.entries_v1_view.is_empty() {
        return if expect_verified {
            RdpAccountantV1::new_verified_mechanism(profile).map_err(CryptoErrorOrIo::Crypto)
        } else {
            RdpAccountantV1::new(profile).map_err(CryptoErrorOrIo::Crypto)
        };
    }

    if validated.budget_exhausted_at_migration {
        return Err(CryptoErrorOrIo::Crypto(CryptoError::PrivacyBudgetExhausted));
    }

    match validated.replay_mode {
        DpLedgerReplayModeV1::ExactCanonicalV2
        | DpLedgerReplayModeV1::ExactCanonicalV2FromLegacyMigration => {
            let last = validated.entries_v2.last().ok_or_else(|| {
                CryptoErrorOrIo::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "empty V2 ledger with non-empty projection",
                ))
            })?;
            // Exact bit-for-bit CanonicalDpProfileIdentityV2 match (zero float tolerance!).
            if last.profile_identity != expected_identity {
                return Err(CryptoErrorOrIo::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson CanonicalDpProfileIdentityV2 mismatch against configured DpMechanismProfileV1",
                )));
            }
            let orders = last
                .cumulative_rdp_orders_f64()
                .map_err(CryptoErrorOrIo::Io)?;
            if expect_verified {
                RdpAccountantV1::restore_verified_mechanism_from_orders(
                    profile,
                    orders,
                    last.committed_rounds,
                )
                .map_err(CryptoErrorOrIo::Crypto)
            } else {
                RdpAccountantV1::restore_from_orders(profile, orders, last.committed_rounds)
                    .map_err(CryptoErrorOrIo::Crypto)
            }
        }
        DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat => {
            // Reconstruct conservatively via the canonical componentwise-max legacy V1 replay so
            // legacy ledgers can never understate cumulative spend.
            let entries = &validated.entries_v1_view;
            let last = entries.last().expect("checked non-empty");
            let expected_cls = if expect_verified {
                VERIFIED_DP_CLASSIFICATION_V1
            } else {
                EXPERIMENTAL_DP_CLASSIFICATION_V1
            };
            if last.guarantees_differential_privacy != expect_verified
                || last.accounting_classification != expected_cls
                || last.unit != profile.unit
                || last.adjacency != profile.adjacency
                || last.conversion_formula != profile.conversion_formula
                || last.target_delta.to_bits() != profile.target_delta.to_bits()
                || last.noise_multiplier.to_bits() != profile.noise_multiplier.to_bits()
                || (expect_verified
                    && last.clipping_radius_tau.to_bits() != profile.clipping_radius_tau.to_bits())
            {
                return Err(CryptoErrorOrIo::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "legacy dp/ledger.ndjson profile mismatch against configured DpMechanismProfileV1",
                )));
            }
            if entries
                .iter()
                .any(|e| e.clipping_radius_tau > profile.clipping_radius_tau)
            {
                return Err(CryptoErrorOrIo::Crypto(
                    CryptoError::InvalidPrivacyParameter,
                ));
            }
            let conservative = match validated.conservative_cumulative_rdp_orders {
                Some(orders) => orders,
                None => {
                    compute_conservative_legacy_v1_replay(entries)
                        .map_err(map_ledger_io_err)?
                        .conservative_max_cum
                }
            };
            if expect_verified {
                RdpAccountantV1::restore_verified_mechanism_from_orders(
                    profile,
                    conservative,
                    last.committed_rounds,
                )
                .map_err(CryptoErrorOrIo::Crypto)
            } else {
                RdpAccountantV1::restore_from_orders(profile, conservative, last.committed_rounds)
                    .map_err(CryptoErrorOrIo::Crypto)
            }
        }
    }
}

/// Reconstruct an [`RdpAccountantV1`] pinned to a verified committed-head [`ManifestV1`],
/// verifying the committed `[..entry.bytes]` prefix SHA-256 and bit-exact replaying any
/// crash-surviving appended pre-release debits (`ST-02`, `AR-14-01`, `Wave 17B-2`).
pub fn reconstruct_dp_accountant_from_committed_head(
    bundle: &RunArtifactBundle,
    head_manifest: &ManifestV1,
    profile: DpMechanismProfileV1,
    after_cas_crash_tail_allowed: bool,
) -> Result<RdpAccountantV1, CryptoErrorOrIo> {
    let _ = CanonicalDpProfileIdentityV2::from_profile(profile).map_err(CryptoErrorOrIo::Crypto)?;
    match bundle
        .read_verified_ndjson_committed_prefix(head_manifest, DP_LEDGER_REL_PATH)
        .map_err(CryptoErrorOrIo::Io)?
    {
        Some((prefix_len, bytes)) => {
            if !after_cas_crash_tail_allowed && bytes.len() != prefix_len {
                return Err(CryptoErrorOrIo::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson contains unexpected uncommitted tail bytes",
                )));
            }
            // Validate committed prefix independently so crash tail cannot span invalid line boundaries.
            let _prefix = parse_and_validate_dp_ledger_v2_slice(&bytes[..prefix_len])
                .map_err(map_ledger_io_err)?;
            let validated =
                parse_and_validate_dp_ledger_v2_slice(&bytes).map_err(map_ledger_io_err)?;
            reconstruct_dp_accountant_from_validated(&validated, profile)
        }
        None => {
            let validated =
                read_validated_dp_ledger_v2(bundle.run_dir()).map_err(map_ledger_io_err)?;
            if !validated.entries_v1_view.is_empty() && !after_cas_crash_tail_allowed {
                return Err(CryptoErrorOrIo::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dp/ledger.ndjson exists on disk despite absence from committed manifest",
                )));
            }
            reconstruct_dp_accountant_from_validated(&validated, profile)
        }
    }
}

/// Reconstruct an [`RdpAccountantV1`] from a [`super::bundle::VerifiedBundleV1`] snapshot (`AR-14-01`, `Wave 17B-2`).
pub fn reconstruct_dp_accountant_from_verified_bundle(
    verified: &super::bundle::VerifiedBundleV1,
    profile: DpMechanismProfileV1,
) -> Result<RdpAccountantV1, CryptoErrorOrIo> {
    let validated = match verified.get_bytes(DP_LEDGER_REL_PATH) {
        Some(bytes) => parse_and_validate_dp_ledger_v2_slice(bytes).map_err(map_ledger_io_err)?,
        None => ValidatedDpLedgerV2::empty(),
    };
    reconstruct_dp_accountant_from_validated(&validated, profile)
}

/// Unauthenticated disk ledger helper (`LegacyPermissive` / tests only). Prefer
/// [`reconstruct_dp_accountant_from_committed_head`] or [`reconstruct_dp_accountant_from_verified_bundle`].
#[deprecated(
    note = "unauthenticated disk ledger read; use reconstruct_dp_accountant_from_committed_head instead"
)]
pub fn reconstruct_dp_accountant_from_ledger(
    run_dir: &Path,
    profile: DpMechanismProfileV1,
) -> Result<RdpAccountantV1, CryptoErrorOrIo> {
    let validated = read_validated_dp_ledger_v2(run_dir).map_err(map_ledger_io_err)?;
    reconstruct_dp_accountant_from_validated(&validated, profile)
}

/// Error returned by [`pre_release_debit_dp_accountant`] and [`reconstruct_dp_accountant_from_committed_head`].
#[derive(Debug)]
pub enum CryptoErrorOrIo {
    /// Cryptographic / privacy budget error.
    Crypto(CryptoError),
    /// Durable storage I/O or ledger consistency error.
    Io(io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use swarm_torch_core::dp::compute_round_rdp_schedule_v1;
    use swarm_torch_core::dp_enclosure::{next_down_f64, next_up_f64};

    fn make_legacy_v1_entry(
        adjacency: DpAdjacencyV1,
        q: f64,
        verified: bool,
        committed_rounds: u64,
        receipt_byte: u8,
    ) -> DpLedgerEntryV1 {
        let sigma_eff = match adjacency {
            DpAdjacencyV1::AddRemoveOne => 2.0,
            DpAdjacencyV1::ReplaceOne => 1.0,
        };
        let mut orders = [0.0f64; RDP_GRID_LEN];
        let step = compute_round_rdp_schedule_v1(q, sigma_eff).unwrap();
        for _ in 0..committed_rounds {
            orders = compose_rdp_schedules_upper_v2(&orders, &step).unwrap();
        }
        let (eps, alpha) =
            convert_rdp_to_approx_dp_v1(&orders, 1e-5, DpConversionFormulaV1::Balle2020Tight)
                .unwrap();
        DpLedgerEntryV1 {
            schema_version: DP_LEDGER_SCHEMA_V1.to_string(),
            receipt_id: hex_lower(&[receipt_byte; 32]),
            round_id: committed_rounds,
            parent_digest_hex: "22".repeat(32),
            cumulative_rdp_orders: orders.to_vec(),
            converted_epsilon: eps,
            optimal_alpha: alpha,
            target_delta: 1e-5,
            subsampling_rate_q: q,
            clipping_radius_tau: 1.0,
            noise_multiplier: 2.0,
            unit: DpUnitV1::ClientLevel,
            adjacency,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            committed_rounds,
            ts_unix_ns: 1_700_000_000_000_000_000 + committed_rounds,
            guarantees_differential_privacy: verified,
            accounting_classification: if verified {
                VERIFIED_DP_CLASSIFICATION_V1.to_string()
            } else {
                EXPERIMENTAL_DP_CLASSIFICATION_V1.to_string()
            },
        }
    }

    #[test]
    fn verified_dp_ledger_rejects_replace_one_with_subsampling_q_below_one() {
        let make_line = |adjacency: DpAdjacencyV1, q: f64, verified: bool| -> Vec<u8> {
            let mut line =
                serde_json::to_vec(&make_legacy_v1_entry(adjacency, q, verified, 1, 0x11)).unwrap();
            line.push(b'\n');
            line
        };

        let one_minus_ulp = f64::from_bits(1.0_f64.to_bits() - 1);

        let ulp_err = validate_single_legacy_v1_entry(&make_legacy_v1_entry(
            DpAdjacencyV1::ReplaceOne,
            one_minus_ulp,
            true,
            1,
            0x11,
        ))
        .unwrap_err();
        assert_eq!(ulp_err.kind(), io::ErrorKind::InvalidData);
        for bad_q in [0.5, 0.999_999_999_999_999] {
            let err = parse_and_validate_dp_ledger_slice(&make_line(
                DpAdjacencyV1::ReplaceOne,
                bad_q,
                true,
            ))
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        // Positive legacy V1 read-only compatibility paths.
        assert_eq!(
            parse_and_validate_dp_ledger_slice(&make_line(DpAdjacencyV1::ReplaceOne, 1.0, true))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            parse_and_validate_dp_ledger_slice(&make_line(DpAdjacencyV1::AddRemoveOne, 0.5, true))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            parse_and_validate_dp_ledger_slice(&make_line(DpAdjacencyV1::ReplaceOne, 0.5, false))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn wave17b2_exact_v2_replay_rejects_1ulp_tamper_profile_drift_conflict_and_unknown_version() {
        let profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 2.0,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
        };
        let r1 = build_native_v2_entry(
            profile,
            hex_lower(&[0x11; 32]),
            hex_lower(&[0xA1; 32]),
            1,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.1,
            &[0.0; RDP_GRID_LEN],
            1,
            1_000,
            false,
        )
        .unwrap();
        let cum1 = r1.cumulative_rdp_orders_f64().unwrap();
        let r2 = build_native_v2_entry(
            profile,
            hex_lower(&[0x22; 32]),
            hex_lower(&[0xA2; 32]),
            2,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.1,
            &cum1,
            2,
            2_000,
            false,
        )
        .unwrap();

        let valid_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&r2).unwrap()
        );
        let validated = parse_and_validate_dp_ledger_v2_slice(valid_ndjson.as_bytes()).unwrap();
        assert_eq!(
            validated.replay_mode,
            DpLedgerReplayModeV1::ExactCanonicalV2
        );
        assert_eq!(validated.entries_v2.len(), 2);

        // Amendment C Case 6: 1-ULP downward tamper on cumulative RDP or converted epsilon fails closed!
        let mut tamper_cum = r2.clone();
        let lowered = next_down_f64(r2.cumulative_rdp_orders_f64().unwrap()[3]);
        tamper_cum.cumulative_rdp_orders_hex[3] = encode_f64_canonical_le_hex(lowered).unwrap();
        let bad_cum_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&tamper_cum).unwrap()
        );
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(bad_cum_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        let mut tamper_eps = r1.clone();
        let lowered_eps = next_down_f64(r1.converted_epsilon_f64().unwrap());
        tamper_eps.converted_epsilon_hex = encode_f64_canonical_le_hex(lowered_eps).unwrap();
        let bad_eps_ndjson = format!("{}\n", serde_json::to_string(&tamper_eps).unwrap());
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(bad_eps_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Amendment C Case 7: Profile drift previously hidden by 1e-15 / 1e-6 tolerances fails closed!
        let tiny_delta_profile = DpMechanismProfileV1 {
            target_delta: next_up_f64(profile.target_delta), // ~1.7e-21 delta drift!
            ..profile
        };
        assert_ne!(
            CanonicalDpProfileIdentityV2::from_profile(profile).unwrap(),
            CanonicalDpProfileIdentityV2::from_profile(tiny_delta_profile).unwrap()
        );
        let mut drifted_r2 = build_native_v2_entry(
            tiny_delta_profile,
            hex_lower(&[0x23; 32]),
            hex_lower(&[0xA3; 32]),
            2,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.1,
            &cum1,
            2,
            2_000,
            false,
        )
        .unwrap();
        drifted_r2.committed_rounds = 2;
        let drifted_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&drifted_r2).unwrap()
        );
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(drifted_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Reconstructing against 1-ULP-drifted profile also fails closed!
        assert!(reconstruct_dp_accountant_from_validated(&validated, tiny_delta_profile).is_err());

        // Amendment C Case 8: Same attempt_id with different receipt_id / payload rejected!
        let mut dup_attempt = r2.clone();
        dup_attempt.attempt_id = r1.attempt_id.clone();
        let dup_attempt_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&dup_attempt).unwrap()
        );
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(dup_attempt_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Amendment C Case 11: Legitimate converted epsilon == 0.0 under Balle2020Tight accepted!
        let zero_eps_profile = DpMechanismProfileV1 {
            noise_multiplier: 100.0,
            target_delta: 0.5,
            max_epsilon: 0.1,
            ..profile
        };
        let zero_eps_entry = build_native_v2_entry(
            zero_eps_profile,
            hex_lower(&[0x33; 32]),
            hex_lower(&[0xB3; 32]),
            1,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.01,
            &[0.0; RDP_GRID_LEN],
            1,
            3_000,
            false,
        )
        .unwrap();
        assert_eq!(zero_eps_entry.converted_epsilon_f64().unwrap(), 0.0);
        let zero_eps_ndjson = format!("{}\n", serde_json::to_string(&zero_eps_entry).unwrap());
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(zero_eps_ndjson.as_bytes())
                .unwrap()
                .entries_v2
                .len(),
            1
        );

        // Amendment C Case 12: Unknown numerical contract version returns UnsupportedPrivacyContractVersion!
        let mut bad_ver = r1.clone();
        bad_ver.profile_identity.numerical_contract_version =
            "swarmtorch.dp.numerical.v99".to_string();
        let bad_ver_ndjson = format!("{}\n", serde_json::to_string(&bad_ver).unwrap());
        let err = parse_and_validate_dp_ledger_v2_slice(bad_ver_ndjson.as_bytes()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert!(matches!(
            map_ledger_io_err(err),
            CryptoErrorOrIo::Crypto(CryptoError::UnsupportedPrivacyContractVersion)
        ));
    }

    #[test]
    fn wave17b2_legacy_v1_migration_uses_conservative_componentwise_max_and_blocks_exhaustion() {
        let profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 2.0,
            target_delta: 1e-5,
            max_epsilon: 5.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        let mut e1 = make_legacy_v1_entry(DpAdjacencyV1::AddRemoveOne, 0.2, true, 1, 0x41);
        let mut e2 = make_legacy_v1_entry(DpAdjacencyV1::AddRemoveOne, 0.2, true, 2, 0x42);
        // Simulate legacy V1 slightly higher on slot 0 and slightly lower on slot 3 to prove componentwise max.
        e2.cumulative_rdp_orders[0] += 1e-6;
        e2.cumulative_rdp_orders[3] = next_down_f64(e2.cumulative_rdp_orders[3]);
        // Recompute e2 converted epsilon to stay internally valid as V1.
        let mut arr = [0.0f64; RDP_GRID_LEN];
        arr.copy_from_slice(&e2.cumulative_rdp_orders);
        let (e2_eps, e2_alpha) =
            convert_rdp_to_approx_dp_v1(&arr, 1e-5, DpConversionFormulaV1::Balle2020Tight).unwrap();
        e2.converted_epsilon = e2_eps;
        e2.optimal_alpha = e2_alpha;
        e1.round_id = 1;
        e2.round_id = 2;

        let legacy_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&e1).unwrap(),
            serde_json::to_string(&e2).unwrap()
        );
        let anchor =
            migrate_legacy_v1_dp_ledger_to_v2(legacy_ndjson.as_bytes(), profile, 9_000).unwrap();
        let prov = anchor.legacy_migration_provenance.as_ref().unwrap();
        assert_eq!(prov.legacy_entry_count, 2);
        assert!(!prov.budget_exhausted_at_migration);

        let migrated_cum = anchor.cumulative_rdp_orders_f64().unwrap();
        let v1_last = decode_hex_order_vec(&prov.v1_last_cumulative_rdp_orders_hex, "v1").unwrap();
        let rep_v2 =
            decode_hex_order_vec(&prov.replayed_v2_cumulative_rdp_orders_hex, "v2").unwrap();
        for i in 0..RDP_GRID_LEN {
            assert_eq!(
                migrated_cum[i].to_bits(),
                v1_last[i].max(rep_v2[i]).to_bits()
            );
        }
        assert!(
            migrated_cum[0] > rep_v2[0],
            "slot 0 retains higher legacy V1 spend"
        );
        assert!(
            migrated_cum[3] > v1_last[3],
            "slot 3 raises underbounded legacy V1 spend"
        );

        // Migrated anchor validates cleanly and allows subsequent native V2 entry.
        let r3 = build_native_v2_entry(
            profile,
            hex_lower(&[0x43; 32]),
            hex_lower(&[0xC3; 32]),
            3,
            &hex_lower(&[0x22; 32]),
            1.0,
            0.2,
            &migrated_cum,
            3,
            10_000,
            false,
        )
        .unwrap();
        let migrated_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&anchor).unwrap(),
            serde_json::to_string(&r3).unwrap()
        );
        let validated = parse_and_validate_dp_ledger_v2_slice(migrated_ndjson.as_bytes()).unwrap();
        assert_eq!(
            validated.replay_mode,
            DpLedgerReplayModeV1::ExactCanonicalV2FromLegacyMigration
        );
        assert_eq!(validated.entries_v2.len(), 2);

        // Tight budget triggers budget_exhausted_at_migration = true and blocks reconstruction + continuation!
        let tight_profile = DpMechanismProfileV1 {
            max_epsilon: 0.01,
            ..profile
        };
        let exhausted_anchor =
            migrate_legacy_v1_dp_ledger_to_v2(legacy_ndjson.as_bytes(), tight_profile, 9_500)
                .unwrap();
        assert!(
            exhausted_anchor
                .legacy_migration_provenance
                .as_ref()
                .unwrap()
                .budget_exhausted_at_migration
        );
        let exhausted_ndjson = format!("{}\n", serde_json::to_string(&exhausted_anchor).unwrap());
        let val_ex = parse_and_validate_dp_ledger_v2_slice(exhausted_ndjson.as_bytes()).unwrap();
        assert!(val_ex.budget_exhausted_at_migration);
        assert!(matches!(
            reconstruct_dp_accountant_from_validated(&val_ex, tight_profile),
            Err(CryptoErrorOrIo::Crypto(CryptoError::PrivacyBudgetExhausted))
        ));

        // Continuation entry after an exhausted migration anchor MUST fail closed!
        let mut bad_cont = r3.clone();
        bad_cont.profile_identity = exhausted_anchor.profile_identity.clone();
        let bad_cont_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&exhausted_anchor).unwrap(),
            serde_json::to_string(&bad_cont).unwrap()
        );
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(bad_cont_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Finding #1 regression: forged migration anchors with rep_v2 < expected_step fail closed
        // for BOTH legacy_entry_count == 1 and legacy_entry_count > 1!
        let tiny_hex = vec![encode_f64_canonical_le_hex(f64::from_bits(1)).unwrap(); RDP_GRID_LEN];
        let tiny_conv = convert_rdp_to_approx_dp_enclosure_v2(
            &[f64::from_bits(1); RDP_GRID_LEN],
            profile.target_delta,
            profile.conversion_formula,
        )
        .unwrap();
        let mut forged_multi = anchor.clone();
        let fprov = forged_multi.legacy_migration_provenance.as_mut().unwrap();
        fprov.v1_last_cumulative_rdp_orders_hex = tiny_hex.clone();
        fprov.replayed_v2_cumulative_rdp_orders_hex = tiny_hex.clone();
        forged_multi.cumulative_rdp_orders_hex = tiny_hex.clone();
        forged_multi.converted_epsilon_hex =
            encode_f64_canonical_le_hex(tiny_conv.epsilon_upper).unwrap();
        forged_multi.optimal_order_index = tiny_conv.optimal_order_index;
        forged_multi.optimal_alpha_hex =
            encode_f64_canonical_le_hex(tiny_conv.optimal_alpha).unwrap();
        let forged_multi_ndjson = format!("{}\n", serde_json::to_string(&forged_multi).unwrap());
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(forged_multi_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        let mut forged_single = forged_multi.clone();
        forged_single.committed_rounds = 1;
        forged_single
            .legacy_migration_provenance
            .as_mut()
            .unwrap()
            .legacy_entry_count = 1;
        let forged_single_ndjson = format!("{}\n", serde_json::to_string(&forged_single).unwrap());
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(forged_single_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        // Abandoned flag on a migration anchor must fail closed.
        let mut abandoned_mig = anchor.clone();
        abandoned_mig.abandoned_attempt = true;
        let ab_ndjson = format!("{}\n", serde_json::to_string(&abandoned_mig).unwrap());
        assert_eq!(
            parse_and_validate_dp_ledger_v2_slice(ab_ndjson.as_bytes())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn wave17b2_adversarial_v2_upward_tamper_hex_extra_fields_tau_abandoned_and_durable_idempotency(
    ) {
        let cert_profile = DpMechanismProfileV1 {
            unit: DpUnitV1::ClientLevel,
            adjacency: DpAdjacencyV1::AddRemoveOne,
            clipping_radius_tau: 1.0,
            noise_multiplier: 2.0,
            target_delta: 1e-5,
            max_epsilon: 10.0,
            conversion_formula: DpConversionFormulaV1::Balle2020Tight,
            classification: PrivacyAccountingClassificationV1::VerifiedMechanismProtected,
        };
        let exp_profile = DpMechanismProfileV1 {
            classification: PrivacyAccountingClassificationV1::ExperimentalHypotheticalBudgetOnly,
            ..cert_profile
        };

        // Finding #4: experimental step_tau > profile.clipping_radius_tau rejected in builder & validator!
        assert_eq!(
            build_native_v2_entry(
                exp_profile,
                hex_lower(&[0x01; 32]),
                hex_lower(&[0x02; 32]),
                1,
                &hex_lower(&[0x00; 32]),
                1.5, // > 1.0
                0.2,
                &[0.0; RDP_GRID_LEN],
                1,
                1_000,
                false,
            )
            .unwrap_err(),
            CryptoError::InvalidPrivacyParameter
        );

        let e1 = build_native_v2_entry(
            cert_profile,
            hex_lower(&[0x11; 32]),
            hex_lower(&[0xA1; 32]),
            1,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.2,
            &[0.0; RDP_GRID_LEN],
            1,
            1_000,
            true, // abandoned certified attempt still folds & counts toward T_max!
        )
        .unwrap();
        let cum1 = e1.cumulative_rdp_orders_f64().unwrap();
        let e2 = build_native_v2_entry(
            cert_profile,
            hex_lower(&[0x22; 32]),
            hex_lower(&[0xA2; 32]),
            2,
            &hex_lower(&[0x00; 32]),
            1.0,
            0.2,
            &cum1,
            2,
            2_000,
            false,
        )
        .unwrap();

        let valid_ndjson = format!(
            "{}\n{}\n",
            serde_json::to_string(&e1).unwrap(),
            serde_json::to_string(&e2).unwrap()
        );
        let validated = parse_and_validate_dp_ledger_v2_slice(valid_ndjson.as_bytes()).unwrap();
        assert_eq!(validated.abandoned_attempt_count, 1);
        assert_eq!(validated.entries_v2.len(), 2);

        // (a) 1-ULP upward tamper on step, cumulative, epsilon, alpha, and wrong optimal_order_index!
        let mut up_step = e1.clone();
        up_step.step_rdp_orders_hex[0] =
            encode_f64_canonical_le_hex(next_up_f64(e1.step_rdp_orders_f64().unwrap()[0])).unwrap();
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&up_step).unwrap()).as_bytes()
        )
        .is_err());

        let mut up_cum = e1.clone();
        up_cum.cumulative_rdp_orders_hex[0] =
            encode_f64_canonical_le_hex(next_up_f64(e1.cumulative_rdp_orders_f64().unwrap()[0]))
                .unwrap();
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&up_cum).unwrap()).as_bytes()
        )
        .is_err());

        let mut up_eps = e1.clone();
        up_eps.converted_epsilon_hex =
            encode_f64_canonical_le_hex(next_up_f64(e1.converted_epsilon_f64().unwrap())).unwrap();
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&up_eps).unwrap()).as_bytes()
        )
        .is_err());

        let mut bad_idx = e1.clone();
        bad_idx.optimal_order_index = (bad_idx.optimal_order_index + 1) % RDP_GRID_LEN;
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&bad_idx).unwrap()).as_bytes()
        )
        .is_err());

        // (b) Uppercase hex, -0.0 hex, nonfinite hex, unknown extra JSON fields, 0.0 step, bad digest!
        let mut upper_hex = e1.clone();
        upper_hex.subsampling_rate_q_hex = upper_hex.subsampling_rate_q_hex.to_uppercase();
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&upper_hex).unwrap()).as_bytes()
        )
        .is_err());

        let mut neg_zero = e1.clone();
        neg_zero.step_rdp_orders_hex[0] = "0000000000000080".to_string();
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&neg_zero).unwrap()).as_bytes()
        )
        .is_err());

        let mut zero_step = e1.clone();
        zero_step.step_rdp_orders_hex = vec!["0000000000000000".to_string(); RDP_GRID_LEN];
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&zero_step).unwrap()).as_bytes()
        )
        .is_err());

        let mut bad_digest = e1.clone();
        bad_digest.profile_identity.profile_digest_sha256 = hex_lower(&[0xFF; 32]);
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&bad_digest).unwrap()).as_bytes()
        )
        .is_err());

        let mut json_val = serde_json::to_value(&e1).unwrap();
        json_val
            .as_object_mut()
            .unwrap()
            .insert("unknown_extra_field".to_string(), serde_json::json!(true));
        assert!(parse_and_validate_dp_ledger_v2_slice(
            format!("{}\n", serde_json::to_string(&json_val).unwrap()).as_bytes()
        )
        .is_err());

        // (f) Durable multi-entry idempotency: E1 retry after E2 succeeds as Ok(false),
        // cross-entry (R1, A2) conflict fails InvalidData, and unsupported schema_version retry fails Unsupported!
        let dir =
            std::env::temp_dir().join(format!("swarmtorch_dp_ledger_idem_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(append_dp_release_record_v2_durable(&dir, &e1).unwrap());
        assert!(append_dp_release_record_v2_durable(&dir, &e2).unwrap());
        // Retry E1 after E2 is idempotent Ok(false).
        assert!(!append_dp_release_record_v2_durable(&dir, &e1).unwrap());
        // Cross-entry conflict (receipt_id from E1, attempt_id from E2) fails InvalidData.
        let mut cross = e2.clone();
        cross.receipt_id = e1.receipt_id.clone();
        assert_eq!(
            append_dp_release_record_v2_durable(&dir, &cross)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        // Finding #3: retry with unsupported schema_version MUST fail Unsupported (not Ok(false))!
        let mut bad_schema_retry = e1.clone();
        bad_schema_retry.schema_version = "swarmtorch.dp_ledger.v99".to_string();
        assert_eq!(
            append_dp_release_record_v2_durable(&dir, &bad_schema_retry)
                .unwrap_err()
                .kind(),
            io::ErrorKind::Unsupported
        );
        // Finding #2: legacy V1 underbounded cumulative_rdp_orders still yields conservative
        // upper bound in ValidatedDpLedgerV2.conservative_converted_epsilon!
        let mut under_v1 = make_legacy_v1_entry(DpAdjacencyV1::AddRemoveOne, 1.0, true, 1, 0x77);
        let true_eps = under_v1.converted_epsilon;
        under_v1.cumulative_rdp_orders = vec![1e-12; RDP_GRID_LEN];
        let (fake_eps, fake_alpha) = convert_rdp_to_approx_dp_v1(
            &[1e-12; RDP_GRID_LEN],
            1e-5,
            DpConversionFormulaV1::Balle2020Tight,
        )
        .unwrap();
        under_v1.converted_epsilon = fake_eps;
        under_v1.optimal_alpha = fake_alpha;
        let under_v1_line = format!("{}\n", serde_json::to_string(&under_v1).unwrap());
        let val_v1 = parse_and_validate_dp_ledger_v2_slice(under_v1_line.as_bytes()).unwrap();
        assert_eq!(
            val_v1.replay_mode,
            DpLedgerReplayModeV1::LegacyV1ReadOnlyCompat
        );
        assert!(
            val_v1.conservative_converted_epsilon.unwrap() >= true_eps,
            "conservative legacy V1 replay must raise underbounded V1 spend ({} < {})",
            val_v1.conservative_converted_epsilon.unwrap(),
            true_eps
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
