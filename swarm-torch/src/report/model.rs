use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use swarm_torch_core::dataops::{
    DatasetLineageV1, DatasetRegistryV1, MaterializationRecordV2, MaterializationStatusV0,
    TrustClass, UnsafeReasonV0,
};
use swarm_torch_core::dp::{DpAdjacencyV1, DpConversionFormulaV1, DpUnitV1};
use swarm_torch_core::dp_enclosure::{format_outward_decimal_upper_v2, next_up_f64};
use swarm_torch_core::observe::{EventRecord, MetricRecord, SpanRecord};
use swarm_torch_core::run_graph::{ExecutionTrust, GraphV1, NodeV1};

use crate::artifacts::{DpLedgerReplayModeV1, VerificationStatus};

use super::load::LoadWarning;

/// Fact 2 of [`DpAssuranceSummaryV1`]: supporting accounting evidence replayed from `dp/ledger.ndjson`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DpAccountingEvidenceV1 {
    /// Exact replay verification mode (`exact_canonical_v2`, `exact_canonical_v2_from_legacy_migration`, or `legacy_v1_read_only_compat`).
    pub replay_mode: DpLedgerReplayModeV1,
    /// Ledger schema version (`"swarmtorch.dp_ledger.v2"` or `"swarmtorch.dp_ledger.v1"`).
    pub ledger_schema_version: String,
    /// Numerical outward-enclosure contract version (`Some("swarmtorch.dp.numerical.v2")` for V2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_contract_version: Option<String>,
    /// Canonical profile identity SHA-256 hex digest (present for native V2 ledgers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_digest_sha256: Option<String>,
    /// Monotonic charged attempt/round count.
    pub committed_rounds: u64,
    /// Count of charged attempts marked `abandoned_attempt == true`.
    pub abandoned_attempt_count: u64,
    /// True iff a legacy V1 migration detected budget exhaustion at migration time.
    pub budget_exhausted_at_migration: bool,
    /// Privacy unit (`ClientLevel` or `ExampleLevel`).
    pub unit: DpUnitV1,
    /// Adjacency relation (`AddRemoveOne` or `ReplaceOne`).
    pub adjacency: DpAdjacencyV1,
    /// RDP-to-DP conversion formula (`Mironov2017` or `Balle2020Tight`).
    pub conversion_formula: DpConversionFormulaV1,
    /// Exact binary64 conservative upper bound $\varepsilon^U(\delta)$.
    pub cumulative_epsilon_upper: f64,
    /// Outward-rounded decimal display of $\varepsilon^U(\delta)$ (never rounds downward).
    pub cumulative_epsilon_upper_display: String,
    /// Configured failure probability $\delta$.
    pub target_delta: f64,
    /// Outward-rounded decimal/scientific display of $\delta$ (never rounds downward).
    pub target_delta_display: String,
    /// Optimal Rényi order $\alpha^*$ achieving $\varepsilon^U(\delta)$.
    pub optimal_alpha: f64,
    /// Explicit note separating the public bundle ledger projection from private coordinator authority.
    pub private_authority_note: String,
}

/// Fact 3 of [`DpAssuranceSummaryV1`]: artifact verification and freshness status (distinct from
/// mechanism classification).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ArtifactFreshnessSummaryV1 {
    /// Cryptographic manifest verification status (`VerifiedStrict` vs `UnverifiedLegacyPermissive`).
    pub artifact_verification_status: VerificationStatus,
    /// Freshness/rollback-protection status (`"external_anchor_not_checked_offline"` in offline report mode).
    pub freshness_status: String,
}

/// Typed 3-fact Differential Privacy assurance summary (`AUD-H02`, `Wave 17B-2`).
///
/// Explicitly separates:
/// 1. Mechanism classification & truthful `guarantees_differential_privacy`,
/// 2. Supporting accounting evidence (replay mode, numerical contract, outward-formatted $\varepsilon,\delta$),
/// 3. Artifact cryptographic verification & freshness status.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DpAssuranceSummaryV1 {
    /// Fact 1a: Mechanism accounting classification (`"verified_mechanism_protected"` or `"experimental_hypothetical_budget_only"`).
    pub accounting_classification: String,
    /// Fact 1b: Truthful mechanism DP guarantee (`true` iff validated as `verified_mechanism_protected`, never hardcoded `false`).
    pub guarantees_differential_privacy: bool,
    /// Fact 1c: Human-readable scope & observer-model statement for the recorded mechanism.
    pub mechanism_notice: String,
    /// Fact 2: Supporting replayed accounting evidence.
    pub evidence: DpAccountingEvidenceV1,
    /// Fact 3: Artifact verification and freshness status.
    pub artifact_verification_and_freshness: ArtifactFreshnessSummaryV1,
}

/// Format an epsilon upper bound strictly outward (never rounding downward).
pub(crate) fn format_dp_epsilon_outward_display(epsilon_upper: f64) -> String {
    format_outward_decimal_upper_v2(epsilon_upper, 6).unwrap_or_else(|| "non_finite".to_string())
}

/// Format a target delta strictly outward (never rounding downward), preserving readability for
/// very small $\delta < 10^{-10}$ via 2-ULP outward scientific notation.
pub(crate) fn format_dp_delta_outward_display(target_delta: f64) -> String {
    if !target_delta.is_finite() || target_delta < 0.0 {
        return "non_finite".to_string();
    }
    if target_delta == 0.0 || target_delta >= 1.0e-10 {
        return format_outward_decimal_upper_v2(target_delta, 10)
            .unwrap_or_else(|| "non_finite".to_string());
    }
    let u1 = next_up_f64(target_delta);
    let u2 = if u1.is_finite() {
        next_up_f64(u1)
    } else {
        f64::INFINITY
    };
    if u2.is_finite() {
        format!("{u2:e}")
    } else {
        "1.7976931348623158e308".to_string()
    }
}

/// Report data loaded from a run artifact bundle.
#[derive(Debug, serde::Serialize)]
pub struct Report {
    #[serde(serialize_with = "serialize_path")]
    pub run_dir: PathBuf,
    pub verification_status: VerificationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_accounting_classification: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_assurance: Option<DpAssuranceSummaryV1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub load_warnings: Vec<LoadWarning>,
    pub graph: GraphV1,
    pub registry: DatasetRegistryV1,
    pub lineage: DatasetLineageV1,
    pub materializations: Vec<MaterializationRecordV2>,
    pub spans: Vec<SpanRecord>,
    pub events: Vec<EventRecord>,
    pub metrics: Vec<MetricRecord>,
}

fn serialize_path<S: serde::Serializer>(path: &Path, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&path.display().to_string())
}

/// Derive whether a node should be marked unsafe.
///
/// A node is unsafe if:
/// - `execution_trust != Core`, OR
/// - any input asset_key is `Untrusted` in the registry, OR
/// - any input asset_key is **missing** from the registry (fail closed).
pub fn is_node_unsafe(node: &NodeV1, registry: &DatasetRegistryV1) -> bool {
    let trust_index = build_registry_trust_index(registry);
    is_node_unsafe_with_index(node, &trust_index)
}

pub(crate) fn build_registry_trust_index(
    registry: &DatasetRegistryV1,
) -> BTreeMap<String, TrustClass> {
    registry
        .datasets
        .iter()
        .map(|entry| (entry.asset_key.clone(), entry.trust))
        .collect()
}

pub(crate) fn is_node_unsafe_with_index(
    node: &NodeV1,
    trust_index: &BTreeMap<String, TrustClass>,
) -> bool {
    if node.execution_trust != ExecutionTrust::Core {
        return true;
    }
    for input in &node.inputs {
        match trust_index.get(&input.asset_key).copied() {
            Some(TrustClass::Untrusted) => return true,
            None => return true, // missing input -> fail closed
            _ => {}
        }
    }
    false
}

pub(crate) fn unsafe_reason_label(reason: UnsafeReasonV0) -> &'static str {
    match reason {
        UnsafeReasonV0::UntrustedInput => "untrusted_input",
        UnsafeReasonV0::UnsafeExtension => "unsafe_extension",
        UnsafeReasonV0::MissingProvenance => "missing_provenance",
    }
}

pub(crate) fn format_unsafe_reasons(reasons: &[UnsafeReasonV0]) -> String {
    if reasons.is_empty() {
        return "none".to_string();
    }
    reasons
        .iter()
        .map(|reason| unsafe_reason_label(*reason))
        .collect::<Vec<_>>()
        .join(",")
}

pub(crate) fn materialization_status_label(status: MaterializationStatusV0) -> &'static str {
    match status {
        MaterializationStatusV0::Ok => "ok",
        MaterializationStatusV0::Error => "error",
        MaterializationStatusV0::Skipped => "skipped",
    }
}

pub(crate) fn format_transform_names(
    transforms: &[swarm_torch_core::dataops::TransformAuditV0],
) -> String {
    if transforms.is_empty() {
        return "none".to_string();
    }
    transforms
        .iter()
        .map(|t| t.transform_name.as_str())
        .collect::<Vec<_>>()
        .join(",")
}
