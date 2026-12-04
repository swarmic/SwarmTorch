//! SwarmTorch run graph schema (artifact spine).
//!
//! This module defines the executable `graph.json` schema described in ADR-0017.
//! The goal is:
//! - semantics-first DAG representation (data + training + comms + governance)
//! - stable node identity derived from a human-stable `node_key`
//! - deterministic `node_def_hash` for caching/materialization correctness
//!
//! IMPORTANT: Do not hash JSON bytes for identity. Hash canonical binary (postcard)
//! encoding of a canonical struct (`NodeDefCanonicalV1`).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::string::ToString;
use alloc::vec::Vec;

use sha2::{Digest, Sha256};

use crate::observe::TraceId;

/// Graph schema version for `graph.json`.
pub const GRAPH_SCHEMA_V1: u32 = 1;

/// A stable node id used for addressing (derived from `node_key`).
///
/// Encoding: 16 bytes, displayed as 32 lowercase hex chars (same style as TraceId).
pub type NodeId = TraceId;

/// Operation kind taxonomy (ADR-0017).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Data,
    Train,
    Comms,
    Governance,
    System,
}

/// Execution trust classification (ADR-0017 / ADR-0018).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTrust {
    #[default]
    Core,
    SandboxedExtension,
    UnsafeExtension,
}

/// Target portability profile for node scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreferredProfile {
    EmbeddedMin,
    EmbeddedAlloc,
    EdgeStd,
}

/// Device role affinity hint (informational; planner may override).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceAffinity {
    Coordinator,
    AnyParticipant,
}

/// Optional scheduling hint for run-graph planning.
///
/// This metadata is intentionally excluded from `node_def_hash` and cache identity.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExecutionHint {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_profile: Option<PreferredProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_affinity: Option<DeviceAffinity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_budget_bytes: Option<u64>,
}

/// Cache policy hint (deferred ADR-0017 field, typed for schema stability).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CachePolicyV0 {
    Auto,
    PreferReuse,
    Bypass,
}

/// Materialization policy hint (deferred ADR-0017 field, typed for schema stability).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterializationPolicyV0 {
    Full,
    MetadataOnly,
    Lazy,
}

/// Resource hints for planner/scheduler decisions.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResourceHintsV0 {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_millis: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accelerator: Option<String>,
}

/// A canonical JSON-like value that is stable for hashing and deterministic for serialization.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum CanonValue {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
    Array(Vec<CanonValue>),
    Object(BTreeMap<String, CanonValue>),
}

/// Canonical parameters map (stable ordering via BTreeMap).
pub type CanonParams = BTreeMap<String, CanonValue>;

/// Reference to an asset (dataset or intermediate).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AssetRefV1 {
    /// Stable asset key (e.g., `dataset://<namespace>/<name>`).
    pub asset_key: String,
    /// Optional fingerprint for a specific asset instance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

/// A run graph edge (optional; inputs/outputs can imply edges).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EdgeV1 {
    pub from_node_id: NodeId,
    pub to_node_id: NodeId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_key: Option<String>,
}

/// A single node in the executable run graph (ADR-0017).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeV1 {
    /// Human-stable key (e.g., `prep/clean_users`). This is the stable authoring handle.
    pub node_key: String,
    /// Stable addressing id derived from `node_key`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<NodeId>,

    pub op_kind: OpKind,
    /// Operation type within the kind (e.g., `ingest`, `validate`, `train`, `aggregate`).
    pub op_type: String,

    #[serde(default)]
    pub inputs: Vec<AssetRefV1>,
    #[serde(default)]
    pub outputs: Vec<AssetRefV1>,

    /// Canonical, deterministic params (BTreeMap for stable ordering).
    #[serde(default)]
    pub params: CanonParams,

    /// Optional explicit op code reference (crate/version/op version).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code_ref: Option<String>,

    /// Derived flag: whether this node introduces an unsafe surface (untrusted input or unsafe extension).
    #[serde(default)]
    pub unsafe_surface: bool,

    /// Execution trust classification (ADR-0018).
    #[serde(default)]
    pub execution_trust: ExecutionTrust,

    /// Deterministic hash of the operation definition (canonical binary encoding).
    ///
    /// Encoding: lowercase hex of SHA-256 (64 chars).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_def_hash: Option<String>,

    /// Optional scheduling hint — excluded from `node_def_hash` and cache identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_hint: Option<ExecutionHint>,

    /// Optional cache policy hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_policy: Option<CachePolicyV0>,

    /// Optional materialization policy hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub materialization_policy: Option<MaterializationPolicyV0>,

    /// Optional resource hints for planner/scheduler.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<ResourceHintsV0>,

    /// Canonical operation hash (computed metadata, not user-authoritative).
    ///
    /// - Includes only operation definition semantics (`op_kind`, `op_type`, `code_ref`, `params`).
    /// - Excludes graph wiring (`inputs`, `outputs`), identity fields, and planner/runtime hints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_hash: Option<String>,
}

/// The executable graph file (`graph.json`) schema v1.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GraphV1 {
    pub schema_version: u32,
    /// Optional stable graph id (may be equal to `run_id`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_id: Option<String>,
    #[serde(default)]
    pub nodes: Vec<NodeV1>,
    #[serde(default)]
    pub edges: Vec<EdgeV1>,
}

impl Default for GraphV1 {
    fn default() -> Self {
        Self {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: None,
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }
}

/// Canonical struct used for node identity hashing.
///
/// IMPORTANT: This excludes runtime-only fields by design.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct NodeDefCanonicalV1<'a> {
    schema_version: u32,
    op_kind: OpKind,
    op_type: &'a str,
    code_ref: &'a str,
    inputs: &'a [AssetRefV1],
    outputs: &'a [AssetRefV1],
    params: &'a CanonParams,
    // execution_hint is intentionally excluded: it is planner metadata, not op identity (F1).
}

/// Canonical struct used for op hash derivation.
///
/// This is narrower than `NodeDefCanonicalV1` by design: it excludes wiring (`inputs`, `outputs`)
/// so `op_hash` is stable across equivalent op definitions placed at different graph positions.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct NodeOpCanonicalV0<'a> {
    schema_version: u32,
    op_kind: OpKind,
    op_type: &'a str,
    code_ref: &'a str,
    params: &'a CanonParams,
}

/// Derive a stable [`NodeId`] from a human-readable `node_key`.
///
/// # Collision characteristics (M-08)
///
/// `NodeId` is 128-bit (16 bytes) derived from `SHA-256(node_key)` truncated to
/// the first 16 bytes. The birthday-bound collision probability for `n` nodes is
/// approximately `n² / 2¹²⁹`. For 10,000 nodes this is ~2⁻¹⁰³ — negligible
/// for all practical graph sizes. If collision avoidance is ever required for
/// cross-graph identity, consider using the full 32-byte SHA-256 digest.
pub fn node_id_from_key(node_key: &str) -> NodeId {
    let digest = Sha256::digest(node_key.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    NodeId::from_bytes(bytes)
}

/// Maximum allowed nesting depth for recursive [`CanonValue`] arrays and objects (`M-05`).
pub const MAX_CANON_VALUE_DEPTH: usize = 32;

fn validate_canon_value(v: &CanonValue, depth: usize) -> Result<(), NodeValidationError> {
    if depth > MAX_CANON_VALUE_DEPTH {
        return Err(NodeValidationError::ParamNestingTooDeep {
            max: MAX_CANON_VALUE_DEPTH,
        });
    }
    match v {
        CanonValue::Null | CanonValue::Bool(_) | CanonValue::I64(_) | CanonValue::U64(_) => Ok(()),
        CanonValue::F64(f) => {
            if !f.is_finite() {
                return Err(NodeValidationError::NonFiniteParamValue);
            }
            Ok(())
        }
        CanonValue::Str(_) => Ok(()),
        CanonValue::Array(items) => {
            for item in items {
                validate_canon_value(item, depth + 1)?;
            }
            Ok(())
        }
        CanonValue::Object(map) => {
            for val in map.values() {
                validate_canon_value(val, depth + 1)?;
            }
            Ok(())
        }
    }
}

/// Canonicalize a [`CanonValue`] recursively for stable JSON/postcard roundtrip hashing (`M-05`):
/// - Rejects nesting depth `> MAX_CANON_VALUE_DEPTH` and non-finite `F64` (`NaN`/`Inf`).
/// - Canonicalizes `-0.0` to `+0.0`.
/// - Normalizes `U64(u)` with `u <= i64::MAX as u64` to `I64(u as i64)` so untagged JSON
///   deserialization yields identical enum variants and identical `node_def_hash_v1`/`op_hash_v0`.
fn canonicalize_canon_value(v: &CanonValue, depth: usize) -> Result<CanonValue, postcard::Error> {
    if depth > MAX_CANON_VALUE_DEPTH {
        return Err(postcard::Error::SerdeSerCustom);
    }
    match v {
        CanonValue::Null => Ok(CanonValue::Null),
        CanonValue::Bool(b) => Ok(CanonValue::Bool(*b)),
        CanonValue::I64(i) => Ok(CanonValue::I64(*i)),
        CanonValue::U64(u) => {
            if *u <= i64::MAX as u64 {
                Ok(CanonValue::I64(*u as i64))
            } else {
                Ok(CanonValue::U64(*u))
            }
        }
        CanonValue::F64(f) => {
            if !f.is_finite() {
                return Err(postcard::Error::SerdeSerCustom);
            }
            Ok(CanonValue::F64(if *f == 0.0 { 0.0 } else { *f }))
        }
        CanonValue::Str(s) => Ok(CanonValue::Str(s.clone())),
        CanonValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(canonicalize_canon_value(item, depth + 1)?);
            }
            Ok(CanonValue::Array(out))
        }
        CanonValue::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, val) in map {
                out.insert(k.clone(), canonicalize_canon_value(val, depth + 1)?);
            }
            Ok(CanonValue::Object(out))
        }
    }
}

fn canonicalize_canon_params(params: &CanonParams) -> Result<CanonParams, postcard::Error> {
    let mut out = BTreeMap::new();
    for (k, v) in params {
        out.insert(k.clone(), canonicalize_canon_value(v, 0)?);
    }
    Ok(out)
}

/// Compute `node_def_hash` for a node (canonical binary encoding).
///
/// Excludes runtime/planner metadata such as `execution_hint`. Rejects non-finite floats or
/// excessive `CanonValue` nesting, canonicalizes `-0.0` to `+0.0`, and normalizes `U64` values
/// representable as `I64` for JSON-roundtrip hash invariance (`M-05`).
pub fn node_def_hash_v1(node: &NodeV1) -> Result<[u8; 32], postcard::Error> {
    let code_ref = node.code_ref.as_deref().unwrap_or("");
    let canonical_params = canonicalize_canon_params(&node.params)?;
    let canonical = NodeDefCanonicalV1 {
        schema_version: GRAPH_SCHEMA_V1,
        op_kind: node.op_kind,
        op_type: &node.op_type,
        code_ref,
        inputs: &node.inputs,
        outputs: &node.outputs,
        params: &canonical_params,
    };

    // Postcard provides a deterministic binary encoding when the input types are deterministic
    // (notably: BTreeMap for maps).
    let bytes = postcard::to_allocvec(&canonical)?;
    let digest = Sha256::digest(&bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest[..]);
    Ok(out)
}

/// Compute canonical op hash from operation definition semantics only.
pub fn op_hash_v0(node: &NodeV1) -> Result<[u8; 32], postcard::Error> {
    let code_ref = node.code_ref.as_deref().unwrap_or("");
    let canonical_params = canonicalize_canon_params(&node.params)?;
    let canonical = NodeOpCanonicalV0 {
        schema_version: GRAPH_SCHEMA_V1,
        op_kind: node.op_kind,
        op_type: &node.op_type,
        code_ref,
        params: &canonical_params,
    };
    let bytes = postcard::to_allocvec(&canonical)?;
    let digest = Sha256::digest(&bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest[..]);
    Ok(out)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Normalize a node for persistence:
/// - canonicalizes `params` (`U64` <= `i64::MAX` -> `I64`, `-0.0` -> `+0.0`, rejects non-finite/deep)
/// - fills `node_id` from `node_key`
/// - computes `node_def_hash` and `op_hash`
pub fn normalize_node_v1(mut node: NodeV1) -> Result<NodeV1, postcard::Error> {
    node.params = canonicalize_canon_params(&node.params)?;
    node.node_id = Some(node_id_from_key(&node.node_key));
    let digest = node_def_hash_v1(&node)?;
    node.node_def_hash = Some(hex_lower(&digest));
    let op_digest = op_hash_v0(&node)?;
    node.op_hash = Some(hex_lower(&op_digest));
    Ok(node)
}

// ── NodeV1 write-path validation (M-09, M-05) ────────────────────

/// Maximum length for `NodeV1.node_key` (in Unicode scalar values).
pub const MAX_NODE_KEY_LEN: usize = 256;
/// Maximum length for `NodeV1.op_type` (in Unicode scalar values).
pub const MAX_OP_TYPE_LEN: usize = 128;
/// Maximum number of inputs per node.
pub const MAX_NODE_INPUTS: usize = 256;
/// Maximum number of outputs per node.
pub const MAX_NODE_OUTPUTS: usize = 256;
/// Maximum number of entries in `NodeV1.params`.
pub const MAX_PARAMS_COUNT: usize = 128;

/// Validation error for `NodeV1` field bounds.
///
/// These checks are applied on the **write path** only (graph construction /
/// artifact persistence). The read path (`load_report` → `normalize`) remains
/// tolerant to avoid breaking historical bundles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeValidationError {
    /// `node_key` is empty.
    EmptyNodeKey,
    /// `op_type` is empty.
    EmptyOpType,
    /// `node_key` exceeds `MAX_NODE_KEY_LEN` chars.
    NodeKeyTooLong { len: usize, max: usize },
    /// `op_type` exceeds `MAX_OP_TYPE_LEN` chars.
    OpTypeTooLong { len: usize, max: usize },
    /// Number of inputs exceeds `MAX_NODE_INPUTS`.
    TooManyInputs { count: usize, max: usize },
    /// Number of outputs exceeds `MAX_NODE_OUTPUTS`.
    TooManyOutputs { count: usize, max: usize },
    /// Number of params exceeds `MAX_PARAMS_COUNT`.
    TooManyParams { count: usize, max: usize },
    /// A `CanonValue::F64` parameter is `NaN` or infinite.
    NonFiniteParamValue,
    /// Recursive `CanonValue` parameter exceeds `MAX_CANON_VALUE_DEPTH`.
    ParamNestingTooDeep { max: usize },
}

impl core::fmt::Display for NodeValidationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyNodeKey => write!(f, "node_key must not be empty"),
            Self::EmptyOpType => write!(f, "op_type must not be empty"),
            Self::NodeKeyTooLong { len, max } => {
                write!(f, "node_key length {len} exceeds maximum {max}")
            }
            Self::OpTypeTooLong { len, max } => {
                write!(f, "op_type length {len} exceeds maximum {max}")
            }
            Self::TooManyInputs { count, max } => {
                write!(f, "input count {count} exceeds maximum {max}")
            }
            Self::TooManyOutputs { count, max } => {
                write!(f, "output count {count} exceeds maximum {max}")
            }
            Self::TooManyParams { count, max } => {
                write!(f, "params count {count} exceeds maximum {max}")
            }
            Self::NonFiniteParamValue => {
                write!(f, "node param contains non-finite float (NaN/Inf rejected)")
            }
            Self::ParamNestingTooDeep { max } => {
                write!(f, "node param nesting depth exceeds maximum {max}")
            }
        }
    }
}

/// Validate `NodeV1` field bounds (write-path only).
///
/// Returns `Ok(())` if all fields are within acceptable limits.
///
/// This function does NOT mutate the node. Call it before `normalize_node_v1`
/// on the write path (graph construction / artifact persistence).
pub fn validate_node_v1(node: &NodeV1) -> Result<(), NodeValidationError> {
    if node.node_key.is_empty() {
        return Err(NodeValidationError::EmptyNodeKey);
    }
    let key_chars = node.node_key.chars().count();
    if key_chars > MAX_NODE_KEY_LEN {
        return Err(NodeValidationError::NodeKeyTooLong {
            len: key_chars,
            max: MAX_NODE_KEY_LEN,
        });
    }
    if node.op_type.is_empty() {
        return Err(NodeValidationError::EmptyOpType);
    }
    let op_chars = node.op_type.chars().count();
    if op_chars > MAX_OP_TYPE_LEN {
        return Err(NodeValidationError::OpTypeTooLong {
            len: op_chars,
            max: MAX_OP_TYPE_LEN,
        });
    }
    if node.inputs.len() > MAX_NODE_INPUTS {
        return Err(NodeValidationError::TooManyInputs {
            count: node.inputs.len(),
            max: MAX_NODE_INPUTS,
        });
    }
    if node.outputs.len() > MAX_NODE_OUTPUTS {
        return Err(NodeValidationError::TooManyOutputs {
            count: node.outputs.len(),
            max: MAX_NODE_OUTPUTS,
        });
    }
    if node.params.len() > MAX_PARAMS_COUNT {
        return Err(NodeValidationError::TooManyParams {
            count: node.params.len(),
            max: MAX_PARAMS_COUNT,
        });
    }
    for val in node.params.values() {
        validate_canon_value(val, 0)?;
    }
    Ok(())
}

/// Validation error for `GraphV1` graph-scope invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphValidationError {
    /// Duplicate `node_key` was found.
    DuplicateNodeKey { node_key: String },
    /// Duplicate effective `node_id` was found.
    DuplicateNodeId {
        node_id: String,
        first_node_key: String,
        duplicate_node_key: String,
    },
    /// An edge references a `node_id` that does not exist in `nodes[]`.
    UnknownEdgeEndpoint {
        from_node_id: NodeId,
        to_node_id: NodeId,
        missing_node_id: NodeId,
    },
}

impl core::fmt::Display for GraphValidationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicateNodeKey { node_key } => {
                write!(f, "duplicate node_key in graph: {node_key}")
            }
            Self::DuplicateNodeId {
                node_id,
                first_node_key,
                duplicate_node_key,
            } => write!(
                f,
                "duplicate node_id in graph: {node_id} (first node_key: {first_node_key}, duplicate node_key: {duplicate_node_key})"
            ),
            Self::UnknownEdgeEndpoint {
                from_node_id,
                to_node_id,
                missing_node_id,
            } => write!(
                f,
                "graph edge references unknown node_id: {} -> {} (missing: {})",
                from_node_id, to_node_id, missing_node_id
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for GraphValidationError {}

/// Validate graph-scope invariants for `GraphV1`.
///
/// Invariants:
/// - `node_key` values are unique.
/// - Effective `node_id` values are unique (`node.node_id` if present, otherwise `node_id_from_key(node_key)`).
/// - Every edge endpoint exists in `nodes[]`.
pub fn validate_graph_v1(graph: &GraphV1) -> Result<(), GraphValidationError> {
    let mut seen_keys: BTreeSet<String> = BTreeSet::new();
    let mut node_ids: BTreeMap<String, String> = BTreeMap::new();

    for node in &graph.nodes {
        if !seen_keys.insert(node.node_key.clone()) {
            return Err(GraphValidationError::DuplicateNodeKey {
                node_key: node.node_key.clone(),
            });
        }

        let effective_id = node
            .node_id
            .unwrap_or_else(|| node_id_from_key(&node.node_key));
        let effective_id_hex = effective_id.to_string();
        if let Some(first_key) = node_ids.get(&effective_id_hex) {
            return Err(GraphValidationError::DuplicateNodeId {
                node_id: effective_id_hex,
                first_node_key: first_key.clone(),
                duplicate_node_key: node.node_key.clone(),
            });
        }
        node_ids.insert(effective_id_hex, node.node_key.clone());
    }

    for edge in &graph.edges {
        let from_hex = edge.from_node_id.to_string();
        if !node_ids.contains_key(&from_hex) {
            return Err(GraphValidationError::UnknownEdgeEndpoint {
                from_node_id: edge.from_node_id,
                to_node_id: edge.to_node_id,
                missing_node_id: edge.from_node_id,
            });
        }

        let to_hex = edge.to_node_id.to_string();
        if !node_ids.contains_key(&to_hex) {
            return Err(GraphValidationError::UnknownEdgeEndpoint {
                from_node_id: edge.from_node_id,
                to_node_id: edge.to_node_id,
                missing_node_id: edge.to_node_id,
            });
        }
    }

    Ok(())
}

impl GraphV1 {
    /// Normalize all nodes (fill derived fields) and remap `edges` from unambiguous pre-normalization
    /// `node_id` values to the canonical derived `node_id_from_key(&node.node_key)` (`M-05`).
    ///
    /// Any stale `old_id` that collides with another node's `old_id` or with any node's canonical
    /// derived `node_id` is intentionally excluded from remapping so canonical endpoints are never
    /// silently miswired; callers must follow normalization with [`validate_graph_v1`].
    pub fn normalize(mut self) -> Result<Self, postcard::Error> {
        self.schema_version = GRAPH_SCHEMA_V1;
        let mut normalized_nodes = Vec::with_capacity(self.nodes.len());
        let mut raw_pairs: Vec<(NodeId, NodeId)> = Vec::new();
        let mut old_id_counts: BTreeMap<[u8; 16], usize> = BTreeMap::new();
        let mut canonical_new_ids: alloc::collections::BTreeSet<[u8; 16]> =
            alloc::collections::BTreeSet::new();

        for node in self.nodes {
            let old_id = node.node_id;
            let norm = normalize_node_v1(node)?;
            if let Some(new_id) = norm.node_id {
                canonical_new_ids.insert(*new_id.as_bytes());
                if let Some(old) = old_id {
                    *old_id_counts.entry(*old.as_bytes()).or_insert(0) += 1;
                    if old != new_id {
                        raw_pairs.push((old, new_id));
                    }
                }
            }
            normalized_nodes.push(norm);
        }

        let mut id_remap: BTreeMap<[u8; 16], NodeId> = BTreeMap::new();
        for (old, new_id) in raw_pairs {
            let old_bytes = *old.as_bytes();
            if old_id_counts.get(&old_bytes).copied().unwrap_or(0) == 1
                && !canonical_new_ids.contains(&old_bytes)
            {
                id_remap.insert(old_bytes, new_id);
            }
        }
        if !id_remap.is_empty() {
            for edge in &mut self.edges {
                if let Some(&mapped) = id_remap.get(edge.from_node_id.as_bytes()) {
                    edge.from_node_id = mapped;
                }
                if let Some(&mapped) = id_remap.get(edge.to_node_id.as_bytes()) {
                    edge.to_node_id = mapped;
                }
            }
        }
        self.nodes = normalized_nodes;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::ToString;
    use alloc::vec;

    #[test]
    fn node_id_is_stable_for_key() {
        let a = node_id_from_key("prep/clean_users").to_string();
        let b = node_id_from_key("prep/clean_users").to_string();
        assert_eq!(a, b);
    }

    #[test]
    fn node_def_hash_changes_with_params() {
        let mut node = NodeV1 {
            node_key: "prep/clean_users".to_string(),
            node_id: None,
            op_kind: OpKind::Data,
            op_type: "validate".to_string(),
            inputs: vec![AssetRefV1 {
                asset_key: "dataset://ns/users".to_string(),
                fingerprint: None,
            }],
            outputs: vec![AssetRefV1 {
                asset_key: "dataset://ns/users_clean".to_string(),
                fingerprint: None,
            }],
            params: CanonParams::new(),
            code_ref: Some("swarm-torch-data@0.1.0".to_string()),
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            execution_hint: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
        };

        node = normalize_node_v1(node).unwrap();
        let h1 = node.node_def_hash.clone().unwrap();

        node.params.insert(
            "null_policy".to_string(),
            CanonValue::Str("drop".to_string()),
        );
        node = normalize_node_v1(node).unwrap();
        let h2 = node.node_def_hash.clone().unwrap();

        assert_ne!(h1, h2);
    }

    // ── M-09 validation tests ──

    fn make_valid_node() -> NodeV1 {
        NodeV1 {
            node_key: "prep/clean".to_string(),
            node_id: None,
            op_kind: OpKind::Data,
            op_type: "validate".to_string(),
            inputs: vec![],
            outputs: vec![],
            params: CanonParams::new(),
            code_ref: None,
            unsafe_surface: false,
            execution_trust: ExecutionTrust::Core,
            node_def_hash: None,
            execution_hint: None,
            cache_policy: None,
            materialization_policy: None,
            resources: None,
            op_hash: None,
        }
    }

    #[test]
    fn valid_node_passes_validation() {
        assert!(validate_node_v1(&make_valid_node()).is_ok());
    }

    #[test]
    fn node_key_too_long_rejected() {
        let mut node = make_valid_node();
        node.node_key = "x".repeat(MAX_NODE_KEY_LEN + 1);
        assert_eq!(
            validate_node_v1(&node),
            Err(NodeValidationError::NodeKeyTooLong {
                len: MAX_NODE_KEY_LEN + 1,
                max: MAX_NODE_KEY_LEN,
            })
        );
    }

    #[test]
    fn op_type_too_long_rejected() {
        let mut node = make_valid_node();
        node.op_type = "x".repeat(MAX_OP_TYPE_LEN + 1);
        assert_eq!(
            validate_node_v1(&node),
            Err(NodeValidationError::OpTypeTooLong {
                len: MAX_OP_TYPE_LEN + 1,
                max: MAX_OP_TYPE_LEN,
            })
        );
    }

    #[test]
    fn too_many_inputs_rejected() {
        let mut node = make_valid_node();
        node.inputs = (0..MAX_NODE_INPUTS + 1)
            .map(|i| AssetRefV1 {
                asset_key: format!("dataset://ns/{i}"),
                fingerprint: None,
            })
            .collect();
        assert_eq!(
            validate_node_v1(&node),
            Err(NodeValidationError::TooManyInputs {
                count: MAX_NODE_INPUTS + 1,
                max: MAX_NODE_INPUTS,
            })
        );
    }

    #[test]
    fn execution_hint_excluded_from_node_def_hash() {
        let mut a = make_valid_node();
        let mut b = a.clone();
        b.execution_hint = Some(ExecutionHint {
            preferred_profile: Some(PreferredProfile::EdgeStd),
            device_affinity: Some(DeviceAffinity::Coordinator),
            memory_budget_bytes: Some(65_536),
        });

        let ha = node_def_hash_v1(&a).unwrap();
        let hb = node_def_hash_v1(&b).unwrap();
        assert_eq!(ha, hb, "execution_hint must not affect node_def_hash");

        a = normalize_node_v1(a).unwrap();
        b = normalize_node_v1(b).unwrap();
        assert_eq!(a.node_def_hash, b.node_def_hash);
    }

    #[test]
    fn node_v1_roundtrips_with_full_execution_hint() {
        let mut node = make_valid_node();
        node.execution_hint = Some(ExecutionHint {
            preferred_profile: Some(PreferredProfile::EmbeddedAlloc),
            device_affinity: Some(DeviceAffinity::AnyParticipant),
            memory_budget_bytes: Some(32_768),
        });

        let json = serde_json::to_string(&node).unwrap();
        let decoded: NodeV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.execution_hint, node.execution_hint);
    }

    #[test]
    fn node_v1_roundtrips_with_no_execution_hint() {
        let node = make_valid_node();
        let json = serde_json::to_string(&node).unwrap();
        assert!(
            !json.contains("execution_hint"),
            "execution_hint should be omitted when None"
        );
        let decoded: NodeV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.execution_hint, None);
    }

    #[test]
    fn graph_json_backward_compatible_without_hint_field() {
        let json = r#"{
            "schema_version": 1,
            "nodes": [{
                "node_key": "prep/clean",
                "op_kind": "data",
                "op_type": "validate",
                "inputs": [],
                "outputs": [],
                "params": {},
                "unsafe_surface": false,
                "execution_trust": "core"
            }],
            "edges": []
        }"#;
        let graph: GraphV1 = serde_json::from_str(json).unwrap();
        assert_eq!(graph.nodes.len(), 1);
        assert!(graph.nodes[0].execution_hint.is_none());
        assert!(graph.nodes[0].cache_policy.is_none());
        assert!(graph.nodes[0].materialization_policy.is_none());
        assert!(graph.nodes[0].resources.is_none());
        assert!(graph.nodes[0].op_hash.is_none());
    }

    #[test]
    fn node_v1_roundtrip_with_cache_materialization_resources_fields() {
        let mut node = make_valid_node();
        node.cache_policy = Some(CachePolicyV0::PreferReuse);
        node.materialization_policy = Some(MaterializationPolicyV0::MetadataOnly);
        node.resources = Some(ResourceHintsV0 {
            cpu_millis: Some(500),
            memory_bytes: Some(64 * 1024 * 1024),
            accelerator: Some("none".to_string()),
        });
        node = normalize_node_v1(node).unwrap();

        let json = serde_json::to_string(&node).unwrap();
        let decoded: NodeV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.cache_policy, node.cache_policy);
        assert_eq!(decoded.materialization_policy, node.materialization_policy);
        assert_eq!(decoded.resources, node.resources);
        assert_eq!(decoded.op_hash, node.op_hash);
    }

    #[test]
    fn op_hash_stable_for_equivalent_op_definition() {
        let mut a = make_valid_node();
        let mut b = make_valid_node();
        a.node_key = "node/a".to_string();
        b.node_key = "node/b".to_string();
        a.inputs = vec![AssetRefV1 {
            asset_key: "dataset://ns/a".to_string(),
            fingerprint: None,
        }];
        b.inputs = vec![AssetRefV1 {
            asset_key: "dataset://ns/b".to_string(),
            fingerprint: None,
        }];
        a.outputs = vec![AssetRefV1 {
            asset_key: "dataset://ns/out_a".to_string(),
            fingerprint: None,
        }];
        b.outputs = vec![AssetRefV1 {
            asset_key: "dataset://ns/out_b".to_string(),
            fingerprint: None,
        }];

        let ha = op_hash_v0(&a).unwrap();
        let hb = op_hash_v0(&b).unwrap();
        assert_eq!(
            ha, hb,
            "op_hash should ignore graph wiring and node identity"
        );
    }

    #[test]
    fn op_hash_changes_when_op_definition_changes() {
        let mut a = make_valid_node();
        let mut b = make_valid_node();
        b.params
            .insert("drop_nulls".to_string(), CanonValue::Bool(true));

        let ha = op_hash_v0(&a).unwrap();
        let hb = op_hash_v0(&b).unwrap();
        assert_ne!(ha, hb, "op_hash must change when op definition changes");

        a = normalize_node_v1(a).unwrap();
        b = normalize_node_v1(b).unwrap();
        assert_ne!(a.op_hash, b.op_hash);
    }

    #[test]
    fn validate_graph_rejects_duplicate_node_keys() {
        let mut a = make_valid_node();
        let mut b = make_valid_node();
        a.node_key = "node/dup".to_string();
        b.node_key = "node/dup".to_string();

        let graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("dup-key".to_string()),
            nodes: vec![a, b],
            edges: vec![],
        };

        let err = validate_graph_v1(&graph).expect_err("duplicate node_key should fail");
        assert!(matches!(err, GraphValidationError::DuplicateNodeKey { .. }));
    }

    #[test]
    fn validate_graph_rejects_duplicate_node_ids() {
        let mut a = make_valid_node();
        let mut b = make_valid_node();
        a.node_key = "node/a".to_string();
        b.node_key = "node/b".to_string();

        let duplicate_id = node_id_from_key(&a.node_key);
        a.node_id = Some(duplicate_id);
        b.node_id = Some(duplicate_id);

        let graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("dup-id".to_string()),
            nodes: vec![a, b],
            edges: vec![],
        };

        let err = validate_graph_v1(&graph).expect_err("duplicate node_id should fail");
        assert!(matches!(err, GraphValidationError::DuplicateNodeId { .. }));
    }

    #[test]
    fn validate_graph_rejects_unknown_edge_endpoints() {
        let mut node = make_valid_node();
        node.node_key = "node/known".to_string();

        let known = node_id_from_key(&node.node_key);
        let missing = node_id_from_key("node/missing");
        let graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("missing-edge-endpoint".to_string()),
            nodes: vec![node],
            edges: vec![EdgeV1 {
                from_node_id: known,
                to_node_id: missing,
                asset_key: None,
            }],
        };

        let err =
            validate_graph_v1(&graph).expect_err("unknown edge endpoint should fail validation");
        assert!(matches!(
            err,
            GraphValidationError::UnknownEdgeEndpoint { .. }
        ));
    }

    #[test]
    fn wave17b3b_canon_value_roundtrip_finiteness_depth_and_graph_edge_remap() {
        // 1. U64(5) and I64(5), plus -0.0 and +0.0, hash identically before & after JSON roundtrip!
        let mut n_u64 = make_valid_node();
        n_u64.params.insert("k".to_string(), CanonValue::U64(5));
        n_u64.params.insert("z".to_string(), CanonValue::F64(-0.0));
        let norm_u64 = normalize_node_v1(n_u64).unwrap();
        let json = serde_json::to_string(&norm_u64).unwrap();
        let decoded: NodeV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, norm_u64);
        assert_eq!(
            node_def_hash_v1(&decoded).unwrap(),
            node_def_hash_v1(&norm_u64).unwrap()
        );
        assert_eq!(
            op_hash_v0(&decoded).unwrap(),
            op_hash_v0(&norm_u64).unwrap()
        );

        // 2. NaN/Inf rejected by both validate_node_v1 and node_def_hash_v1!
        let mut n_nan = make_valid_node();
        n_nan
            .params
            .insert("x".to_string(), CanonValue::F64(f64::NAN));
        assert_eq!(
            validate_node_v1(&n_nan),
            Err(NodeValidationError::NonFiniteParamValue)
        );
        assert!(node_def_hash_v1(&n_nan).is_err());

        // 3. Empty node_key / op_type and deep nesting rejected!
        let mut n_empty = make_valid_node();
        n_empty.node_key = String::new();
        assert_eq!(
            validate_node_v1(&n_empty),
            Err(NodeValidationError::EmptyNodeKey)
        );
        let mut deep = CanonValue::Null;
        for _ in 0..=(MAX_CANON_VALUE_DEPTH + 1) {
            deep = CanonValue::Array(vec![deep]);
        }
        let mut n_deep = make_valid_node();
        n_deep.params.insert("d".to_string(), deep);
        assert_eq!(
            validate_node_v1(&n_deep),
            Err(NodeValidationError::ParamNestingTooDeep {
                max: MAX_CANON_VALUE_DEPTH
            })
        );
        assert!(node_def_hash_v1(&n_deep).is_err());

        // 4. GraphV1::normalize remaps edges from pre-normalization node_ids!
        let mut a = make_valid_node();
        a.node_key = "stage/a".to_string();
        let old_a = NodeId::from_bytes([0x11; 16]);
        a.node_id = Some(old_a);
        let mut b = make_valid_node();
        b.node_key = "stage/b".to_string();
        let old_b = NodeId::from_bytes([0x22; 16]);
        b.node_id = Some(old_b);
        let graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("remap".to_string()),
            nodes: vec![a, b],
            edges: vec![EdgeV1 {
                from_node_id: old_a,
                to_node_id: old_b,
                asset_key: None,
            }],
        };
        let norm = graph.normalize().unwrap();
        assert!(validate_graph_v1(&norm).is_ok());
        assert_eq!(norm.edges[0].from_node_id, node_id_from_key("stage/a"));
        assert_eq!(norm.edges[0].to_node_id, node_id_from_key("stage/b"));

        // 5. Colliding pre-normalization node_id (Node A carries Node B's canonical ID, or two
        //    nodes share the same stale old_id) MUST NOT silently miswire canonical endpoints!
        let canonical_a = node_id_from_key("stage/a");
        let canonical_b = node_id_from_key("stage/b");
        let mut a_collide = make_valid_node();
        a_collide.node_key = "stage/a".to_string();
        a_collide.node_id = Some(canonical_b); // stale ID collides with Node B's canonical ID!
        let mut b_clean = make_valid_node();
        b_clean.node_key = "stage/b".to_string();
        b_clean.node_id = None;
        let colliding_graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("collide".to_string()),
            nodes: vec![a_collide, b_clean],
            edges: vec![EdgeV1 {
                from_node_id: canonical_a,
                to_node_id: canonical_b, // legitimately targets Node B
                asset_key: None,
            }],
        };
        let norm_collide = colliding_graph.normalize().unwrap();
        assert!(validate_graph_v1(&norm_collide).is_ok());
        // Edge targeting canonical_b MUST remain targeting canonical_b (never miswired to A)!
        assert_eq!(norm_collide.edges[0].from_node_id, canonical_a);
        assert_eq!(norm_collide.edges[0].to_node_id, canonical_b);

        // Duplicate stale old_id across two nodes MUST NOT silently pick the last node!
        let dup_old = NodeId::from_bytes([0x99; 16]);
        let mut a_dup = make_valid_node();
        a_dup.node_key = "stage/a".to_string();
        a_dup.node_id = Some(dup_old);
        let mut b_dup = make_valid_node();
        b_dup.node_key = "stage/b".to_string();
        b_dup.node_id = Some(dup_old);
        let dup_graph = GraphV1 {
            schema_version: GRAPH_SCHEMA_V1,
            graph_id: Some("dup_old".to_string()),
            nodes: vec![a_dup, b_dup],
            edges: vec![EdgeV1 {
                from_node_id: dup_old,
                to_node_id: canonical_b,
                asset_key: None,
            }],
        };
        let norm_dup = dup_graph.normalize().unwrap();
        assert_eq!(norm_dup.edges[0].from_node_id, dup_old);
        assert!(matches!(
            validate_graph_v1(&norm_dup),
            Err(GraphValidationError::UnknownEdgeEndpoint { .. })
        ));
    }
}
