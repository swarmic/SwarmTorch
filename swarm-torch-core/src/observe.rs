//! Offline-first observability primitives (artifact-compatible).
//!
//! This module defines SwarmTorch's canonical ID types and record schemas for
//! spans/events/metrics. The goal is to be compatible with W3C Trace Context and
//! OpenTelemetry ID sizing, while remaining OTel-independent.
//!
//! Note (L-15): all `Display`/`Debug` implementations in this module use
//! stack-based fixed buffers. No heap allocation occurs on the span formatting
//! hot path.

use core::fmt;

/// Error parsing a hex-encoded ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseIdError {
    /// The input had the wrong length for the target ID type.
    InvalidLength,
    /// The input contained non-hex characters.
    InvalidHex,
    /// All-zero IDs are invalid by contract.
    AllZeroInvalid,
}

impl fmt::Display for ParseIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseIdError::InvalidLength => write!(f, "invalid id length"),
            ParseIdError::InvalidHex => write!(f, "invalid hex in id"),
            ParseIdError::AllZeroInvalid => write!(f, "all-zero id is invalid"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ParseIdError {}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn write_hex_lower(bytes: &[u8], out: &mut [u8]) {
    debug_assert_eq!(out.len(), bytes.len() * 2);
    for (i, b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[(b >> 4) as usize];
        out[i * 2 + 1] = HEX_LOWER[(b & 0x0f) as usize];
    }
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn parse_hex_exact<const N: usize>(s: &str) -> core::result::Result<[u8; N], ParseIdError> {
    let expected = N * 2;
    if s.len() != expected {
        return Err(ParseIdError::InvalidLength);
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = decode_hex_nibble(bytes[i * 2]).ok_or(ParseIdError::InvalidHex)?;
        let lo = decode_hex_nibble(bytes[i * 2 + 1]).ok_or(ParseIdError::InvalidHex)?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|b| *b == 0)
}

fn serialize_id_hex_or_bytes<S, const N: usize>(
    bytes: &[u8; N],
    serializer: S,
) -> core::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if serializer.is_human_readable() {
        // Rust 1.75 doesn't support `N * 2` in array lengths; use a fixed max buffer.
        // L-08: 32-byte buffer only supports up to 16-byte IDs in hex mode.
        if N > 16 {
            return Err(serde::ser::Error::custom(
                "observe hex buffer supports at most 16-byte IDs (N <= 16)",
            ));
        }
        let mut buf = [0u8; 32];
        let hex_len = N * 2;
        write_hex_lower(bytes, &mut buf[..hex_len]);
        let s = core::str::from_utf8(&buf[..hex_len]).map_err(serde::ser::Error::custom)?;
        serializer.serialize_str(s)
    } else {
        serializer.serialize_bytes(bytes)
    }
}

fn deserialize_fixed_bytes<'de, D, const N: usize>(
    deserializer: D,
) -> core::result::Result<[u8; N], D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct FixedBytesVisitor<const N: usize>;

    impl<'de, const N: usize> serde::de::Visitor<'de> for FixedBytesVisitor<N> {
        type Value = [u8; N];

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "a byte array of length {N}")
        }

        fn visit_bytes<E>(self, v: &[u8]) -> core::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            if v.len() != N {
                return Err(E::invalid_length(v.len(), &self));
            }
            let mut out = [0u8; N];
            out.copy_from_slice(v);
            Ok(out)
        }

        #[cfg(feature = "alloc")]
        fn visit_byte_buf<E>(self, v: alloc::vec::Vec<u8>) -> core::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            self.visit_bytes(&v)
        }
    }

    // `visit_byte_buf` needs `alloc`; when `alloc` is not available, serde will use `visit_bytes`.
    deserializer.deserialize_bytes(FixedBytesVisitor::<N>)
}

fn deserialize_id_hex_or_bytes<'de, D, const N: usize>(
    deserializer: D,
) -> core::result::Result<[u8; N], D::Error>
where
    D: serde::Deserializer<'de>,
{
    if deserializer.is_human_readable() {
        struct HexVisitor<const N: usize>;

        impl<'de, const N: usize> serde::de::Visitor<'de> for HexVisitor<N> {
            type Value = [u8; N];

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a lowercase hex string of length {}", N * 2)
            }

            fn visit_str<E>(self, v: &str) -> core::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                parse_hex_exact::<N>(v).map_err(E::custom)
            }

            #[cfg(feature = "alloc")]
            fn visit_string<E>(
                self,
                v: alloc::string::String,
            ) -> core::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                self.visit_str(&v)
            }
        }

        deserializer.deserialize_str(HexVisitor::<N>)
    } else {
        deserialize_fixed_bytes::<D, N>(deserializer)
    }
}

/// A 16-byte trace identifier (32 lowercase hex chars in human-readable encodings).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TraceId(pub [u8; 16]);

impl TraceId {
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn is_valid(&self) -> bool {
        !is_all_zero(&self.0)
    }

    pub fn parse_hex(s: &str) -> core::result::Result<Self, ParseIdError> {
        let bytes = parse_hex_exact::<16>(s)?;
        if is_all_zero(&bytes) {
            return Err(ParseIdError::AllZeroInvalid);
        }
        Ok(Self(bytes))
    }

    pub fn write_lower_hex(&self, out: &mut [u8; 32]) {
        write_hex_lower(&self.0, out);
    }
}

impl fmt::Debug for TraceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for TraceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 32];
        self.write_lower_hex(&mut buf);
        let s = core::str::from_utf8(&buf).map_err(|_| fmt::Error)?;
        f.write_str(s)
    }
}

impl serde::Serialize for TraceId {
    fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serialize_id_hex_or_bytes::<S, 16>(&self.0, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for TraceId {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let bytes = deserialize_id_hex_or_bytes::<D, 16>(deserializer)?;
        if is_all_zero(&bytes) {
            return Err(serde::de::Error::custom(ParseIdError::AllZeroInvalid));
        }
        Ok(Self(bytes))
    }
}

/// An 8-byte span identifier (16 lowercase hex chars in human-readable encodings).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpanId(pub [u8; 8]);

impl SpanId {
    pub const fn from_bytes(bytes: [u8; 8]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 8] {
        &self.0
    }

    pub fn is_valid(&self) -> bool {
        !is_all_zero(&self.0)
    }

    pub fn parse_hex(s: &str) -> core::result::Result<Self, ParseIdError> {
        let bytes = parse_hex_exact::<8>(s)?;
        if is_all_zero(&bytes) {
            return Err(ParseIdError::AllZeroInvalid);
        }
        Ok(Self(bytes))
    }

    pub fn write_lower_hex(&self, out: &mut [u8; 16]) {
        write_hex_lower(&self.0, out);
    }
}

impl fmt::Debug for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 16];
        self.write_lower_hex(&mut buf);
        let s = core::str::from_utf8(&buf).map_err(|_| fmt::Error)?;
        f.write_str(s)
    }
}

impl serde::Serialize for SpanId {
    fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serialize_id_hex_or_bytes::<S, 8>(&self.0, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for SpanId {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let bytes = deserialize_id_hex_or_bytes::<D, 8>(deserializer)?;
        if is_all_zero(&bytes) {
            return Err(serde::de::Error::custom(ParseIdError::AllZeroInvalid));
        }
        Ok(Self(bytes))
    }
}

/// A 16-byte run identifier (by default, equal to the run root `trace_id`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunId(pub [u8; 16]);

impl RunId {
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn is_valid(&self) -> bool {
        !is_all_zero(&self.0)
    }

    pub fn parse_hex(s: &str) -> core::result::Result<Self, ParseIdError> {
        let bytes = parse_hex_exact::<16>(s)?;
        if is_all_zero(&bytes) {
            return Err(ParseIdError::AllZeroInvalid);
        }
        Ok(Self(bytes))
    }

    pub fn write_lower_hex(&self, out: &mut [u8; 32]) {
        write_hex_lower(&self.0, out);
    }
}

impl fmt::Debug for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 32];
        self.write_lower_hex(&mut buf);
        let s = core::str::from_utf8(&buf).map_err(|_| fmt::Error)?;
        f.write_str(s)
    }
}

impl serde::Serialize for RunId {
    fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serialize_id_hex_or_bytes::<S, 16>(&self.0, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for RunId {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let bytes = deserialize_id_hex_or_bytes::<D, 16>(deserializer)?;
        if is_all_zero(&bytes) {
            return Err(serde::de::Error::custom(ParseIdError::AllZeroInvalid));
        }
        Ok(Self(bytes))
    }
}

#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, string::String};

/// A sink for SwarmTorch span/event/metric records.
///
/// This is intentionally OTel-independent: it emits SwarmTorch's canonical record
/// types (artifact-compatible). Implementations may export to OTLP or persist
/// NDJSON/Parquet as an implementation detail.
#[cfg(feature = "alloc")]
pub trait RunEventEmitter: Send + Sync {
    type Error;

    fn emit_span(&self, span: &SpanRecord) -> core::result::Result<(), Self::Error>;
    fn emit_event(&self, event: &EventRecord) -> core::result::Result<(), Self::Error>;
    fn emit_metric(&self, metric: &MetricRecord) -> core::result::Result<(), Self::Error>;
}

/// Attribute values for spans/events/metrics.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Str(String),
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
}

/// Canonical attribute map type (deterministic ordering via BTreeMap).
#[cfg(feature = "alloc")]
pub type AttrMap = BTreeMap<String, AttrValue>;

/// Maximum allowed length for span/event/metric record names.
#[cfg(feature = "alloc")]
pub const MAX_RECORD_NAME_LEN: usize = 256;
/// Maximum number of attributes per record.
#[cfg(feature = "alloc")]
pub const MAX_RECORD_ATTRS: usize = 64;
/// Maximum allowed length for attribute keys.
#[cfg(feature = "alloc")]
pub const MAX_ATTR_KEY_LEN: usize = 128;
/// Maximum allowed length for string attribute values.
#[cfg(feature = "alloc")]
pub const MAX_ATTR_VALUE_STR_LEN: usize = 1024;
/// Maximum allowed length for metric unit strings.
#[cfg(feature = "alloc")]
pub const MAX_METRIC_UNIT_LEN: usize = 64;

/// Canonical schema version for span, event, and metric records.
#[cfg(feature = "alloc")]
pub const OBSERVE_SCHEMA_V1: u32 = 1;

/// Validation error for span/event/metric records.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordValidationError {
    EmptyName,
    NameTooLong { len: usize },
    TooManyAttrs { count: usize },
    AttrKeyTooLong { key: String, len: usize },
    AttrValueTooLong { key: String, len: usize },
    MetricUnitTooLong { len: usize },
    NonFiniteMetricValue,
    NonFiniteAttrValue { key: String },
    EndBeforeStart { start: u64, end: u64 },
    UnsupportedSchemaVersion { expected: u32, got: u32 },
}

#[cfg(feature = "alloc")]
impl fmt::Display for RecordValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => write!(f, "record name must not be empty"),
            Self::NameTooLong { len } => write!(f, "record name length {len} exceeds maximum"),
            Self::TooManyAttrs { count } => {
                write!(f, "record attribute count {count} exceeds maximum")
            }
            Self::AttrKeyTooLong { key, len } => {
                write!(f, "attribute key '{key}' length {len} exceeds maximum")
            }
            Self::AttrValueTooLong { key, len } => {
                write!(
                    f,
                    "string attribute value for key '{key}' length {len} exceeds maximum"
                )
            }
            Self::MetricUnitTooLong { len } => {
                write!(f, "metric unit length {len} exceeds maximum")
            }
            Self::NonFiniteMetricValue => {
                write!(f, "metric value must be finite (NaN/Inf rejected)")
            }
            Self::NonFiniteAttrValue { key } => {
                write!(f, "attribute '{key}' float value must be finite")
            }
            Self::EndBeforeStart { start, end } => {
                write!(
                    f,
                    "span end_unix_nanos ({end}) precedes start_unix_nanos ({start})"
                )
            }
            Self::UnsupportedSchemaVersion { expected, got } => {
                write!(
                    f,
                    "unsupported record schema_version {got} (expected {expected})"
                )
            }
        }
    }
}

#[cfg(all(feature = "alloc", feature = "std"))]
impl std::error::Error for RecordValidationError {}

#[cfg(feature = "alloc")]
fn validate_schema_version(schema_version: u32) -> Result<(), RecordValidationError> {
    if schema_version != OBSERVE_SCHEMA_V1 {
        return Err(RecordValidationError::UnsupportedSchemaVersion {
            expected: OBSERVE_SCHEMA_V1,
            got: schema_version,
        });
    }
    Ok(())
}

#[cfg(feature = "alloc")]
fn validate_name_and_attrs(name: &str, attrs: &AttrMap) -> Result<(), RecordValidationError> {
    if name.is_empty() {
        return Err(RecordValidationError::EmptyName);
    }
    let name_chars = name.chars().count();
    if name_chars > MAX_RECORD_NAME_LEN {
        return Err(RecordValidationError::NameTooLong { len: name_chars });
    }
    if attrs.len() > MAX_RECORD_ATTRS {
        return Err(RecordValidationError::TooManyAttrs { count: attrs.len() });
    }
    for (key, value) in attrs {
        let key_chars = key.chars().count();
        if key_chars > MAX_ATTR_KEY_LEN {
            return Err(RecordValidationError::AttrKeyTooLong {
                key: key.clone(),
                len: key_chars,
            });
        }
        match value {
            AttrValue::Str(s) => {
                let s_chars = s.chars().count();
                if s_chars > MAX_ATTR_VALUE_STR_LEN {
                    return Err(RecordValidationError::AttrValueTooLong {
                        key: key.clone(),
                        len: s_chars,
                    });
                }
            }
            AttrValue::F64(v) if !v.is_finite() => {
                return Err(RecordValidationError::NonFiniteAttrValue { key: key.clone() });
            }
            AttrValue::Bool(_) | AttrValue::I64(_) | AttrValue::U64(_) | AttrValue::F64(_) => {}
        }
    }
    Ok(())
}

/// A span record (NDJSON line schema v1).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpanRecord {
    pub schema_version: u32,
    pub trace_id: TraceId,
    pub span_id: SpanId,
    pub parent_span_id: Option<SpanId>,
    pub name: String,
    pub start_unix_nanos: u64,
    pub end_unix_nanos: Option<u64>,
    pub attrs: AttrMap,
}

/// An event record (NDJSON line schema v1).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EventRecord {
    pub schema_version: u32,
    pub ts_unix_nanos: u64,
    pub trace_id: TraceId,
    pub span_id: Option<SpanId>,
    pub name: String,
    pub attrs: AttrMap,
}

/// A metric record (NDJSON line schema v1).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MetricRecord {
    pub schema_version: u32,
    pub ts_unix_nanos: u64,
    pub trace_id: TraceId,
    pub span_id: Option<SpanId>,
    pub name: String,
    pub value: f64,
    pub unit: Option<String>,
    pub attrs: AttrMap,
}

/// Validate a span record against size/count/schema/timestamp bounds (L-09, M-05).
#[cfg(feature = "alloc")]
pub fn validate_span_record(r: &SpanRecord) -> Result<(), RecordValidationError> {
    validate_schema_version(r.schema_version)?;
    if let Some(end) = r.end_unix_nanos {
        if end < r.start_unix_nanos {
            return Err(RecordValidationError::EndBeforeStart {
                start: r.start_unix_nanos,
                end,
            });
        }
    }
    validate_name_and_attrs(&r.name, &r.attrs)
}

/// Validate an event record against size/count/schema bounds (L-09).
#[cfg(feature = "alloc")]
pub fn validate_event_record(r: &EventRecord) -> Result<(), RecordValidationError> {
    validate_schema_version(r.schema_version)?;
    validate_name_and_attrs(&r.name, &r.attrs)
}

/// Validate a metric record against size/count/finiteness/schema bounds (L-09, M-05).
#[cfg(feature = "alloc")]
pub fn validate_metric_record(r: &MetricRecord) -> Result<(), RecordValidationError> {
    validate_schema_version(r.schema_version)?;
    if !r.value.is_finite() {
        return Err(RecordValidationError::NonFiniteMetricValue);
    }
    validate_name_and_attrs(&r.name, &r.attrs)?;
    if let Some(unit) = r.unit.as_ref() {
        let unit_chars = unit.chars().count();
        if unit_chars > MAX_METRIC_UNIT_LEN {
            return Err(RecordValidationError::MetricUnitTooLong { len: unit_chars });
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::ToString;
    use serde::Serialize;

    #[test]
    fn trace_id_hex_roundtrip() {
        let id = TraceId::from_bytes([0x11u8; 16]);
        let s = id.to_string();
        let parsed = TraceId::parse_hex(&s).unwrap();
        assert_eq!(parsed.as_bytes(), id.as_bytes());
    }

    #[test]
    fn span_id_hex_roundtrip() {
        let id = SpanId::from_bytes([0x22u8; 8]);
        let s = id.to_string();
        let parsed = SpanId::parse_hex(&s).unwrap();
        assert_eq!(parsed.as_bytes(), id.as_bytes());
    }

    #[test]
    fn all_zero_invalid() {
        assert_eq!(
            TraceId::parse_hex("00000000000000000000000000000000").unwrap_err(),
            ParseIdError::AllZeroInvalid
        );
        assert_eq!(
            SpanId::parse_hex("0000000000000000").unwrap_err(),
            ParseIdError::AllZeroInvalid
        );
        assert_eq!(
            RunId::parse_hex("00000000000000000000000000000000").unwrap_err(),
            ParseIdError::AllZeroInvalid
        );
    }

    #[test]
    fn invalid_length_rejected() {
        assert_eq!(
            TraceId::parse_hex("abcd").unwrap_err(),
            ParseIdError::InvalidLength
        );
        assert_eq!(
            SpanId::parse_hex("abcd").unwrap_err(),
            ParseIdError::InvalidLength
        );
    }

    #[test]
    fn serialize_id_hex_or_bytes_rejects_large_id_len() {
        struct Id20([u8; 20]);
        impl Serialize for Id20 {
            fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                serialize_id_hex_or_bytes::<S, 20>(&self.0, serializer)
            }
        }

        let err = serde_json::to_string(&Id20([1u8; 20])).unwrap_err();
        assert!(
            err.to_string().contains("at most 16-byte IDs"),
            "expected fail-closed N>16 error, got: {err}"
        );
    }

    #[test]
    fn validate_span_rejects_oversized_name() {
        let span = SpanRecord {
            schema_version: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: SpanId::from_bytes([2u8; 8]),
            parent_span_id: None,
            name: "x".repeat(MAX_RECORD_NAME_LEN + 1),
            start_unix_nanos: 1,
            end_unix_nanos: Some(2),
            attrs: AttrMap::new(),
        };
        assert!(matches!(
            validate_span_record(&span),
            Err(RecordValidationError::NameTooLong { .. })
        ));
    }

    #[test]
    fn validate_span_rejects_too_many_attrs() {
        let mut attrs = AttrMap::new();
        for i in 0..(MAX_RECORD_ATTRS + 1) {
            attrs.insert(format!("k{i}"), AttrValue::Bool(true));
        }

        let span = SpanRecord {
            schema_version: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: SpanId::from_bytes([2u8; 8]),
            parent_span_id: None,
            name: "span".to_string(),
            start_unix_nanos: 1,
            end_unix_nanos: Some(2),
            attrs,
        };

        assert!(matches!(
            validate_span_record(&span),
            Err(RecordValidationError::TooManyAttrs { .. })
        ));
    }

    #[test]
    fn validate_span_accepts_valid_record() {
        let mut attrs = AttrMap::new();
        attrs.insert("k".to_string(), AttrValue::Str("v".to_string()));

        let span = SpanRecord {
            schema_version: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: SpanId::from_bytes([2u8; 8]),
            parent_span_id: None,
            name: "ok".to_string(),
            start_unix_nanos: 1,
            end_unix_nanos: Some(2),
            attrs,
        };
        assert!(validate_span_record(&span).is_ok());
    }

    #[test]
    fn validate_metric_rejects_oversized_unit() {
        let metric = MetricRecord {
            schema_version: 1,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: "loss".to_string(),
            value: 0.1,
            unit: Some("x".repeat(MAX_METRIC_UNIT_LEN + 1)),
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_metric_record(&metric),
            Err(RecordValidationError::MetricUnitTooLong {
                len: MAX_METRIC_UNIT_LEN + 1
            })
        );
    }

    #[test]
    fn validate_records_reject_non_finite_floats_and_unsupported_schema_versions() {
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let metric = MetricRecord {
                schema_version: OBSERVE_SCHEMA_V1,
                ts_unix_nanos: 1,
                trace_id: TraceId::from_bytes([1u8; 16]),
                span_id: None,
                name: "loss".to_string(),
                value: bad_val,
                unit: None,
                attrs: AttrMap::new(),
            };
            assert_eq!(
                validate_metric_record(&metric),
                Err(RecordValidationError::NonFiniteMetricValue)
            );

            let mut bad_attrs = AttrMap::new();
            bad_attrs.insert("lr".to_string(), AttrValue::F64(bad_val));
            let event = EventRecord {
                schema_version: OBSERVE_SCHEMA_V1,
                ts_unix_nanos: 1,
                trace_id: TraceId::from_bytes([1u8; 16]),
                span_id: None,
                name: "step".to_string(),
                attrs: bad_attrs,
            };
            assert!(matches!(
                validate_event_record(&event),
                Err(RecordValidationError::NonFiniteAttrValue { .. })
            ));
        }

        let bad_span = SpanRecord {
            schema_version: 2,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: SpanId::from_bytes([2u8; 8]),
            parent_span_id: None,
            name: "span".to_string(),
            start_unix_nanos: 1,
            end_unix_nanos: None,
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_span_record(&bad_span),
            Err(RecordValidationError::UnsupportedSchemaVersion {
                expected: OBSERVE_SCHEMA_V1,
                got: 2
            })
        );
    }

    #[test]
    fn validate_records_reject_all_types_bad_schema_and_non_finite_attrs() {
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_attrs = AttrMap::new();
            bad_attrs.insert("lr".to_string(), AttrValue::F64(bad_val));

            let span = SpanRecord {
                schema_version: OBSERVE_SCHEMA_V1,
                trace_id: TraceId::from_bytes([1u8; 16]),
                span_id: SpanId::from_bytes([2u8; 8]),
                parent_span_id: None,
                name: "span".to_string(),
                start_unix_nanos: 1,
                end_unix_nanos: None,
                attrs: bad_attrs.clone(),
            };
            assert!(matches!(
                validate_span_record(&span),
                Err(RecordValidationError::NonFiniteAttrValue { .. })
            ));

            let metric = MetricRecord {
                schema_version: OBSERVE_SCHEMA_V1,
                ts_unix_nanos: 1,
                trace_id: TraceId::from_bytes([1u8; 16]),
                span_id: None,
                name: "loss".to_string(),
                value: 1.0,
                unit: None,
                attrs: bad_attrs,
            };
            assert!(matches!(
                validate_metric_record(&metric),
                Err(RecordValidationError::NonFiniteAttrValue { .. })
            ));
        }

        let bad_event = EventRecord {
            schema_version: 0,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: "step".to_string(),
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_event_record(&bad_event),
            Err(RecordValidationError::UnsupportedSchemaVersion {
                expected: OBSERVE_SCHEMA_V1,
                got: 0
            })
        );

        let bad_metric = MetricRecord {
            schema_version: 99,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: "loss".to_string(),
            value: 1.0,
            unit: None,
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_metric_record(&bad_metric),
            Err(RecordValidationError::UnsupportedSchemaVersion {
                expected: OBSERVE_SCHEMA_V1,
                got: 99
            })
        );
    }

    #[test]
    fn wave17b3b_observe_strict_lowercase_hex_non_empty_name_unicode_chars_and_span_order() {
        assert_eq!(
            RunId::parse_hex("0123456789ABCDEF0123456789abcdef").unwrap_err(),
            ParseIdError::InvalidHex
        );
        assert_eq!(
            TraceId::parse_hex("0123456789abcdef0123456789abcdeF").unwrap_err(),
            ParseIdError::InvalidHex
        );
        assert_eq!(
            SpanId::parse_hex("0123456789abcdeA").unwrap_err(),
            ParseIdError::InvalidHex
        );

        let empty_event = EventRecord {
            schema_version: OBSERVE_SCHEMA_V1,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: String::new(),
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_event_record(&empty_event),
            Err(RecordValidationError::EmptyName)
        );

        // Multi-byte Unicode scalar count: exactly MAX_RECORD_NAME_LEN 'é' chars (512 bytes) succeeds,
        // MAX_RECORD_NAME_LEN + 1 fails.
        let unicode_ok = EventRecord {
            schema_version: OBSERVE_SCHEMA_V1,
            ts_unix_nanos: 1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: None,
            name: "é".repeat(MAX_RECORD_NAME_LEN),
            attrs: AttrMap::new(),
        };
        assert!(validate_event_record(&unicode_ok).is_ok());

        let bad_span = SpanRecord {
            schema_version: OBSERVE_SCHEMA_V1,
            trace_id: TraceId::from_bytes([1u8; 16]),
            span_id: SpanId::from_bytes([2u8; 8]),
            parent_span_id: None,
            name: "step".to_string(),
            start_unix_nanos: 200,
            end_unix_nanos: Some(100),
            attrs: AttrMap::new(),
        };
        assert_eq!(
            validate_span_record(&bad_span),
            Err(RecordValidationError::EndBeforeStart {
                start: 200,
                end: 100
            })
        );
    }
}
