//! Standalone HTML report generator (artifact reader).
//!
//! This is intentionally offline-first:
//! - reads a run artifact bundle directory
//! - validates `manifest.json`
//! - generates a self-contained `report.html` without requiring a server/DB/UI framework

mod load;
mod model;
mod render;

pub use load::{
    load_report, load_report_from_verified, load_report_strict, load_report_with_policy,
    load_report_with_warnings, LoadWarning,
};
pub use model::{
    is_node_unsafe, ArtifactFreshnessSummaryV1, DpAccountingEvidenceV1, DpAssuranceSummaryV1,
    Report,
};
pub use render::{
    generate_report, generate_report_html, generate_report_html_with_policy,
    generate_report_with_policy,
};

#[cfg(test)]
mod tests;
