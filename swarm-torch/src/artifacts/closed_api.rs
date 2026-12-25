//! Functions that could change a run folder without its lock, or dataset files without the session's
//! trust rules, and must stay out of the public API (`REV-01`, `RAW-SINK-WRITE`, `EMPTY-SESSION`).
//!
//! Each name gets an example that must not compile. Each group also gets the same text with a public
//! name, which must compile, so a typo or a renamed type cannot make the others pass by accident.
//! Functions are only named, not called, so a changed signature does not hide one that is public again.

macro_rules! closed_api {
    ($($group:ident: $before:literal [$($closed:ident)*] $after:literal, not $open:ident;)*) => {$(
        mod $group {
            #[doc = concat!("```no_run\n", $before, stringify!($open), $after, ";\n```")]
            fn twin() {}
            $(
                #[doc = concat!("```compile_fail\n", $before, stringify!($closed), $after, ";\n```")]
                fn $closed() {}
            )*
        }
    )*};
}

closed_api! {
    bundle: "let _ = swarm_torch::artifacts::RunArtifactBundle::" [
        append_event append_event_with_durability append_lineage_edge_update append_materialization
        append_materialization_v2 append_metric append_metric_with_durability append_registry_update
        append_span append_span_with_durability finalize_manifest finalize_signed_manifest
        rewrite_registry_updates sync_required_v1 write_dataset_lineage write_dataset_registry
        write_graph
    ] "", not run_id;

    // `create` takes an `impl` type, so it can only be named in a call. The trait supplies the twin.
    bundle_create: "
        use swarm_torch::artifacts::RunArtifactBundle;
        use swarm_torch_core::observe::RunId;
        trait Twin: Sized { fn twin(_: &str, _: RunId) -> Option<Self> { None } }
        impl Twin for RunArtifactBundle {}
        let _ = RunArtifactBundle::" [create] "(\"runs\", RunId::from_bytes([1; 16]))", not twin;

    sink: "let _ = swarm_torch::artifacts::RunArtifactSink::" [
        new with_profile
        append_lineage_edge_update append_materialization append_materialization_v2
        append_registry_update rewrite_registry_updates write_dataset_lineage write_dataset_registry
    ] "", not append_metric;

    session: "let _ = swarm_torch::artifacts::DataOpsSession::" [new with_profile] "", not sink;

    cas: "use swarm_torch::artifacts::cas::" [
        put_cclip_center_v1 put_checkpoint_model put_coordinator_resume_state_v2
        put_historical_anchors_v1 put_optimizer_state_snapshot_v1 put_safetensors_checkpoint_v1
        put_safetensors_checkpoint_with_layout_v1 write_committed_head_v1 write_round_resume_state
    ] "", not read_committed_head_v1;

    dp_ledger: "use swarm_torch::artifacts::dp_ledger::" [
        append_dp_release_record_durable append_dp_release_record_v2_durable
        pre_release_debit_abandoned_dp_attempt_v2 pre_release_debit_dp_accountant
        pre_release_debit_verified_dp_accountant
        pre_release_debit_verified_dp_accountant_for_attempt
        project_dp_debit_authorization_v2_durable
    ] "", not read_validated_dp_ledger_v2;

    dp_controller: "
        use swarm_torch::dp_authority::*;
        let _ = DpAttemptControllerV1::<FileDpAuthorityStoreV1, FileDpSpendAnchorStoreV1>::"
        [project_domain_ledger_v2_durable] "", not spend_anchor;
}
