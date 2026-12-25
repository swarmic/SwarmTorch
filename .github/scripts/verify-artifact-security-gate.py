#!/usr/bin/env python3
"""Fail-closed aggregate qualification gate for multi-OS artifact security (REV-09).

Verifies that all required native runtime lanes (linux-x86_64, linux-arm64,
windows-x86_64, macos-arm64) AND the separate cross-target compilation gate
produced valid passing receipts, keeping cross-target compilation strictly
distinguishable from native runtime qualification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


EXPECTED_SCHEMA = "swarmtorch.ci.artifact_security_receipt.v1"

EXPECTED_NATIVE_LANES: dict[str, tuple[str, set[str]]] = {
    "linux-x86_64": ("Linux", {"x86_64", "AMD64"}),
    "linux-arm64": ("Linux", {"aarch64", "arm64"}),
    "windows-x86_64": ("Windows", {"AMD64", "x86_64"}),
    "macos-arm64": ("Darwin", {"arm64", "aarch64"}),
}

REQUIRED_SUITES = {
    "artifacts_lib",
    "report_lib",
    "dp_authority_lib",
    "dp_crash_recovery_matrix",
    "bundle_confinement",
    "schema_conformance",
    "cli_binaries",
}

COMMON_MANDATORY_TESTS = {
    "artifacts::capability_tests::t_write_capability_works_on_its_own_bundle_and_no_other",
    "artifacts::capability_tests::t_lock_guard_is_refused_for_another_bundle",
    "artifacts::capability_tests::t_lock_file_replaced_while_being_locked_is_not_accepted",
    "artifacts::capability_tests::t_capability_is_checked_again_by_every_write",
    "artifacts::capability_tests::t_one_run_id_has_one_creator_and_losers_change_nothing",
    "artifacts::tests::t_bundle_lock_and_ancestor_dir_symlink_clobber_rejected",
    "artifacts::tests::t_portable_manifest_paths_windows_reserved_trailing_root_aliases_and_case_collisions",
    "artifacts::tests::st05_persistent_bundle_lock_preserves_inode_and_survives_process_crash_and_contention",
    "artifacts::tests::st05_cas_write_once_collision_verifies_sha256_and_rejects_corrupt_target",
    "artifacts::sink::tests::t_sink_seal_none_cannot_strip_signed_committed_head_and_overflow_touches_zero_files",
    "artifacts::sink::tests::t_sink_mutation_holds_bundle_lock_and_second_writer_cannot_interleave",
    "artifacts::tests::t_schema_check_raw_manifest_and_ref_siblings",
    "artifacts::tests::m06_nested_manifest_json_artifact_is_hashed_and_tamper_detected",
    "artifacts::tests::t_f4c_cas_concurrent_identical_writers_and_reader_visibility",
    "artifacts::tests::t_f4c_cas_corrupt_target_untouched_and_fault_no_rename_fallback",
    "artifacts::tests::t_f4c_cas_post_publish_dir_sync_failure_retains_blob_and_retry_succeeds",
    "artifacts::tests::t_rev06_staging_collision_preserves_unowned_file_on_atomic_write_and_cas",
    "artifacts::tests::t_f4c_orphaned_hard_link_staging_readable_and_strictly_scoped",
    "artifacts::tests::t_rev03_rtos_unsupported_capability_fails_closed",
    "artifacts::tests::t_rev03_cross_os_hard_link_rejected_on_lock_ndjson_control_and_manifest_alias",
    "artifacts::tests::t_rev08_strict_portable_ascii_paths_and_unicode_logical_metadata",
    "artifacts::tests::t_rev19_cas_writer_enforces_single_artifact_limit_before_publish",
    "artifacts::tests::t_rev05_cas_ancestor_dir_sync_failure_retry_establishes_full_chain_durability",
}

UNIX_MANDATORY_TESTS = COMMON_MANDATORY_TESTS | {
    "artifacts::tests::validate_manifest_rejects_symlink_escape",
    "artifacts::tests::t_f4c_unix_creation_mode_respects_umask",
}

WINDOWS_BASE_MANDATORY_TESTS = COMMON_MANDATORY_TESTS | {
    "artifacts::tests::validate_manifest_rejects_windows_drive_absolute_path",
    "artifacts::tests::validate_manifest_rejects_windows_verbatim_prefix_path",
    "artifacts::tests::t_f4c_windows_restricted_acl_and_readonly_no_clobber",
}

REQUIRED_CROSS_LANES = [
    "cross-compile-linux",
]

REQUIRED_CROSS_TARGETS = {
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
}


def require_int(value: Any, label: str, errors: list[str]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{label}: expected integer, got {type(value).__name__} ({value!r})")
        return -1
    return value


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON object member: {k!r}")
        obj[k] = v
    return obj


def load_receipts(receipt_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    receipts: dict[str, dict[str, Any]] = {}
    load_errors: list[str] = []
    if not receipt_dir.exists():
        load_errors.append(f"receipt directory does not exist: {receipt_dir}")
        return receipts, load_errors
    for path in sorted(receipt_dir.rglob("*.json")):
        try:
            data = json.loads(
                path.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except Exception as exc:
            load_errors.append(f"failed to parse JSON receipt {path.name}: {exc}")
            continue
        if not isinstance(data, dict):
            load_errors.append(f"receipt {path.name} is not a JSON object")
            continue
        lane_id = data.get("lane_id")
        if not isinstance(lane_id, str) or not lane_id:
            load_errors.append(f"receipt {path.name} missing non-empty string lane_id")
            continue
        if lane_id in receipts:
            load_errors.append(
                f"duplicate receipt detected for lane_id '{lane_id}' (file {path.name}); refusing to overwrite"
            )
            continue
        receipts[lane_id] = data
    return receipts, load_errors


def validate_receipt_git_identity(
    lane_id: str,
    receipt: dict[str, Any],
    expected_head_sha: str,
    expected_tree_sha: str,
    expected_github_sha: str,
    expected_pr_head_sha: str,
    expected_pr_base_sha: str,
    require_empty_pr_shas: bool,
    expected_run_id: str,
    expected_run_attempt: str,
    seen_tree_shas: set[str],
    errors: list[str],
) -> None:
    git_obj = receipt.get("git")
    if not isinstance(git_obj, dict):
        errors.append(f"{lane_id}: missing git identity object (REV-09 receipt SHA binding)")
    else:
        head_sha = git_obj.get("head_sha")
        tree_sha = git_obj.get("tree_sha")
        if not isinstance(head_sha, str) or not SHA40_RE.match(head_sha):
            errors.append(f"{lane_id}: invalid git.head_sha ({head_sha!r})")
        elif expected_head_sha and head_sha != expected_head_sha:
            errors.append(
                f"{lane_id}: stale/mismatched git.head_sha {head_sha} != expected {expected_head_sha}"
            )
        if not isinstance(tree_sha, str) or not SHA40_RE.match(tree_sha):
            errors.append(f"{lane_id}: invalid git.tree_sha ({tree_sha!r})")
        else:
            seen_tree_shas.add(tree_sha)
            if expected_tree_sha and tree_sha != expected_tree_sha:
                errors.append(
                    f"{lane_id}: stale/mismatched git.tree_sha {tree_sha} != expected {expected_tree_sha}"
                )
        if expected_github_sha:
            gh_sha = git_obj.get("github_sha")
            if gh_sha != expected_github_sha:
                errors.append(
                    f"{lane_id}: mismatched git.github_sha {gh_sha!r} != expected {expected_github_sha!r}"
                )
        if expected_pr_head_sha:
            pr_head_sha = git_obj.get("pr_head_sha")
            if pr_head_sha != expected_pr_head_sha:
                errors.append(
                    f"{lane_id}: mismatched git.pr_head_sha {pr_head_sha!r} != expected {expected_pr_head_sha!r}"
                )
        elif require_empty_pr_shas:
            pr_head_sha = git_obj.get("pr_head_sha")
            if pr_head_sha != "":
                errors.append(
                    f"{lane_id}: non-PR event expected empty git.pr_head_sha, got {pr_head_sha!r}"
                )
        if expected_pr_base_sha:
            pr_base_sha = git_obj.get("pr_base_sha")
            if pr_base_sha != expected_pr_base_sha:
                errors.append(
                    f"{lane_id}: mismatched git.pr_base_sha {pr_base_sha!r} != expected {expected_pr_base_sha!r}"
                )
        elif require_empty_pr_shas:
            pr_base_sha = git_obj.get("pr_base_sha")
            if pr_base_sha != "":
                errors.append(
                    f"{lane_id}: non-PR event expected empty git.pr_base_sha, got {pr_base_sha!r}"
                )

    wf_obj = receipt.get("workflow")
    if not isinstance(wf_obj, dict):
        errors.append(f"{lane_id}: missing workflow identity object (REV-09 run/attempt binding)")
    else:
        if expected_run_id:
            r_id = wf_obj.get("run_id")
            if r_id != expected_run_id:
                errors.append(
                    f"{lane_id}: stale/cross-run workflow.run_id {r_id!r} != expected {expected_run_id!r}"
                )
        if expected_run_attempt:
            r_att = wf_obj.get("run_attempt")
            if r_att != expected_run_attempt:
                errors.append(
                    f"{lane_id}: stale workflow.run_attempt {r_att!r} != expected {expected_run_attempt!r}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify aggregate multi-OS artifact security receipts")
    parser.add_argument("--receipt-dir", required=True)
    parser.add_argument("--expected-head-sha", default=os.environ.get("EXPECTED_HEAD_SHA", ""))
    parser.add_argument("--expected-tree-sha", default=os.environ.get("EXPECTED_TREE_SHA", ""))
    parser.add_argument("--expected-github-sha", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--expected-pr-head-sha", default=os.environ.get("PR_HEAD_SHA", ""))
    parser.add_argument("--expected-pr-base-sha", default=os.environ.get("PR_BASE_SHA", ""))
    parser.add_argument("--expected-run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    parser.add_argument("--expected-run-attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", ""))
    args = parser.parse_args()

    expected_head_sha = args.expected_head_sha.strip()
    expected_tree_sha = args.expected_tree_sha.strip()
    expected_github_sha = args.expected_github_sha.strip()
    expected_pr_head_sha = args.expected_pr_head_sha.strip()
    expected_pr_base_sha = args.expected_pr_base_sha.strip()
    expected_run_id = args.expected_run_id.strip()
    expected_run_attempt = args.expected_run_attempt.strip()
    head_was_auto = False
    if not expected_head_sha:
        head_was_auto = True
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            expected_head_sha = proc.stdout.strip()
    if not expected_tree_sha and head_was_auto:
        proc_tree = subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc_tree.returncode == 0:
            expected_tree_sha = proc_tree.stdout.strip()

    in_github_actions = os.environ.get("GITHUB_ACTIONS", "").strip().lower() == "true"
    github_event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    require_empty_pr_shas = in_github_actions and github_event_name != "pull_request"

    receipts, errors = load_receipts(Path(args.receipt_dir))
    if not SHA40_RE.match(expected_head_sha):
        errors.append(
            f"unable to determine valid 40-char expected git HEAD SHA (got {expected_head_sha!r})"
        )
    if expected_tree_sha and not SHA40_RE.match(expected_tree_sha):
        errors.append(f"invalid --expected-tree-sha value ({expected_tree_sha!r})")
    for flag_label, sha_val in (
        ("--expected-github-sha", expected_github_sha),
        ("--expected-pr-head-sha", expected_pr_head_sha),
        ("--expected-pr-base-sha", expected_pr_base_sha),
    ):
        if sha_val and not SHA40_RE.match(sha_val):
            errors.append(f"invalid {flag_label} value ({sha_val!r})")
    if in_github_actions:
        if not expected_tree_sha:
            errors.append("GITHUB_ACTIONS=true requires non-empty --expected-tree-sha")
        if not expected_github_sha:
            errors.append("GITHUB_ACTIONS=true requires non-empty --expected-github-sha")
        if not expected_run_id:
            errors.append("GITHUB_ACTIONS=true requires non-empty --expected-run-id")
        if not expected_run_attempt:
            errors.append("GITHUB_ACTIONS=true requires non-empty --expected-run-attempt")
        if github_event_name == "pull_request":
            if not expected_pr_head_sha:
                errors.append("GITHUB_EVENT_NAME=pull_request requires non-empty --expected-pr-head-sha")
            if not expected_pr_base_sha:
                errors.append("GITHUB_EVENT_NAME=pull_request requires non-empty --expected-pr-base-sha")
    seen_tree_shas: set[str] = set()

    # Upstream GitHub Actions job-result verification (prevents post-upload failures or dropped env bindings slipping through)
    for env_key in ("MATRIX_JOB_RESULT", "CROSS_JOB_RESULT"):
        val = os.environ.get(env_key)
        if in_github_actions and (val is None or not val.strip()):
            errors.append(f"GITHUB_ACTIONS=true requires {env_key}='success' (got {val!r})")
        elif val is not None and val != "success":
            errors.append(f"upstream workflow job {env_key} concluded '{val}' (expected 'success')")

    native_rows: list[str] = []
    cross_rows: list[str] = []
    all_notes: list[str] = []

    for lane_id, (expected_os, expected_arches) in EXPECTED_NATIVE_LANES.items():
        r = receipts.get(lane_id)
        if r is None:
            errors.append(f"missing mandatory native runtime receipt: {lane_id}")
            native_rows.append(
                f"| `{lane_id}` | MISSING | — | — | — | — | 0 | 0 | 0 | 0/0 |"
            )
            continue

        if r.get("schema") != EXPECTED_SCHEMA:
            errors.append(f"{lane_id}: expected schema {EXPECTED_SCHEMA!r}, got {r.get('schema')!r}")
        kind = r.get("qualification_kind")
        if kind != "native_runtime":
            errors.append(f"{lane_id}: expected qualification_kind='native_runtime', got {kind!r}")
        status = r.get("status")
        if status != "pass":
            errors.append(f"{lane_id}: lane status is {status!r}")

        validate_receipt_git_identity(
            lane_id,
            r,
            expected_head_sha,
            expected_tree_sha,
            expected_github_sha,
            expected_pr_head_sha,
            expected_pr_base_sha,
            require_empty_pr_shas,
            expected_run_id,
            expected_run_attempt,
            seen_tree_shas,
            errors,
        )

        build_rc = require_int(r.get("build_exit_code"), f"{lane_id}.build_exit_code", errors)
        if build_rc != 0:
            errors.append(f"{lane_id}: build_exit_code must be 0 (got {build_rc})")

        runner = r.get("runner")
        if not isinstance(runner, dict):
            errors.append(f"{lane_id}: missing runner metadata object")
            runner = {}
        else:
            r_os = runner.get("os")
            r_arch = runner.get("machine")
            if r_os != expected_os:
                errors.append(f"{lane_id}: runner.os mismatch (expected {expected_os!r}, got {r_os!r})")
            if r_arch not in expected_arches:
                errors.append(
                    f"{lane_id}: runner.machine mismatch (expected one of {sorted(expected_arches)}, got {r_arch!r})"
                )

        cap_failures = r.get("capability_failures")
        if not isinstance(cap_failures, list) or len(cap_failures) != 0:
            errors.append(f"{lane_id}: capability_failures must be empty list (got {cap_failures!r})")

        caps = r.get("filesystem_capabilities")
        if not isinstance(caps, dict):
            errors.append(f"{lane_id}: missing filesystem_capabilities object")
            caps = {}
        else:
            if lane_id == "windows-x86_64":
                if caps.get("ntfs_junction") != "supported":
                    errors.append(f"{lane_id}: mandatory ntfs_junction not supported ({caps.get('ntfs_junction')!r})")
                if caps.get("hard_link") != "supported":
                    errors.append(f"{lane_id}: mandatory hard_link not supported ({caps.get('hard_link')!r})")
            else:
                for key in ("symlink_file", "symlink_dir", "hard_link"):
                    if caps.get(key) != "supported":
                        errors.append(f"{lane_id}: mandatory Unix capability {key} not supported ({caps.get(key)!r})")

        # Validate all 6 suites individually
        suites = r.get("suites")
        seen_suites: set[str] = set()
        sum_passed = 0
        sum_failed = 0
        sum_ignored = 0
        if not isinstance(suites, list):
            errors.append(f"{lane_id}: suites must be a list")
        else:
            for idx, s in enumerate(suites):
                if not isinstance(s, dict):
                    errors.append(f"{lane_id}: suites[{idx}] must be an object")
                    continue
                sname = s.get("name")
                if not isinstance(sname, str) or not sname:
                    errors.append(f"{lane_id}: suites[{idx}] missing name")
                    continue
                if sname in seen_suites:
                    errors.append(f"{lane_id}: duplicate suite entry {sname}")
                    continue
                seen_suites.add(sname)
                s_rc = require_int(s.get("exit_code"), f"{lane_id}.suites.{sname}.exit_code", errors)
                s_pass = require_int(s.get("passed"), f"{lane_id}.suites.{sname}.passed", errors)
                s_fail = require_int(s.get("failed"), f"{lane_id}.suites.{sname}.failed", errors)
                s_ign = require_int(s.get("ignored"), f"{lane_id}.suites.{sname}.ignored", errors)
                s_blocks = require_int(s.get("result_blocks"), f"{lane_id}.suites.{sname}.result_blocks", errors)
                if s_rc != 0 or s_pass <= 0 or s_fail != 0 or s_ign < 0 or s_blocks <= 0:
                    errors.append(
                        f"{lane_id}: suite {sname} failed contract (rc={s_rc}, passed={s_pass}, failed={s_fail}, ignored={s_ign}, blocks={s_blocks})"
                    )
                if s_pass > 0:
                    sum_passed += s_pass
                if s_fail > 0:
                    sum_failed += s_fail
                if s_ign > 0:
                    sum_ignored += s_ign
            missing_suites = sorted(REQUIRED_SUITES - seen_suites)
            if missing_suites:
                errors.append(f"{lane_id}: missing required suites: {missing_suites}")

        totals = r.get("totals")
        if not isinstance(totals, dict):
            errors.append(f"{lane_id}: missing totals object")
            passed = failed = ignored = 0
        else:
            passed = require_int(totals.get("passed"), f"{lane_id}.totals.passed", errors)
            failed = require_int(totals.get("failed"), f"{lane_id}.totals.failed", errors)
            ignored = require_int(totals.get("ignored"), f"{lane_id}.totals.ignored", errors)
            s_failures = totals.get("suite_failures")
            if not isinstance(s_failures, list) or len(s_failures) != 0:
                errors.append(f"{lane_id}: totals.suite_failures must be empty list (got {s_failures!r})")
            if passed <= 0 or failed != 0:
                errors.append(f"{lane_id}: invalid totals passed={passed}, failed={failed}")
            if passed != sum_passed or failed != sum_failed or ignored != sum_ignored:
                errors.append(
                    f"{lane_id}: totals ({passed}/{failed}/{ignored}) disagree with suite sums ({sum_passed}/{sum_failed}/{sum_ignored})"
                )

        # Validate per-test mandatory results against exact required OS test set
        expected_mandatory = set(WINDOWS_BASE_MANDATORY_TESTS if lane_id == "windows-x86_64" else UNIX_MANDATORY_TESTS)
        if lane_id == "windows-x86_64" and caps.get("symlink_file") == "supported":
            expected_mandatory.add("artifacts::tests::validate_manifest_rejects_symlink_escape_windows")

        mandatory = r.get("mandatory_checks")
        m_pass = m_exp = 0
        if not isinstance(mandatory, dict):
            errors.append(f"{lane_id}: missing mandatory_checks object")
        else:
            m_exp = require_int(mandatory.get("expected"), f"{lane_id}.mandatory_checks.expected", errors)
            m_pass = require_int(mandatory.get("passed"), f"{lane_id}.mandatory_checks.passed", errors)
            m_fail = require_int(mandatory.get("failed"), f"{lane_id}.mandatory_checks.failed", errors)
            m_results = mandatory.get("results")
            if not isinstance(m_results, list):
                errors.append(f"{lane_id}: mandatory_checks.results must be a list")
                m_results = []
            seen_mandatory: set[str] = set()
            valid_mandatory_count = 0
            for idx, item in enumerate(m_results):
                if not isinstance(item, dict):
                    errors.append(f"{lane_id}: mandatory_checks.results[{idx}] must be an object")
                    continue
                tname = item.get("test_name")
                if not isinstance(tname, str) or not tname:
                    errors.append(f"{lane_id}: mandatory_checks.results[{idx}] missing test_name")
                    continue
                if tname in seen_mandatory:
                    errors.append(f"{lane_id}: duplicate mandatory check entry {tname}")
                    continue
                seen_mandatory.add(tname)
                t_rc = require_int(item.get("exit_code"), f"{lane_id}.mandatory.{tname}.exit_code", errors)
                t_pass = require_int(item.get("passed"), f"{lane_id}.mandatory.{tname}.passed", errors)
                t_fail = require_int(item.get("failed"), f"{lane_id}.mandatory.{tname}.failed", errors)
                t_ign = require_int(item.get("ignored"), f"{lane_id}.mandatory.{tname}.ignored", errors)
                t_blocks = require_int(item.get("result_blocks"), f"{lane_id}.mandatory.{tname}.result_blocks", errors)
                t_exact = item.get("executed_exact_one")
                if (
                    t_rc == 0
                    and t_exact is True
                    and t_blocks == 1
                    and t_pass == 1
                    and t_fail == 0
                    and t_ign == 0
                ):
                    valid_mandatory_count += 1
                else:
                    errors.append(
                        f"{lane_id}: mandatory test {tname} failed execution contract "
                        f"(rc={t_rc}, exact={t_exact!r}, blocks={t_blocks}, pass={t_pass}, fail={t_fail}, ign={t_ign})"
                    )
            missing_mandatory = sorted(expected_mandatory - seen_mandatory)
            if missing_mandatory:
                errors.append(f"{lane_id}: missing required mandatory tests: {missing_mandatory}")
            if (
                m_exp < len(expected_mandatory)
                or m_pass != m_exp
                or m_fail != 0
                or valid_mandatory_count != len(seen_mandatory)
                or valid_mandatory_count != m_pass
            ):
                errors.append(
                    f"{lane_id}: mandatory check counts invalid (reported {m_pass}/{m_exp} fail={m_fail}, verified={valid_mandatory_count})"
                )

        notes = r.get("unsupported_or_skipped_notes")
        if isinstance(notes, list):
            for note in notes:
                all_notes.append(f"- **`{lane_id}`:** {note}")

        compiler_obj = r.get("compiler")
        rustc_vv = compiler_obj.get("rustc_vv", "") if isinstance(compiler_obj, dict) else ""
        compiler_first_line = rustc_vv.splitlines()[0] if isinstance(rustc_vv, str) and rustc_vv else "unknown"

        fs_desc = (
            f"{caps.get('fs_type', '?')} "
            f"(case_sens={caps.get('case_sensitive')}, "
            f"nfc_nfd_alias={caps.get('unicode_nfc_nfd_aliasing')}, "
            f"sym={caps.get('symlink_file')}, symdir={caps.get('symlink_dir')}, "
            f"hl={caps.get('hard_link')}, junc={caps.get('ntfs_junction')}, "
            f"8.3={caps.get('windows_8dot3_names')})"
        )
        runner_desc = f"{runner.get('os', '?')}/{runner.get('machine', '?')}"
        native_rows.append(
            f"| `{lane_id}` | `{status}` | `{runner_desc}` | `{compiler_first_line}` | {fs_desc} | `native_runtime` | {passed} | {failed} | {ignored} | {m_pass}/{m_exp} |"
        )

    for lane_id in REQUIRED_CROSS_LANES:
        r = receipts.get(lane_id)
        if r is None:
            errors.append(f"missing cross-target compile receipt: {lane_id}")
            cross_rows.append(f"| `{lane_id}` | MISSING | — | `cross_target_compile_only` |")
            continue
        if r.get("schema") != EXPECTED_SCHEMA:
            errors.append(f"{lane_id}: expected schema {EXPECTED_SCHEMA!r}, got {r.get('schema')!r}")
        kind = r.get("qualification_kind")
        status = r.get("status")
        targets = r.get("targets")
        if kind != "cross_target_compile_only":
            errors.append(f"{lane_id}: expected qualification_kind='cross_target_compile_only', got {kind!r}")
        if status != "pass":
            errors.append(f"{lane_id}: cross-target compilation gate failed")
        validate_receipt_git_identity(
            lane_id,
            r,
            expected_head_sha,
            expected_tree_sha,
            expected_github_sha,
            expected_pr_head_sha,
            expected_pr_base_sha,
            require_empty_pr_shas,
            expected_run_id,
            expected_run_attempt,
            seen_tree_shas,
            errors,
        )
        if (
            not isinstance(targets, list)
            or not all(isinstance(t, str) for t in targets)
            or not REQUIRED_CROSS_TARGETS.issubset(set(targets))
        ):
            errors.append(
                f"{lane_id}: targets must include {sorted(REQUIRED_CROSS_TARGETS)} (got {targets!r})"
            )
            target_str = str(targets)
        else:
            target_str = ", ".join(str(t) for t in targets)
        cross_rows.append(f"| `{lane_id}` | `{status}` | `{target_str}` | `{kind}` (NOT native runtime) |")

    if len(seen_tree_shas) > 1:
        errors.append(
            f"receipts disagree on git.tree_sha across lanes: {sorted(seen_tree_shas)}"
        )

    pr_note = f", `pr_head_sha={expected_pr_head_sha}`" if expected_pr_head_sha else ""
    tree_note = next(iter(seen_tree_shas)) if len(seen_tree_shas) == 1 else "mismatch/missing"
    md_lines = [
        "## Aggregate Artifact-Security Qualification Gate (`REV-09`)",
        "",
        f"- **Tested Git Identity:** `head_sha={expected_head_sha}`, `tree_sha={tree_note}`{pr_note}",
        "- **Platform-Gated Test Inventory Note:** Windows executes `+2` net `artifacts::tests` cases relative to Unix (`4` Windows-only vs `2` Unix-only tests: drive-prefix, verbatim-prefix, Windows symlink escape, and Windows restricted-ACL/read-only no-clobber vs Unix symlink escape and Unix umask creation-mode); per-OS mandatory capability execution is enforced rather than raw cross-OS count equality.",
        "",
        "### 1. Native Runtime Qualification Matrix (Real OS/Filesystem Execution)",
        "| Lane | Status | Runner | Compiler | Filesystem Capabilities | Kind | Passed | Failed | Ignored | Mandatory Checks |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
        *native_rows,
        "",
        "### 2. Cross-Target Compilation Gate (Compile/Lint Only — NOT Native Runtime)",
        "| Lane | Status | Checked Targets | Kind |",
        "| :--- | :--- | :--- | :--- |",
        *cross_rows,
        "",
    ]
    if all_notes:
        md_lines.append("### 3. Unsupported / Skipped Capabilities & Runner Qualifications")
        md_lines.extend(all_notes)
        md_lines.append("")

    if errors:
        md_lines.append("### Gate Verdict: FAILED (Fail-Closed)")
        for err in errors:
            md_lines.append(f"- `ERROR`: {err}")
    else:
        md_lines.append("### Gate Verdict: PASSED (All 4 Native Runtime Platforms + Cross-Target Gate Verified)")

    report = "\n".join(md_lines) + "\n"
    print(report, flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(report)

    if errors:
        for err in errors:
            print(f"::error::{err}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
