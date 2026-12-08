#!/usr/bin/env python3
"""Adversarial self-test suite for .github/scripts/verify-artifact-security-gate.py (REV-09)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
GATE_SCRIPT = SCRIPT_DIR / "verify-artifact-security-gate.py"
sys.path.insert(0, str(SCRIPT_DIR))

import importlib.util

spec = importlib.util.spec_from_file_location("verify_gate", str(GATE_SCRIPT))
assert spec and spec.loader
verify_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_gate)

HEAD_SHA = "a" * 40
TREE_SHA = "b" * 40
GITHUB_SHA = "a" * 40
PR_HEAD_SHA = "c" * 40
PR_BASE_SHA = "d" * 40
RUN_ID = "48009999999"
RUN_ATTEMPT = "2"


def make_native_receipt(lane_id: str, os_name: str, arch: str) -> dict[str, Any]:
    mandatory_names = sorted(
        verify_gate.WINDOWS_BASE_MANDATORY_TESTS
        if lane_id == "windows-x86_64"
        else verify_gate.UNIX_MANDATORY_TESTS
    )
    suites = [
        {
            "name": s,
            "command": f"cargo test {s}",
            "exit_code": 0,
            "result_blocks": 1,
            "passed": 10,
            "failed": 0,
            "ignored": 0,
            "measured": 0,
            "filtered_out": 0,
        }
        for s in sorted(verify_gate.REQUIRED_SUITES)
    ]
    mandatory_results = [
        {
            "test_name": t,
            "exit_code": 0,
            "executed_exact_one": True,
            "result_blocks": 1,
            "passed": 1,
            "failed": 0,
            "ignored": 0,
            "measured": 0,
            "filtered_out": 0,
        }
        for t in mandatory_names
    ]
    caps = (
        {
            "fs_type": "NTFS",
            "case_sensitive": False,
            "unicode_nfc_nfd_aliasing": False,
            "hard_link": "supported",
            "symlink_file": "permission_denied",
            "symlink_dir": "permission_denied",
            "ntfs_junction": "supported",
            "windows_8dot3_names": "disabled_or_not_generated",
        }
        if lane_id == "windows-x86_64"
        else {
            "fs_type": "ext4" if os_name == "Linux" else "APFS",
            "case_sensitive": os_name == "Linux",
            "unicode_nfc_nfd_aliasing": os_name == "Darwin",
            "hard_link": "supported",
            "symlink_file": "supported",
            "symlink_dir": "supported",
            "ntfs_junction": "not_applicable",
            "windows_8dot3_names": "not_applicable",
        }
    )
    return {
        "schema": verify_gate.EXPECTED_SCHEMA,
        "qualification_kind": "native_runtime",
        "lane_id": lane_id,
        "timestamp_utc": "2026-12-08T00:00:00Z",
        "status": "pass",
        "git": {
            "head_sha": HEAD_SHA,
            "tree_sha": TREE_SHA,
            "github_sha": GITHUB_SHA,
            "pr_head_sha": PR_HEAD_SHA,
            "pr_base_sha": PR_BASE_SHA,
        },
        "workflow": {
            "run_id": RUN_ID,
            "run_attempt": RUN_ATTEMPT,
        },
        "runner": {"os": os_name, "machine": arch},
        "compiler": {"rustc_vv": "rustc 1.100.1"},
        "filesystem_capabilities": caps,
        "capability_failures": [],
        "build_exit_code": 0,
        "suites": suites,
        "totals": {
            "passed": 10 * len(suites),
            "failed": 0,
            "ignored": 0,
            "suite_failures": [],
        },
        "mandatory_checks": {
            "expected": len(mandatory_results),
            "passed": len(mandatory_results),
            "failed": 0,
            "results": mandatory_results,
        },
        "unsupported_or_skipped_notes": [],
    }


def make_cross_receipt() -> dict[str, Any]:
    return {
        "schema": verify_gate.EXPECTED_SCHEMA,
        "qualification_kind": "cross_target_compile_only",
        "lane_id": "cross-compile-linux",
        "status": "pass",
        "git": {
            "head_sha": HEAD_SHA,
            "tree_sha": TREE_SHA,
            "github_sha": GITHUB_SHA,
            "pr_head_sha": PR_HEAD_SHA,
            "pr_base_sha": PR_BASE_SHA,
        },
        "workflow": {
            "run_id": RUN_ID,
            "run_attempt": RUN_ATTEMPT,
        },
        "targets": ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"],
        "compiler": {"rustc_vv": "rustc 1.100.1"},
    }


def make_valid_set() -> dict[str, dict[str, Any]]:
    return {
        "linux-x86_64": make_native_receipt("linux-x86_64", "Linux", "x86_64"),
        "linux-arm64": make_native_receipt("linux-arm64", "Linux", "aarch64"),
        "windows-x86_64": make_native_receipt("windows-x86_64", "Windows", "AMD64"),
        "macos-arm64": make_native_receipt("macos-arm64", "Darwin", "arm64"),
        "cross-compile-linux": make_cross_receipt(),
    }


def run_gate(
    receipts: dict[str, Any],
    *,
    raw_overrides: dict[str, str] | None = None,
    env_extra: dict[str, str] | None = None,
    expected_tree_sha: str = TREE_SHA,
    expected_github_sha: str = GITHUB_SHA,
    expected_pr_head_sha: str = PR_HEAD_SHA,
    expected_pr_base_sha: str = PR_BASE_SHA,
    expected_run_id: str = RUN_ID,
    expected_run_attempt: str = RUN_ATTEMPT,
) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="st_rev09_gate_test_") as td:
        root = Path(td)
        for name, obj in receipts.items():
            (root / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
        if raw_overrides:
            for name, raw in raw_overrides.items():
                (root / f"{name}.json").write_text(raw, encoding="utf-8")
        env = os.environ.copy()
        for ci_var in (
            "GITHUB_STEP_SUMMARY",
            "GITHUB_ACTIONS",
            "GITHUB_EVENT_NAME",
            "GITHUB_SHA",
            "GITHUB_RUN_ID",
            "GITHUB_RUN_ATTEMPT",
            "PR_HEAD_SHA",
            "PR_BASE_SHA",
            "EXPECTED_HEAD_SHA",
            "EXPECTED_TREE_SHA",
        ):
            env.pop(ci_var, None)
        env["MATRIX_JOB_RESULT"] = "success"
        env["CROSS_JOB_RESULT"] = "success"
        if env_extra:
            for k, v in env_extra.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        proc = subprocess.run(
            [
                sys.executable,
                str(GATE_SCRIPT),
                "--receipt-dir",
                str(root),
                "--expected-head-sha",
                HEAD_SHA,
                "--expected-tree-sha",
                expected_tree_sha,
                "--expected-github-sha",
                expected_github_sha,
                "--expected-pr-head-sha",
                expected_pr_head_sha,
                "--expected-pr-base-sha",
                expected_pr_base_sha,
                "--expected-run-id",
                expected_run_id,
                "--expected-run-attempt",
                expected_run_attempt,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        return proc.returncode, proc.stdout


def assert_fail(label: str, rc: int, out: str, marker: str) -> None:
    if rc == 0 or marker not in out:
        raise AssertionError(
            f"case {label!r} failed: rc={rc}, expected marker={marker!r}\nOUTPUT:\n{out}"
        )
    print(f"ok   [rev09-gate] {label}")


def main() -> int:
    # 1. Positive baseline (pull_request & push modes under GITHUB_ACTIONS=true)
    rc, out = run_gate(
        make_valid_set(),
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert rc == 0 and "Gate Verdict: PASSED" in out, f"PR baseline failed (rc={rc}):\n{out}"
    print("ok   [rev09-gate] baseline 4-OS + cross-compile passes (pull_request mode)")

    push_set = make_valid_set()
    for r in push_set.values():
        r["git"]["pr_head_sha"] = ""
        r["git"]["pr_base_sha"] = ""
    rc, out = run_gate(
        push_set,
        expected_pr_head_sha="",
        expected_pr_base_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "push"},
    )
    assert rc == 0 and "Gate Verdict: PASSED" in out, f"push baseline failed (rc={rc}):\n{out}"
    print("ok   [rev09-gate] baseline 4-OS + cross-compile passes (push mode)")

    # 2. Missing native lane
    s = make_valid_set()
    del s["macos-arm64"]
    rc, out = run_gate(s)
    assert_fail("missing macos-arm64 lane", rc, out, "missing mandatory native runtime receipt: macos-arm64")

    # 3. Failed/cancelled/skipped/unset prerequisite workflow jobs (BOTH matrix AND cross-compile)
    for state in ("failure", "cancelled", "skipped"):
        rc, out = run_gate(make_valid_set(), env_extra={"MATRIX_JOB_RESULT": state})
        assert_fail(f"MATRIX_JOB_RESULT={state}", rc, out, f"concluded '{state}'")
        rc, out = run_gate(make_valid_set(), env_extra={"CROSS_JOB_RESULT": state})
        assert_fail(f"CROSS_JOB_RESULT={state}", rc, out, f"concluded '{state}'")
    rc, out = run_gate(
        make_valid_set(),
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "MATRIX_JOB_RESULT": None},  # type: ignore[dict-item]
    )
    assert_fail("GITHUB_ACTIONS=true unset MATRIX_JOB_RESULT", rc, out, "requires MATRIX_JOB_RESULT='success'")
    rc, out = run_gate(
        make_valid_set(),
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "MATRIX_JOB_RESULT": ""},
    )
    assert_fail("GITHUB_ACTIONS=true empty MATRIX_JOB_RESULT", rc, out, "requires MATRIX_JOB_RESULT='success'")
    rc, out = run_gate(
        make_valid_set(),
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "CROSS_JOB_RESULT": None},  # type: ignore[dict-item]
    )
    assert_fail("GITHUB_ACTIONS=true unset CROSS_JOB_RESULT", rc, out, "requires CROSS_JOB_RESULT='success'")
    rc, out = run_gate(
        make_valid_set(),
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "CROSS_JOB_RESULT": ""},
    )
    assert_fail("GITHUB_ACTIONS=true empty CROSS_JOB_RESULT", rc, out, "requires CROSS_JOB_RESULT='success'")

    # 4. Stale git.head_sha & uniformly stale git.tree_sha across all lanes
    s = make_valid_set()
    s["linux-arm64"]["git"]["head_sha"] = "e" * 40
    rc, out = run_gate(s)
    assert_fail("stale git.head_sha", rc, out, "stale/mismatched git.head_sha")

    s = make_valid_set()
    for r in s.values():
        r["git"]["tree_sha"] = "2" * 40
    rc, out = run_gate(s)
    assert_fail("uniformly stale git.tree_sha", rc, out, "stale/mismatched git.tree_sha")

    # 5. Stale cross-run workflow.run_id & GITHUB_ACTIONS=true missing identity enforcement
    s = make_valid_set()
    s["windows-x86_64"]["workflow"]["run_id"] = "48001111111"
    rc, out = run_gate(s)
    assert_fail("stale cross-run workflow.run_id", rc, out, "stale/cross-run workflow.run_id")

    rc, out = run_gate(
        make_valid_set(),
        expected_run_id="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("GITHUB_ACTIONS=true missing run_id", rc, out, "requires non-empty --expected-run-id")

    rc, out = run_gate(
        make_valid_set(),
        expected_tree_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("GITHUB_ACTIONS=true missing tree_sha", rc, out, "requires non-empty --expected-tree-sha")

    rc, out = run_gate(
        make_valid_set(),
        expected_github_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("GITHUB_ACTIONS=true missing github_sha", rc, out, "requires non-empty --expected-github-sha")

    rc, out = run_gate(
        make_valid_set(),
        expected_run_attempt="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("GITHUB_ACTIONS=true missing run_attempt", rc, out, "requires non-empty --expected-run-attempt")

    rc, out = run_gate(
        make_valid_set(),
        expected_pr_head_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("pull_request missing pr_head_sha", rc, out, "requires non-empty --expected-pr-head-sha")

    rc, out = run_gate(
        make_valid_set(),
        expected_pr_base_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request"},
    )
    assert_fail("pull_request missing pr_base_sha", rc, out, "requires non-empty --expected-pr-base-sha")

    # 6. Stale rerun workflow.run_attempt & mismatched git.github_sha
    s = make_valid_set()
    s["cross-compile-linux"]["workflow"]["run_attempt"] = "1"
    rc, out = run_gate(s)
    assert_fail("stale workflow.run_attempt", rc, out, "stale workflow.run_attempt")

    s = make_valid_set()
    s["windows-x86_64"]["git"]["github_sha"] = "e" * 40
    rc, out = run_gate(s)
    assert_fail("mismatched git.github_sha", rc, out, "mismatched git.github_sha")

    # 7. Mismatched PR head / base SHAs & cross-event non-empty PR SHA on push
    s = make_valid_set()
    s["macos-arm64"]["git"]["pr_head_sha"] = "f" * 40
    rc, out = run_gate(s)
    assert_fail("mismatched pr_head_sha", rc, out, "mismatched git.pr_head_sha")

    s = make_valid_set()
    s["linux-x86_64"]["git"]["pr_base_sha"] = "f" * 40
    rc, out = run_gate(s)
    assert_fail("mismatched pr_base_sha", rc, out, "mismatched git.pr_base_sha")

    rc, out = run_gate(
        make_valid_set(),
        expected_pr_head_sha="",
        expected_pr_base_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "push"},
    )
    assert_fail("push event rejects non-empty pr_head_sha", rc, out, "non-PR event expected empty git.pr_head_sha")

    s = make_valid_set()
    for r in s.values():
        r["git"]["pr_head_sha"] = ""
    rc, out = run_gate(
        s,
        expected_pr_head_sha="",
        expected_pr_base_sha="",
        env_extra={"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "push"},
    )
    assert_fail("push event rejects non-empty pr_base_sha", rc, out, "non-PR event expected empty git.pr_base_sha")

    # 8. Cross-lane tree_sha disagreement
    s = make_valid_set()
    s["linux-arm64"]["git"]["tree_sha"] = "1" * 40
    rc, out = run_gate(s)
    assert_fail("tree_sha disagreement", rc, out, "receipts disagree on git.tree_sha")

    # 9. Duplicate JSON keys inside receipt (both top-level AND nested git object)
    s = make_valid_set()
    raw_dup = json.dumps(s["linux-x86_64"]).replace('"status": "pass"', '"status": "fail", "status": "pass"', 1)
    del s["linux-x86_64"]
    rc, out = run_gate(s, raw_overrides={"linux-x86_64": raw_dup})
    assert_fail("top-level duplicate JSON keys rejected", rc, out, "duplicate JSON object member")

    s = make_valid_set()
    raw_nested_dup = json.dumps(s["macos-arm64"]).replace(
        f'"head_sha": "{HEAD_SHA}"',
        f'"head_sha": "{"f" * 40}", "head_sha": "{HEAD_SHA}"',
        1,
    )
    del s["macos-arm64"]
    rc, out = run_gate(s, raw_overrides={"macos-arm64": raw_nested_dup})
    assert_fail("nested duplicate JSON keys rejected", rc, out, "duplicate JSON object member")

    # 10. Zero-test suite / arch mismatch / cross-compile substituted for native / unsupported cap
    s = make_valid_set()
    s["linux-x86_64"]["suites"][0]["passed"] = 0
    s["linux-x86_64"]["totals"]["passed"] -= 10
    rc, out = run_gate(s)
    assert_fail("zero-test suite rejected", rc, out, "failed contract")

    s = make_valid_set()
    s["linux-arm64"]["runner"]["machine"] = "x86_64"
    rc, out = run_gate(s)
    assert_fail("native arch mismatch rejected", rc, out, "runner.machine mismatch")

    s = make_valid_set()
    s["macos-arm64"]["qualification_kind"] = "cross_target_compile_only"
    rc, out = run_gate(s)
    assert_fail("cross-compile substituted for native rejected", rc, out, "expected qualification_kind='native_runtime'")

    s = make_valid_set()
    s["windows-x86_64"]["filesystem_capabilities"]["ntfs_junction"] = "failed"
    rc, out = run_gate(s)
    assert_fail("unsupported mandatory capability rejected", rc, out, "mandatory ntfs_junction not supported")

    print("=== ALL REV-09 ARTIFACT-SECURITY GATE NEGATIVE CONTROLS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
