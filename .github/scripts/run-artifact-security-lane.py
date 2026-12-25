#!/usr/bin/env python3
"""Run one native artifact-security qualification lane and emit a structured JSON receipt (REV-09).

Records compiler identity, runner environment, live filesystem capabilities (FS type,
case-sensitivity, Unicode NFC/NFD aliasing, symlinks, hard links, Windows NTFS junctions,
Windows 8.3 short-name capability), exact per-suite cargo test counts, mandatory single-test
execution assertions, and any unsupported or skipped capabilities.

Exits non-zero on any test failure, mandatory capability failure, or zero-test suite.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TEST_RESULT_RE = re.compile(
    r"test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;\s+(\d+)\s+measured;\s+(\d+)\s+filtered out"
)


def run_capture(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout


def parse_cargo_test_counts(output: str) -> dict[str, int]:
    cleaned = ANSI_ESCAPE_RE.sub("", output)
    passed = 0
    failed = 0
    ignored = 0
    measured = 0
    filtered_out = 0
    result_blocks = 0
    for m in TEST_RESULT_RE.finditer(cleaned):
        result_blocks += 1
        passed += int(m.group(2))
        failed += int(m.group(3))
        ignored += int(m.group(4))
        measured += int(m.group(5))
        filtered_out += int(m.group(6))
    return {
        "result_blocks": result_blocks,
        "passed": passed,
        "failed": failed,
        "ignored": ignored,
        "measured": measured,
        "filtered_out": filtered_out,
    }


def _extract_diskutil_fs(output: str) -> str | None:
    personality: str | None = None
    bundle_type: str | None = None
    for ln in output.splitlines():
        if "File System Personality:" in ln:
            personality = ln.split(":", 1)[1].strip()
        elif "Type (Bundle):" in ln:
            bundle_type = ln.split(":", 1)[1].strip()
    return personality or bundle_type


def detect_fs_type(probe_dir: Path) -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        rc, out = run_capture(["df", "-PT", str(probe_dir)])
        if rc == 0:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[-1].split()
                if len(parts) >= 2:
                    return parts[1]
        return "unknown-linux"
    if sys_name == "Darwin":
        rc_df, out_df = run_capture(["df", "-P", str(probe_dir)])
        if rc_df == 0:
            lines = [ln.strip() for ln in out_df.splitlines() if ln.strip()]
            if len(lines) >= 2:
                device = lines[-1].split()[0]
                rc_info, out_info = run_capture(["diskutil", "info", device])
                if rc_info == 0:
                    fs = _extract_diskutil_fs(out_info)
                    if fs:
                        return fs
        rc_root, out_root = run_capture(["diskutil", "info", "/"])
        if rc_root == 0:
            fs = _extract_diskutil_fs(out_root)
            if fs:
                return fs
        return "unknown-darwin"
    if sys_name == "Windows":
        try:
            import ctypes

            drive = probe_dir.drive
            if drive:
                root_path = drive + "\\"
                fs_buf = ctypes.create_unicode_buffer(261)
                vol_buf = ctypes.create_unicode_buffer(261)
                ok = ctypes.windll.kernel32.GetVolumeInformationW(
                    root_path,
                    vol_buf,
                    len(vol_buf),
                    None,
                    None,
                    None,
                    fs_buf,
                    len(fs_buf),
                )
                if ok and fs_buf.value:
                    return fs_buf.value
        except Exception:  # pragma: no cover
            pass
        return "unknown-windows"
    return f"unknown-{sys_name}"


def probe_windows_8dot3(probe_dir: Path) -> str:
    if platform.system() != "Windows":
        return "not_applicable"
    try:
        import ctypes

        long_file = probe_dir / "swarmtorch_long_filename_8dot3_probe.txt"
        long_file.write_text("probe", encoding="utf-8")
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(str(long_file), buf, len(buf))
        if res == 0:
            return "query_failed"
        short_name = Path(buf.value).name
        if short_name.lower() != long_file.name.lower() and "~" in short_name:
            return f"enabled ({short_name})"
        return "disabled_or_not_generated"
    except Exception as exc:  # pragma: no cover
        return f"probe_error ({exc.__class__.__name__})"


def probe_filesystem_capabilities(lane_id: str) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    probe_root = Path(tempfile.mkdtemp(prefix=f"st_rev09_probe_{lane_id}_"))
    try:
        fs_type = detect_fs_type(probe_root)

        # 1. Case sensitivity probe
        upper = probe_root / "Probe_Case_Check.txt"
        lower = probe_root / "probe_case_check.txt"
        upper.write_text("case-probe", encoding="utf-8")
        case_sensitive = not lower.exists()

        # 2. Unicode NFC vs NFD aliasing probe (distinguishes APFS normalization-insensitivity)
        nfc_path = probe_root / "caf\u00e9.txt"
        nfd_path = probe_root / "cafe\u0301.txt"
        nfc_path.write_text("nfc-probe", encoding="utf-8")
        unicode_nfc_nfd_aliasing = nfd_path.exists()

        # 3. Hard-link probe
        hl_src = probe_root / "hl_src.txt"
        hl_dst = probe_root / "hl_dst.txt"
        hl_src.write_text("hardlink-probe", encoding="utf-8")
        try:
            os.link(hl_src, hl_dst)
            hard_link = "supported"
        except PermissionError:
            hard_link = "permission_denied"
        except OSError as exc:
            hard_link = f"unsupported ({exc.strerror or exc})"

        # 4. File symlink probe
        sym_target = probe_root / "sym_target.txt"
        sym_link = probe_root / "sym_link.txt"
        sym_target.write_text("symlink-probe", encoding="utf-8")
        try:
            os.symlink(sym_target, sym_link)
            symlink_file = "supported"
        except PermissionError:
            symlink_file = "permission_denied"
        except OSError as exc:
            # Windows privilege error ERROR_PRIVILEGE_NOT_HELD (1314)
            if getattr(exc, "winerror", None) == 1314:
                symlink_file = "permission_denied"
            else:
                symlink_file = f"unsupported ({exc.strerror or exc})"

        # 5. Directory symlink probe
        sym_dir_target = probe_root / "sym_dir_target"
        sym_dir_target.mkdir()
        sym_dir_link = probe_root / "sym_dir_link"
        try:
            os.symlink(sym_dir_target, sym_dir_link, target_is_directory=True)
            symlink_dir = "supported"
        except PermissionError:
            symlink_dir = "permission_denied"
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                symlink_dir = "permission_denied"
            else:
                symlink_dir = f"unsupported ({exc.strerror or exc})"

        # 6. Windows NTFS junction probe (unprivileged mklink /J)
        if platform.system() == "Windows":
            j_target = probe_root / "junction_target"
            j_target.mkdir()
            j_link = probe_root / "junction_link"
            rc_j, out_j = run_capture(["cmd", "/C", "mklink", "/J", str(j_link), str(j_target)])
            if rc_j == 0 and j_link.exists():
                ntfs_junction = "supported"
            else:
                ntfs_junction = f"failed (rc={rc_j}: {out_j.strip()[:120]})"
            if j_link.exists():
                run_capture(["cmd", "/C", "rmdir", str(j_link)])
        else:
            ntfs_junction = "not_applicable"

        # 7. Windows 8.3 short-name probe
        windows_8dot3 = probe_windows_8dot3(probe_root)

        if platform.system() == "Windows" and symlink_file != "supported":
            notes.append(
                f"Windows runner file-symlink capability is '{symlink_file}': validate_manifest_rejects_symlink_escape_windows is not counted as exercised; NTFS junction confinement is mandatory and exercised via t_bundle_lock_and_ancestor_dir_symlink_clobber_rejected."
            )
        if platform.system() == "Windows" and windows_8dot3.startswith("disabled"):
            notes.append(
                "Windows 8.3 short-name generation is disabled on the runner temp volume (expected on modern GitHub runners); lexical short-name rules run unconditionally while live NTFS 8.3 alias generation is recorded unavailable."
            )

        caps = {
            "fs_type": fs_type,
            "case_sensitive": case_sensitive,
            "unicode_nfc_nfd_aliasing": unicode_nfc_nfd_aliasing,
            "hard_link": hard_link,
            "symlink_file": symlink_file,
            "symlink_dir": symlink_dir,
            "ntfs_junction": ntfs_junction,
            "windows_8dot3_names": windows_8dot3,
        }
        return caps, notes
    finally:
        shutil.rmtree(probe_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute native artifact-security CI lane")
    parser.add_argument("--lane-id", required=True)
    parser.add_argument("--receipt-out", required=True)
    args = parser.parse_args()

    lane_id = args.lane_id
    receipt_path = Path(args.receipt_out)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)

    _, rustc_vv = run_capture(["rustc", "-vV"])
    _, cargo_ver = run_capture(["cargo", "--version"])
    head_rc, head_out = run_capture(["git", "rev-parse", "HEAD"])
    tree_rc, tree_out = run_capture(["git", "rev-parse", "HEAD^{tree}"])
    git_head_sha = head_out.strip() if head_rc == 0 else ""
    git_tree_sha = tree_out.strip() if tree_rc == 0 else ""
    fs_caps, notes = probe_filesystem_capabilities(lane_id)

    # Mandatory platform filesystem capability invariants
    cap_failures: list[str] = []
    if head_rc != 0 or len(git_head_sha) != 40:
        cap_failures.append(f"failed to resolve 40-char git HEAD SHA (rc={head_rc}, out={git_head_sha!r})")
    if tree_rc != 0 or len(git_tree_sha) != 40:
        cap_failures.append(f"failed to resolve 40-char git HEAD^{{tree}} SHA (rc={tree_rc}, out={git_tree_sha!r})")
    if platform.system() == "Windows":
        if fs_caps["ntfs_junction"] != "supported":
            cap_failures.append(f"ntfs_junction must be supported on Windows (got {fs_caps['ntfs_junction']})")
        if fs_caps["hard_link"] != "supported":
            cap_failures.append(f"hard_link must be supported on Windows (got {fs_caps['hard_link']})")
    else:
        if fs_caps["symlink_file"] != "supported":
            cap_failures.append(f"symlink_file must be supported on Unix (got {fs_caps['symlink_file']})")
        if fs_caps["symlink_dir"] != "supported":
            cap_failures.append(f"symlink_dir must be supported on Unix (got {fs_caps['symlink_dir']})")
        if fs_caps["hard_link"] != "supported":
            cap_failures.append(f"hard_link must be supported on Unix (got {fs_caps['hard_link']})")

    # Build swarm-torch test/bin targets up front
    print(f"=== [{lane_id}] Building swarm-torch tests & binaries (--locked) ===", flush=True)
    build_rc, build_out = run_capture(["cargo", "build", "-p", "swarm-torch", "--tests", "--bins", "--locked"])
    if build_rc != 0:
        print(build_out, flush=True)

    # Full artifact-security runtime suites
    suite_defs: list[tuple[str, list[str]]] = [
        ("artifacts_lib", ["cargo", "test", "-p", "swarm-torch", "--lib", "artifacts::", "--locked", "--", "--color=never"]),
        ("report_lib", ["cargo", "test", "-p", "swarm-torch", "--lib", "report::", "--locked", "--", "--color=never"]),
        ("dp_authority_lib", ["cargo", "test", "-p", "swarm-torch", "--lib", "dp_authority::", "--locked", "--", "--color=never"]),
        (
            "dp_crash_recovery_matrix",
            ["cargo", "test", "-p", "swarm-torch", "--test", "dp_crash_recovery_matrix", "--locked", "--", "--color=never"],
        ),
        (
            "bundle_confinement",
            ["cargo", "test", "-p", "swarm-torch", "--test", "bundle_confinement", "--locked", "--", "--color=never"],
        ),
        (
            "schema_conformance",
            ["cargo", "test", "-p", "swarm-torch", "--test", "schema_conformance", "--locked", "--", "--color=never"],
        ),
        (
            "cli_binaries",
            ["cargo", "test", "-p", "swarm-torch", "--test", "cli_binaries", "--locked", "--", "--color=never"],
        ),
    ]

    suites: list[dict[str, Any]] = []
    for name, cmd in suite_defs:
        print(f"=== [{lane_id}] Suite: {name} ===", flush=True)
        rc, out = run_capture(cmd)
        counts = parse_cargo_test_counts(out)
        print(
            f"  rc={rc} passed={counts['passed']} failed={counts['failed']} ignored={counts['ignored']}",
            flush=True,
        )
        if rc != 0 or counts["passed"] == 0 or counts["failed"] > 0 or counts["result_blocks"] == 0:
            print(out, flush=True)
        if counts["ignored"] > 0:
            notes.append(f"Suite {name} reported {counts['ignored']} ignored test(s).")
        suites.append(
            {
                "name": name,
                "command": " ".join(cmd),
                "exit_code": rc,
                **counts,
            }
        )

    # Mandatory capability tests: each must execute exactly 1 passed, 0 failed, 0 ignored, 1 result block
    mandatory_tests: list[str] = [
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
    ]
    if platform.system() == "Windows":
        mandatory_tests.extend(
            [
                "artifacts::tests::validate_manifest_rejects_windows_drive_absolute_path",
                "artifacts::tests::validate_manifest_rejects_windows_verbatim_prefix_path",
                "artifacts::tests::t_f4c_windows_restricted_acl_and_readonly_no_clobber",
            ]
        )
        if fs_caps["symlink_file"] == "supported":
            mandatory_tests.append("artifacts::tests::validate_manifest_rejects_symlink_escape_windows")
    else:
        mandatory_tests.extend(
            [
                "artifacts::tests::validate_manifest_rejects_symlink_escape",
                "artifacts::tests::t_f4c_unix_creation_mode_respects_umask",
            ]
        )

    mandatory_results: list[dict[str, Any]] = []
    for test_name in mandatory_tests:
        cmd = [
            "cargo",
            "test",
            "-p",
            "swarm-torch",
            "--lib",
            test_name,
            "--locked",
            "--",
            "--exact",
            "--color=never",
        ]
        rc, out = run_capture(cmd)
        counts = parse_cargo_test_counts(out)
        executed_exact_one = (
            rc == 0
            and counts["result_blocks"] == 1
            and counts["passed"] == 1
            and counts["failed"] == 0
            and counts["ignored"] == 0
        )
        if not executed_exact_one:
            print(f"!!! MANDATORY CHECK FAILED [{lane_id}]: {test_name}", flush=True)
            print(out, flush=True)
        mandatory_results.append(
            {
                "test_name": test_name,
                "exit_code": rc,
                "executed_exact_one": executed_exact_one,
                **counts,
            }
        )

    total_passed = sum(s["passed"] for s in suites)
    total_failed = sum(s["failed"] for s in suites)
    total_ignored = sum(s["ignored"] for s in suites)
    suite_failures = [
        s["name"]
        for s in suites
        if s["exit_code"] != 0 or s["failed"] > 0 or s["passed"] == 0 or s["result_blocks"] == 0
    ]
    mandatory_passed = sum(1 for m in mandatory_results if m["executed_exact_one"])
    mandatory_failed = len(mandatory_results) - mandatory_passed

    status = (
        "pass"
        if build_rc == 0
        and not cap_failures
        and not suite_failures
        and mandatory_failed == 0
        and total_passed > 0
        and total_failed == 0
        else "fail"
    )

    receipt = {
        "schema": "swarmtorch.ci.artifact_security_receipt.v1",
        "qualification_kind": "native_runtime",
        "lane_id": lane_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
        "git": {
            "head_sha": git_head_sha,
            "tree_sha": git_tree_sha,
            "github_sha": os.environ.get("GITHUB_SHA", ""),
            "pr_head_sha": os.environ.get("PR_HEAD_SHA", ""),
            "pr_base_sha": os.environ.get("PR_BASE_SHA", ""),
        },
        "workflow": {
            "run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        },
        "runner": {
            "os": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "github_runner_os": os.environ.get("RUNNER_OS", ""),
            "github_runner_arch": os.environ.get("RUNNER_ARCH", ""),
            "github_image_os": os.environ.get("ImageOS", ""),
            "github_image_version": os.environ.get("ImageVersion", ""),
        },
        "compiler": {
            "rustc_vv": rustc_vv.strip(),
            "cargo_version": cargo_ver.strip(),
            "rustflags": os.environ.get("RUSTFLAGS", "<unset>") or "<unset>",
            "cargo_encoded_rustflags": os.environ.get("CARGO_ENCODED_RUSTFLAGS", "<unset>") or "<unset>",
            "rustc_bootstrap": os.environ.get("RUSTC_BOOTSTRAP", "<unset>") or "<unset>",
        },
        "filesystem_capabilities": fs_caps,
        "capability_failures": cap_failures,
        "build_exit_code": build_rc,
        "suites": suites,
        "totals": {
            "passed": total_passed,
            "failed": total_failed,
            "ignored": total_ignored,
            "suite_failures": suite_failures,
        },
        "mandatory_checks": {
            "expected": len(mandatory_results),
            "passed": mandatory_passed,
            "failed": mandatory_failed,
            "results": mandatory_results,
        },
        "unsupported_or_skipped_notes": notes,
    }

    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [{lane_id}] Receipt written: status={status} total_passed={total_passed} "
        f"total_failed={total_failed} total_ignored={total_ignored} "
        f"mandatory={mandatory_passed}/{len(mandatory_results)} ===",
        flush=True,
    )

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(f"### Native Artifact-Security Runtime Receipt (`{lane_id}`)\n")
            fh.write(f"- **Qualification Kind:** `native_runtime` (Status: `{status}`)\n")
            pr_head_disp = receipt["git"]["pr_head_sha"] or "<n/a>"
            fh.write(
                f"- **Git Identity:** `head_sha={git_head_sha}` (`tree_sha={git_tree_sha}`, `pr_head_sha={pr_head_disp}`)\n"
            )
            fh.write(
                f"- **Runner:** `{receipt['runner']['os']} {receipt['runner']['release']} ({receipt['runner']['machine']})` "
                f"(GitHub: `{receipt['runner']['github_runner_os']}/{receipt['runner']['github_runner_arch']}`)\n"
            )
            fh.write(f"- **Compiler:** `{receipt['compiler']['cargo_version']}`\n")
            fh.write("```text\n" + receipt["compiler"]["rustc_vv"] + "\n```\n")
            fh.write(
                f"- **Filesystem:** `type={fs_caps['fs_type']}`, `case_sensitive={fs_caps['case_sensitive']}`, "
                f"`nfc_nfd_aliasing={fs_caps['unicode_nfc_nfd_aliasing']}`, `symlink_file={fs_caps['symlink_file']}`, "
                f"`symlink_dir={fs_caps['symlink_dir']}`, `hard_link={fs_caps['hard_link']}`, "
                f"`ntfs_junction={fs_caps['ntfs_junction']}`, `windows_8dot3={fs_caps['windows_8dot3_names']}`\n"
            )
            fh.write(
                f"- **Counts:** `{total_passed}` passed, `{total_failed}` failed, `{total_ignored}` ignored; "
                f"mandatory capability checks: `{mandatory_passed}/{len(mandatory_results)}`\n"
            )
            if notes:
                for note in notes:
                    fh.write(f"- **Note / Capability Qualification:** {note}\n")
            fh.write("\n")

    return 0 if status == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
