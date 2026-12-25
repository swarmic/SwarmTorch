#!/usr/bin/env python3
"""Parsed-TOML cargo-vet exemption reconciliation & PR diff gate (REV-17).

Shared single canonical parser used by BOTH:
1. `.github/scripts/check-supply-chain-policy.sh` (Phase 6 full register parity), and
2. `.github/workflows/rust.yml` (`Enforce exemption rationale policy (PR)`).

Compares exact parsed `(crate, version, criteria, dependency-criteria)` tuples rather than
regex-scanning `[[exemptions.*]]` headers, so criteria promotions (`safe-to-run` ->
`safe-to-deploy`) or `dependency-criteria` changes without matching rationale updates always
fail closed, and Git command failures are NEVER masked into empty deltas.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tomllib
from typing import Any

DepCriteriaTuple = tuple[tuple[str, tuple[str, ...]], ...]
ExemptionRecord = tuple[str, str, tuple[str, ...], DepCriteriaTuple]

ENTRY_RE = re.compile(r"^`([A-Za-z0-9_-]+)`\s*\((.+)\)$")
BACKTICK_VAL_RE = re.compile(r"^`([^`]+)`$")


def _normalize_criteria_value(raw: Any, label: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        val = raw.strip()
        if not val:
            raise ValueError(f"{label}: empty criteria string")
        return (val,)
    if isinstance(raw, list) and raw and all(isinstance(x, str) and x.strip() for x in raw):
        return tuple(sorted(set(x.strip() for x in raw)))
    raise ValueError(f"{label}: invalid criteria value {raw!r}")


def _normalize_dep_criteria(raw: Any, label: str) -> DepCriteriaTuple:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: dependency-criteria must be a table, got {type(raw).__name__}")
    items: list[tuple[str, tuple[str, ...]]] = []
    for dep, crit in sorted(raw.items()):
        if not isinstance(dep, str) or not dep.strip():
            raise ValueError(f"{label}: invalid dependency-criteria key {dep!r}")
        items.append((dep.strip(), _normalize_criteria_value(crit, f"{label}.dependency-criteria.{dep}")))
    return tuple(items)


def format_record(rec: ExemptionRecord) -> str:
    crate, ver, crit, dep_crit = rec
    crit_s = "+".join(crit)
    if dep_crit:
        dep_s = ", ".join(f"{d}={'+'.join(c)}" for d, c in dep_crit)
        return f"{crate} {ver} [criteria={crit_s}; dependency-criteria={{{dep_s}}}]"
    return f"{crate} {ver} [criteria={crit_s}]"


ALLOWED_CONFIG_TOP_LEVEL_KEYS = {
    "cargo-vet",
    "imports",
    "exemptions",
    "default-criteria",
}
ALLOWED_EXEMPTION_ENTRY_KEYS = {
    "version",
    "criteria",
    "dependency-criteria",
    "notes",
    "suggest",
}


def parse_config_exemptions(toml_text: str) -> tuple[dict[tuple[str, str], ExemptionRecord], list[str]]:
    errors: list[str] = []
    records: dict[tuple[str, str], ExemptionRecord] = {}
    try:
        cfg = tomllib.loads(toml_text)
    except Exception as exc:
        return records, [f"failed to parse supply-chain/config.toml: {exc}"]

    if "policy" in cfg:
        policy_keys = sorted(cfg["policy"].keys()) if isinstance(cfg["policy"], dict) else [type(cfg["policy"]).__name__]
        errors.append(
            f"REV-17 POLICY WAIVER FORBIDDEN: supply-chain/config.toml must not declare [policy.*] "
            f"overrides (found {policy_keys}); audit/criteria relaxations must use explicit reviewed "
            f"[[exemptions.*]] reconciled in supply-chain/exemption-rationale.md"
        )
    if "unaudited" in cfg:
        errors.append(
            "REV-17 UNAUDITED ALIAS FORBIDDEN: supply-chain/config.toml must not use legacy "
            "[unaudited.*] alias; declare explicit [[exemptions.<crate>]] entries reconciled in "
            "supply-chain/exemption-rationale.md"
        )
    unknown_top = sorted(set(cfg.keys()) - ALLOWED_CONFIG_TOP_LEVEL_KEYS - {"policy", "unaudited"})
    if unknown_top:
        errors.append(
            f"REV-17 UNSUPPORTED CONFIG KEY: supply-chain/config.toml contains unrecognized top-level "
            f"key(s) {unknown_top}"
        )
    if "default-criteria" in cfg and cfg["default-criteria"] != "safe-to-deploy":
        errors.append(
            f"REV-17 DEFAULT CRITERIA DOWNGRADE FORBIDDEN: supply-chain/config.toml default-criteria "
            f"must be omitted or 'safe-to-deploy' (found {cfg['default-criteria']!r})"
        )

    exemptions = cfg.get("exemptions", {})
    if not isinstance(exemptions, dict):
        errors.append("supply-chain/config.toml: [exemptions] must be a table")
        return records, errors

    for crate, entries in sorted(exemptions.items()):
        if not isinstance(entries, list):
            errors.append(f"supply-chain/config.toml: exemptions.{crate} must be an array of tables")
            continue
        for idx, entry in enumerate(entries):
            label = f"exemptions.{crate}[{idx}]"
            if not isinstance(entry, dict):
                errors.append(f"supply-chain/config.toml: {label} must be a table")
                continue
            unknown_entry_keys = sorted(set(entry.keys()) - ALLOWED_EXEMPTION_ENTRY_KEYS)
            if unknown_entry_keys:
                errors.append(
                    f"REV-17 UNSUPPORTED EXEMPTION KEY: supply-chain/config.toml {label} contains "
                    f"unrecognized key(s) {unknown_entry_keys}"
                )
            if "suggest" in entry and entry["suggest"] is not True:
                errors.append(
                    f"REV-17 EXEMPTION SUGGEST SUPPRESSION FORBIDDEN: supply-chain/config.toml {label} "
                    f"sets suggest={entry['suggest']!r} (only omitted or true permitted)"
                )
            ver = entry.get("version")
            if not isinstance(ver, str) or not ver.strip():
                errors.append(f"supply-chain/config.toml: {label} missing valid string version")
                continue
            ver = ver.strip()
            try:
                crit = _normalize_criteria_value(entry.get("criteria"), label)
                dep_crit = _normalize_dep_criteria(entry.get("dependency-criteria"), label)
            except ValueError as exc:
                errors.append(f"supply-chain/config.toml: {exc}")
                continue
            key = (crate, ver)
            rec: ExemptionRecord = (crate, ver, crit, dep_crit)
            if key in records:
                errors.append(
                    f"supply-chain/config.toml: duplicate exemption entry for {crate} {ver}"
                )
                continue
            records[key] = rec
    return records, errors


def _parse_dep_criteria_spec(spec: str, label: str) -> DepCriteriaTuple:
    spec = spec.strip()
    if not spec:
        raise ValueError(f"{label}: empty dep-criteria specification")
    out: list[tuple[str, tuple[str, ...]]] = []
    seen_deps: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"{label}: empty item in dep-criteria {spec!r}")
        if "=" not in part:
            raise ValueError(f"{label}: invalid dep-criteria item {part!r} (expected dep=crit)")
        dep, raw_crit = part.split("=", 1)
        dep = dep.strip()
        crits = tuple(sorted(set(c.strip() for c in raw_crit.split("+") if c.strip())))
        if not dep or not crits:
            raise ValueError(f"{label}: invalid dep-criteria item {part!r}")
        if dep in seen_deps:
            raise ValueError(f"{label}: duplicate dep-criteria key {dep!r}")
        seen_deps.add(dep)
        out.append((dep, crits))
    return tuple(sorted(out))


def _parse_roster_section(
    section_text: str,
    default_criteria: tuple[str, ...],
    section_label: str,
) -> tuple[dict[tuple[str, str], ExemptionRecord], list[str]]:
    records: dict[tuple[str, str], ExemptionRecord] = {}
    errors: list[str] = []
    table_rows_seen = 0

    for line_no, raw_line in enumerate(section_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue
        if cells[0].lower() == "group" or set(cells[0].replace(":", "").replace("-", "").strip()) == set():
            continue
        if not cells[2].strip():
            errors.append(
                f"supply-chain/exemption-rationale.md ({section_label} line {line_no}): "
                f"missing non-empty rationale column for row {cells[0]!r}"
            )
        table_rows_seen += 1
        col_entries = cells[1]
        # Split entries on `), ` boundaries so optional `dep-criteria: a=x, b=y` inside parens stays intact.
        tokens = re.split(r"(?<=\))\s*,\s*(?=`)", col_entries)
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            m = ENTRY_RE.match(token)
            if not m:
                errors.append(
                    f"supply-chain/exemption-rationale.md ({section_label} line {line_no}): "
                    f"malformed roster token {token!r}"
                )
                continue
            crate = m.group(1)
            inner = m.group(2).strip()
            parts = [p.strip() for p in inner.split(";")]
            m_ver = BACKTICK_VAL_RE.match(parts[0])
            if not m_ver:
                errors.append(
                    f"supply-chain/exemption-rationale.md ({section_label} line {line_no}): "
                    f"missing backticked version in {token!r}"
                )
                continue
            ver = m_ver.group(1).strip()
            crit = default_criteria
            dep_crit: DepCriteriaTuple = ()
            seen_crit_qual = False
            seen_dep_qual = False
            for extra in parts[1:]:
                m_extra = BACKTICK_VAL_RE.match(extra)
                extra_val = m_extra.group(1).strip() if m_extra else extra
                if extra_val.startswith("criteria:"):
                    if seen_crit_qual:
                        errors.append(
                            f"supply-chain/exemption-rationale.md ({section_label}): duplicate criteria qualifier in {token!r}"
                        )
                        continue
                    seen_crit_qual = True
                    raw_c = extra_val.split(":", 1)[1].strip()
                    crits = tuple(sorted(set(c.strip() for c in raw_c.split("+") if c.strip())))
                    if not crits:
                        errors.append(
                            f"supply-chain/exemption-rationale.md ({section_label}): empty criteria in {token!r}"
                        )
                        continue
                    if default_criteria == ("safe-to-run",) and "safe-to-deploy" in crits:
                        errors.append(
                            f"REV-17 SECTION CRITERIA VIOLATION: supply-chain/exemption-rationale.md "
                            f"({section_label}) must not declare safe-to-deploy override in {token!r}; "
                            f"move production safe-to-deploy exemptions to Section 1"
                        )
                        continue
                    if default_criteria == ("safe-to-deploy",) and "safe-to-deploy" not in crits:
                        errors.append(
                            f"REV-17 SECTION CRITERIA VIOLATION: supply-chain/exemption-rationale.md "
                            f"({section_label}) must include safe-to-deploy in {token!r}; "
                            f"move non-deploy exemptions to Section 2"
                        )
                        continue
                    crit = crits
                elif extra_val.startswith("dep-criteria:"):
                    if seen_dep_qual:
                        errors.append(
                            f"supply-chain/exemption-rationale.md ({section_label}): duplicate dep-criteria qualifier in {token!r}"
                        )
                        continue
                    seen_dep_qual = True
                    try:
                        dep_crit = _parse_dep_criteria_spec(
                            extra_val.split(":", 1)[1],
                            f"{section_label}:{crate}@{ver}",
                        )
                    except ValueError as exc:
                        errors.append(f"supply-chain/exemption-rationale.md: {exc}")
                else:
                    errors.append(
                        f"supply-chain/exemption-rationale.md ({section_label}): unknown scope qualifier {extra!r} in {token!r}"
                    )
            key = (crate, ver)
            if key in records:
                errors.append(
                    f"supply-chain/exemption-rationale.md ({section_label}): duplicate roster entry for {crate} {ver}"
                )
                continue
            records[key] = (crate, ver, crit, dep_crit)

    if table_rows_seen == 0:
        errors.append(f"supply-chain/exemption-rationale.md: no table rows found in {section_label}")
    return records, errors


def parse_rationale_exemptions(md_text: str) -> tuple[dict[tuple[str, str], ExemptionRecord], list[str]]:
    errors: list[str] = []
    roster_matches = list(re.finditer(r"^## Complete Remaining Exemption Roster\b.*$", md_text, re.M))
    if len(roster_matches) != 1:
        return {}, [
            f"supply-chain/exemption-rationale.md: expected exactly 1 '## Complete Remaining Exemption Roster' section (found {len(roster_matches)})"
        ]
    roster_body = md_text[roster_matches[0].end() :]
    # Stop at the next `## ` heading if any future top-level section is appended.
    next_h2 = re.search(r"^##\s+", roster_body, re.M)
    if next_h2:
        roster_body = roster_body[: next_h2.start()]

    h3_deploy = list(re.finditer(r"^###\s+1\.[^\n]*`safe-to-deploy`[^\n]*$", roster_body, re.M))
    h3_run = list(re.finditer(r"^###\s+2\.[^\n]*`safe-to-run`[^\n]*$", roster_body, re.M))
    if len(h3_deploy) != 1 or len(h3_run) != 1:
        return {}, [
            f"supply-chain/exemption-rationale.md: expected exactly 1 '### 1. ... `safe-to-deploy`' and "
            f"1 '### 2. ... `safe-to-run`' roster subsections (found deploy={len(h3_deploy)}, run={len(h3_run)})"
        ]
    if h3_deploy[0].start() >= h3_run[0].start():
        return {}, [
            "supply-chain/exemption-rationale.md: '### 1. ... `safe-to-deploy`' must precede '### 2. ... `safe-to-run`'"
        ]

    deploy_body = roster_body[h3_deploy[0].end() : h3_run[0].start()]
    run_body = roster_body[h3_run[0].end() :]

    deploy_recs, deploy_errs = _parse_roster_section(deploy_body, ("safe-to-deploy",), "section-1 safe-to-deploy")
    run_recs, run_errs = _parse_roster_section(run_body, ("safe-to-run",), "section-2 safe-to-run")
    errors.extend(deploy_errs)
    errors.extend(run_errs)

    combined: dict[tuple[str, str], ExemptionRecord] = dict(deploy_recs)
    for key, rec in sorted(run_recs.items()):
        if key in combined:
            errors.append(
                f"REV-17 AMBIGUOUS RATIONALE ENTRY: {key[0]} {key[1]} appears in BOTH safe-to-deploy and safe-to-run roster sections"
            )
            continue
        combined[key] = rec
    return combined, errors


def reconcile_exemptions(
    cfg_records: dict[tuple[str, str], ExemptionRecord],
    rationale_records: dict[tuple[str, str], ExemptionRecord],
) -> list[str]:
    errors: list[str] = []
    for key, cfg_rec in sorted(cfg_records.items()):
        crate, ver, cfg_crit, cfg_dep = cfg_rec
        rat_rec = rationale_records.get(key)
        if rat_rec is None:
            errors.append(
                f"unrationed cargo-vet exemption: {format_record(cfg_rec)}"
            )
            continue
        _, _, rat_crit, rat_dep = rat_rec
        if cfg_crit != rat_crit:
            errors.append(
                f"REV-17 EXEMPTION CRITERIA MISMATCH: {crate} {ver} has criteria={list(cfg_crit)} in "
                f"supply-chain/config.toml but criteria={list(rat_crit)} in supply-chain/exemption-rationale.md"
            )
        if cfg_dep != rat_dep:
            errors.append(
                f"REV-17 EXEMPTION DEPENDENCY-CRITERIA MISMATCH: {crate} {ver} has dependency-criteria={list(cfg_dep)} "
                f"in supply-chain/config.toml but dependency-criteria={list(rat_dep)} in supply-chain/exemption-rationale.md"
            )
    for key, rat_rec in sorted(rationale_records.items()):
        if key not in cfg_records:
            errors.append(
                f"REV-17 STALE RATIONALE ENTRY: {format_record(rat_rec)} is listed in "
                f"supply-chain/exemption-rationale.md roster but absent from supply-chain/config.toml"
            )
    return errors


def _run_git(repo_root: pathlib.Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout


def _git_commit_exists(repo_root: pathlib.Path, rev: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{rev}^{{commit}}"],
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def verify_pr_exemption_diff(
    repo_root: pathlib.Path,
    base_sha: str,
    base_ref: str,
    head_sha: str,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    try:
        resolved_head = _run_git(repo_root, ["rev-parse", "--verify", f"{head_sha}^{{commit}}"]).strip()
    except RuntimeError as exc:
        return 1, [f"REV-17 GIT ERROR: cannot resolve head revision {head_sha!r}: {exc}"]

    target_base_rev = ""
    if base_sha:
        if not _git_commit_exists(repo_root, base_sha):
            # Explicitly fetch the missing base commit/ref without swallowing failure.
            fetched = False
            try:
                _run_git(repo_root, ["fetch", "--no-tags", "origin", base_sha])
                fetched = _git_commit_exists(repo_root, base_sha)
            except RuntimeError:
                fetched = False
            if not fetched and base_ref:
                try:
                    _run_git(
                        repo_root,
                        ["fetch", "--no-tags", "origin", f"+refs/heads/{base_ref}:refs/remotes/origin/{base_ref}"],
                    )
                except RuntimeError as exc:
                    return 1, [f"REV-17 GIT ERROR: failed to fetch base_sha={base_sha} / base_ref={base_ref}: {exc}"]
        if not _git_commit_exists(repo_root, base_sha):
            return 1, [f"REV-17 GIT ERROR: base commit {base_sha!r} is unavailable after fetch"]
        target_base_rev = base_sha
    elif base_ref:
        remote_ref = f"origin/{base_ref}"
        if not _git_commit_exists(repo_root, remote_ref):
            try:
                _run_git(
                    repo_root,
                    ["fetch", "--no-tags", "origin", f"+refs/heads/{base_ref}:refs/remotes/origin/{base_ref}"],
                )
            except RuntimeError as exc:
                return 1, [f"REV-17 GIT ERROR: failed to fetch base_ref={base_ref}: {exc}"]
        target_base_rev = remote_ref
    else:
        return 1, ["REV-17 CONFIG ERROR: one of --base-sha or --base-ref is required"]

    try:
        merge_base = _run_git(repo_root, ["merge-base", resolved_head, target_base_rev]).strip()
    except RuntimeError as exc:
        return 1, [
            f"REV-17 GIT ERROR: failed to compute merge-base between {resolved_head} and {target_base_rev}: {exc}"
        ]

    try:
        base_cfg_txt = _run_git(repo_root, ["show", f"{merge_base}:supply-chain/config.toml"])
        head_cfg_txt = _run_git(repo_root, ["show", f"{resolved_head}:supply-chain/config.toml"])
        head_rat_txt = _run_git(repo_root, ["show", f"{resolved_head}:supply-chain/exemption-rationale.md"])
    except RuntimeError as exc:
        return 1, [f"REV-17 GIT ERROR: failed to read supply-chain files from git history: {exc}"]

    base_recs, base_errs = parse_config_exemptions(base_cfg_txt)
    head_recs, head_errs = parse_config_exemptions(head_cfg_txt)
    rat_recs, rat_errs = parse_rationale_exemptions(head_rat_txt)
    errors.extend(base_errs)
    errors.extend(head_errs)
    errors.extend(rat_errs)
    errors.extend(reconcile_exemptions(head_recs, rat_recs))

    base_set = set(base_recs.values())
    head_set = set(head_recs.values())
    added_or_changed = sorted(head_set - base_set)

    if added_or_changed:
        try:
            changed_files = set(
                ln.strip()
                for ln in _run_git(repo_root, ["diff", "--name-only", merge_base, resolved_head]).splitlines()
                if ln.strip()
            )
        except RuntimeError as exc:
            return 1, [f"REV-17 GIT ERROR: failed to list changed files between {merge_base} and {resolved_head}: {exc}"]
        if "supply-chain/exemption-rationale.md" not in changed_files:
            summary = "; ".join(format_record(r) for r in added_or_changed)
            errors.append(
                f"REV-17 PR EXEMPTION POLICY VIOLATION: added or modified exemption criteria/scope in "
                f"supply-chain/config.toml ({summary}) without updating supply-chain/exemption-rationale.md"
            )

    if errors:
        return 1, errors

    print(
        f"ok   REV-17 PR exemption policy verified: merge_base={merge_base[:12]} head={resolved_head[:12]} "
        f"added_or_changed={len(added_or_changed)} total_reconciled={len(head_recs)}"
    )
    return 0, []


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify parsed-TOML cargo-vet exemption diff and rationale parity (REV-17)")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--base-sha", default="")
    parser.add_argument("--base-ref", default="")
    parser.add_argument("--head-sha", default="HEAD")
    args = parser.parse_args()

    rc, errors = verify_pr_exemption_diff(
        pathlib.Path(args.repo_root).resolve(),
        args.base_sha.strip(),
        args.base_ref.strip(),
        args.head_sha.strip(),
    )
    for err in errors:
        print(f"::error::{err}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
