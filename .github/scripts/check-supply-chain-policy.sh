#!/usr/bin/env bash
# Supply-chain policy, zero-affected-Dalek enforcement (`ADR-0026` Option A), & negative-control gate:
# 1. Enforces yanked="deny", unsound="all", unused-ignored-advisory="deny" across root + all 6
#    standalone adapter deny.toml files, requires ZERO advisory ignores in root deny.toml and
#    in the 4 zero-exception adapters (embassy, wasm, mcp, iroh), and forbids retired advisories
#    (RUSTSEC-2026-0620) in any deny.toml or cargo audit invocation.
# 2. Enforces 100% registration & exact per-scope binding of every ignored RUSTSEC advisory
#    (across adapters/*/deny.toml and .github/workflows/*.yml cargo audit --ignore flags) inside
#    supply-chain/adapter-advisory-exceptions.md, with real UTC expiry checks (now_utc >= expiry).
# 3. Inspects EVERY curve25519-dalek entry across all 7+ Cargo.lock files: forbids ANY affected
#    copy (< 5.1.0 final, including 4.1.3 and 5.0.0), requires crates.io + valid SHA-256 on
#    patched copies, verifies swarm-torch-core's direct curve25519-dalek >= 5.1.0 floor in
#    manifests, and records whole-lockfile SHA-256 provenance digests.
# 4. Enforces stable-build qualification against the active rustc compiler, RUSTC_BOOTSTRAP,
#    RUSTFLAGS/CARGO_ENCODED_RUSTFLAGS/.cargo/config*, rust-toolchain*, and .github/workflows/*.yml.
# 5. Enforces 100% registration of every [[exemptions.<crate>]] in supply-chain/config.toml
#    inside supply-chain/exemption-rationale.md.
# 6. Runs offline negative-control cargo-deny fixtures against root deny.toml proving:
#    (a) a vulnerable crate (RUSTSEC-2026-0007), unsound crates (RUSTSEC-2026-0386,
#        RUSTSEC-2026-0002), a prohibited GPL license, a wildcard version, and an unknown git
#        source ALL fail with their specific category/advisory diagnostics; and
#    (b) a clean fixture containing vulnerable curve25519-dalek 5.0.0 fails specifically with
#        error[vulnerability] for RUSTSEC-2026-0620 (proving the advisory is unwaived).
set -euo pipefail

POLICY_ROOT="${SWARMTORCH_POLICY_ROOT:-$(git rev-parse --show-toplevel)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && (pwd -W 2>/dev/null || pwd))"
cd "$POLICY_ROOT"

# Select a Python 3.11+ interpreter (tomllib stdlib) across Linux and Windows Git Bash.
PYTHON_BIN=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys, tomllib; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done
if [[ -z "$PYTHON_BIN" ]]; then
  echo "::error::Python 3.11+ with stdlib tomllib is required by check-supply-chain-policy.sh"
  exit 1
fi

fail=0

# Phases 1-5: TOML-accurate config, scope, expiry, Dalek lockfile identity, stable-build, & vet checks
set +e
"$PYTHON_BIN" - "$SCRIPT_DIR" <<'PYEOF'
import datetime
import glob
import hashlib
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tomllib

SCRIPT_DIR = pathlib.Path(sys.argv[1])
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import check_pr_exemption_diff as rev17_exemptions

CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
DALEK_ADVISORY = "RUSTSEC-2026-0620"
RETIRED_FORBIDDEN_ADVISORIES = {DALEK_ADVISORY}


def posix_glob(pattern: str) -> list[str]:
    return sorted(pathlib.Path(p).as_posix() for p in glob.glob(pattern))


ALLOWED_ROOT_IGNORES: set[str] = set()
ZERO_EXCEPTION_ADAPTERS = {
    "adapters/swarm-torch-runtime-embassy",
    "adapters/swarm-torch-wasm",
    "adapters/swarm-torch-mcp",
    "adapters/swarm-torch-transport-iroh",
}
REQUIRED_ADAPTERS = [
    "adapters/swarm-torch-runtime-embassy",
    "adapters/swarm-torch-wasm",
    "adapters/swarm-torch-mcp",
    "adapters/swarm-torch-transport-iroh",
    "adapters/swarm-torch-transport-zenoh",
    "adapters/swarm-torch-backends",
]
REQUIRED_LOCKFILES = ["Cargo.lock"] + [f"{a}/Cargo.lock" for a in REQUIRED_ADAPTERS]
REQUIRED_DENY_CONFIGS = ["deny.toml"] + [f"{a}/deny.toml" for a in REQUIRED_ADAPTERS]
ALL_LOCKFILES = sorted(set(REQUIRED_LOCKFILES) | set(posix_glob("adapters/*/Cargo.lock")))
ALL_DENY_CONFIGS = sorted(set(REQUIRED_DENY_CONFIGS) | set(posix_glob("adapters/*/deny.toml")))

errors = []


def err(msg: str, file_path: str | None = None) -> None:
    prefix = f"::error file={file_path}::" if file_path else "::error::"
    print(f"{prefix}{msg}")
    errors.append(msg)


def parse_utc(ts: str) -> datetime.datetime:
    ts = ts.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", ts):
        return datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc
        )
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ts):
        return datetime.datetime.strptime(ts, "%Y-%m-%d").replace(
            tzinfo=datetime.timezone.utc
        )
    raise ValueError(f"Unsupported UTC timestamp format: {ts!r}")


now_override = os.environ.get("SWARMTORCH_POLICY_NOW_UTC", "").strip()
try:
    now_utc = (
        parse_utc(now_override)
        if now_override
        else datetime.datetime.now(datetime.timezone.utc)
    )
except ValueError as exc:
    err(f"invalid SWARMTORCH_POLICY_NOW_UTC: {exc}")
    sys.exit(1)

print(f"info policy evaluation UTC: {now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}")


def extract_ignore_ids(deny_cfg: dict, cfg_path: str) -> list[str]:
    advisories = deny_cfg.get("advisories", {})
    ignores = advisories.get("ignore", [])
    if not isinstance(ignores, list):
        err("advisories.ignore must be a list", cfg_path)
        return []
    ids: list[str] = []
    for entry in ignores:
        if isinstance(entry, dict):
            # Enforce cargo-deny 0.19 compatibility: only { id, reason } keys permitted.
            unknown_keys = set(entry.keys()) - {"id", "reason"}
            if unknown_keys:
                err(
                    f"unsupported cargo-deny 0.19 ignore keys {sorted(unknown_keys)} in {entry}",
                    cfg_path,
                )
            adv_id = entry.get("id")
            reason = entry.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                err(f"advisory ignore entry must carry a non-empty reason: {entry!r}", cfg_path)
            if not isinstance(adv_id, str) or not re.fullmatch(
                r"RUSTSEC-\d{4}-\d{4}", adv_id
            ):
                err(f"malformed advisory ignore id: {entry!r}", cfg_path)
            else:
                ids.append(adv_id)
        else:
            err(
                f"advisory ignore entry must be an inline table {{ id, reason }}, found: {entry!r}",
                cfg_path,
            )
    return ids


# ---------------------------------------------------------------------------
# Phase 1: Validate all 7 deny.toml files (baseline flags, root allowlist, Embassy exclusion)
# ---------------------------------------------------------------------------
deny_ignores_by_cfg: dict[str, list[str]] = {}
for cfg_path in ALL_DENY_CONFIGS:
    p = pathlib.Path(cfg_path)
    if not p.is_file():
        err(f"missing cargo-deny config {cfg_path}", cfg_path)
        continue
    try:
        parsed = tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"failed to parse TOML: {exc}", cfg_path)
        continue

    adv = parsed.get("advisories", {})
    cfg_ok = True
    if adv.get("yanked") != "deny":
        err('must explicitly set yanked = "deny"', cfg_path)
        cfg_ok = False
    if adv.get("unsound") != "all":
        err('must explicitly set unsound = "all"', cfg_path)
        cfg_ok = False
    if adv.get("unused-ignored-advisory") != "deny":
        err('must explicitly set unused-ignored-advisory = "deny"', cfg_path)
        cfg_ok = False

    ids = extract_ignore_ids(parsed, cfg_path)
    deny_ignores_by_cfg[cfg_path] = ids

    retired_hit = sorted(set(ids) & RETIRED_FORBIDDEN_ADVISORIES)
    if retired_hit:
        err(
            f"RETIRED ADVISORY WAIVER FORBIDDEN: {cfg_path} must not ignore permanently retired "
            f"advisory {retired_hit}",
            cfg_path,
        )
        cfg_ok = False

    if cfg_path == "deny.toml":
        unexpected_root = sorted(set(ids) - ALLOWED_ROOT_IGNORES)
        if unexpected_root:
            err(
                f"root deny.toml must carry zero advisory ignores, found unauthorized ignore(s): "
                f"{unexpected_root}",
                cfg_path,
            )
            cfg_ok = False
    elif cfg_path in {f"{a}/deny.toml" for a in ZERO_EXCEPTION_ADAPTERS}:
        if ids:
            err(
                f"zero-exception adapter {cfg_path} must carry zero advisory ignores, found: {ids}",
                cfg_path,
            )
            cfg_ok = False

    if cfg_ok:
        print(
            f"ok   {cfg_path} enforces yanked=deny, unsound=all, unused-ignored-advisory=deny "
            f"(ignores={ids})"
        )

# ---------------------------------------------------------------------------
# Phase 2: Parse cargo audit invocations in .github/workflows/*.{yml,yaml} & .cargo/audit.toml
# ---------------------------------------------------------------------------
workflow_files = sorted(
    set(posix_glob(".github/workflows/*.yml")) | set(posix_glob(".github/workflows/*.yaml"))
)
audit_ignores_by_lockfile: dict[str, set[str]] = {}
all_workflow_ignores: set[str] = set()


def parse_audit_tokens(tokens: list[str], wf_path: str) -> None:
    # Split token stream on top-level shell command separators.
    cmds: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in ("&&", "||", ";", "|"):
            if cur:
                cmds.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        cmds.append(cur)

    for cmd in cmds:
        if not cmd:
            continue
        # Strip leading env/var assignments (e.g., `FOO=bar cargo audit ...`).
        start = 0
        while start < len(cmd) and (
            cmd[start] == "env" or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", cmd[start])
        ):
            start += 1
        if start >= len(cmd):
            continue
        cmd = cmd[start:]
        head = pathlib.Path(cmd[0]).name
        if head in ("echo", "printf"):
            continue
        # Unwrap `sh -c '...'` / `bash -lc '...'` subshell invocations.
        if head in ("sh", "bash", "zsh", "dash"):
            for i, tok in enumerate(cmd[1:], 1):
                if re.fullmatch(r"-[A-Za-z]*c", tok) and i + 1 < len(cmd):
                    inspect_shell_script(cmd[i + 1], wf_path)
                    break
            continue

        audit_arg_start: int | None = None
        if head in ("cargo-audit", "cargo-audit.exe"):
            audit_arg_start = 2 if len(cmd) > 1 and cmd[1] == "audit" else 1
        elif head in ("cargo", "cargo.exe"):
            j = 1
            # Skip optional `+toolchain` and global cargo flags before subcommand.
            while j < len(cmd):
                t = cmd[j]
                if t.startswith("+") or t in (
                    "-q",
                    "--quiet",
                    "-v",
                    "--verbose",
                    "-vv",
                    "--locked",
                    "--offline",
                    "--frozen",
                ) or t.startswith("--color=") or t.startswith("-Z"):
                    j += 1
                elif t in ("--color", "-C", "--config") and j + 1 < len(cmd):
                    j += 2
                else:
                    break
            if j < len(cmd) and cmd[j] == "audit":
                audit_arg_start = j + 1

        if audit_arg_start is None:
            continue
        args = cmd[audit_arg_start:]
        # Ignore purely informational `cargo audit --version` / `--help` calls.
        if any(a in ("--version", "-V", "--help", "-h", "help") for a in args):
            continue

        lf = "Cargo.lock"
        ignores: set[str] = set()
        k = 0
        while k < len(args):
            tok = args[k]
            if tok in ("--file", "-f") and k + 1 < len(args):
                lf = pathlib.Path(args[k + 1]).as_posix()
                k += 2
                continue
            if tok.startswith("--file="):
                lf = pathlib.Path(tok.split("=", 1)[1]).as_posix()
                k += 1
                continue
            if tok.startswith("-f="):
                lf = pathlib.Path(tok.split("=", 1)[1]).as_posix()
                k += 1
                continue
            if tok == "--ignore" and k + 1 < len(args):
                adv = args[k + 1]
                if not re.fullmatch(r"RUSTSEC-\d{4}-\d{4}", adv):
                    err(
                        f"unsupported non-RUSTSEC cargo-audit --ignore {adv!r} for {lf}",
                        wf_path,
                    )
                else:
                    ignores.add(adv)
                k += 2
                continue
            if tok.startswith("--ignore="):
                adv = tok.split("=", 1)[1]
                if not re.fullmatch(r"RUSTSEC-\d{4}-\d{4}", adv):
                    err(
                        f"unsupported non-RUSTSEC cargo-audit --ignore {adv!r} for {lf}",
                        wf_path,
                    )
                else:
                    ignores.add(adv)
                k += 1
                continue
            k += 1
        audit_ignores_by_lockfile.setdefault(lf, set()).update(ignores)
        all_workflow_ignores.update(ignores)


def inspect_shell_script(script_text: str, wf_path: str) -> None:
    joined = re.sub(r"\\\r?\n[ \t]*", " ", script_text)
    for line in joined.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if "audit" not in stripped:
            continue
        cmd_line = re.sub(r"^\s*-?\s*run:\s*", "", stripped)
        # Raw fail-closed guard against any retired advisory --ignore regardless of shell syntax.
        for retired in sorted(RETIRED_FORBIDDEN_ADVISORIES):
            if re.search(rf"--ignore(?:=|\s+)[\"']?{re.escape(retired)}\b", cmd_line):
                err(
                    f"RETIRED ADVISORY WAIVER FORBIDDEN: {wf_path} references --ignore for "
                    f"permanently retired advisory {retired}",
                    wf_path,
                )
        # Split on shell separators outside quotes using shlex punctuation_chars.
        try:
            lex = shlex.shlex(cmd_line, posix=True, punctuation_chars=";&|")
            lex.whitespace_split = True
            tokens = list(lex)
        except ValueError as exc:
            if re.search(r"\bcargo(?:-audit|\s+(?:\+\S+\s+)?audit)\b", cmd_line):
                err(f"failed to parse cargo audit command {cmd_line!r}: {exc}", wf_path)
            continue
        parse_audit_tokens(tokens, wf_path)


for wf_path in workflow_files:
    raw_text = pathlib.Path(wf_path).read_text(encoding="utf-8")
    inspect_shell_script(raw_text, wf_path)

# Reject hidden cargo-audit ignores in checked-in .cargo/audit.toml files.
audit_toml_candidates = sorted(
    set(
        [".cargo/audit.toml"]
        + posix_glob("swarm-torch*/.cargo/audit.toml")
        + posix_glob("adapters/*/.cargo/audit.toml")
    )
)
for audit_toml in audit_toml_candidates:
    ap = pathlib.Path(audit_toml)
    if not ap.is_file():
        continue
    try:
        parsed_audit = tomllib.loads(ap.read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"failed to parse {audit_toml}: {exc}", audit_toml)
        continue
    adv_tbl = parsed_audit.get("advisories", {})
    if isinstance(adv_tbl, dict) and adv_tbl.get("ignore"):
        err(
            f"UNAUTHORIZED AUDIT.TOML IGNORE: {audit_toml} must not declare [advisories].ignore "
            f"(found {adv_tbl.get('ignore')!r}); all ignores must be explicit in CI and register",
            audit_toml,
        )

for lf in ALL_LOCKFILES:
    if lf not in audit_ignores_by_lockfile:
        err(
            f"missing blocking `cargo audit --file {lf}` invocation in .github/workflows/*.yml",
            ".github/workflows/rust.yml",
        )

unexpected_root_audit = sorted(audit_ignores_by_lockfile.get("Cargo.lock", set()) - ALLOWED_ROOT_IGNORES)
if unexpected_root_audit:
    err(
        f"root cargo audit invocation must carry zero --ignore flags, found unauthorized "
        f"ignore(s): {unexpected_root_audit}",
        ".github/workflows/rust.yml",
    )
else:
    print("ok   Cargo.lock has zero cargo-audit ignores")

for adapter_dir in sorted(ZERO_EXCEPTION_ADAPTERS):
    alf = f"{adapter_dir}/Cargo.lock"
    if audit_ignores_by_lockfile.get(alf):
        err(
            f"zero-exception adapter {alf} cargo audit invocation must carry zero --ignore flags, "
            f"found: {sorted(audit_ignores_by_lockfile[alf])}",
            ".github/workflows/rust.yml",
        )
    else:
        print(f"ok   {alf} has zero cargo-audit ignores")

for lf, ids in sorted(audit_ignores_by_lockfile.items()):
    retired_hit = sorted(ids & RETIRED_FORBIDDEN_ADVISORIES)
    if retired_hit:
        err(
            f"RETIRED ADVISORY WAIVER FORBIDDEN: cargo audit for {lf} must not ignore permanently "
            f"retired advisory {retired_hit}",
            ".github/workflows/rust.yml",
        )

# ---------------------------------------------------------------------------
# Phase 3: Validate supply-chain/adapter-advisory-exceptions.md & enforce UTC expiry + scope binding
# ---------------------------------------------------------------------------
reg_path = pathlib.Path("supply-chain/adapter-advisory-exceptions.md")
if not reg_path.is_file():
    err("missing advisory exception register", str(reg_path))
    sys.exit(1)

reg_text = reg_path.read_text(encoding="utf-8")
reg_rows: dict[str, list[str]] = {}
reg_deny_scopes: dict[str, set[str]] = {}
reg_lock_scopes: dict[str, set[str]] = {}
for line in reg_text.splitlines():
    m = re.match(r"^\|\s*`(RUSTSEC-\d{4}-\d{4})`\s*\|(.*)$", line)
    if m:
        adv_id = m.group(1)
        if adv_id in reg_rows:
            err(f"duplicate exception register row for {adv_id}", str(reg_path))
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        reg_rows[adv_id] = cells
        scope_cell_clean = re.sub(r"\([^)]*\)", "", cells[1]) if len(cells) > 1 else ""
        deny_set: set[str] = set()
        lock_set: set[str] = set()
        for tok in re.findall(r"`([^`]+)`", scope_cell_clean):
            tok_norm = tok.strip()
            if tok_norm == "root":
                deny_set.add("deny.toml")
                lock_set.add("Cargo.lock")
            elif tok_norm.startswith("adapters/"):
                deny_set.add(f"{tok_norm}/deny.toml")
                lock_set.add(f"{tok_norm}/Cargo.lock")
        reg_deny_scopes[adv_id] = deny_set
        reg_lock_scopes[adv_id] = lock_set

all_ignored_ids = sorted(
    set().union(*deny_ignores_by_cfg.values(), all_workflow_ignores)
)

for cfg_path, ids in sorted(deny_ignores_by_cfg.items()):
    for adv_id in ids:
        if adv_id in reg_rows and cfg_path not in reg_deny_scopes.get(adv_id, set()):
            err(
                f"SCOPE VIOLATION: advisory {adv_id} ignored in {cfg_path}, which is outside "
                f"its registered scopes {sorted(reg_deny_scopes.get(adv_id, set()))}",
                cfg_path,
            )

for lf, ids in sorted(audit_ignores_by_lockfile.items()):
    for adv_id in sorted(ids):
        if adv_id in reg_rows and lf not in reg_lock_scopes.get(adv_id, set()):
            err(
                f"SCOPE VIOLATION: advisory {adv_id} ignored by cargo-audit for {lf}, which is "
                f"outside its registered scopes {sorted(reg_lock_scopes.get(adv_id, set()))}",
                ".github/workflows/rust.yml",
            )

for adv_id in all_ignored_ids:
    if adv_id not in reg_rows:
        err(
            f"ignored advisory {adv_id} is missing from exception register",
            str(reg_path),
        )
        continue
    cells = reg_rows[adv_id]
    row_joined = " | ".join(cells)

    # Extract explicit UTC timestamps (`YYYY-MM-DDTHH:MM:SSZ`) first, else ISO dates (`YYYY-MM-DD`).
    full_utc_matches = re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", row_joined)
    date_matches = re.findall(r"\d{4}-\d{2}-\d{2}", row_joined)

    if not full_utc_matches and not date_matches:
        err(
            f"exception row for {adv_id} is missing an ISO review/expiry date",
            str(reg_path),
        )
        continue
    # Validate non-empty Owner column (3rd column from the right: Owner | Last Reviewed | Target).
    if len(cells) < 8 or not cells[-3].strip():
        err(
            f"exception row for {adv_id} is missing a non-empty Owner column",
            str(reg_path),
        )
        continue
    # The rightmost column is the Review / Expiry Target.
    target_cell = cells[-1]
    m_target_utc = re.search(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", target_cell)
    m_target_date = re.search(r"(\d{4}-\d{2}-\d{2})", target_cell)
    if not m_target_utc and not m_target_date:
        err(
            f"exception row for {adv_id} review/expiry target column lacks an ISO date: "
            f"{target_cell!r}",
            str(reg_path),
        )
        continue
    target_str = m_target_utc.group(1) if m_target_utc else m_target_date.group(1)
    target_utc = parse_utc(target_str)
    if now_utc >= target_utc:
        err(
            f"EXPIRED EXCEPTION: {adv_id} review/expiry target {target_str} has passed "
            f"(current UTC {now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')})",
            str(reg_path),
        )
    else:
        print(
            f"ok   {adv_id} is registered with owner and active review/expiry target "
            f"({target_str}) in {reg_path}"
        )

# ---------------------------------------------------------------------------
# Phase 4: Permanent zero-affected-Dalek lockfile & downstream-floor manifest gate
# ---------------------------------------------------------------------------
def parse_semver(ver: str):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?", ver)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)


def is_dalek_patched(ver: str) -> bool:
    """Return True iff version is strictly >= 5.1.0 final (patched for RUSTSEC-2026-0620)."""
    sv = parse_semver(ver)
    if sv is None:
        return False
    major, minor, patch, pre = sv
    if (major, minor, patch) > (5, 1, 0):
        return True
    if (major, minor, patch) == (5, 1, 0) and pre is None:
        return True
    return False


def is_dalek_req_safe(req: str) -> bool:
    """Return True iff a Cargo version requirement enforces curve25519-dalek >= 5.1.0, < 6."""
    req = req.strip()
    # Bare `5.1.0` or `^5.1.0` implicitly bounds `< 6.0.0` in Cargo SemVer (explicit `< 6` optional).
    m = re.fullmatch(r"\^?\s*(\d+)\.(\d+)\.(\d+)(?:\s*,\s*<\s*6(?:\.0(?:\.0)?)?)?", req)
    if not m:
        # Explicit `>= 5.1.0` MUST carry an explicit `< 6` upper bound.
        m = re.fullmatch(r">=\s*(\d+)\.(\d+)\.(\d+)\s*,\s*<\s*6(?:\.0(?:\.0)?)?", req)
    if not m:
        return False
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return major == 5 and (minor, patch) >= (1, 0)


# 4a. Enforce direct `curve25519-dalek >= 5.1.0, < 6` floor in swarm-torch-core/Cargo.toml so
# downstream consumers cannot resolve vulnerable 5.0.0 through ed25519-dalek 3.0.0's `^5.0.0`.
root_manifest_path = pathlib.Path("Cargo.toml")
core_manifest_path = pathlib.Path("swarm-torch-core/Cargo.toml")
if not root_manifest_path.is_file() or not core_manifest_path.is_file():
    err("missing Cargo.toml or swarm-torch-core/Cargo.toml for Dalek floor check")
else:
    root_manifest = tomllib.loads(root_manifest_path.read_text(encoding="utf-8"))
    core_manifest = tomllib.loads(core_manifest_path.read_text(encoding="utf-8"))
    ws_deps = root_manifest.get("workspace", {}).get("dependencies", {})
    core_deps = core_manifest.get("dependencies", {})
    dalek_dep = core_deps.get("curve25519-dalek")
    if dalek_dep is None:
        err(
            "MISSING DOWNSTREAM DALEK FLOOR: swarm-torch-core/Cargo.toml must declare direct "
            "curve25519-dalek >= 5.1.0 dependency to block vulnerable 5.0.0 resolution",
            "swarm-torch-core/Cargo.toml",
        )
    else:
        if isinstance(dalek_dep, dict) and dalek_dep.get("optional") is True:
            err(
                "DOWNSTREAM DALEK FLOOR OPTIONAL: swarm-torch-core/Cargo.toml curve25519-dalek "
                "dependency must be non-optional",
                "swarm-torch-core/Cargo.toml",
            )
        if isinstance(dalek_dep, dict) and dalek_dep.get("workspace") is True:
            ws_dalek = ws_deps.get("curve25519-dalek")
            req_str = ws_dalek.get("version", "") if isinstance(ws_dalek, dict) else str(ws_dalek or "")
        elif isinstance(dalek_dep, dict):
            req_str = str(dalek_dep.get("version", ""))
        else:
            req_str = str(dalek_dep)
        if not is_dalek_req_safe(req_str):
            err(
                f"UNSAFE DOWNSTREAM DALEK FLOOR: swarm-torch-core curve25519-dalek requirement "
                f"{req_str!r} does not enforce >= 5.1.0, < 6",
                "swarm-torch-core/Cargo.toml",
            )
        else:
            print(
                f"ok   swarm-torch-core/Cargo.toml enforces direct downstream curve25519-dalek "
                f"floor ({req_str!r})"
            )

# 4b. Inspect every curve25519-dalek entry across all 7+ lockfiles (zero affected copies permitted).
for lf in ALL_LOCKFILES:
    lf_path = pathlib.Path(lf)
    if not lf_path.is_file():
        err(f"missing lockfile {lf}", lf)
        continue
    raw = lf_path.read_bytes()
    lf_sha = hashlib.sha256(raw).hexdigest()
    try:
        lock_doc = tomllib.loads(raw.decode("utf-8"))
    except Exception as exc:
        err(f"failed to parse lockfile TOML: {exc}", lf)
        continue

    pkgs = lock_doc.get("package", [])
    dalek_pkgs = [p for p in pkgs if p.get("name") == "curve25519-dalek"]
    patched_copies = []
    affected_copies = []

    for p in dalek_pkgs:
        ver = str(p.get("version", ""))
        src = p.get("source")
        chk = p.get("checksum")
        if is_dalek_patched(ver):
            if src != CRATES_IO_SOURCE or not isinstance(chk, str) or not re.fullmatch(r"[0-9a-f]{64}", chk):
                err(
                    f"patched curve25519-dalek {ver} in {lf} must come from crates.io with valid lowercase SHA-256 checksum",
                    lf,
                )
            patched_copies.append((ver, chk))
        else:
            affected_copies.append(ver)
            err(
                f"AFFECTED DALEK FORBIDDEN: {lf} contains vulnerable curve25519-dalek {ver!r} "
                f"(< 5.1.0 final; {DALEK_ADVISORY} is permanently retired under ADR-0026)",
                lf,
            )

    patched_summary = ", ".join(f"{v} (patched)" for v, _ in patched_copies) or "none"
    affected_summary = ", ".join(affected_copies) or "none"
    print(
        f"ok   {lf} sha256={lf_sha[:16]}... dalek_affected=[{affected_summary}] "
        f"dalek_patched=[{patched_summary}]"
    )

# ---------------------------------------------------------------------------
# Phase 5: Stable-build qualification & checked-in workflow/config audit
# ---------------------------------------------------------------------------
rustc_vv = os.environ.get("SWARMTORCH_POLICY_RUSTC_VV", "").strip()
rustc_bin = os.environ.get("RUSTC", "").strip() or "rustc"
if not rustc_vv:
    try:
        rustc_vv = subprocess.check_output(
            [rustc_bin, "-vV"], text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as exc:
        err(f"failed to inspect effective rustc compiler identity via `{rustc_bin} -vV`: {exc}")

if rustc_vv:
    m_rel = re.search(r"^release:\s*(\S+)", rustc_vv, re.M)
    m_host = re.search(r"^host:\s*(\S+)", rustc_vv, re.M)
    m_commit = re.search(r"^commit-hash:\s*(\S+)", rustc_vv, re.M)
    release = m_rel.group(1) if m_rel else ""
    host = m_host.group(1) if m_host else "unknown"
    commit = m_commit.group(1) if m_commit else "unknown"
    # Qualified builds MUST use a stable release compiler (strict X.Y.Z, no -nightly/-beta/-dev).
    if not re.fullmatch(r"\d+\.\d+\.\d+", release):
        err(
            f"UNSUPPORTED COMPILER QUALIFICATION: SwarmTorch CI requires a stable release compiler; "
            f"active rustc release {release!r} is not a stable release channel (X.Y.Z)"
        )
    else:
        print(
            f"ok   effective compiler qualified stable: rustc {release} "
            f"(host={host}, commit={commit[:12]})"
        )

rustc_bootstrap = os.environ.get("RUSTC_BOOTSTRAP", "").strip()
if rustc_bootstrap:
    err(
        f"UNSUPPORTED BUILD OVERRIDE: RUSTC_BOOTSTRAP={rustc_bootstrap!r} is forbidden under "
        f"SwarmTorch's stable-toolchain qualification policy"
    )

rustup_toolchain = os.environ.get("RUSTUP_TOOLCHAIN", "").strip()
if rustup_toolchain and re.search(r"\b(?:nightly|beta|dev)\b", rustup_toolchain, re.I):
    err(
        f"UNSUPPORTED BUILD OVERRIDE: RUSTUP_TOOLCHAIN={rustup_toolchain!r} selects a non-stable "
        f"toolchain under SwarmTorch's stable-toolchain qualification policy"
    )

FORBIDDEN_FLAG_PATTERNS = [
    (
        re.compile(
            r"(?:^|[\s\x1f\"'=])--cfg(?:=|[\s\x1f]+|\\x1f)(?:\\?[\"'])?nightly(?:\\?[\"']|[\s\x1f]|$)"
        ),
        "--cfg nightly",
    ),
    (
        re.compile(
            r"curve25519_dalek_backend\s*=\s*(?:\\?[\"'])?(?:avx512|unstable_avx512)(?:\\?[\"'])?"
        ),
        "curve25519_dalek_backend=avx512/unstable_avx512",
    ),
]


def check_flag_value(source_label: str, val: str, file_path: str | None = None) -> None:
    for pat, label in FORBIDDEN_FLAG_PATTERNS:
        if pat.search(val):
            err(
                f"UNSUPPORTED BUILD OVERRIDE: {source_label} enables forbidden {label} "
                f"under SwarmTorch's stable-toolchain qualification policy",
                file_path,
            )


flag_env_vars = [
    k
    for k in os.environ
    if k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
    or (k.startswith("CARGO_TARGET_") and k.endswith("_RUSTFLAGS"))
]
for k in sorted(flag_env_vars):
    check_flag_value(f"environment variable {k}", os.environ.get(k, ""))


def flatten_rustflags(val) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\x1f".join(str(item) for item in val)
    return ""


cargo_cfg_candidates = sorted(
    set(
        [".cargo/config.toml", ".cargo/config"]
        + posix_glob("swarm-torch*/.cargo/config.toml")
        + posix_glob("swarm-torch*/.cargo/config")
        + posix_glob("adapters/*/.cargo/config.toml")
        + posix_glob("adapters/*/.cargo/config")
    )
)
for cargo_cfg in cargo_cfg_candidates:
    cp = pathlib.Path(cargo_cfg)
    if not cp.is_file():
        continue
    try:
        parsed_cfg = tomllib.loads(cp.read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"UNSUPPORTED BUILD CONFIG: failed to parse {cargo_cfg}: {exc}", cargo_cfg)
        continue
    build_tbl = parsed_cfg.get("build", {})
    if isinstance(build_tbl, dict) and "rustflags" in build_tbl:
        check_flag_value(
            f"{cargo_cfg} [build].rustflags",
            flatten_rustflags(build_tbl["rustflags"]),
            cargo_cfg,
        )
    target_tbl = parsed_cfg.get("target", {})
    if isinstance(target_tbl, dict):
        for tname, tcfg in target_tbl.items():
            if isinstance(tcfg, dict) and "rustflags" in tcfg:
                check_flag_value(
                    f"{cargo_cfg} [target.{tname}].rustflags",
                    flatten_rustflags(tcfg["rustflags"]),
                    cargo_cfg,
                )
    env_tbl = parsed_cfg.get("env", {})
    if isinstance(env_tbl, dict):
        for ek, ev in env_tbl.items():
            raw_v = ev.get("value", "") if isinstance(ev, dict) else ev
            sv = str(raw_v).strip()
            if ek == "RUSTC_BOOTSTRAP" and sv:
                err(
                    f"UNSUPPORTED BUILD CONFIG: {cargo_cfg} [env].RUSTC_BOOTSTRAP={sv!r} is forbidden",
                    cargo_cfg,
                )
            elif ek == "RUSTUP_TOOLCHAIN" and re.search(r"\b(?:nightly|beta|dev)\b", sv, re.I):
                err(
                    f"UNSUPPORTED BUILD CONFIG: {cargo_cfg} [env].RUSTUP_TOOLCHAIN={sv!r} is forbidden",
                    cargo_cfg,
                )
            elif ek == "RUSTC" and sv:
                err(
                    f"UNSUPPORTED BUILD CONFIG: {cargo_cfg} [env].RUSTC={sv!r} overrides compiler identity",
                    cargo_cfg,
                )
            elif "RUSTFLAGS" in ek:
                check_flag_value(f"{cargo_cfg} [env].{ek}", sv, cargo_cfg)

toolchain_files = sorted(
    set(
        ["rust-toolchain", "rust-toolchain.toml"]
        + posix_glob("swarm-torch*/rust-toolchain")
        + posix_glob("swarm-torch*/rust-toolchain.toml")
        + posix_glob("adapters/*/rust-toolchain")
        + posix_glob("adapters/*/rust-toolchain.toml")
    )
)
for tc_file in toolchain_files:
    tp = pathlib.Path(tc_file)
    if not tp.is_file():
        continue
    tc_txt = tp.read_text(encoding="utf-8")
    if re.search(r"\b(?:nightly|beta|dev)\b", tc_txt, re.I):
        err(
            f"UNSUPPORTED BUILD CONFIG: {tc_file} selects a non-stable toolchain channel",
            tc_file,
        )

WORKFLOW_FORBIDDEN_PATTERNS = [
    (
        re.compile(r"^\s*toolchain:\s*[\"']?(?:nightly|beta|dev)\b", re.M),
        "non-stable toolchain selection",
    ),
    (
        re.compile(r"^\s*rust:\s*\[[^\]]*\b(?:nightly|beta|dev)\b", re.M),
        "non-stable rust matrix entry",
    ),
    (
        re.compile(r"^\s*-\s*[\"']?(?:nightly|beta|dev)(?:-[^\s\"']+)?[\"']?\s*$", re.M),
        "non-stable matrix list entry",
    ),
    (
        re.compile(r"\bRUSTUP_TOOLCHAIN\s*[:=]\s*[\"']?(?:nightly|beta|dev)\b"),
        "non-stable RUSTUP_TOOLCHAIN override",
    ),
    (
        re.compile(r"\brustup\s+(?:toolchain\s+install|default|override\s+set)\b[^\n]*\b(?:nightly|beta|dev)\b"),
        "rustup non-stable toolchain command",
    ),
    (
        re.compile(r"\bcargo\s+\+(?:nightly|beta|dev)\b"),
        "cargo +nightly/+beta/+dev invocation",
    ),
    (
        re.compile(r"--cfg(?:=|\s+|\\x1f)(?:\\?[\"'])?nightly\b"),
        "--cfg nightly flag",
    ),
    (
        re.compile(
            r"curve25519_dalek_backend\s*=\s*(?:\\?[\"'])?(?:avx512|unstable_avx512)(?:\\?[\"'])?"
        ),
        "avx512 dalek backend override",
    ),
]
for wf_path in workflow_files:
    wf_txt = pathlib.Path(wf_path).read_text(encoding="utf-8")
    for pat, label in WORKFLOW_FORBIDDEN_PATTERNS:
        if pat.search(wf_txt):
            err(
                f"UNSUPPORTED CI QUALIFICATION: {wf_path} contains {label} incompatible with "
                f"SwarmTorch's stable-toolchain qualification policy",
                wf_path,
            )
    for line in wf_txt.splitlines():
        ls = line.lstrip()
        if not ls or ls.startswith("#"):
            continue
        if "RUSTC_BOOTSTRAP" not in ls:
            continue
        # Allow purely diagnostic echo lines that report `${RUSTC_BOOTSTRAP:-<unset>}`.
        if re.match(r"^echo\b", ls) and "${RUSTC_BOOTSTRAP" in ls and not re.search(r"\bRUSTC_BOOTSTRAP\s*=", ls):
            continue
        if re.search(r"\bRUSTC_BOOTSTRAP\s*[:=]\s*[\"']?[^\"'\s}]+", ls):
            err(
                f"UNSUPPORTED CI QUALIFICATION: {wf_path} contains RUSTC_BOOTSTRAP assignment "
                f"incompatible with SwarmTorch's stable-toolchain qualification policy",
                wf_path,
            )
print(
    f"ok   stable-build qualification verified across env, .cargo/config*, rust-toolchain*, and {len(workflow_files)} workflow(s)"
)

# ---------------------------------------------------------------------------
# Phase 6: REV-17 parsed-TOML reconciliation of EVERY [[exemptions.<crate>]]
#          (crate, version, criteria, dependency-criteria) against exemption-rationale.md
# ---------------------------------------------------------------------------
vet_cfg_path = pathlib.Path("supply-chain/config.toml")
rationale_path = pathlib.Path("supply-chain/exemption-rationale.md")
if not vet_cfg_path.is_file() or not rationale_path.is_file():
    err("missing supply-chain/config.toml or supply-chain/exemption-rationale.md")
else:
    cfg_recs, cfg_errs = rev17_exemptions.parse_config_exemptions(
        vet_cfg_path.read_text(encoding="utf-8")
    )
    rat_recs, rat_errs = rev17_exemptions.parse_rationale_exemptions(
        rationale_path.read_text(encoding="utf-8")
    )
    reconcile_errs = (
        rev17_exemptions.reconcile_exemptions(cfg_recs, rat_recs)
        if not cfg_errs and not rat_errs
        else []
    )
    phase6_errs = cfg_errs + rat_errs + reconcile_errs
    for e_msg in phase6_errs:
        err(e_msg, str(rationale_path))
    if not phase6_errs:
        print(
            f"ok   100% of supply-chain/config.toml exemptions ({len(cfg_recs)} records, exact criteria & dependency-criteria) reconciled in {rationale_path}"
        )

# ---------------------------------------------------------------------------
# Phase 6b: REV-03 `winapi-util` confinement (`HandleRef` / `as_file_mut` / `AsHandleRef` banned;
#           only synchronous `winapi_util::file::information(` allowed in `artifacts/io.rs`;
#           TOML-accurate Cargo.toml rename ban; Windows Clippy CI enforcement check)
# ---------------------------------------------------------------------------
CHAR_LITERAL_RE = re.compile(
    r"'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]+\}|.)|[^'\\\r\n])'"
)


def _is_ident_start(ch: str) -> bool:
    # Python PEP 3131 `str.isidentifier()` matches Unicode UAX #31 `XID_Start | '_'`,
    # matching Rust 2021 identifier / raw-identifier / lifetime / suffix lexing.
    return ch.isidentifier()


def _is_ident_continue(ch: str) -> bool:
    # Matches Unicode UAX #31 `XID_Continue` (including Mn/Mc combining marks like U+0301
    # and Pc connector punctuation like U+203F).
    return ("a" + ch).isidentifier()


def _prev_is_ident_char(src: str, idx: int) -> bool:
    return idx > 0 and _is_ident_continue(src[idx - 1])


def _consume_ident_tail(src: str, idx: int) -> int:
    n = len(src)
    while idx < n and _is_ident_continue(src[idx]):
        idx += 1
    return idx


def strip_rust_comments(src: str) -> str:
    """Strip Rust `//` line comments and nested `/* ... */` block comments while accurately
    lexing Rust 2021 tokens that interact with quotes/comments:
    - char/byte-char literals (`'\"'`, `b'\"'`, `'\\''`, `'\\u{...}'`) + optional literal suffixes,
    - lifetimes (`'a`, `'r`) and raw lifetimes (`'r#r`),
    - raw identifiers (`r#r`, `r#br`, `r#cr`),
    - raw strings (`r#*"..."#*`, `br#*"..."#*`, `cr#*"..."#*`) + optional literal suffixes, and
    - normal/byte/C string literals (`"..."`, `b"..."`, `c"..."`) + optional literal suffixes."""
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    while i < n:
        if block_depth > 0:
            if src[i : i + 2] == "/*":
                block_depth += 1
                i += 2
            elif src[i : i + 2] == "*/":
                block_depth -= 1
                out.append(" ")
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue

        ch = src[i]
        # Line comment
        if src[i : i + 2] == "//":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Block comment
        if src[i : i + 2] == "/*":
            block_depth = 1
            i += 2
            continue

        # Byte-char literal `b'...'` + optional literal suffix (only outside an identifier)
        if ch == "b" and not _prev_is_ident_char(src, i) and i + 1 < n and src[i + 1] == "'":
            m_bchar = CHAR_LITERAL_RE.match(src, i + 1)
            if m_bchar:
                end = _consume_ident_tail(src, m_bchar.end())
                out.append(src[i:end])
                i = end
                continue

        # Char literal `'...'` (+ optional suffix), raw lifetime `'r#<ident>`, or lifetime `'<ident>`
        if ch == "'":
            m_char = CHAR_LITERAL_RE.match(src, i)
            if m_char:
                end = _consume_ident_tail(src, m_char.end())
                out.append(src[i:end])
                i = end
                continue
            if src[i : i + 3] == "'r#" and i + 3 < n and _is_ident_start(src[i + 3]):
                end = _consume_ident_tail(src, i + 4)
                out.append(src[i:end])
                i = end
                continue
            if i + 1 < n and _is_ident_start(src[i + 1]):
                end = _consume_ident_tail(src, i + 2)
                out.append(src[i:end])
                i = end
                continue

        # Raw identifier `r#<ident>` (must run BEFORE raw-string `r#"..."#` detection!)
        if (
            ch == "r"
            and not _prev_is_ident_char(src, i)
            and i + 2 < n
            and src[i + 1] == "#"
            and _is_ident_start(src[i + 2])
        ):
            end = _consume_ident_tail(src, i + 3)
            out.append(src[i:end])
            i = end
            continue

        # Raw string literal: r"...", r#"..."#, br"...", br#"..."#, cr"...", cr#"..."# + suffix
        raw_prefix = 0
        if not _prev_is_ident_char(src, i):
            if ch == "r":
                raw_prefix = 1
            elif ch in ("b", "c") and i + 1 < n and src[i + 1] == "r":
                raw_prefix = 2
        if raw_prefix:
            j = i + raw_prefix
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                end_marker = '"' + ("#" * hashes)
                end_idx = src.find(end_marker, j + 1)
                if end_idx == -1:
                    out.append(src[i:])
                    break
                end = _consume_ident_tail(src, end_idx + len(end_marker))
                out.append(src[i:end])
                i = end
                continue

        # Normal / byte / C string literal + optional literal suffix
        is_prefixed_str = (
            ch in ("b", "c")
            and not _prev_is_ident_char(src, i)
            and i + 1 < n
            and src[i + 1] == '"'
        )
        if ch == '"' or is_prefixed_str:
            start = i
            i += 1 if ch == '"' else 2
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            end = _consume_ident_tail(src, i)
            out.append(src[start:end])
            i = end
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def walk_repo_files(filename_pred) -> list[str]:
    """Walk the repository pruning `.git` and Cargo build `target/` directories in place."""
    found: list[str] = []
    for root, dirs, files in os.walk("."):
        rel_root = pathlib.Path(root).as_posix()
        rel_root = "" if rel_root == "." else rel_root.removeprefix("./")
        pruned: list[str] = []
        for d in sorted(dirs):
            if d == ".git":
                continue
            child_rel = f"{rel_root}/{d}" if rel_root else d
            # Prune root `target/` and standalone adapter `adapters/<name>/target/`.
            if child_rel == "target" or (
                d == "target" and rel_root.startswith("adapters/") and rel_root.count("/") == 1
            ):
                continue
            pruned.append(d)
        dirs[:] = pruned
        for fname in sorted(files):
            if filename_pred(fname):
                found.append(f"{rel_root}/{fname}" if rel_root else fname)
    return sorted(found)


clippy_cfg_path = pathlib.Path("clippy.toml")
REQUIRED_WINAPI_DISALLOWED_TYPES = {"winapi_util::HandleRef"}
REQUIRED_WINAPI_DISALLOWED_METHODS = {
    "winapi_util::HandleRef::from_file",
    "winapi_util::HandleRef::from_raw_handle",
    "winapi_util::HandleRef::as_file_mut",
    "winapi_util::HandleRef::stdin",
    "winapi_util::HandleRef::stdout",
    "winapi_util::HandleRef::stderr",
    "winapi_util::Handle::as_file_mut",
    "winapi_util::AsHandleRef::as_handle_ref",
    "winapi_util::AsHandleRef::as_raw",
}
if not clippy_cfg_path.is_file():
    err("REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: missing repository clippy.toml", "clippy.toml")
else:
    try:
        clippy_cfg = tomllib.loads(clippy_cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: failed to parse clippy.toml: {exc}", "clippy.toml")
        clippy_cfg = {}
    dt_paths = {
        (entry.get("path") if isinstance(entry, dict) else entry)
        for entry in clippy_cfg.get("disallowed-types", [])
    }
    dm_paths = {
        (entry.get("path") if isinstance(entry, dict) else entry)
        for entry in clippy_cfg.get("disallowed-methods", [])
    }
    missing_dt = sorted(REQUIRED_WINAPI_DISALLOWED_TYPES - dt_paths)
    missing_dm = sorted(REQUIRED_WINAPI_DISALLOWED_METHODS - dm_paths)
    if missing_dt:
        err(
            f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: clippy.toml disallowed-types missing {missing_dt}",
            "clippy.toml",
        )
    if missing_dm:
        err(
            f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: clippy.toml disallowed-methods missing {missing_dm}",
            "clippy.toml",
        )

# Forbid nested/shadowing `clippy.toml` or `.clippy.toml` files that could override root bans.
extra_clippy_cfgs = [
    p for p in walk_repo_files(lambda f: f in ("clippy.toml", ".clippy.toml")) if p != "clippy.toml"
]
for shadow_cfg in extra_clippy_cfgs:
    err(
        f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: shadowing Clippy config {shadow_cfg} is forbidden; "
        f"all Clippy safety rules must live in root clippy.toml",
        shadow_cfg,
    )

ALLOWED_WINAPI_UTIL_FILE = "swarm-torch/src/artifacts/io.rs"
rs_files = walk_repo_files(lambda f: f.endswith(".rs"))
winapi_violations = 0
for rs_path in rs_files:
    code = strip_rust_comments(pathlib.Path(rs_path).read_text(encoding="utf-8", errors="replace"))
    matches = list(re.finditer(r"\bwinapi_util\b", code))
    if not matches:
        continue
    if rs_path != ALLOWED_WINAPI_UTIL_FILE:
        err(
            f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: forbidden winapi_util reference in {rs_path} "
            f"(only synchronous winapi_util::file::information( in {ALLOWED_WINAPI_UTIL_FILE} is allowed)",
            rs_path,
        )
        winapi_violations += 1
        continue
    if re.search(r"\b(?:use|extern\s+crate)\s+[^;]*\bwinapi_util\b", code):
        err(
            f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: winapi_util import/alias forbidden in {rs_path}; "
            f"invoke fully-qualified winapi_util::file::information(&file) directly",
            rs_path,
        )
        winapi_violations += 1
    for m in matches:
        tail = code[m.end() :]
        if not re.match(r"\s*::\s*file\s*::\s*information\s*\(", tail):
            snippet = code[m.start() : m.start() + 48].replace("\n", " ")
            err(
                f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: unauthorized winapi_util call/type in {rs_path}: {snippet!r}",
                rs_path,
            )
            winapi_violations += 1


DEP_TABLE_SECTIONS = (
    "dependencies",
    "dev-dependencies",
    "dev_dependencies",
    "build-dependencies",
    "build_dependencies",
)


def iter_manifest_dep_entries(parsed_toml: dict):
    for section in DEP_TABLE_SECTIONS:
        tbl = parsed_toml.get(section)
        if isinstance(tbl, dict):
            for k, v in tbl.items():
                yield section, k, v
    ws_deps = parsed_toml.get("workspace", {}).get("dependencies")
    if isinstance(ws_deps, dict):
        for k, v in ws_deps.items():
            yield "workspace.dependencies", k, v
    targets = parsed_toml.get("target")
    if isinstance(targets, dict):
        for tcfg, ttbl in targets.items():
            if not isinstance(ttbl, dict):
                continue
            for section in DEP_TABLE_SECTIONS:
                tbl = ttbl.get(section)
                if isinstance(tbl, dict):
                    for k, v in tbl.items():
                        yield f"target.{tcfg}.{section}", k, v


cargo_manifests = walk_repo_files(lambda f: f == "Cargo.toml")
for manifest_path in cargo_manifests:
    try:
        parsed_manifest = tomllib.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
    except Exception as exc:
        err(
            f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: failed to parse {manifest_path}: {exc}",
            manifest_path,
        )
        winapi_violations += 1
        continue
    for table_path, dep_key, dep_spec in iter_manifest_dep_entries(parsed_manifest):
        pkg_name = dep_spec.get("package") if isinstance(dep_spec, dict) else None
        if dep_key != "winapi-util" and pkg_name != "winapi-util":
            continue
        if manifest_path != "swarm-torch/Cargo.toml":
            err(
                f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: winapi-util dependency (key={dep_key!r}, package={pkg_name!r}) "
                f"is restricted exclusively to swarm-torch/Cargo.toml, found in {manifest_path} [{table_path}]",
                manifest_path,
            )
            winapi_violations += 1
            continue
        if (
            table_path != "target.cfg(windows).dependencies"
            or dep_key != "winapi-util"
            or pkg_name not in (None, "winapi-util")
            or not isinstance(dep_spec, dict)
            or dep_spec.get("optional") is not True
        ):
            err(
                f"REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: swarm-torch/Cargo.toml must declare winapi-util "
                f"exclusively as an unrenamed optional [target.'cfg(windows)'.dependencies] entry "
                f"(found [{table_path}] key={dep_key!r}, spec={dep_spec!r})",
                manifest_path,
            )
            winapi_violations += 1

rust_wf_path = pathlib.Path(".github/workflows/rust.yml")
REQUIRED_WIN_CLIPPY_ARGS = (
    "cargo clippy -p swarm-torch --all-targets --all-features --locked -- "
    "-D warnings -F clippy::disallowed_types -F clippy::disallowed_methods"
)
if not rust_wf_path.is_file():
    err(
        "missing .github/workflows/rust.yml required for REV-03 Windows Clippy and REV-17 PR exemption gates",
        ".github/workflows/rust.yml",
    )
    winapi_violations += 1
else:
    wf_raw_text = rust_wf_path.read_text(encoding="utf-8")
    wf_norm_text = wf_raw_text.replace("\r\n", "\n")
    wf_parse_ok = True
    bad_ctrl = re.search(r"[\r\t\x00-\x08\x0b-\x1f\x7f\x85\u2028\u2029]", wf_norm_text)
    if bad_ctrl is not None:
        err(
            f"REV-03/REV-17 CI GATE VIOLATION: forbidden control, tab, or non-LF line-break character "
            f"{bad_ctrl.group(0)!r} in .github/workflows/rust.yml",
            ".github/workflows/rust.yml",
        )
        winapi_violations += 1
        wf_parse_ok = False
    wf_raw_lines = wf_norm_text.split("\n")

    def _indent_of(line: str) -> int:
        lead = len(line) - len(line.lstrip(" \t"))
        if "\t" in line[:lead]:
            raise ValueError(f"tab indentation forbidden in workflow YAML: {line!r}")
        return lead

    def _strip_unquoted_yaml_comment(val: str) -> str:
        in_sq = False
        in_dq = False
        i = 0
        while i < len(val):
            ch = val[i]
            if in_dq and ch == "\\" and i + 1 < len(val):
                i += 2
                continue
            if ch == "'" and not in_dq:
                if in_sq and i + 1 < len(val) and val[i + 1] == "'":
                    i += 2
                    continue
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "#" and not in_sq and not in_dq and (i == 0 or val[i - 1].isspace()):
                return val[:i].rstrip()
            i += 1
        return val.strip()

    def _unquote_yaml_scalar(val: str) -> str:
        v = _strip_unquoted_yaml_comment(val)
        if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
            return v[1:-1].replace("''", "'")
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            return v[1:-1]
        return v

    def _split_yaml_kv(text: str) -> tuple[str, str] | None:
        s = text.strip()
        if not s or s.startswith("#"):
            return None
        if s[0] in ("'", '"'):
            quote = s[0]
            i = 1
            while i < len(s):
                if quote == '"' and s[i] == "\\" and i + 1 < len(s):
                    return None
                if quote == "'" and s[i] == "'" and i + 1 < len(s) and s[i + 1] == "'":
                    i += 2
                    continue
                if s[i] == quote:
                    rest = s[i + 1 :].lstrip()
                    if rest.startswith(":"):
                        raw_key = s[1:i].replace("''", "'") if quote == "'" else s[1:i]
                        return raw_key, rest[1:].strip()
                    return None
                i += 1
            return None
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*:(?:\s+(.*)|\s*)$", s)
        if not m:
            return None
        return m.group(1), (m.group(2) or "").strip()

    def _parse_indented_mapping_block(lines: list[tuple[int, str]], start_idx: int, parent_indent: int) -> tuple[dict[str, str] | None, int]:
        """Parse a simple key->scalar YAML mapping strictly more indented than parent_indent."""
        mapping: dict[str, str] = {}
        i = start_idx
        map_indent: int | None = None
        while i < len(lines):
            ind, content = lines[i]
            if ind <= parent_indent:
                break
            if map_indent is None:
                map_indent = ind
            if ind != map_indent or content.startswith("{") or content.startswith("- "):
                return None, i
            kv = _split_yaml_kv(content)
            if kv is None:
                return None, i
            k, v = kv
            if k in mapping:
                return None, i
            # Forbid indented multiline scalar continuation inside env/simple maps.
            if i + 1 < len(lines) and lines[i + 1][0] > map_indent:
                return None, i
            mapping[k] = _unquote_yaml_scalar(v)
            i += 1
        return mapping, i

    def _parse_steps_list(lines: list[tuple[int, str]], start_idx: int, steps_indent: int) -> tuple[list[dict] | None, int]:
        """Parse an indentation-preserving YAML sequence of step mappings under `steps:` or `include:`."""
        steps: list[dict] = []
        i = start_idx
        list_indent: int | None = None
        while i < len(lines):
            ind, content = lines[i]
            if ind <= steps_indent:
                break
            if list_indent is None:
                list_indent = ind
            if ind != list_indent or not (content == "-" or content.startswith("- ")):
                return None, i

            step: dict[str, object] = {"__valid__": True, "__keys__": set()}
            step_keys: set[str] = step["__keys__"]  # type: ignore[assignment]
            first_after = content[1:].lstrip(" ") if content.startswith("- ") else ""
            if first_after.startswith("{"):
                step["__valid__"] = False
                steps.append(step)
                i += 1
                while i < len(lines) and lines[i][0] > list_indent:
                    i += 1
                continue

            step_key_indent: int | None = None
            pending_kv: tuple[int, str] | None = None
            if first_after:
                step_key_indent = ind + (len(content) - len(first_after))
                pending_kv = (step_key_indent, first_after)
                i += 1
            else:
                i += 1

            def _record_step_entry(key_ind: int, raw_entry: str, next_idx: int) -> int:
                kv = _split_yaml_kv(raw_entry)
                if kv is None:
                    step["__valid__"] = False
                    j = next_idx
                    while j < len(lines) and lines[j][0] > key_ind:
                        j += 1
                    return j
                k, raw_v = kv
                if k in step_keys:
                    step["__valid__"] = False
                    j = next_idx
                    while j < len(lines) and lines[j][0] > key_ind:
                        j += 1
                    return j
                step_keys.add(k)
                if k == "run":
                    raw_v_clean = _strip_unquoted_yaml_comment(raw_v)
                    if raw_v_clean in ("|", "|-", "|+"):
                        body: list[str] = []
                        j = next_idx
                        while j < len(lines) and lines[j][0] > key_ind:
                            body.append(lines[j][1])
                            j += 1
                        step["run_lines"] = body
                        return j
                    elif raw_v_clean.startswith(">") or raw_v_clean.startswith("|") or not raw_v_clean:
                        step["__valid__"] = False
                        j = next_idx
                        while j < len(lines) and lines[j][0] > key_ind:
                            j += 1
                        return j
                    else:
                        if next_idx < len(lines) and lines[next_idx][0] > key_ind:
                            step["__valid__"] = False
                            j = next_idx
                            while j < len(lines) and lines[j][0] > key_ind:
                                j += 1
                            return j
                        step["run_lines"] = [raw_v]
                        return next_idx
                elif k == "env":
                    if raw_v:
                        step["__valid__"] = False
                        j = next_idx
                        while j < len(lines) and lines[j][0] > key_ind:
                            j += 1
                        return j
                    env_map, j = _parse_indented_mapping_block(lines, next_idx, key_ind)
                    if env_map is None:
                        step["__valid__"] = False
                        while j < len(lines) and lines[j][0] > key_ind:
                            j += 1
                        return j
                    step["env"] = env_map
                    return j
                elif k == "with":
                    # `with:` is a mapping on `uses:` steps (and banned on security-gate `run:` steps).
                    step[k] = _unquote_yaml_scalar(raw_v)
                    j = next_idx
                    while j < len(lines) and lines[j][0] > key_ind:
                        j += 1
                    return j
                else:
                    # Reject indented multiline plain-scalar continuations on `if:`, `shell:`, `lane_id:`, `os:`, etc.
                    if next_idx < len(lines) and lines[next_idx][0] > key_ind:
                        step["__valid__"] = False
                        j = next_idx
                        while j < len(lines) and lines[j][0] > key_ind:
                            j += 1
                        return j
                    step[k] = _unquote_yaml_scalar(raw_v)
                    return next_idx

            if pending_kv is not None:
                i = _record_step_entry(pending_kv[0], pending_kv[1], i)

            while i < len(lines):
                sub_ind, sub_content = lines[i]
                if sub_ind <= list_indent:
                    break
                if step_key_indent is None:
                    step_key_indent = sub_ind
                if sub_ind != step_key_indent:
                    step["__valid__"] = False
                    i += 1
                    continue
                i = _record_step_entry(sub_ind, sub_content, i + 1)

            steps.append(step)
        return steps, i

    # Pass 1: Build indentation-preserving line stream while keeping literal `run: |`/`|-`/`|+`
    # bodies verbatim (preserving `#`-prefixed shell lines and trailing whitespace) AND running
    # workflow-wide strict YAML subset & continue-on-error guards on every non-literal line.
    wf_nonblank: list[tuple[int, str]] = []
    in_literal_run_indent: int | None = None
    for raw_ln in wf_raw_lines:
        if not raw_ln.strip():
            continue
        try:
            ind = _indent_of(raw_ln)
        except ValueError as exc:
            err(f"REV-03/REV-17 CI GATE VIOLATION: {exc}", ".github/workflows/rust.yml")
            winapi_violations += 1
            wf_parse_ok = False
            continue
        if in_literal_run_indent is not None:
            if ind > in_literal_run_indent:
                # Preserve exact shell line text (including leading `#` and trailing whitespace).
                wf_nonblank.append((ind, raw_ln[ind:]))
                continue
            in_literal_run_indent = None

        content = raw_ln.strip()
        if content.startswith("#"):
            continue
        wf_nonblank.append((ind, content))

        m_seq = re.match(r"^-[ \t]+(.*)$", content)
        probe = m_seq.group(1) if m_seq else ("" if content == "-" else content)
        probe_no_expr = re.sub(r"\$\{\{[^{}]*\}\}", "", probe)
        if probe.startswith("?") or probe.startswith(":"):
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: explicit YAML key syntax forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        if "<<" in probe_no_expr:
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: YAML merge key `<<` forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        if "{" in probe_no_expr or "}" in probe_no_expr:
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: YAML flow mapping/brace syntax outside `${{{{ ... }}}}` forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        if "\\" in probe_no_expr:
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: backslash escape outside literal `run:` block forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        if re.search(r"(?:^|:\s*|[\[,]\s*)!", probe_no_expr):
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: YAML tag syntax forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        if re.search(r"(?:^|:\s*|[\[,]\s*)[&*]\S", probe_no_expr):
            err(
                f"REV-03/REV-17 CI GATE VIOLATION: YAML anchor/alias syntax forbidden in .github/workflows/rust.yml: `{content}`",
                ".github/workflows/rust.yml",
            )
            winapi_violations += 1
            wf_parse_ok = False
        kv = _split_yaml_kv(probe)
        if kv is not None:
            k, v = kv
            if k == "run" and _strip_unquoted_yaml_comment(v) in ("|", "|-", "|+"):
                in_literal_run_indent = ind + (len(content) - len(probe))
            if k.lower() == "continue-on-error":
                if _unquote_yaml_scalar(v).lower() != "false":
                    err(
                        f"REV-03/REV-17 CI GATE VIOLATION: .github/workflows/rust.yml must not declare non-false "
                        f"`{content}` at workflow, job, or step scope",
                        ".github/workflows/rust.yml",
                    )
                    winapi_violations += 1

    # Structured parse of top-level keys (strict allowlist) and `jobs:` map.
    ALLOWED_TOP_KEYS = {"name", "on", "permissions", "concurrency", "env", "jobs"}
    ALLOWED_TOP_ENV_KEYS = {"CARGO_TERM_COLOR"}
    seen_top_keys: set[str] = set()
    jobs_map: dict[str, dict[str, object]] = {}
    if wf_parse_ok:
        idx = 0
        while idx < len(wf_nonblank):
            ind, content = wf_nonblank[idx]
            if ind != 0:
                err(
                    f"REV-03/REV-17 CI GATE VIOLATION: unexpected indented line at top level in .github/workflows/rust.yml: `{content}`",
                    ".github/workflows/rust.yml",
                )
                winapi_violations += 1
                wf_parse_ok = False
                break
            kv = _split_yaml_kv(content)
            if kv is None:
                err(
                    f"REV-03/REV-17 CI GATE VIOLATION: unrecognized top-level YAML line in .github/workflows/rust.yml: `{content}`",
                    ".github/workflows/rust.yml",
                )
                winapi_violations += 1
                wf_parse_ok = False
                idx += 1
                continue
            top_k, top_v = kv
            if top_k in seen_top_keys or top_k not in ALLOWED_TOP_KEYS:
                err(
                    f"REV-03/REV-17 CI GATE VIOLATION: forbidden or duplicate top-level key `{top_k}` in .github/workflows/rust.yml",
                    ".github/workflows/rust.yml",
                )
                winapi_violations += 1
                wf_parse_ok = False
                idx += 1
                while idx < len(wf_nonblank) and wf_nonblank[idx][0] > 0:
                    idx += 1
                continue
            seen_top_keys.add(top_k)
            if top_k == "env":
                if top_v:
                    err(
                        "REV-03/REV-17 CI GATE VIOLATION: top-level `env:` must be a block mapping",
                        ".github/workflows/rust.yml",
                    )
                    winapi_violations += 1
                    wf_parse_ok = False
                top_env, idx = _parse_indented_mapping_block(wf_nonblank, idx + 1, 0)
                if top_env is None or not set(top_env.keys()).issubset(ALLOWED_TOP_ENV_KEYS):
                    err(
                        f"REV-03/REV-17 CI GATE VIOLATION: unauthorized workflow-level `env:` keys in .github/workflows/rust.yml "
                        f"(allowed {sorted(ALLOWED_TOP_ENV_KEYS)}, found {sorted(top_env.keys()) if isinstance(top_env, dict) else 'invalid'})",
                        ".github/workflows/rust.yml",
                    )
                    winapi_violations += 1
                    wf_parse_ok = False
                    while idx < len(wf_nonblank) and wf_nonblank[idx][0] > 0:
                        idx += 1
                continue
            if top_k != "jobs":
                idx += 1
                while idx < len(wf_nonblank) and wf_nonblank[idx][0] > 0:
                    idx += 1
                continue
            idx += 1
            job_indent: int | None = None
            while idx < len(wf_nonblank) and wf_nonblank[idx][0] > 0:
                j_ind, j_content = wf_nonblank[idx]
                if job_indent is None:
                    job_indent = j_ind
                if j_ind != job_indent:
                    err(
                        f"REV-03/REV-17 CI GATE VIOLATION: unexpected indentation under `jobs:` in .github/workflows/rust.yml: `{j_content}`",
                        ".github/workflows/rust.yml",
                    )
                    winapi_violations += 1
                    wf_parse_ok = False
                    break
                j_kv = _split_yaml_kv(j_content)
                if j_kv is None:
                    wf_parse_ok = False
                    idx += 1
                    continue
                job_id, _ = j_kv
                if job_id in jobs_map:
                    err(
                        f"REV-03/REV-17 CI GATE VIOLATION: duplicate job `{job_id}` in .github/workflows/rust.yml",
                        ".github/workflows/rust.yml",
                    )
                    winapi_violations += 1
                    wf_parse_ok = False
                job_info: dict[str, object] = {
                    "props": set(),
                    "runs_on": "",
                    "strategy_lines": [],
                    "steps": [],
                    "steps_valid": True,
                }
                jobs_map[job_id] = job_info
                idx += 1
                prop_indent: int | None = None
                seen_job_props: set[str] = job_info["props"]  # type: ignore[assignment]
                while idx < len(wf_nonblank) and wf_nonblank[idx][0] > job_indent:
                    p_ind, p_content = wf_nonblank[idx]
                    if prop_indent is None:
                        prop_indent = p_ind
                    if p_ind != prop_indent:
                        job_info["steps_valid"] = False
                        idx += 1
                        continue
                    p_kv = _split_yaml_kv(p_content)
                    if p_kv is None:
                        job_info["steps_valid"] = False
                        idx += 1
                        while idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                            idx += 1
                        continue
                    pk, pv = p_kv
                    if pk in seen_job_props:
                        job_info["steps_valid"] = False
                    seen_job_props.add(pk)
                    if pk == "runs-on":
                        idx += 1
                        if idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                            job_info["steps_valid"] = False
                            while idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                                idx += 1
                        else:
                            job_info["runs_on"] = _unquote_yaml_scalar(pv)
                    elif pk == "strategy":
                        strat_lines: list[tuple[int, str]] = []
                        idx += 1
                        while idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                            strat_lines.append(wf_nonblank[idx])
                            idx += 1
                        job_info["strategy_lines"] = strat_lines
                    elif pk == "steps":
                        parsed_steps, idx = _parse_steps_list(wf_nonblank, idx + 1, prop_indent)
                        if parsed_steps is None:
                            job_info["steps_valid"] = False
                            while idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                                idx += 1
                        else:
                            job_info["steps"] = parsed_steps
                    else:
                        idx += 1
                        while idx < len(wf_nonblank) and wf_nonblank[idx][0] > prop_indent:
                            idx += 1

    def _run_lines_to_commands(step: dict) -> list[str] | None:
        """Convert validated literal/single-line `run` lines to POSIX shell commands fail-closed."""
        raw_lines = step.get("run_lines")
        if not isinstance(raw_lines, list) or not raw_lines:
            return None
        for ln in raw_lines:
            # Forbid `#`-prefixed lines (preventing `\`+`\n`+`#|| exit 0` POSIX splice bypasses).
            if ln.lstrip().startswith("#"):
                return None
            # Forbid trailing whitespace after `\` (POSIX escapes space instead of continuing line).
            if re.search(r"\\[ \t]+$", ln):
                return None
            # Forbid mid-token `\` continuation without preceding whitespace (e.g. `-F\` / `--head-sha\`).
            if ln.endswith("\\") and not re.search(r"[ \t]\\$", ln):
                return None
        joined = re.sub(r"[ \t]+\\\n[ \t]*", " ", "\n".join(raw_lines))
        return [ln.strip() for ln in joined.split("\n") if ln.strip()]

    def _matrix_includes_windows_lane(strat_lines: list[tuple[int, str]]) -> bool:
        """Structurally parse `strategy -> matrix -> include` by exact indentation (no flat scanning, no exclude/decoy keys)."""
        if not strat_lines:
            return False
        strat_child_indent = strat_lines[0][0]
        seen_strat_keys: set[str] = set()
        matrix_lines: list[tuple[int, str]] | None = None
        i = 0
        while i < len(strat_lines):
            ind_s, content_s = strat_lines[i]
            if ind_s != strat_child_indent:
                return False
            kv_s = _split_yaml_kv(content_s)
            if kv_s is None:
                return False
            sk, sv = kv_s
            if sk in seen_strat_keys or sk not in ("fail-fast", "max-parallel", "matrix"):
                return False
            seen_strat_keys.add(sk)
            i += 1
            if sk == "matrix":
                if sv:
                    return False
                m_lines: list[tuple[int, str]] = []
                while i < len(strat_lines) and strat_lines[i][0] > strat_child_indent:
                    m_lines.append(strat_lines[i])
                    i += 1
                matrix_lines = m_lines
            else:
                if i < len(strat_lines) and strat_lines[i][0] > strat_child_indent:
                    return False

        if not matrix_lines:
            return False
        matrix_child_indent = matrix_lines[0][0]
        seen_matrix_keys: set[str] = set()
        found_windows = False
        j = 0
        while j < len(matrix_lines):
            ind_m, content_m = matrix_lines[j]
            if ind_m != matrix_child_indent:
                return False
            kv_m = _split_yaml_kv(content_m)
            if kv_m is None:
                return False
            mk, mv = kv_m
            # Allow strictly `include` at matrix direct-child indent (forbids `exclude`, decoy dimensions, duplicate keys).
            if mk in seen_matrix_keys or mk != "include" or mv:
                return False
            seen_matrix_keys.add(mk)
            items, j = _parse_steps_list(matrix_lines, j + 1, matrix_child_indent)
            if not items:
                return False
            for item in items:
                if item.get("__valid__") is not True:
                    return False
                ikeys: set[str] = item["__keys__"]
                if not ikeys.issubset({"lane_id", "os", "python"}):
                    return False
                if (
                    item.get("lane_id") == "windows-x86_64"
                    and isinstance(item.get("os"), str)
                    and str(item.get("os")).startswith("windows-")
                ):
                    found_windows = True
        return found_windows

    # Scoped check 1: REV-03 Windows Clippy step strictly inside `jobs.artifact_security_matrix`.
    ALLOWED_MATRIX_JOB_PROPS = {"name", "runs-on", "permissions", "timeout-minutes", "strategy", "steps"}
    matrix_job = jobs_map.get("artifact_security_matrix")
    has_win_clippy_step = False
    if (
        wf_parse_ok
        and isinstance(matrix_job, dict)
        and matrix_job.get("steps_valid") is True
        and all(step.get("__valid__") is True for step in matrix_job.get("steps", []))  # type: ignore[union-attr]
        and isinstance(matrix_job.get("props"), set)
        and matrix_job["props"].issubset(ALLOWED_MATRIX_JOB_PROPS)  # type: ignore[union-attr]
        and matrix_job.get("runs_on") == "${{ matrix.os }}"
        and _matrix_includes_windows_lane(matrix_job.get("strategy_lines", []))  # type: ignore[arg-type]
    ):
        for step in matrix_job.get("steps", []):  # type: ignore[union-attr]
            if step.get("__valid__") is not True:
                continue
            skeys: set[str] = step["__keys__"]
            if not skeys.issubset({"name", "if", "shell", "run", "continue-on-error"}):
                continue
            if step.get("if") != "matrix.lane_id == 'windows-x86_64'":
                continue
            if step.get("shell") not in (None, "bash"):
                continue
            if step.get("continue-on-error") not in (None, "false"):
                continue
            cmds = _run_lines_to_commands(step)
            if cmds == [REQUIRED_WIN_CLIPPY_ARGS]:
                has_win_clippy_step = True
                break
    if not has_win_clippy_step:
        err(
            "REV-03 WINAPI_UTIL CONFINEMENT VIOLATION: .github/workflows/rust.yml `jobs.artifact_security_matrix` "
            "(with active windows-x86_64 matrix include and zero job `if:`/`defaults:`/`env:`/`continue-on-error`) must run "
            "an active blocking Windows cargo clippy step on swarm-torch with "
            "`-F clippy::disallowed_types -F clippy::disallowed_methods`",
            ".github/workflows/rust.yml",
        )
        winapi_violations += 1

    # Scoped check 2: REV-17 PR Exemption gate strictly inside `jobs.supply_chain`.
    def _is_valid_rev17_pr_step(step: dict) -> bool:
        if step.get("__valid__") is not True:
            return False
        skeys: set[str] = step["__keys__"]
        if not skeys.issubset({"name", "if", "shell", "env", "run", "continue-on-error"}):
            return False
        if step.get("if") != "github.event_name == 'pull_request'":
            return False
        if step.get("shell") not in (None, "bash"):
            return False
        if step.get("continue-on-error") not in (None, "false"):
            return False
        env_map = step.get("env")
        if not isinstance(env_map, dict) or not set(env_map.keys()).issubset({"PR_BASE_SHA", "BASE_REF"}):
            return False
        if env_map.get("PR_BASE_SHA") != "${{ github.event.pull_request.base.sha }}":
            return False
        cmds = _run_lines_to_commands(step)
        if cmds is None:
            return False
        if cmds and cmds[0] == "set -euo pipefail":
            cmds = cmds[1:]
        if len(cmds) != 1:
            return False
        cmd = cmds[0]
        if re.search(r"[|;&<>()`]", cmd):
            return False
        try:
            argv = shlex.split(cmd)
        except ValueError:
            return False
        if len(argv) < 2 or argv[0] not in ("python3", "python") or argv[1] != ".github/scripts/check_pr_exemption_diff.py":
            return False
        opts: dict[str, str] = {}
        k_idx = 2
        while k_idx < len(argv):
            tok = argv[k_idx]
            if not tok.startswith("--"):
                return False
            if "=" in tok:
                flag, val = tok.split("=", 1)
                k_idx += 1
            else:
                if k_idx + 1 >= len(argv):
                    return False
                flag, val = tok, argv[k_idx + 1]
                k_idx += 2
            if flag in opts:
                return False
            opts[flag] = val
        if not set(opts.keys()).issubset({"--base-sha", "--head-sha", "--base-ref"}):
            return False
        if opts.get("--base-sha") != "${PR_BASE_SHA}" or opts.get("--head-sha") != "HEAD":
            return False
        if "--base-ref" in opts:
            if opts["--base-ref"] != "${BASE_REF}" or env_map.get("BASE_REF") != "${{ github.base_ref }}":
                return False
        return True

    ALLOWED_SUPPLY_CHAIN_JOB_PROPS = {"name", "runs-on", "permissions", "timeout-minutes", "steps"}
    sc_job = jobs_map.get("supply_chain")
    has_rev17_pr_step = False
    if (
        wf_parse_ok
        and isinstance(sc_job, dict)
        and sc_job.get("steps_valid") is True
        and all(step.get("__valid__") is True for step in sc_job.get("steps", []))  # type: ignore[union-attr]
        and isinstance(sc_job.get("props"), set)
        and sc_job["props"].issubset(ALLOWED_SUPPLY_CHAIN_JOB_PROPS)  # type: ignore[union-attr]
    ):
        has_rev17_pr_step = any(_is_valid_rev17_pr_step(step) for step in sc_job.get("steps", []))  # type: ignore[union-attr]
    if not has_rev17_pr_step:
        err(
            "REV-17 PR EXEMPTION GATE VIOLATION: .github/workflows/rust.yml `jobs.supply_chain` "
            "(with zero job `if:`/`defaults:`/`env:`/`continue-on-error`) must run an active, blocking "
            "`if: github.event_name == 'pull_request'` step binding `PR_BASE_SHA: ${{ github.event.pull_request.base.sha }}` "
            "whose sole literal/single-line run command (after optional `set -euo pipefail`) directly invokes "
            "`python3 .github/scripts/check_pr_exemption_diff.py` with unique `--base-sha \"${PR_BASE_SHA}\"` and "
            "`--head-sha \"HEAD\"`, zero `defaults:`/`working-directory:`/`continue-on-error` overrides, and zero shell masking",
            ".github/workflows/rust.yml",
        )

if winapi_violations == 0 and clippy_cfg_path.is_file() and not extra_clippy_cfgs:
    print(
        f"ok   REV-03 winapi-util confinement verified across clippy.toml, Windows CI clippy step, {len(rs_files)} .rs file(s), and {len(cargo_manifests)} Cargo.toml manifest(s)"
    )

sys.exit(1 if errors else 0)
PYEOF
py_rc=$?
set -e
if [[ "$py_rc" -ne 0 ]]; then
  fail=1
fi

# ---------------------------------------------------------------------------
# Phase 7: Offline negative-control cargo-deny fixtures (4-category + stale-exception)
# ---------------------------------------------------------------------------
if [[ "${SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES:-0}" == "1" ]]; then
  echo "info skipping cargo-deny negative-control fixtures (SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1)"
  exit "$fail"
fi

if [[ -z "${MSYSTEM:-}" ]] && command -v cargo-deny >/dev/null 2>&1; then
  CARGO_DENY_BIN="cargo-deny"
  tmpdir=$(mktemp -d)
  tmp_native="$tmpdir"
elif command -v cargo-deny.exe >/dev/null 2>&1 || command -v cargo-deny >/dev/null 2>&1; then
  CARGO_DENY_BIN=$(command -v cargo-deny.exe || command -v cargo-deny)
  mkdir -p target
  tmpdir=$(mktemp -d "$PWD/target/.supply-chain-neg-XXXXXX")
  if command -v wslpath >/dev/null 2>&1; then
    tmp_native=$(wslpath -m "$tmpdir")
  elif command -v cygpath >/dev/null 2>&1; then
    tmp_native=$(cygpath -m "$tmpdir")
  else
    tmp_native="$tmpdir"
  fi
else
  echo "::error::cargo-deny binary not found in PATH"
  exit 1
fi
trap 'rm -rf "$tmpdir"' EXIT

tmp_uri_path="${tmp_native// /%20}"
if [[ "$tmp_uri_path" == /* ]]; then
  tmp_file_uri="file://${tmp_uri_path}"
else
  tmp_file_uri="file:///${tmp_uri_path}"
fi

# Fixture A: 4-category negative control (vulnerability, unsound, copyleft license, wildcard, git source)
mkdir -p "$tmpdir/neg/src"
cat >"$tmpdir/neg/Cargo.toml" <<'EOF'
[package]
name = "neg-control-root"
version = "0.1.0"
edition = "2021"
license = "MPL-2.0"

[dependencies]
prohibited-gpl = "1.0.0"
bytes = "=1.11.0"
tokio = "=1.49.0"
lru = "=0.12.5"
untrusted-git = "*"
EOF
echo "" >"$tmpdir/neg/src/lib.rs"

cat >"$tmpdir/neg/metadata.json" <<EOF
{
  "packages": [
    {
      "name": "neg-control-root",
      "version": "0.1.0",
      "id": "path+${tmp_file_uri}/neg#0.1.0",
      "license": "MPL-2.0",
      "license_file": null,
      "description": null,
      "source": null,
      "dependencies": [
        { "name": "prohibited-gpl", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "^1.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "bytes", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=1.11.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "tokio", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=1.49.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "lru", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=0.12.5", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "untrusted-git", "source": "git+https://example.invalid/evil.git#deadbeef", "req": "*", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null }
      ],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "neg_control_root", "src_path": "${tmp_native}/neg/src/lib.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/Cargo.toml",
      "metadata": null,
      "publish": [],
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "bytes",
      "version": "1.11.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#bytes@1.11.0",
      "license": "MIT",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "bytes", "src_path": "${tmp_native}/neg/bytes.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/bytes/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "prohibited-gpl",
      "version": "1.0.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0",
      "license": "GPL-3.0-only",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "prohibited_gpl", "src_path": "${tmp_native}/neg/prohibited_gpl.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/prohibited_gpl/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "tokio",
      "version": "1.49.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0",
      "license": "MIT",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "tokio", "src_path": "${tmp_native}/neg/tokio.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/tokio/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "lru",
      "version": "0.12.5",
      "id": "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5",
      "license": "MIT",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "lru", "src_path": "${tmp_native}/neg/lru.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/lru/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "untrusted-git",
      "version": "0.1.0",
      "id": "git+https://example.invalid/evil.git#untrusted-git@0.1.0",
      "license": "MIT",
      "license_file": null,
      "description": null,
      "source": "git+https://example.invalid/evil.git#deadbeef",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "untrusted_git", "src_path": "${tmp_native}/neg/untrusted_git.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/neg/untrusted_git/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    }
  ],
  "workspace_members": ["path+${tmp_file_uri}/neg#0.1.0"],
  "workspace_default_members": ["path+${tmp_file_uri}/neg#0.1.0"],
  "resolve": {
    "nodes": [
      {
        "id": "path+${tmp_file_uri}/neg#0.1.0",
        "dependencies": [
          "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0",
          "registry+https://github.com/rust-lang/crates.io-index#bytes@1.11.0",
          "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0",
          "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5",
          "git+https://example.invalid/evil.git#untrusted-git@0.1.0"
        ],
        "deps": [
          { "name": "prohibited_gpl", "pkg": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "bytes", "pkg": "registry+https://github.com/rust-lang/crates.io-index#bytes@1.11.0", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "tokio", "pkg": "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "lru", "pkg": "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "untrusted_git", "pkg": "git+https://example.invalid/evil.git#untrusted-git@0.1.0", "dep_kinds": [{ "kind": null, "target": null }] }
        ],
        "features": []
      },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0", "dependencies": [], "deps": [], "features": [] },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#bytes@1.11.0", "dependencies": [], "deps": [], "features": [] },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0", "dependencies": [], "deps": [], "features": [] },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5", "dependencies": [], "deps": [], "features": [] },
      { "id": "git+https://example.invalid/evil.git#untrusted-git@0.1.0", "dependencies": [], "deps": [], "features": [] }
    ],
    "root": "path+${tmp_file_uri}/neg#0.1.0"
  },
  "target_directory": "${tmp_native}/neg/target",
  "version": 1,
  "workspace_root": "${tmp_native}/neg",
  "metadata": null
}
EOF

set +e
neg_out=$("$CARGO_DENY_BIN" --color never --manifest-path "$tmp_native/neg/Cargo.toml" check --config deny.toml --metadata-path "$tmp_native/neg/metadata.json" --disable-fetch 2>&1)
neg_rc=$?
set -e

if [[ "$neg_rc" -eq 0 ]]; then
  echo "::error::negative-control cargo-deny fixture unexpectedly exited 0"
  echo "$neg_out"
  fail=1
else
  neg_ok=1
  for expected in \
    "advisories FAILED" \
    "bans FAILED" \
    "licenses FAILED" \
    "sources FAILED" \
    "error[vulnerability]" \
    "RUSTSEC-2026-0007" \
    "error[unsound]" \
    "RUSTSEC-2026-0386" \
    "RUSTSEC-2026-0002" \
    "error[rejected]" \
    "GPL-3.0-only" \
    "error[wildcard]" \
    "error[source-not-allowed]" \
    "untrusted-git"; do
    if ! grep -qF "$expected" <<<"$neg_out"; then
      echo "::error::negative-control cargo-deny output missing expected diagnostic marker: ${expected}"
      echo "$neg_out"
      neg_ok=0
      fail=1
    fi
  done
  if [[ "$neg_ok" -eq 1 ]]; then
    echo "ok   negative-control cargo-deny fixture failed all 4 gates with exact diagnostics (exit ${neg_rc}: vulnerability, unsound, GPL license, wildcard, git source)"
  fi
fi

# Fixture B: Unwaived RUSTSEC-2026-0620 negative control (vulnerable curve25519-dalek 5.0.0 MUST fail root deny.toml)
mkdir -p "$tmpdir/dalek500/src"
cat >"$tmpdir/dalek500/Cargo.toml" <<'EOF'
[package]
name = "dalek500-neg-root"
version = "0.1.0"
edition = "2021"
license = "MPL-2.0"

[dependencies]
curve25519-dalek = "=5.0.0"
EOF
echo "" >"$tmpdir/dalek500/src/lib.rs"

cat >"$tmpdir/dalek500/metadata.json" <<EOF
{
  "packages": [
    {
      "name": "dalek500-neg-root",
      "version": "0.1.0",
      "id": "path+${tmp_file_uri}/dalek500#0.1.0",
      "license": "MPL-2.0",
      "license_file": null,
      "description": null,
      "source": null,
      "dependencies": [
        { "name": "curve25519-dalek", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=5.0.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null }
      ],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "dalek500_neg_root", "src_path": "${tmp_native}/dalek500/src/lib.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/dalek500/Cargo.toml",
      "metadata": null,
      "publish": [],
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    },
    {
      "name": "curve25519-dalek",
      "version": "5.0.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#curve25519-dalek@5.0.0",
      "license": "BSD-3-Clause",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "curve25519_dalek", "src_path": "${tmp_native}/dalek500/curve25519_dalek.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/dalek500/curve25519_dalek/Cargo.toml",
      "metadata": null,
      "publish": null,
      "authors": [],
      "categories": [],
      "keywords": [],
      "readme": null,
      "repository": null,
      "homepage": null,
      "documentation": null,
      "edition": "2021",
      "links": null,
      "default_run": null,
      "rust_version": null
    }
  ],
  "workspace_members": ["path+${tmp_file_uri}/dalek500#0.1.0"],
  "workspace_default_members": ["path+${tmp_file_uri}/dalek500#0.1.0"],
  "resolve": {
    "nodes": [
      {
        "id": "path+${tmp_file_uri}/dalek500#0.1.0",
        "dependencies": ["registry+https://github.com/rust-lang/crates.io-index#curve25519-dalek@5.0.0"],
        "deps": [{ "name": "curve25519_dalek", "pkg": "registry+https://github.com/rust-lang/crates.io-index#curve25519-dalek@5.0.0", "dep_kinds": [{ "kind": null, "target": null }] }],
        "features": []
      },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#curve25519-dalek@5.0.0", "dependencies": [], "deps": [], "features": [] }
    ],
    "root": "path+${tmp_file_uri}/dalek500#0.1.0"
  },
  "target_directory": "${tmp_native}/dalek500/target",
  "version": 1,
  "workspace_root": "${tmp_native}/dalek500",
  "metadata": null
}
EOF

set +e
dalek500_out=$("$CARGO_DENY_BIN" --color never --manifest-path "$tmp_native/dalek500/Cargo.toml" check --config deny.toml --metadata-path "$tmp_native/dalek500/metadata.json" --disable-fetch 2>&1)
dalek500_rc=$?
set -e

if [[ "$dalek500_rc" -eq 0 ]]; then
  echo "::error::unwaived RUSTSEC-2026-0620 cargo-deny fixture unexpectedly exited 0 for curve25519-dalek 5.0.0"
  echo "$dalek500_out"
  fail=1
else
  dalek500_ok=1
  for expected in \
    "advisories FAILED" \
    "bans ok" \
    "licenses ok" \
    "sources ok" \
    "error[vulnerability]" \
    "RUSTSEC-2026-0620"; do
    if ! grep -qF "$expected" <<<"$dalek500_out"; then
      echo "::error::unwaived RUSTSEC-2026-0620 cargo-deny output missing expected diagnostic marker: ${expected}"
      echo "$dalek500_out"
      dalek500_ok=0
      fail=1
    fi
  done
  if [[ "$dalek500_ok" -eq 1 ]]; then
    echo "ok   unwaived RUSTSEC-2026-0620 cargo-deny fixture failed specifically on curve25519-dalek 5.0.0 vulnerability (exit ${dalek500_rc})"
  fi
fi

exit "$fail"
