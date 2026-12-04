#!/usr/bin/env bash
# Adversarial self-test suite for .github/scripts/check-supply-chain-policy.sh (`ADR-0026` Option A).
# Exercises permanent zero-affected-Dalek, zero-root-ignore, downstream-floor, scope-binding,
# UTC expiry, build-qualification, and offline cargo-deny negative-control invariants against
# isolated temporary copies of the repository's supply-chain files and manifests.
set -euo pipefail

# Isolate from ambient developer environment variables that could distort policy checks.
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS RUSTC_BOOTSTRAP RUSTUP_TOOLCHAIN RUSTC SWARMTORCH_POLICY_RUSTC_VV || true

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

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
  echo "::error::Python 3.11+ with stdlib tomllib is required by test-supply-chain-policy.sh"
  exit 1
fi

mkdir -p target
TMP_BASE="$(mktemp -d "$REPO_ROOT/target/.supply-chain-selftest-XXXXXX")"
trap 'rm -rf "$TMP_BASE"' EXIT

py_replace() {
  local file_path="$1"
  local old_str="$2"
  local new_str="$3"
  "$PYTHON_BIN" - "$file_path" "$old_str" "$new_str" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
old, new = sys.argv[2], sys.argv[3]
txt = p.read_text(encoding="utf-8")
if old not in txt:
    sys.stderr.write(f"py_replace: pattern not found in {p}: {old!r}\n")
    sys.exit(2)
p.write_text(txt.replace(old, new, 1), encoding="utf-8", newline="\n")
PY
}

seed_sandbox() {
  local dst="$1"
  mkdir -p "$dst/.github/workflows" "$dst/supply-chain" "$dst/swarm-torch-core"
  cp "$REPO_ROOT/Cargo.toml" "$dst/Cargo.toml"
  cp "$REPO_ROOT/swarm-torch-core/Cargo.toml" "$dst/swarm-torch-core/Cargo.toml"
  cp "$REPO_ROOT/deny.toml" "$dst/deny.toml"
  cp "$REPO_ROOT/Cargo.lock" "$dst/Cargo.lock"
  cp "$REPO_ROOT/.github/workflows/rust.yml" "$dst/.github/workflows/rust.yml"
  cp "$REPO_ROOT/supply-chain/adapter-advisory-exceptions.md" "$dst/supply-chain/adapter-advisory-exceptions.md"
  cp "$REPO_ROOT/supply-chain/config.toml" "$dst/supply-chain/config.toml"
  cp "$REPO_ROOT/supply-chain/exemption-rationale.md" "$dst/supply-chain/exemption-rationale.md"
  for adir in "$REPO_ROOT"/adapters/swarm-torch-*; do
    local name
    name="$(basename "$adir")"
    mkdir -p "$dst/adapters/$name"
    cp "$adir/deny.toml" "$dst/adapters/$name/deny.toml"
    cp "$adir/Cargo.lock" "$dst/adapters/$name/Cargo.lock"
  done
}

expect_fail() {
  local label="$1"
  local expected_marker="$2"
  shift 2
  set +e
  local out
  out="$("$@" 2>&1)"
  local rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    echo "::error::adversarial case FAILED (unexpectedly exited 0): ${label}"
    echo "$out"
    exit 1
  fi
  if ! grep -qF "$expected_marker" <<<"$out"; then
    echo "::error::adversarial case '${label}' exited ${rc} but missed expected diagnostic '${expected_marker}'"
    echo "$out"
    exit 1
  fi
  echo "ok   [adversarial] ${label} rejected (exit ${rc}, matched '${expected_marker}')"
}

# Case 1: Positive baseline + real offline cargo-deny 4-category & unwaived RUSTSEC-2026-0620 fixtures
sb_pos="$TMP_BASE/pos"
seed_sandbox "$sb_pos"
if ! pos_out="$(CARGO_TERM_COLOR=always \
  SWARMTORCH_POLICY_ROOT="$sb_pos" \
  SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
  SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=0 \
  bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh" 2>&1)"; then
  echo "::error::Case 1 failed:"
  echo "$pos_out"
  exit 1
fi
for required_ok in \
  "ok   negative-control cargo-deny fixture failed all 4 gates with exact diagnostics" \
  "ok   unwaived RUSTSEC-2026-0620 cargo-deny fixture failed specifically on curve25519-dalek 5.0.0 vulnerability"; do
  if ! grep -qF "$required_ok" <<<"$pos_out"; then
    echo "::error::Case 1 passed but missed required fixture confirmation: ${required_ok}"
    echo "$pos_out"
    exit 1
  fi
done
echo "ok   [adversarial] Case 1: approved baseline (0 root ignores, 0 affected Dalek, full cargo-deny fixtures) passed"

# Case 2: Adapter exception UTC expiry boundary (2027-02-28) -> MUST FAIL at/after expiry
expect_fail "Case 2: adapter exception expiry boundary 2027-02-28T00:00:00Z" "EXPIRED EXCEPTION: RUSTSEC-2026-0041" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2027-02-28T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 3: Unauthorized root ignore (deny.toml & cargo audit), retired RUSTSEC-2026-0620, & cross-scope leakage
sb_root="$TMP_BASE/extra_root"
seed_sandbox "$sb_root"
py_replace "$sb_root/deny.toml" "ignore = []" 'ignore = [{ id = "RUSTSEC-2026-0386", reason = "unauthorized root ignore" }]'
expect_fail "Case 3a: root deny.toml ignore added" "root deny.toml must carry zero advisory ignores" \
  env SWARMTORCH_POLICY_ROOT="$sb_root" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_root_audit="$TMP_BASE/extra_root_audit"
seed_sandbox "$sb_root_audit"
py_replace "$sb_root_audit/.github/workflows/rust.yml" \
  "--file Cargo.lock" \
  "--file Cargo.lock --ignore RUSTSEC-2026-0041"
expect_fail "Case 3b: root cargo-audit ignore added" "root cargo audit invocation must carry zero --ignore flags" \
  env SWARMTORCH_POLICY_ROOT="$sb_root_audit" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_retired="$TMP_BASE/retired_advisory"
seed_sandbox "$sb_retired"
py_replace "$sb_retired/adapters/swarm-torch-transport-zenoh/deny.toml" "ignore = [" \
  $'ignore = [\n    { id = "RUSTSEC-2026-0620", reason = "retired waiver re-introduced" },'
expect_fail "Case 3c: retired RUSTSEC-2026-0620 waiver reintroduced" "RETIRED ADVISORY WAIVER FORBIDDEN" \
  env SWARMTORCH_POLICY_ROOT="$sb_retired" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_cross_scope="$TMP_BASE/cross_scope"
seed_sandbox "$sb_cross_scope"
py_replace "$sb_cross_scope/adapters/swarm-torch-backends/deny.toml" "ignore = [" \
  $'ignore = [\n    { id = "RUSTSEC-2026-0041", reason = "wrong adapter scope" },'
expect_fail "Case 3d: cross-adapter advisory scope leakage" "SCOPE VIOLATION: advisory RUSTSEC-2026-0041 ignored in adapters/swarm-torch-backends/deny.toml" \
  env SWARMTORCH_POLICY_ROOT="$sb_cross_scope" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 4: Affected curve25519-dalek (< 5.1.0 final) reintroduced OR downstream >=5.1.0 floor weakened -> MUST FAIL
sb_dalek500="$TMP_BASE/dalek_500"
seed_sandbox "$sb_dalek500"
cat >>"$sb_dalek500/adapters/swarm-torch-transport-iroh/Cargo.lock" <<'EOF'

[[package]]
name = "curve25519-dalek"
version = "5.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "0000000000000000000000000000000000000000000000000000000000000000"
EOF
expect_fail "Case 4a: affected curve25519-dalek 5.0.0 in iroh" "AFFECTED DALEK FORBIDDEN" \
  env SWARMTORCH_POLICY_ROOT="$sb_dalek500" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_dalek413="$TMP_BASE/dalek_413"
seed_sandbox "$sb_dalek413"
cat >>"$sb_dalek413/Cargo.lock" <<'EOF'

[[package]]
name = "curve25519-dalek"
version = "4.1.3"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "97fb8b7c4503de7d6ae7b42ab72a5a59857b4c937ec27a3d4539dba95b5ab2be"
EOF
expect_fail "Case 4b: affected curve25519-dalek 4.1.3 in root" "AFFECTED DALEK FORBIDDEN" \
  env SWARMTORCH_POLICY_ROOT="$sb_dalek413" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_weak_floor="$TMP_BASE/weak_floor"
seed_sandbox "$sb_weak_floor"
py_replace "$sb_weak_floor/Cargo.toml" 'curve25519-dalek = { version = "5.1.0"' 'curve25519-dalek = { version = "5.0.0"'
expect_fail "Case 4c: weakened downstream curve25519-dalek floor (5.0.0)" "UNSAFE DOWNSTREAM DALEK FLOOR" \
  env SWARMTORCH_POLICY_ROOT="$sb_weak_floor" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_missing_floor="$TMP_BASE/missing_floor"
seed_sandbox "$sb_missing_floor"
py_replace "$sb_missing_floor/swarm-torch-core/Cargo.toml" "curve25519-dalek = { workspace = true }" "# removed"
expect_fail "Case 4d: removed direct curve25519-dalek dep in swarm-torch-core" "MISSING DOWNSTREAM DALEK FLOOR" \
  env SWARMTORCH_POLICY_ROOT="$sb_missing_floor" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 5: Zero-exception adapters (Embassy / Wasm / Mcp / Iroh) ignore rejection incl. quoted audit arg
sb_emb_deny="$TMP_BASE/embassy_deny"
seed_sandbox "$sb_emb_deny"
py_replace "$sb_emb_deny/adapters/swarm-torch-runtime-embassy/deny.toml" \
  "ignore = []" \
  'ignore = [{ id = "RUSTSEC-2026-0041", reason = "should fail in embassy" }]'
expect_fail "Case 5a: ignore injected into Embassy deny.toml" "zero-exception adapter adapters/swarm-torch-runtime-embassy/deny.toml must carry zero advisory ignores" \
  env SWARMTORCH_POLICY_ROOT="$sb_emb_deny" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_emb_audit="$TMP_BASE/embassy_audit"
seed_sandbox "$sb_emb_audit"
py_replace "$sb_emb_audit/.github/workflows/rust.yml" \
  "--file adapters/swarm-torch-runtime-embassy/Cargo.lock" \
  '--file adapters/swarm-torch-runtime-embassy/Cargo.lock --ignore "RUSTSEC-2026-0620"'
expect_fail "Case 5b: quoted ignore injected into Embassy cargo audit" "zero-exception adapter adapters/swarm-torch-runtime-embassy/Cargo.lock cargo audit invocation must carry zero --ignore flags" \
  env SWARMTORCH_POLICY_ROOT="$sb_emb_audit" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 6: Unsupported compiler, env, .cargo/config.toml, & workflow overrides -> MUST FAIL
nightly_vv=$'rustc 1.95.0-nightly (deadbeef0 2026-12-01)\nbinary: rustc\ncommit-hash: deadbeef0\ncommit-date: 2026-12-01\nhost: x86_64-unknown-linux-gnu\nrelease: 1.95.0-nightly\nLLVM version: 20.0.0'
expect_fail "Case 6a: nightly rustc compiler" "UNSUPPORTED COMPILER QUALIFICATION" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_RUSTC_VV="$nightly_vv" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

expect_fail "Case 6b: RUSTC_BOOTSTRAP=1 override" "UNSUPPORTED BUILD OVERRIDE: RUSTC_BOOTSTRAP=" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      RUSTC_BOOTSTRAP=1 \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

expect_fail "Case 6c: RUSTFLAGS='--cfg nightly' override" "UNSUPPORTED BUILD OVERRIDE: environment variable RUSTFLAGS" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      RUSTFLAGS="--cfg nightly" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

encoded_nightly="$(printf -- '--cfg\x1fnightly')"
expect_fail "Case 6d: CARGO_ENCODED_RUSTFLAGS='--cfg\\x1fnightly'" "UNSUPPORTED BUILD OVERRIDE: environment variable CARGO_ENCODED_RUSTFLAGS" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      CARGO_ENCODED_RUSTFLAGS="$encoded_nightly" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

expect_fail "Case 6e: RUSTFLAGS avx512 dalek backend override" "curve25519_dalek_backend=avx512/unstable_avx512" \
  env SWARMTORCH_POLICY_ROOT="$sb_pos" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      RUSTFLAGS='--cfg curve25519_dalek_backend="avx512"' \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_wf_matrix="$TMP_BASE/wf_matrix_nightly"
seed_sandbox "$sb_wf_matrix"
py_replace "$sb_wf_matrix/.github/workflows/rust.yml" 'rust: [stable, "1.85"]' 'rust: [stable, nightly, "1.85"]'
expect_fail "Case 6f: nightly in rust.yml matrix" "UNSUPPORTED CI QUALIFICATION" \
  env SWARMTORCH_POLICY_ROOT="$sb_wf_matrix" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_wf_bootstrap="$TMP_BASE/wf_inline_bootstrap"
seed_sandbox "$sb_wf_bootstrap"
py_replace "$sb_wf_bootstrap/.github/workflows/rust.yml" 'run: cargo fmt --all -- --check' 'run: RUSTC_BOOTSTRAP=1 cargo fmt --all -- --check'
expect_fail "Case 6g: inline RUSTC_BOOTSTRAP=1 in rust.yml" "RUSTC_BOOTSTRAP assignment" \
  env SWARMTORCH_POLICY_ROOT="$sb_wf_bootstrap" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_cargo_arr="$TMP_BASE/cargo_cfg_array"
seed_sandbox "$sb_cargo_arr"
mkdir -p "$sb_cargo_arr/.cargo"
cat >"$sb_cargo_arr/.cargo/config.toml" <<'EOF'
[build]
rustflags = ["--cfg", "nightly"]
EOF
expect_fail "Case 6h: .cargo/config.toml array rustflags --cfg nightly" "UNSUPPORTED BUILD OVERRIDE: .cargo/config.toml [build].rustflags" \
  env SWARMTORCH_POLICY_ROOT="$sb_cargo_arr" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

sb_cargo_env="$TMP_BASE/cargo_cfg_env"
seed_sandbox "$sb_cargo_env"
mkdir -p "$sb_cargo_env/.cargo"
cat >"$sb_cargo_env/.cargo/config.toml" <<'EOF'
[env]
RUSTC_BOOTSTRAP = "1"
EOF
expect_fail "Case 6i: .cargo/config.toml [env] RUSTC_BOOTSTRAP" "UNSUPPORTED BUILD CONFIG: .cargo/config.toml [env].RUSTC_BOOTSTRAP" \
  env SWARMTORCH_POLICY_ROOT="$sb_cargo_env" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 4e (T-Agent HIGH #1): unbounded ">= 5.1.0" without "< 6" -> MUST FAIL
sb_unbounded_floor="$TMP_BASE/unbounded_floor"
seed_sandbox "$sb_unbounded_floor"
py_replace "$sb_unbounded_floor/Cargo.toml" 'curve25519-dalek = { version = "5.1.0"' 'curve25519-dalek = { version = ">= 5.1.0"'
expect_fail "Case 4e: unbounded '>= 5.1.0' downstream Dalek floor" "UNSAFE DOWNSTREAM DALEK FLOOR" \
  env SWARMTORCH_POLICY_ROOT="$sb_unbounded_floor" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 5c (T-Agent HIGH #2A): deleting root cargo audit line MUST FAIL (never masked by echo cargo audit --version)
sb_del_root_audit="$TMP_BASE/del_root_audit"
seed_sandbox "$sb_del_root_audit"
py_replace "$sb_del_root_audit/.github/workflows/rust.yml" \
  $'          cargo audit --db "${RUNNER_TEMP}/rustsec-advisory-db" --file Cargo.lock\n' ""
expect_fail "Case 5c: deleted root cargo audit line" "missing blocking \`cargo audit --file Cargo.lock\`" \
  env SWARMTORCH_POLICY_ROOT="$sb_del_root_audit" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 5d (T-Agent HIGH #2B): double-space, +stable, cargo-audit binary, & bash -c evasion -> MUST FAIL
for variant in \
  'cargo  audit --db "${RUNNER_TEMP}/rustsec-advisory-db" --file Cargo.lock --ignore RUSTSEC-2026-0620' \
  'cargo +stable audit --db "${RUNNER_TEMP}/rustsec-advisory-db" --file Cargo.lock --ignore RUSTSEC-2026-0620' \
  'cargo-audit audit --db "${RUNNER_TEMP}/rustsec-advisory-db" --file Cargo.lock --ignore RUSTSEC-2026-0620' \
  "bash -c 'cargo audit --file Cargo.lock --ignore RUSTSEC-2026-0620'"; do
  sb_evade="$TMP_BASE/evade_$(echo "$variant" | tr -cd '[:alnum:]' | cut -c1-16)"
  seed_sandbox "$sb_evade"
  py_replace "$sb_evade/.github/workflows/rust.yml" \
    'cargo audit --db "${RUNNER_TEMP}/rustsec-advisory-db" --file Cargo.lock' \
    "$variant"
  expect_fail "Case 5d: audit evasion ($variant)" "RETIRED ADVISORY WAIVER FORBIDDEN" \
    env SWARMTORCH_POLICY_ROOT="$sb_evade" \
        SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
        SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
        bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"
done

# Case 5e (T-Agent MEDIUM #3): hidden .cargo/audit.toml ignore -> MUST FAIL
sb_audit_toml="$TMP_BASE/audit_toml"
seed_sandbox "$sb_audit_toml"
mkdir -p "$sb_audit_toml/.cargo"
cat >"$sb_audit_toml/.cargo/audit.toml" <<'EOF'
[advisories]
ignore = ["RUSTSEC-2026-0620"]
EOF
expect_fail "Case 5e: hidden .cargo/audit.toml ignore" "UNAUTHORIZED AUDIT.TOML IGNORE" \
  env SWARMTORCH_POLICY_ROOT="$sb_audit_toml" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 6j (T-Agent MEDIUM #3): escaped avx512 RUSTFLAGS in rust.yml -> MUST FAIL
sb_esc_avx="$TMP_BASE/esc_avx"
seed_sandbox "$sb_esc_avx"
py_replace "$sb_esc_avx/.github/workflows/rust.yml" \
  'run: cargo fmt --all -- --check' \
  'run: RUSTFLAGS="--cfg curve25519_dalek_backend=\"avx512\"" cargo fmt --all -- --check'
expect_fail "Case 6j: escaped avx512 RUSTFLAGS in rust.yml" "avx512 dalek backend override" \
  env SWARMTORCH_POLICY_ROOT="$sb_esc_avx" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 6k (T-Agent MEDIUM #3): .github/workflows/evil.yaml with nightly -> MUST FAIL
sb_yaml="$TMP_BASE/wf_yaml"
seed_sandbox "$sb_yaml"
cat >"$sb_yaml/.github/workflows/evil.yaml" <<'EOF'
name: Evil
on: push
jobs:
  bad:
    runs-on: ubuntu-latest
    steps:
      - uses: dtolnay/rust-toolchain@29eef336d9b2848a0b548edc03f92a220660cdb8
        with:
          toolchain: nightly
EOF
expect_fail "Case 6k: .github/workflows/*.yaml nightly workflow" "UNSUPPORTED CI QUALIFICATION" \
  env SWARMTORCH_POLICY_ROOT="$sb_yaml" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

# Case 6l (T-Agent MEDIUM #3): workspace member swarm-torch-core/.cargo/config.toml -> MUST FAIL
sb_member_cfg="$TMP_BASE/member_cfg"
seed_sandbox "$sb_member_cfg"
mkdir -p "$sb_member_cfg/swarm-torch-core/.cargo"
cat >"$sb_member_cfg/swarm-torch-core/.cargo/config.toml" <<'EOF'
[build]
rustflags = ["--cfg", "nightly"]
EOF
expect_fail "Case 6l: workspace member .cargo/config.toml --cfg nightly" "UNSUPPORTED BUILD OVERRIDE: swarm-torch-core/.cargo/config.toml [build].rustflags" \
  env SWARMTORCH_POLICY_ROOT="$sb_member_cfg" \
      SWARMTORCH_POLICY_NOW_UTC="2026-12-05T00:00:00Z" \
      SWARMTORCH_POLICY_SKIP_CARGO_DENY_FIXTURES=1 \
      bash "$REPO_ROOT/.github/scripts/check-supply-chain-policy.sh"

echo "=== ALL OPTION-A ADVERSARIAL SUPPLY-CHAIN POLICY CASES PASSED ==="
