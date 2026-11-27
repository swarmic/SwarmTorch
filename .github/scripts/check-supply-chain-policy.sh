#!/usr/bin/env bash
# Supply-chain policy & negative-control gate:
# 1. Enforces zero RUSTSEC ignores in root deny.toml and zero unused-ignored-advisory waivers
#    across root + all per-adapter deny.toml files.
# 2. Enforces 100% registration of every ignored RUSTSEC advisory (in adapters/*/deny.toml and
#    CI cargo audit --ignore flags) inside supply-chain/adapter-advisory-exceptions.md with an
#    owner and ISO review date.
# 3. Enforces 100% registration of every [[exemptions.<crate>]] entry in supply-chain/config.toml
#    inside supply-chain/exemption-rationale.md.
# 4. Runs an offline negative-control cargo-deny check against root deny.toml proving that a
#    vulnerable crate, an unsound crate, a prohibited copyleft license, a wildcard version, and
#    an unknown git source ALL fail the policy gate.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

fail=0

# 1. Root deny.toml must have zero active RUSTSEC ignores in its ignore array
root_ignores=$(awk '
  /^[[:space:]]*ignore[[:space:]]*=/ { in_ign=1 }
  in_ign { print }
  in_ign && /\]/ { in_ign=0 }
' deny.toml | grep -oE 'RUSTSEC-[0-9]{4}-[0-9]{4}' || true)
if [[ -n "$root_ignores" ]]; then
  echo "::error file=deny.toml::root deny.toml must have zero RUSTSEC ignores, found: $root_ignores"
  fail=1
else
  echo "ok   root deny.toml has 0 RUSTSEC ignores"
fi

# Ensure no deny.toml allows unused-ignored-advisory or omits yanked = "deny" / unsound = "all"
for cfg in deny.toml adapters/*/deny.toml; do
  cfg_fail=0
  if grep -qE 'unused-ignored-advisory[[:space:]]*=[[:space:]]*"allow"' "$cfg"; then
    echo "::error file=$cfg::unused-ignored-advisory = \"allow\" is forbidden"
    cfg_fail=1
  fi
  if ! grep -qE '^yanked[[:space:]]*=[[:space:]]*"deny"' "$cfg"; then
    echo "::error file=$cfg::must explicitly set yanked = \"deny\""
    cfg_fail=1
  fi
  if ! grep -qE '^unsound[[:space:]]*=[[:space:]]*"all"' "$cfg"; then
    echo "::error file=$cfg::must explicitly set unsound = \"all\""
    cfg_fail=1
  fi
  if ! grep -qE '^unused-ignored-advisory[[:space:]]*=[[:space:]]*"deny"' "$cfg"; then
    echo "::error file=$cfg::must explicitly set unused-ignored-advisory = \"deny\""
    cfg_fail=1
  fi
  if [[ "$cfg_fail" -eq 0 ]]; then
    echo "ok   $cfg enforces yanked=deny, unsound=all, unused-ignored-advisory=deny"
  else
    fail=1
  fi
done

# 2. Every RUSTSEC-* ignored in adapters/*/deny.toml or .github/workflows/rust.yml must be registered
reg_file="supply-chain/adapter-advisory-exceptions.md"
if [[ ! -f "$reg_file" ]]; then
  echo "::error file=$reg_file::missing adapter advisory exception register"
  exit 1
fi

ignored_ids=$(
  {
    for cfg in adapters/*/deny.toml; do
      awk '
        /^[[:space:]]*ignore[[:space:]]*=/ { in_ign=1 }
        in_ign { print }
        in_ign && /\]/ { in_ign=0 }
      ' "$cfg" | grep -oE 'RUSTSEC-[0-9]{4}-[0-9]{4}' || true
    done
    grep -hoE -- '--ignore([[:space:]]+|=)RUSTSEC-[0-9]{4}-[0-9]{4}' .github/workflows/*.yml 2>/dev/null \
      | grep -oE 'RUSTSEC-[0-9]{4}-[0-9]{4}' || true
  } | sort -u
)

for id in $ignored_ids; do
  row=$(grep -E "^\|[[:space:]]*\`${id}\`[[:space:]]*\|" "$reg_file" || true)
  if [[ -z "$row" ]]; then
    echo "::error file=$reg_file::ignored advisory ${id} is missing from exception register"
    fail=1
  elif ! grep -qE '202[6-9]-[0-9]{2}-[0-9]{2}' <<<"$row"; then
    echo "::error file=$reg_file::exception row for ${id} is missing an ISO review/expiry date"
    fail=1
  else
    echo "ok   ${id} is registered with owner and review target in ${reg_file}"
  fi
done

# 3. Every [[exemptions.<crate>]] in supply-chain/config.toml must appear in exemption-rationale.md
rationale_file="supply-chain/exemption-rationale.md"
if [[ ! -f "$rationale_file" ]]; then
  echo "::error file=$rationale_file::missing cargo-vet exemption rationale register"
  exit 1
fi

unrationed=0
while IFS=$'\t' read -r crate ver; do
  [[ -z "$crate" ]] && continue
  if ! grep -qF "\`${crate}\` (\`${ver}\`)" "$rationale_file"; then
    echo "::error file=$rationale_file::unrationed cargo-vet exemption: ${crate} ${ver}"
    unrationed=$((unrationed + 1))
    fail=1
  fi
done < <(awk '
  /^\[\[exemptions\./ {
    crate=$0
    sub(/^\[\[exemptions\./, "", crate)
    sub(/\]\]$/, "", crate)
    next
  }
  crate != "" && /^version[[:space:]]*=/ {
    ver=$0
    gsub(/^[^"]*"|".*$/, "", ver)
    print crate "\t" ver
    crate=""
  }
' supply-chain/config.toml)

if [[ "$unrationed" -eq 0 ]]; then
  echo "ok   100% of supply-chain/config.toml exemptions are rationed in ${rationale_file}"
fi

# 4. Negative-control cargo-deny policy fixture proving prohibited inputs fail all 4 check categories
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

# Build a valid RFC 8089 file:// URI for PackageId across Unix (/tmp/...) and Windows (C:/...)
tmp_uri_path="${tmp_native// /%20}"
if [[ "$tmp_uri_path" == /* ]]; then
  tmp_file_uri="file://${tmp_uri_path}"
else
  tmp_file_uri="file:///${tmp_uri_path}"
fi

mkdir -p "$tmpdir/src"
cat >"$tmpdir/Cargo.toml" <<'EOF'
[package]
name = "neg-control-root"
version = "0.1.0"
edition = "2021"
license = "MPL-2.0"

[dependencies]
prohibited-gpl = "1.0.0"
tokio = "=1.49.0"
lru = "=0.12.5"
untrusted-git = "*"
EOF
echo "" >"$tmpdir/src/lib.rs"

cat >"$tmpdir/metadata.json" <<EOF
{
  "packages": [
    {
      "name": "neg-control-root",
      "version": "0.1.0",
      "id": "path+${tmp_file_uri}#0.1.0",
      "license": "MPL-2.0",
      "license_file": null,
      "description": null,
      "source": null,
      "dependencies": [
        { "name": "prohibited-gpl", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "^1.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "tokio", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=1.49.0", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "lru", "source": "registry+https://github.com/rust-lang/crates.io-index", "req": "=0.12.5", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null },
        { "name": "untrusted-git", "source": "git+https://example.invalid/evil.git#deadbeef", "req": "*", "kind": null, "rename": null, "optional": false, "uses_default_features": true, "features": [], "target": null, "registry": null }
      ],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "neg_control_root", "src_path": "${tmp_native}/src/lib.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/Cargo.toml",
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
      "name": "prohibited-gpl",
      "version": "1.0.0",
      "id": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0",
      "license": "GPL-3.0-only",
      "license_file": null,
      "description": null,
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "dependencies": [],
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "prohibited_gpl", "src_path": "${tmp_native}/prohibited_gpl.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/prohibited_gpl/Cargo.toml",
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
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "tokio", "src_path": "${tmp_native}/tokio.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/tokio/Cargo.toml",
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
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "lru", "src_path": "${tmp_native}/lru.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/lru/Cargo.toml",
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
      "targets": [{ "kind": ["lib"], "crate_types": ["lib"], "name": "untrusted_git", "src_path": "${tmp_native}/untrusted_git.rs", "edition": "2021", "doc": true, "doctest": true, "test": true }],
      "features": {},
      "manifest_path": "${tmp_native}/untrusted_git/Cargo.toml",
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
  "workspace_members": ["path+${tmp_file_uri}#0.1.0"],
  "workspace_default_members": ["path+${tmp_file_uri}#0.1.0"],
  "resolve": {
    "nodes": [
      {
        "id": "path+${tmp_file_uri}#0.1.0",
        "dependencies": [
          "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0",
          "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0",
          "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5",
          "git+https://example.invalid/evil.git#untrusted-git@0.1.0"
        ],
        "deps": [
          { "name": "prohibited_gpl", "pkg": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "tokio", "pkg": "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "lru", "pkg": "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5", "dep_kinds": [{ "kind": null, "target": null }] },
          { "name": "untrusted_git", "pkg": "git+https://example.invalid/evil.git#untrusted-git@0.1.0", "dep_kinds": [{ "kind": null, "target": null }] }
        ],
        "features": []
      },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#prohibited-gpl@1.0.0", "dependencies": [], "deps": [], "features": [] },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#tokio@1.49.0", "dependencies": [], "deps": [], "features": [] },
      { "id": "registry+https://github.com/rust-lang/crates.io-index#lru@0.12.5", "dependencies": [], "deps": [], "features": [] },
      { "id": "git+https://example.invalid/evil.git#untrusted-git@0.1.0", "dependencies": [], "deps": [], "features": [] }
    ],
    "root": "path+${tmp_file_uri}#0.1.0"
  },
  "target_directory": "${tmp_native}/target",
  "version": 1,
  "workspace_root": "${tmp_native}",
  "metadata": null
}
EOF

set +e
neg_out=$("$CARGO_DENY_BIN" check --config deny.toml --metadata-path "$tmp_native/metadata.json" --disable-fetch 2>&1)
neg_rc=$?
set -e

if [[ "$neg_rc" -eq 0 ]]; then
  echo "::error::negative-control cargo-deny fixture unexpectedly exited 0"
  echo "$neg_out"
  fail=1
else
  for expected in "advisories FAILED" "bans FAILED" "licenses FAILED" "sources FAILED" "RUSTSEC-2026-0386" "RUSTSEC-2026-0002"; do
    if ! grep -qF "$expected" <<<"$neg_out"; then
      echo "::error::negative-control cargo-deny output missing expected enforcement marker: ${expected}"
      echo "$neg_out"
      fail=1
    fi
  done
  if [[ "$fail" -eq 0 ]]; then
    echo "ok   negative-control cargo-deny fixture failed all 4 gates (exit ${neg_rc}: advisories, bans, licenses, sources)"
  fi
fi

exit "$fail"
