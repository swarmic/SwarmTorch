#!/usr/bin/env bash
# Version-cohort & adapter inventory gate:
# 1. All 5 workspace crates and all standalone `adapters/*` crates share the exact root
#    `[workspace.package].version` (`0.3.0-alpha.17` in Wave 17).
# 2. Every first-party `swarm-torch*` dependency pin uses `workspace = true` or exact `=<version>`.
# 3. Every `adapters/*` crate is `publish = false`, listed in root `workspace.exclude`, and owns
#    its own narrow `adapters/<adapter>/deny.toml` (no shared `adapters/deny.toml`).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

fail=0

ws_version=$(awk '
  /^\[workspace\.package\]/ { in_ws=1; next }
  /^\[/ { in_ws=0 }
  in_ws && /^version[[:space:]]*=/ {
    gsub(/^[^"]*"|".*$/, "")
    print
    exit
  }
' Cargo.toml)

if [[ -z "$ws_version" ]]; then
  echo "::error file=Cargo.toml::could not extract [workspace.package].version"
  exit 1
fi
echo "Workspace cohort version: $ws_version"

if [[ -e adapters/deny.toml ]]; then
  echo "::error file=adapters/deny.toml::deprecated broad shared adapters/deny.toml must not exist; use per-adapter deny.toml"
  fail=1
fi

# Verify root [workspace.dependencies] exact first-party pins
while IFS= read -r line; do
  if ! grep -qF "version = \"=${ws_version}\"" <<<"$line"; then
    echo "::error file=Cargo.toml::workspace first-party pin does not match =${ws_version}: $line"
    fail=1
  fi
done < <(grep -E '^swarm-torch(-[a-z0-9-]+)?[[:space:]]*=' Cargo.toml)

# Verify workspace members
for member in swarm-torch-core swarm-torch-net swarm-torch-runtime swarm-torch-models swarm-torch; do
  manifest="$member/Cargo.toml"
  if [[ ! -f "$manifest" ]]; then
    echo "::error file=$manifest::missing workspace member manifest"
    fail=1
    continue
  fi
  if ! grep -qE '^version\.workspace[[:space:]]*=[[:space:]]*true' "$manifest" \
    && ! grep -qE "^version[[:space:]]*=[[:space:]]*\"${ws_version}\"" "$manifest"; then
    echo "::error file=$manifest::member version does not inherit workspace or match ${ws_version}"
    fail=1
  else
    echo "ok   $manifest matches cohort version ${ws_version}"
  fi
  while IFS= read -r line; do
    if ! grep -qE 'workspace[[:space:]]*=[[:space:]]*true' <<<"$line" \
      && ! grep -qF "version = \"=${ws_version}\"" <<<"$line"; then
      echo "::error file=$manifest::first-party dependency does not use workspace=true or =${ws_version}: $line"
      fail=1
    fi
  done < <(grep -E '^swarm-torch(-[a-z0-9-]+)?[[:space:]]*=' "$manifest" || true)
done

# Verify standalone adapters
adapter_count=0
for manifest in adapters/*/Cargo.toml; do
  adapter_dir="${manifest%/Cargo.toml}"
  adapter_count=$((adapter_count + 1))

  if ! grep -qF "\"${adapter_dir}\"" Cargo.toml; then
    echo "::error file=Cargo.toml::standalone adapter '${adapter_dir}' is missing from workspace.exclude"
    fail=1
  fi

  pkg_version=$(awk '
    /^\[package\]/ { in_pkg=1; next }
    /^\[/ { in_pkg=0 }
    in_pkg && /^version[[:space:]]*=/ {
      gsub(/^[^"]*"|".*$/, "")
      print
      exit
    }
  ' "$manifest")
  if [[ "$pkg_version" != "$ws_version" ]]; then
    echo "::error file=$manifest::adapter version '${pkg_version}' != workspace version '${ws_version}'"
    fail=1
  fi

  if ! awk '
    /^\[package\]/ { in_pkg=1; next }
    /^\[/ { in_pkg=0 }
    in_pkg && /^publish[[:space:]]*=[[:space:]]*false/ { found=1 }
    END { exit(found ? 0 : 1) }
  ' "$manifest"; then
    echo "::error file=$manifest::standalone adapter must set publish = false"
    fail=1
  fi

  if [[ ! -f "${adapter_dir}/deny.toml" ]]; then
    echo "::error file=${adapter_dir}/deny.toml::missing narrow per-adapter deny.toml"
    fail=1
  fi

  while IFS= read -r line; do
    if ! grep -qF "version = \"=${ws_version}\"" <<<"$line"; then
      echo "::error file=$manifest::adapter first-party dependency must pin exact version =${ws_version}: $line"
      fail=1
    fi
  done < <(grep -E '^swarm-torch(-[a-z0-9-]+)?[[:space:]]*=' "$manifest" || true)

  echo "ok   $manifest (${pkg_version}, publish=false, per-adapter deny.toml, exact pins)"
done

if [[ "$adapter_count" -ne 6 ]]; then
  echo "::error::expected 6 standalone adapters under adapters/*, found ${adapter_count}"
  fail=1
fi

exit "$fail"
