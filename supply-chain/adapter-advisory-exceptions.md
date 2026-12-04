# Standalone Adapter Advisory Exception Register

This register governs every RustSec advisory exception across `adapters/*/deny.toml` and
`.github/workflows/rust.yml` (`cargo audit --file adapters/*/Cargo.lock --ignore ...`).

Root `deny.toml` and root `Cargo.lock` maintain **zero** advisory ignores.
`RUSTSEC-2026-0620` (`curve25519-dalek < 5.1.0`) was permanently retired under `ADR-0026` (Option A)
by upgrading `swarm-torch-core` to `ed25519-dalek 3.0.0` with a direct `curve25519-dalek >= 5.1.0, < 6`
floor; `.github/scripts/check-supply-chain-policy.sh` permanently forbids any `RUSTSEC-2026-0620`
ignore or any `curve25519-dalek < 5.1.0` lockfile entry across root and all six standalone adapters.

## Policy

1. `cargo-deny 0.19` `ignore` entries carry `{ id, reason }`; this register supplies the
   required **Owner**, **Affected Profiles & Reachability**, **Expiry / Next Review Target**,
   and **Review Evidence** validated in CI by `.github/scripts/check-supply-chain-policy.sh`.
2. Every per-adapter `deny.toml` enforces `yanked = "deny"`, `unsound = "all"`, and
   `unused-ignored-advisory = "deny"`.
3. Every exception must be re-evaluated at or before its review target and retired immediately
   when upstream SDK dependencies upgrade past the affected range.

## Active Adapter Exceptions

| Advisory ID | Adapter | Crate & Locked Version | Tool Scope | Affected Profiles & Non-Reachability Evidence | Owner | Last Reviewed | Review / Expiry Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `RUSTSEC-2026-0041` | `adapters/swarm-torch-transport-zenoh` | `lz4_flex 0.10.0` (via `zenoh-transport 1.10.2` <- `zenoh 1.10.2`) | `cargo-deny` + `cargo-audit` | Affects LZ4 block decompression only. `adapters/swarm-torch-transport-zenoh/Cargo.toml` disables default features and enables only `transport_tcp` (`transport_compression` is disabled); Zenoh LZ4 decompression is never compiled or invoked. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Zenoh SDK bump) |
| `RUSTSEC-2026-0367` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects `zip` archive extraction (`.npz` / archive unpacking). `adapters/swarm-torch-backends` exclusively loads/saves SwarmTorch `SafeTensorsHeaderV1` payloads and never invokes `zip` extraction APIs; `burn-tch` is never enabled by any adapter feature. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0368` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects `ZipArchive::extract` symlink targets. SwarmTorch uses SafeTensors only and never calls `ZipArchive::extract`; `burn-tch` is inactive. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0369` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects `ZipArchive::extract` / `ZipStreamReader::extract` symlink permissions. SwarmTorch uses SafeTensors only and never invokes zip extraction; `burn-tch` is inactive. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0429` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects `ZipArchive::extract` symlink OOM abort. SwarmTorch uses SafeTensors only and never invokes zip extraction; `burn-tch` is inactive. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0545` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects WinZip AES entry reading in `zip`. SwarmTorch uses SafeTensors only and never opens zip archives; `burn-tch` is inactive. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0546` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) | `cargo-deny` + `cargo-audit` | Affects `ZipArchive::extract` chained symlink escape. SwarmTorch uses SafeTensors only and never calls `ZipArchive::extract`. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle SDK bump) |
| `RUSTSEC-2026-0547` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) | `cargo-deny` + `cargo-audit` | Affects `zip` legacy-zip Shrink/Reduce/Implode decoders (`legacy-zip` disabled and zip extraction unused). SwarmTorch uses SafeTensors only. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle SDK bump) |
| `RUSTSEC-2026-0548` | `adapters/swarm-torch-backends` | `zip 7.4.0` (`candle-core 0.10.2`) & `zip 0.6.6` (inactive `burn-tch 0.21.0`) | `cargo-deny` + `cargo-audit` | Affects `ZipStreamReader` local-vs-central header mismatch. SwarmTorch uses SafeTensors only and never invokes `ZipStreamReader`; `burn-tch` is inactive. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Candle/Burn SDK bump) |
| `RUSTSEC-2026-0403` | `adapters/swarm-torch-backends` | `zstd-safe 5.0.2+zstd.1.5.2` (via inactive optional `burn-tch 0.21.0 -> tch 0.22.0 -> zip 0.6.6 -> zstd 0.11.2`) | `cargo-audit` lockfile-only | `burn-tch` is NOT enabled by default or `--all-features` in `adapters/swarm-torch-backends` (verified absent from `cargo deny --all-features`, so omitted from `adapters/swarm-torch-backends/deny.toml` under `unused-ignored-advisory = "deny"`). Present only as an inactive lockfile entry scanned by `cargo audit --file`. | SwarmTorch maintainers (`swarmic`) | `2026-11-27` | `2027-02-28` (Wave 18 Burn SDK bump) |

## Zero-Exception Adapters

The following four standalone adapters carry **zero** ignored advisories in both `cargo deny` and `cargo audit`:

- `adapters/swarm-torch-runtime-embassy` (`unmaintained = "all"`, `unsound = "all"`, `yanked = "deny"`)
- `adapters/swarm-torch-wasm` (`wasmi 2.0.3`; `unmaintained = "all"`, `unsound = "all"`, `yanked = "deny"`)
- `adapters/swarm-torch-mcp` (`rmcp 3.11.0`; `unsound = "all"`, `yanked = "deny"`; 1 informational `cargo audit` warning for transitive `chrono 0.4.45` `RUSTSEC-2026-0543`)
- `adapters/swarm-torch-transport-iroh` (`iroh 1.4.1`, `url 2.5.9`, deduplicated single `ed25519-dalek 3.0.0` / `curve25519-dalek 5.1.0`; `unsound = "all"`, `yanked = "deny"`; 2 informational `cargo audit` warnings for transitive `chrono 0.4.45` and `paste 1.0.15`)
