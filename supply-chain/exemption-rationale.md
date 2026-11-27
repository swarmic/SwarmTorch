# Cargo Vet Exemption Rationale Register

This file is the required rationale register for every `[[exemptions.*]]` entry in
`supply-chain/config.toml`.

Policy:

1. Any PR that adds a new `[[exemptions.<crate>]]` entry must update this file.
2. Every exemption entry must include crate + version, criteria, reason for temporary
   exemption, owner, and planned removal phase or review date.
3. Exemptions are temporary controls, not permanent approval. Every entry in
   `supply-chain/config.toml` must be accounted for in this register (enforced in CI by
   `.github/scripts/check-supply-chain-policy.sh`).
4. Never record `cargo-deny`, `cargo-audit`, or `cargo-vet` as passed on a host where those
   binaries were not executed; record CI-only verification status honestly.

## Verification Posture (Wave 17 `17A-5`)

- **Blocking CI enforcement (`.github/workflows/rust.yml`, `supply_chain` job):**
  - Root `cargo deny --all-features --locked check` against root `deny.toml` (`yanked = "deny"`, `unmaintained = "all"`, `unsound = "all"`, `unused-ignored-advisory = "deny"`, `ignore = []`).
  - Per-adapter `cargo deny --manifest-path adapters/<adapter>/Cargo.toml --all-features --locked check --config adapters/<adapter>/deny.toml` across all **6 standalone adapters** (replacing the retired shared `adapters/deny.toml` with zero `unused-ignored-advisory = "allow"` waivers).
  - `cargo audit --db "${RUNNER_TEMP}/rustsec-advisory-db"` across all **7 lockfiles** (root + 6 adapters), with adapter-scoped ignores governed by [supply-chain/adapter-advisory-exceptions.md](adapter-advisory-exceptions.md).
  - `cargo vet --locked` against first-party audits (`supply-chain/audits.toml`) plus committed upstream publisher imports (`supply-chain/imports.lock` from `bytecode-alliance`, `google`, and `mozilla`).
  - `.github/scripts/check-supply-chain-policy.sh` verifying 100% exception/exemption registration parity and running an offline negative-control `cargo deny` check proving vulnerabilities, unsound crates, copyleft licenses, wildcards, and unknown git sources fail the gate.
- **Local Windows build host status (`17A-5`):**
  - `cargo-deny 0.19.0`: Root `--all-features --locked check` and all 6 per-adapter `--all-features --locked check --config adapters/<adapter>/deny.toml` lanes verified locally.
  - `cargo-audit 0.22.1`: Root `Cargo.lock` (`113` crate dependencies, `0` vulnerabilities, `0` warnings) and all 6 adapter lockfiles verified locally against isolated `--db "$env:TEMP\swarmtorch-rustsec-db"`.
  - `cargo-vet 0.10.2`: `cargo vet --locked` exits `0` (`Vetting Succeeded (26 fully audited, 82 exempted)`):
    - **6 first-party audits (`supply-chain/audits.toml`):** `ed25519-dalek 2.1.1`, `fs4 1.1.0`, `getrandom 0.2.17`, `portable-atomic 1.15.0`, `postcard 1.1.3`, `sha2 0.10.9`.
    - **20 crates covered via reviewed upstream imports (`supply-chain/imports.lock` — `bytecode-alliance`, `google`, `mozilla`):** `anes 0.1.6`, `bumpalo 3.19.1`, `cast 0.3.0`, `ciborium 0.2.2`, `ciborium-io 0.2.2`, `ciborium-ll 0.2.2`, `cobs 0.3.0`, `der 0.7.10`, `either 1.15.0`, `embedded-io 0.4.0`, `embedded-io 0.6.1`, `itertools 0.10.5`, `num-traits 0.2.19`, `oorandom 11.1.5`, `pin-project-lite 0.2.16`, `rand_core 0.6.4`, `rustc_version 0.4.1`, `same-file 1.0.6`, `tinytemplate 1.2.1`, `zeroize 1.8.2`.
    - **82 remaining temporary exemptions (`51 safe-to-deploy`, `31 safe-to-run`):** Verified via `cargo tree --workspace --all-features --locked --edges normal,build` that **0** of the `31 safe-to-run` crates appear in normal or build dependency graphs (strictly dev/benchmark-only via `criterion`), while all proc-macros and build-dependencies generating deployed code remain at `safe-to-deploy`.

## Tracked Exemption & Disposition History (`EX-*`)

| ID | Crate(s) | Version(s) | Criteria | Wave 17 (`17A-5`) Disposition & Rationale | Owner | Next Review / Removal Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EX-2026-04-05-01` | `bytes` | `1.11.1` | `safe-to-deploy` | **Wave 17 Reviewed Renewal (`17A-5`):** Added for `RUSTSEC-2026-0007` remediation. Upstream `mozilla`/`google`/`bytecode-alliance` imports were evaluated in `17A-5` and do not yet publish a `safe-to-deploy` audit covering exact patch `1.11.1`; re-verified `0` open advisories via `cargo-deny 0.19.0` + `cargo-audit 0.22.1 --db` and renewed pending upstream delta publication or dedicated unsafe review. | SwarmTorch maintainers (`swarmic`) | `2027-02-28` (Wave 18 `cargo vet regenerate imports` or first-party `bytes` delta review) |
| `EX-2026-04-05-02` | `lru` | `0.12.5` | `safe-to-deploy` | **CLOSED (`W9-02` / `P2-04` / `P2-11`):** Replaced with deterministic safe `BTreeMap` replay store in `swarm-torch-core::replay`. | SwarmTorch maintainers (`swarmic`) | Closed in Wave 9 |
| `EX-2026-04-05-03` | `bincode` | `2.0.0-rc.3` | `safe-to-deploy` | **CLOSED (`W9-05` / `P2-11`):** Removed unused Burn 0.14 workspace dependency. | SwarmTorch maintainers (`swarmic`) | Closed in Wave 9 |
| `EX-2026-11-05-01` | `crossbeam-epoch` | `0.9.21` | `safe-to-run` | **Wave 17 Narrowed & Renewed (`17A-3`/`17A-5`):** Patched for `RUSTSEC-2026-0204`. Confirmed dev/benchmark-only reachability (`criterion -> rayon -> crossbeam-deque`, absent from `--edges normal,build`) and narrowed to `safe-to-run`. Upstream imports do not yet carry an exact `0.9.21` delta; renewed as dev-only `safe-to-run`. | SwarmTorch maintainers (`swarmic`) | `2027-02-28` (Wave 18 `cargo vet regenerate imports`) |
| `EX-2026-11-14-01` | `rustix`, `linux-raw-sys`, `errno`, `bitflags`, `libc` | `1.1.6` / `0.12.1` / `0.3.15` / `2.13.2` / `0.2.191` | `safe-to-deploy` | **Wave 17 Reviewed Renewal (`17A-5`):** Syscall/FFI stack backing audited `fs4 1.1.0` (`ST-05`). Upstream `bytecode-alliance`/`mozilla`/`google` imports were configured in `17A-5`, reducing diff distance (e.g., `errno` delta reduced to 339 LOC) but not yet publishing exact `safe-to-deploy` audits for these latest versions; re-verified `0` open advisories and renewed. | SwarmTorch maintainers (`swarmic`) | `2027-02-28` (Wave 18 `cargo vet regenerate imports` or scoped delta certification) |
| `EX-2026-11-27-01` | `tokio`, `tokio-macros`, `mio`, `socket2`, `syn` | `1.53.3` / `2.7.2` / `1.2.5` / `0.6.5` / `3.0.10` | `safe-to-deploy` | **Wave 17 Reviewed Renewal (`17A-3`/`17A-5`):** Security upgrade (`tokio 1.49.0 -> 1.53.3`, MSRV `1.71`) closing `RUSTSEC-2026-0386` and retiring all root `deny.toml` advisory ignores. Upstream `mozilla`/`google`/`bytecode-alliance` imports do not yet carry exact audits for `tokio 1.53.3` / `syn 3.0.10`; re-verified `0` advisories and renewed. | SwarmTorch maintainers (`swarmic`) | `2027-02-28` (Wave 18 `cargo vet regenerate imports`) |

## Complete Remaining Exemption Roster (`82` Crates in `supply-chain/config.toml`)

Every crate currently exempted in `supply-chain/config.toml` has `0` open RustSec advisories (`cargo-deny 0.19.0` + `cargo-audit 0.22.1`), is owned by `SwarmTorch maintainers (swarmic)`, and is scheduled for re-evaluation at `2027-02-28` (Wave 18 `cargo vet regenerate imports` + targeted delta audits).

### 1. Deployed Runtime, Crypto, Serialization, Regex, Syscall, & Codegen Exemptions (`51` crates, `safe-to-deploy`)

| Group | Crates & Exact Locked Versions | Rationale |
| :--- | :--- | :--- |
| **Serialization & JSON** (`6`) | `itoa` (`1.0.17`), `serde` (`1.0.228`), `serde_core` (`1.0.228`), `serde_derive` (`1.0.228`), `serde_json` (`1.0.149`), `zmij` (`1.0.12`) | Canonical workspace serialization (`serde`/`serde_json`/`postcard`); `serde_derive` generates deployed code so stays `safe-to-deploy`. Awaits upstream `mozilla`/`google`/`bytecode-alliance` delta coverage for latest patch versions. |
| **Cryptography & Key Encoding** (`16`) | `base64ct` (`1.6.0`), `block-buffer` (`0.10.4`), `const-oid` (`0.9.6`), `cpufeatures` (`0.2.17`), `crypto-common` (`0.1.7`), `curve25519-dalek` (`4.1.3`), `curve25519-dalek-derive` (`0.1.1`), `digest` (`0.10.7`), `ed25519` (`2.2.3`), `fiat-crypto` (`0.2.9`), `generic-array` (`0.14.7`), `pkcs8` (`0.10.2`), `signature` (`2.2.0`), `spki` (`0.7.3`), `subtle` (`2.6.1`), `typenum` (`1.19.0`) | Transitive RustCrypto / dalek primitives backing first-party-audited `ed25519-dalek 2.1.1` and `sha2 0.10.9` (`der 0.7.10` and `zeroize 1.8.2` are already fully audited via `imports.lock`). Awaits upstream version coverage or scoped delta review. |
| **Async Runtime & Networking** (`6`) | `bytes` (`1.11.1`), `mio` (`1.2.5`), `socket2` (`0.6.5`), `tokio` (`1.53.3`), `tokio-macros` (`2.7.2`), `wasi` (`0.11.1+wasi-snapshot-preview1`) | Covers `EX-2026-04-05-01` and `EX-2026-11-27-01` plus `wasi` target support for `mio`/`getrandom` (`pin-project-lite 0.2.16` is already fully audited via `google`+`mozilla` imports). |
| **OS Syscalls, FFI, & Atomics** (`9`) | `bitflags` (`2.13.2`), `cfg-if` (`1.0.4`), `critical-section` (`1.2.0`), `errno` (`0.3.15`), `libc` (`0.2.191`), `linux-raw-sys` (`0.12.1`), `rustix` (`1.1.6`), `windows-link` (`0.2.1`), `windows-sys` (`0.61.2`) | Covers `EX-2026-11-14-01` (`fs4 1.1.0` syscall locking) plus `critical-section` (`portable-atomic`), `cfg-if`, and Windows API bindings for `tokio`/`fs4`/`mio`. |
| **Regex Engine (JSON Schema)** (`5`) | `aho-corasick` (`1.1.4`), `memchr` (`2.7.6`), `regex` (`1.12.2`), `regex-automata` (`0.4.13`), `regex-syntax` (`0.8.8`) | Required by `swarm-torch` JSON Schema Draft 2020-12 `pattern` validation (`Decision A7`); linear-time NFA engine avoiding backtracking ReDoS. Awaits upstream delta coverage for exact patch releases. |
| **Proc-Macro, Error, & Build Codegen** (`9`) | `proc-macro2` (`1.0.105`), `quote` (`1.0.43`), `semver` (`1.0.27`), `syn` (`2.0.114`), `syn` (`3.0.10`), `thiserror` (`2.0.17`), `thiserror-impl` (`2.0.17`), `unicode-ident` (`1.0.22`), `version_check` (`0.9.5`) | Build-time proc-macro/codegen dependencies producing deployed code (`serde_derive`, `tokio-macros`, `curve25519-dalek-derive`, `cobs -> thiserror 2.0.17`); intentionally kept at `safe-to-deploy` (`rustc_version 0.4.1` is already audited via `imports.lock`). |

### 2. Dev / Benchmark-Only Exemptions (`31` crates, `safe-to-run`)

Verified absent from `cargo tree --workspace --all-features --locked --edges normal,build`; reachable exclusively through `[dev-dependencies]` (`criterion 0.5.1`).

| Group | Crates & Exact Locked Versions | Rationale |
| :--- | :--- | :--- |
| **Criterion Harness & CLI** (`7`) | `anstyle` (`1.0.13`), `clap` (`4.5.54`), `clap_builder` (`4.5.54`), `clap_lex` (`0.7.6`), `criterion` (`0.5.1`), `criterion-plot` (`0.5.0`), `is-terminal` (`0.4.17`) | Dev/benchmark-only CLI and harness infrastructure; never compiled into shipped library or binary targets. |
| **Benchmark Parallelism** (`5`) | `crossbeam-deque` (`0.8.6`), `crossbeam-epoch` (`0.9.21`), `crossbeam-utils` (`0.8.21`), `rayon` (`1.11.0`), `rayon-core` (`1.13.0`) | Covers `EX-2026-11-05-01`; dev/benchmark-only parallelism for `criterion`. |
| **Benchmark Plotting & Utilities** (`13`) | `autocfg` (`1.5.0`), `crunchy` (`0.2.4`), `half` (`2.7.1`), `hermit-abi` (`0.5.2`), `once_cell` (`1.21.3`), `plotters` (`0.3.7`), `plotters-backend` (`0.3.7`), `plotters-svg` (`0.3.7`), `rustversion` (`1.0.22`), `walkdir` (`2.5.0`), `winapi-util` (`0.1.11`), `zerocopy` (`0.8.33`), `zerocopy-derive` (`0.8.33`) | Dev/benchmark-only SVG report generation and numeric helpers under `criterion` (`cast`, `ciborium*`, `either`, `itertools`, `num-traits`, `oorandom`, `same-file`, `tinytemplate`, `anes`, `bumpalo` are already audited via `imports.lock`). |
| **Wasm Benchmark Target Bindings** (`6`) | `js-sys` (`0.3.83`), `wasm-bindgen` (`0.2.106`), `wasm-bindgen-macro` (`0.2.106`), `wasm-bindgen-macro-support` (`0.2.106`), `wasm-bindgen-shared` (`0.2.106`), `web-sys` (`0.3.83`) | Target-conditional browser bindings pulled only by dev-only `plotters 0.3.7` under `criterion`; never compiled for native or embedded production builds. |
