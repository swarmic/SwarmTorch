# Cargo Vet Supply Chain

This directory is the `cargo vet` store for this workspace.

## Files

- `config.toml`: vet policy, reviewed upstream imports (`bytecode-alliance`, `google`, `mozilla`), and temporary exemptions.
- `audits.toml`: first-party `safe-to-deploy` audit records.
- `imports.lock`: pinned upstream import audits checked in CI with `cargo vet --locked`.
- `exemption-rationale.md`: mandatory rationale register covering 100% of `[[exemptions.*]]` entries.
- `adapter-advisory-exceptions.md`: validated register covering every adapter-scoped RustSec advisory exception across `adapters/*/deny.toml` and lockfile `cargo audit` lanes.

## CI Enforcement Policy

- `cargo deny --all-features --locked check` (root `deny.toml` + 6 narrow per-adapter `adapters/<adapter>/deny.toml` configs), `cargo audit` (all 7 lockfiles), `cargo vet --locked`, and `.github/scripts/check-supply-chain-policy.sh` (exception parity + offline negative-control `cargo deny` fixture) all run as **blocking** gates in CI (`.github/workflows/rust.yml`).
- CI pins supply-chain tool versions:
  - `cargo-deny` `0.19.0`
  - `cargo-audit` `0.22.1`
  - `cargo-vet` `0.10.2`
- First-party `safe-to-deploy` audits exist in `audits.toml` for:
  - `aes-gcm 0.10.3`
  - `curve25519-dalek 5.1.0`
  - `ed25519-dalek 3.0.0` (plus historical `2.1.1`)
  - `fs4 1.1.0`
  - `getrandom 0.2.17`
  - `hkdf 0.12.4`
  - `portable-atomic 1.15.0`
  - `postcard 1.1.3`
  - `sha2 0.10.9` and `0.11.0`

## Exemption Policy

- Every `[[exemptions.*]]` entry in `config.toml` must include an explicit rationale entry in [`exemption-rationale.md`](exemption-rationale.md) with owner and review target (enforced by `.github/scripts/check-supply-chain-policy.sh` and PR diff checks).

## Local Commands

```bash
cargo deny --all-features --locked check
cargo vet --locked
bash .github/scripts/check-supply-chain-policy.sh
```
