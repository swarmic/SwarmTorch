# `swarm-torch-runtime-embassy`

Isolated standalone Embassy async runtime adapter for SwarmTorch (`ADR-0002`, `ADR-0003`, Wave `17A-2`).

## Qualified Dependency Graph & Compiler Policy
- **Declared MSRV:** Rust **`1.88`** (`heapless 0.9.4` floor; `embassy-executor 0.10.0` & `embassy-time 0.5.1` use Rust 2024 edition).
- **Qualified Stack:** `embassy-executor 0.10.0`, `embassy-time 0.5.1`, `embassy-time-driver 0.2.2`, optional `embassy-time-queue-utils 0.3.2` + `heapless 0.9.4`.
- **Dependency Direction:** Depends on `swarm-torch-runtime` with `default-features = false`. Root portable crates remain strictly independent of Embassy (preserving uniform workspace Rust `1.85` MSRV per `ADR-0026`).

## Ownership Split
- **This adapter:** `SwarmClock` / `SwarmRuntime` integration, `embassy-executor 0.10` fallible static task admission (`try_spawn_task`, `try_spawn_local_task`), overflow-safe absolute deadlines (`checked_deadline_from`, `saturating_deadline_from`, `try_sleep`), and adapter conformance tests.
- **Firmware / board integration:** Executor platform (`platform-cortex-m`, `platform-riscv32`, etc.), hardware timer driver, `TICK_HZ` feature, timer queue capacity, and `critical-section` implementation.

## Maturity Tier
- `Integration verified` on host (`std-test`) + cross-compilation verified on `thumbv6m-none-eabi` and `thumbv7em-none-eabihf`. Physical board timing, energy, and radio scheduling remain Wave 18 board-profile qualification work.
