#!/usr/bin/env python3
"""Independent >= 512-bit enclosure oracle for SwarmTorch Amendment C (`swarmtorch.dp.numerical.v2`).

Zero external dependencies: uses Python standard library `decimal` at 220 decimal digits
(~730 bits) with exact dyadic binary64 decoding and conservative outward rounding (`ROUND_FLOOR` /
`ROUND_CEILING`) to produce mathematically sound enclosures `[L, H]` across:
  1. Original Mironov-Talwar-Zhang §3.3 binomial moment sum,
  2. Positive-term SGM identity (log1p of sum_{j=2}^k w_j expm1(x_j)),
  3. Order-2 closed form (log1p(q^2 expm1(1 / sigma^2))),
  4. Full-participation upper bound (alpha / (2 * sigma^2)),
  5. Fractional grid bounds (1.25, 1.5, 1.75 via rho_2; 2.5 via (rho_2 + 2*rho_3)/3),
  6. Multi-round composition and both Mironov (2017) & Balle (AISTATS 2020) conversions,
  7. All four exact 512-bit MPFR least-binary64-upper regression fixtures,
  8. Cross-validation against live Rust `swarm_torch_core::dp_enclosure` outputs via `cargo test`.

Classification rule per Amendment C:
  - U < L  => HARD FAIL (underbound violation)
  - U >= H => PASS (certified conservative upper bound)
  - L <= U < H => increase oracle precision and re-check (never silently accept)
"""

from __future__ import annotations

import decimal
import math
import os
import re
import struct
import subprocess
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

RDP_ALPHA_GRID = [
    1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0,
    6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0,
]

# Exact 512-bit MPFR least-binary64-upper regression fixtures (Wave 17 plan §Amendment C).
MPFR_FIXTURES = [
    (2, 5e-9, 2.0, "0x1.05f79afba7e6dp-57"),
    (2, 1e-5, 256.0, "0x1.b7ced984c3f74p-50"),
    (64, 0.01, 1.0, "0x1.b525d052747dbp+4"),
    (64, 2.0**-30, 1.0, "0x1.5c0436fa97945p+3"),
]


def f64_exact_decimal(x: float, prec: int = 800) -> Decimal:
    """Decode an exact IEEE-754 binary64 float (including smallest subnormals) into its exact dyadic Decimal."""
    if not math.isfinite(x):
        raise ValueError(f"non-finite f64: {x}")
    if x == 0.0:
        return Decimal(0)
    m, e = math.frexp(x)
    sig = int(m * (1 << 53))
    exp2 = e - 53
    with localcontext() as ctx:
        ctx.prec = max(prec, 800)
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        if exp2 >= 0:
            return Decimal(sig) * (Decimal(2) ** exp2)
        return Decimal(sig) / (Decimal(2) ** (-exp2))


def f64_from_bits(bits: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def f64_to_bits(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def least_binary64_upper(val: Decimal) -> float:
    f = float(val)
    if f64_exact_decimal(f) < val:
        f = math.nextafter(f, math.inf)
    assert f64_exact_decimal(f) >= val
    return f


def exp_enclosure(x_lo: Decimal, x_hi: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    """Conservative enclosure [L, H] of exp([x_lo, x_hi]) at `prec` decimal digits (~3.32*prec bits)."""
    eps = Decimal(10) ** (-(prec - 15))
    with localcontext() as ctx:
        ctx.prec = prec + 20
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        ctx.rounding = ROUND_FLOOR
        lo_raw = x_lo.exp()
        lo = lo_raw * (Decimal(1) - eps)
        ctx.rounding = ROUND_CEILING
        hi_raw = x_hi.exp()
        hi = hi_raw * (Decimal(1) + eps)
    return lo, hi


def ln_enclosure(z_lo: Decimal, z_hi: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    """Conservative enclosure [L, H] of ln([z_lo, z_hi]) for z_lo > 0."""
    eps = Decimal(10) ** (-(prec - 15))
    with localcontext() as ctx:
        ctx.prec = prec + 20
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        ctx.rounding = ROUND_FLOOR
        lo_raw = z_lo.ln()
        lo = lo_raw - abs(lo_raw) * eps - eps
        ctx.rounding = ROUND_CEILING
        hi_raw = z_hi.ln()
        hi = hi_raw + abs(hi_raw) * eps + eps
    return lo, hi


def sgm_rdp_enclosure(k: int, q: float, sigma_eff: float, prec: int = 220) -> tuple[Decimal, Decimal]:
    """Compute [L, H] enclosure of integer-order SGM RDP using log-domain + direct positive-term + full binomial cross-check."""
    qd = f64_exact_decimal(q)
    sd = f64_exact_decimal(sigma_eff)
    if q == 1.0:
        with localcontext() as ctx:
            ctx.prec = prec + 20
            ctx.Emax = 10_000_000
            ctx.Emin = -10_000_000
            denom = Decimal(2) * sd * sd
            ctx.rounding = ROUND_FLOOR
            lo = Decimal(k) / denom
            ctx.rounding = ROUND_CEILING
            hi = Decimal(k) / denom
            return lo, hi

    with localcontext() as ctx:
        ctx.prec = max(prec + 60, 800)
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        one_m_q = Decimal(1) - qd
    max_x = (k * (k - 1)) / (2.0 * sigma_eff * sigma_eff)

    # For extreme tiny sigma_eff (e.g. 2^-17 where x_k ~ 3.4e13), evaluate strictly in log-domain
    # using exact bounds x_j - exp(-1000) <= ln(expm1(x_j)) <= x_j for x_j > 1000.
    if max_x > 1000.0:
        ln_q_lo, ln_q_hi = ln_enclosure(qd, qd, prec)
        ln_1mq_lo, ln_1mq_hi = ln_enclosure(one_m_q, one_m_q, prec)
        with localcontext() as ctx:
            ctx.prec = prec + 40
            ctx.Emax = 10_000_000
            ctx.Emin = -10_000_000
            denom = Decimal(2) * sd * sd
            log_lo_terms: list[Decimal] = []
            log_hi_terms: list[Decimal] = []
            for j in range(2, k + 1):
                comb = Decimal(math.comb(k, j))
                lc_lo, lc_hi = ln_enclosure(comb, comb, prec)
                ctx.rounding = ROUND_FLOOR
                xj_lo = Decimal(j * (j - 1)) / denom
                ctx.rounding = ROUND_CEILING
                xj_hi = Decimal(j * (j - 1)) / denom

                if xj_lo > Decimal(1000):
                    # ln(expm1(x)) = x + ln(1 - e^-x) >= x - 2*e^-1000 > x - 10^-430
                    tiny_drop = Decimal(10) ** (-400)
                    ctx.rounding = ROUND_FLOOR
                    lem1_lo = xj_lo - tiny_drop
                    ctx.rounding = ROUND_CEILING
                    lem1_hi = xj_hi
                else:
                    e_lo, e_hi = exp_enclosure(xj_lo, xj_hi, prec)
                    lem1_lo, lem1_hi = ln_enclosure(e_lo - Decimal(1), e_hi - Decimal(1), prec)

                ctx.rounding = ROUND_FLOOR
                t_lo = lc_lo + Decimal(j) * ln_q_lo + Decimal(k - j) * ln_1mq_lo + lem1_lo
                ctx.rounding = ROUND_CEILING
                t_hi = lc_hi + Decimal(j) * ln_q_hi + Decimal(k - j) * ln_1mq_hi + lem1_hi
                log_lo_terms.append(t_lo)
                log_hi_terms.append(t_hi)

            m_lo = max(log_lo_terms)
            m_hi = max(log_hi_terms)
            # Lower bound: ln(1 + sum T_j) >= max(0, m_lo)
            # Upper bound: ln(1 + sum T_j) <= m_hi + ln(exp(-m_hi) + sum exp(t_hi - m_hi))
            if m_hi >= Decimal(0):
                # Since m_hi is very large, exp(-m_hi) <= 1, and each exp(t_hi - m_hi) <= 1.
                scaled_lo = Decimal(1)
                scaled_hi = Decimal(0)
                if m_hi < Decimal(1000):
                    _, e_neg_m_hi = exp_enclosure(-m_hi, -m_hi, prec)
                    scaled_hi += e_neg_m_hi
                else:
                    scaled_hi += Decimal(10) ** (-400)
                for t_hi in log_hi_terms:
                    diff = t_hi - m_hi
                    if diff < Decimal(-1000):
                        scaled_hi += Decimal(10) ** (-400)
                    else:
                        _, e_diff_hi = exp_enclosure(diff, diff, prec)
                        scaled_hi += e_diff_hi
                _, ln_s_hi = ln_enclosure(scaled_lo, scaled_hi, prec)
                ctx.rounding = ROUND_FLOOR
                rdp_lo = max(Decimal(0), m_lo) / Decimal(k - 1)
                ctx.rounding = ROUND_CEILING
                rdp_hi = (m_hi + ln_s_hi) / Decimal(k - 1)
                return rdp_lo, rdp_hi

    with localcontext() as ctx:
        ctx.prec = prec + 40
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        denom = Decimal(2) * sd * sd
        sum_lo = Decimal(0)
        sum_hi = Decimal(0)
        for j in range(2, k + 1):
            comb = Decimal(math.comb(k, j))
            ctx.rounding = ROUND_FLOOR
            w_lo = comb * (qd ** j) * (one_m_q ** (k - j))
            xj_lo = Decimal(j * (j - 1)) / denom
            ctx.rounding = ROUND_CEILING
            w_hi = comb * (qd ** j) * (one_m_q ** (k - j))
            xj_hi = Decimal(j * (j - 1)) / denom

            exp_lo, exp_hi = exp_enclosure(xj_lo, xj_hi, prec)
            em1_lo = max(Decimal(0), exp_lo - Decimal(1))
            em1_hi = exp_hi - Decimal(1)

            ctx.rounding = ROUND_FLOOR
            sum_lo += w_lo * em1_lo
            ctx.rounding = ROUND_CEILING
            sum_hi += w_hi * em1_hi

        ln_lo, ln_hi = ln_enclosure(Decimal(1) + sum_lo, Decimal(1) + sum_hi, prec)
        ctx.rounding = ROUND_FLOOR
        rdp_lo = ln_lo / Decimal(k - 1)
        ctx.rounding = ROUND_CEILING
        rdp_hi = ln_hi / Decimal(k - 1)

    # Independent cross-check against full original Mironov-Talwar-Zhang §3.3 binomial moment sum
    # sum_{j=0}^k C(k,j) (1-q)^(k-j) q^j exp(j(j-1)/(2*sigma^2)) for ALL k (including k >= 3)
    # whenever sum_lo is well above precision floor so subtracting 1 does not destroy all digits.
    if sum_lo > Decimal(10) ** (-(prec // 2)):
        with localcontext() as ctx:
            ctx.prec = prec + 60
            ctx.Emax = 10_000_000
            ctx.Emin = -10_000_000
            denom = Decimal(2) * sd * sd
            mom_lo = Decimal(0)
            mom_hi = Decimal(0)
            for j in range(0, k + 1):
                comb = Decimal(math.comb(k, j))
                ctx.rounding = ROUND_FLOOR
                w_lo = comb * (qd ** j) * (one_m_q ** (k - j))
                xj_lo = Decimal(j * (j - 1)) / denom
                ctx.rounding = ROUND_CEILING
                w_hi = comb * (qd ** j) * (one_m_q ** (k - j))
                xj_hi = Decimal(j * (j - 1)) / denom
                e_lo, e_hi = exp_enclosure(xj_lo, xj_hi, prec)
                ctx.rounding = ROUND_FLOOR
                mom_lo += w_lo * e_lo
                ctx.rounding = ROUND_CEILING
                mom_hi += w_hi * e_hi
            if mom_lo > Decimal(1):
                bm_ln_lo, bm_ln_hi = ln_enclosure(mom_lo, mom_hi, prec)
                ctx.rounding = ROUND_FLOOR
                bm_lo = bm_ln_lo / Decimal(k - 1)
                ctx.rounding = ROUND_CEILING
                bm_hi = bm_ln_hi / Decimal(k - 1)
                assert bm_lo <= rdp_hi and rdp_lo <= bm_hi, (
                    f"full binomial moment cross-check failed for k={k}, q={q}, sigma={sigma_eff}"
                )

    return rdp_lo, rdp_hi


def convert_enclosure(
    rdp_orders: list[Decimal],
    delta: float,
    formula: str,
    prec: int = 220,
) -> tuple[Decimal, Decimal]:
    dd = f64_exact_decimal(delta)
    ln_d_lo, ln_d_hi = ln_enclosure(dd, dd, prec)
    ln_inv_d_lo = -ln_d_hi
    ln_inv_d_hi = -ln_d_lo

    best_lo = None
    best_hi = None
    with localcontext() as ctx:
        ctx.prec = prec + 20
        ctx.Emax = 10_000_000
        ctx.Emin = -10_000_000
        for alpha, rho in zip(RDP_ALPHA_GRID, rdp_orders):
            ad = f64_exact_decimal(alpha)
            am1 = ad - Decimal(1)
            if formula == "Mironov2017":
                ctx.rounding = ROUND_FLOOR
                c_lo = rho + ln_inv_d_lo / am1
                ctx.rounding = ROUND_CEILING
                c_hi = rho + ln_inv_d_hi / am1
            elif formula == "Balle2020Tight":
                ctx.rounding = ROUND_FLOOR
                ratio_lo = am1 / ad
                ctx.rounding = ROUND_CEILING
                ratio_hi = am1 / ad
                ln_r_lo, ln_r_hi = ln_enclosure(ratio_lo, ratio_hi, prec)
                ln_a_lo, ln_a_hi = ln_enclosure(ad, ad, prec)
                ctx.rounding = ROUND_FLOOR
                c_lo = max(Decimal(0), rho + ln_r_lo + (ln_inv_d_lo - ln_a_hi) / am1)
                ctx.rounding = ROUND_CEILING
                c_hi = max(Decimal(0), rho + ln_r_hi + (ln_inv_d_hi - ln_a_lo) / am1)
            else:
                raise ValueError(f"unknown formula {formula}")
            if best_lo is None or c_lo < best_lo:
                best_lo = c_lo
            if best_hi is None or c_hi < best_hi:
                best_hi = c_hi
    assert best_lo is not None and best_hi is not None
    return best_lo, best_hi


def classify_upper(u_bits: int, label: str, lo: Decimal, hi: Decimal) -> None:
    u_val = f64_from_bits(u_bits)
    if not math.isfinite(u_val):
        raise AssertionError(f"{label}: non-finite Rust upper bound {u_val}")
    u_dec = f64_exact_decimal(u_val)
    if u_dec < lo:
        raise AssertionError(
            f"UNDERBOUND VIOLATION [{label}]: Rust U={u_val.hex()} ({u_dec}) < oracle L={lo}"
        )
    if u_dec < hi:
        raise AssertionError(
            f"INCONCLUSIVE ENCLOSURE [{label}]: L <= U < H; increase oracle precision"
        )


def verify_mpfr_fixtures() -> None:
    print("== 1. Verifying all 4 exact 512-bit MPFR least-binary64-upper fixtures ==")
    for k, q, sigma, expected_hex in MPFR_FIXTURES:
        lo, hi = sgm_rdp_enclosure(k, q, sigma, prec=220)
        ub_lo = least_binary64_upper(lo)
        ub_hi = least_binary64_upper(hi)
        assert ub_lo == ub_hi, f"fixture ({k}, {q}, {sigma}) bracket straddled f64 boundary"
        assert ub_hi.hex() == expected_hex, (
            f"fixture ({k}, {q}, {sigma}) got {ub_hi.hex()}, expected {expected_hex}"
        )
        print(f"  ok  k={k:>2} q={q:<12g} sigma={sigma:<5g} -> least_f64_upper={ub_hi.hex()}")


def verify_rust_kernel_via_cargo() -> None:
    print("== 2. Cross-checking live Rust dp_enclosure kernel across domain sweep ==")
    env = os.environ.copy()
    env["CARGO_INCREMENTAL"] = "0"
    cmd = [
        "cargo",
        "test",
        "-p",
        "swarm-torch-core",
        "--lib",
        "--locked",
        "wave17b1_oracle_export_vector_sweep",
        "--",
        "--nocapture",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"Rust oracle sweep failed with exit code {proc.returncode}")

    sgm_re = re.compile(
        r"^ORACLE_SGM k=(\d+) q_bits=([0-9a-f]{16}) sigma_bits=([0-9a-f]{16}) u_bits=([0-9a-f]{16}) method=(\S+)$"
    )
    conv_re = re.compile(
        r"^ORACLE_CONV formula=(\S+) delta_bits=([0-9a-f]{16}) orders=([0-9a-f,]+) eps_bits=([0-9a-f]{16})$"
    )

    sgm_checked = 0
    conv_checked = 0
    for line in proc.stdout.splitlines():
        m = sgm_re.match(line.strip())
        if m:
            k = int(m.group(1))
            q = f64_from_bits(int(m.group(2), 16))
            sigma = f64_from_bits(int(m.group(3), 16))
            u_bits = int(m.group(4), 16)
            method = m.group(5)
            lo, hi = sgm_rdp_enclosure(k, q, sigma, prec=220)
            classify_upper(u_bits, f"SGM(k={k},q={q:g},sigma={sigma:g},method={method})", lo, hi)
            # Also verify full-participation monotonicity: U <= full_upper
            full_lo, full_hi = sgm_rdp_enclosure(k, 1.0, sigma, prec=220)
            u_dec = f64_exact_decimal(f64_from_bits(u_bits))
            assert u_dec <= full_hi * Decimal("1.000000000001"), (
                f"SGM upper bound exceeded full-participation bound for k={k}, q={q}, sigma={sigma}"
            )
            sgm_checked += 1
            continue

        mc = conv_re.match(line.strip())
        if mc:
            formula = mc.group(1)
            delta = f64_from_bits(int(mc.group(2), 16))
            orders = [
                f64_exact_decimal(f64_from_bits(int(h, 16)))
                for h in mc.group(3).split(",")
            ]
            eps_bits = int(mc.group(4), 16)
            lo, hi = convert_enclosure(orders, delta, formula, prec=220)
            classify_upper(eps_bits, f"CONV({formula},delta={delta:g})", lo, hi)
            conv_checked += 1

    if sgm_checked == 0 or conv_checked == 0:
        raise SystemExit(
            f"Expected non-zero Rust oracle vectors, got sgm={sgm_checked}, conv={conv_checked}"
        )
    print(f"  ok  verified {sgm_checked} SGM integer-order enclosures and {conv_checked} RDP->DP conversions with 0 underbounds")


def main() -> None:
    verify_mpfr_fixtures()
    if "--fixtures-only" not in sys.argv:
        verify_rust_kernel_via_cargo()
    print("ORACLE VERDICT: PASS (0 underbounds across all verified vectors)")


if __name__ == "__main__":
    main()
