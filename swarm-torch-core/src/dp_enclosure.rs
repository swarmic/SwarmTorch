//! Software-controlled outward-enclosure `no_std` Differential Privacy accounting kernel
//! (`ADR-0023`, Wave `17B-1`, Amendment C).
//!
//! # Version-Bound Numerical Proof Specification (`swarmtorch.dp.numerical.v2`)
//!
//! ## 1. Central Numerical Invariant
//! For every admitted mechanism descriptor and supported Rényi order $\alpha$ within the frozen
//! 8-dimension domain below:
//!
//! $$\text{mathematical RDP bound} \;\le\; \text{returned RDP upper bound} \;<\; \infty$$
//!
//! and for every multi-step composition and RDP-to-$(\varepsilon, \delta)$-DP conversion:
//!
//! $$r_{t,i}^U = \operatorname{StepUpper}_v(d_t, \alpha_i),\quad C_{t,i}^U = \operatorname{AddUpper}_v(C_{t-1,i}^U, r_{t,i}^U),\quad \varepsilon_t^U = \min_i \operatorname{ConvertUpper}_v(C_{t,i}^U, \delta).$$
//!
//! ## 2. Frozen 8-Dimension Admitted Domain
//! 1. **Rényi orders:** Integer orders $2 \le k \le 64$ (`DP_MIN_INTEGER_RENYI_ORDER_V2..=DP_MAX_INTEGER_RENYI_ORDER_V2`)
//!    enforced **before** any fast path (`q == 1.0`, etc.), plus canonical 16-order grid $\Lambda$
//!    with fractional orders $\alpha \in \{1.25, 1.5, 1.75\}$ bounded via $\rho_\alpha \le \min(\rho_2, \frac{\alpha}{2\sigma_{\mathrm{eff}}^2})$
//!    and $\alpha = 2.5$ bounded via convexity of $K(\alpha) = (\alpha - 1)\rho(\alpha)$:
//!    $\rho_{2.5} \le \min\left(\frac{\rho_2 + 2\rho_3}{3}, \frac{2.5}{2\sigma_{\mathrm{eff}}^2}\right)$.
//! 2. **Subsampling probability $q$:** $q \in [2^{-76}, 1.0]$ (`DP_MIN_SUBSAMPLING_Q_V2..=1.0`),
//!    matching the exact 128-bit Bernoulli sampler `sample_bernoulli_f64_exact_v1`.
//! 3. **Effective noise multiplier $\sigma_{\mathrm{eff}}$:** $\sigma_{\mathrm{eff}} \in [2^{-17}, 2^{24}]$
//!    (`DP_MIN_SIGMA_EFF_V2..=DP_MAX_SIGMA_EFF_V2`), covering discrete-Gaussian scales
//!    $1 \le \sigma_{\mathbb{Z}} \le 2^{24}$ ($B = 2^{16}$) under both `AddRemoveOne` and `ReplaceOne`.
//! 4. **Failure probability $\delta$:** $\delta \in [2^{-100}, 1 - 2^{-53}]$
//!    (`DP_MIN_TARGET_DELTA_V2..=DP_MAX_TARGET_DELTA_V2`).
//! 5. **Charged attempt bound $T_{\max}$:** Up to `DP_MAX_CHARGED_ATTEMPTS_V2` ($2^{32}$) charged
//!    attempts per lineage (counting both committed rounds and crash-abandoned attempts).
//! 6. **Arithmetic / Target / FMA / Subnormal policy:** IEEE-754 binary64 round-to-nearest-ties-to-even
//!    (Rust RFC 3514). Hardware rounding modes are never mutated. Every basic arithmetic operation
//!    passes through a bit-level `next_up_f64`/`next_down_f64` barrier (`to_bits`/`from_bits`),
//!    preventing FMA contraction across interval steps and guaranteeing
//!    $\text{next\_down}(\mathrm{RN}(a \circ b)) \le a \circ b \le \text{next\_up}(\mathrm{RN}(a \circ b))$
//!    across normals, subnormals, power-of-2 boundaries, and overflow. One identical `no_std` kernel
//!    executes in both `std` and `no_std` builds (zero calls to platform `libm`/`std` transcendentals).
//! 7. **Stack & work envelope:** Zero heap allocation (`no_std` without `alloc`), $O(k)$ bounded work
//!    ($k \le 64$, constant stack frame safe for `thumbv6m` Cortex-M0+).
//! 8. **Error taxonomy:** Out-of-domain inputs return [`CryptoError::InvalidPrivacyParameter`];
//!    numerical enclosure overflow returns [`CryptoError::PrivacyNumericalEnclosureFailed`];
//!    budget or $T_{\max}$ exhaustion returns [`CryptoError::PrivacyBudgetExhausted`]; unknown
//!    contract versions return [`CryptoError::UnsupportedPrivacyContractVersion`].
//!
//! ## 3. Transcendental Error Bounds & Domain Partition
//! - **$\operatorname{expm1}(x)$ for $x \in [0, 0.5]$:** 18-term positive Horner series with
//!   certified 260-digit interval reciprocal factorials and explicit geometric remainder
//!   $0 \le R_{18}(x) \le \frac{2 x^{19}}{19!}$.
//! - **$\exp(x)$ for general finite $x$:** Exact Cody-Waite split $x = m\ln 2 + r$ with 2-limb
//!   certified $\ln 2 \in \text{LN2\_HI} + [\text{LN2\_LO\_DOWN}, \text{LN2\_LO\_UP}]$ (20 trailing
//!   zero mantissa bits in `LN2_HI` so $m \cdot \text{LN2\_HI}$ is bit-exact for $|m| \le 2^{20}$),
//!   18-term interval Taylor polynomial on $|r| \le 0.35$, explicit remainder
//!   $|R_{18}(r)| \le \frac{2 |r|^{19}}{19!}$, and bit-exact IEEE-754 $2^m$ scaling.
//! - **$\operatorname{log1p}(y)$ for $y \in [0, 0.5]$:** Monotone substitution
//!   $u = \frac{y}{y+2} \in [0, 0.2]$ and 12-term positive odd-power series
//!   $2\sum_{j=0}^{11} \frac{u^{2j+1}}{2j+1} + R_{11}(u)$ with
//!   $0 \le R_{11}(u) \le \frac{2 u^{25}}{25(1 - u^2)}$.
//! - **$\ln(z)$ for $z > 0$:** Exact subnormal scaling ($2^{54}$), bit-exact decomposition
//!   $z = m \cdot 2^e$ with $m \in [\sqrt{2}/2, \sqrt{2}]$, monotone $u = \frac{m-1}{m+1}$,
//!   12-term interval series + explicit remainder $\pm \frac{2|u|^{25}}{25(1 - u^2)}$, and 2-limb
//!   $e \cdot [\ln 2]_I$.
//! - **$\ln(1 - q)$ for $q \in (0, 0.25]$:** Direct negative positive-term series in
//!   $v = \frac{q}{2 - q} \in (0, 1/7]$, avoiding `1.0 - q` cancellation down to $q = 2^{-76}$.
//! - **SGM domain partition:** Direct positive-term summation when $x_k^U \le 600$ and
//!   $k \ln q \ge -650$; proved scaled log-domain positive-term path otherwise (using exact
//!   $\ln(\operatorname{expm1}(x_j)) < x_j$ for $x_j > 40$ and log-sum-exp shift $-M \le 0$);
//!   and independently proved full-participation upper bound $\frac{k}{2\sigma_{\mathrm{eff}}^2}$.
//! - **Balle et al. (AISTATS 2020 Theorem 20 / arXiv:1905.09982 Theorem 21) constants:**
//!   Precomputed 260-digit certified upper bounds `BALLE_C_ALPHA_UPPER_V2` for all 16 orders in $\Lambda$.

#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::crypto::CryptoError;
use crate::dp::{DpConversionFormulaV1, RDP_ALPHA_GRID_V1, RDP_GRID_LEN};
use crate::num::abs_f64;

/// Version identifier of this outward-enclosure numerical contract (`Wave 17B-1`).
pub const DP_NUMERICAL_CONTRACT_VERSION_V2: &str = "swarmtorch.dp.numerical.v2";

/// Minimum supported integer Rényi order $k = 2$.
pub const DP_MIN_INTEGER_RENYI_ORDER_V2: u32 = 2;

/// Maximum supported integer Rényi order $k = 64$.
pub const DP_MAX_INTEGER_RENYI_ORDER_V2: u32 = 64;

/// Minimum admitted Poisson subsampling probability $q_{\min} = 2^{-76}$
/// (aligned with `sample_bernoulli_f64_exact_v1`, IEEE-754 bits `0x3b30_0000_0000_0000`).
pub const DP_MIN_SUBSAMPLING_Q_V2: f64 = 1.3234889800848443e-23;

/// Maximum admitted Poisson subsampling probability $q_{\max} = 1.0$.
pub const DP_MAX_SUBSAMPLING_Q_V2: f64 = 1.0;

/// Minimum admitted effective noise multiplier $\sigma_{\mathrm{eff},\min} = 2^{-17}$
/// (covers $\sigma_{\mathbb{Z}} = 1, B = 2^{16}$ under both `AddRemoveOne` and `ReplaceOne`,
/// IEEE-754 bits `0x3ee0_0000_0000_0000`).
pub const DP_MIN_SIGMA_EFF_V2: f64 = 7.62939453125e-06;

/// Maximum admitted effective noise multiplier $\sigma_{\mathrm{eff},\max} = 2^{24}$
/// (IEEE-754 bits `0x4170_0000_0000_0000`).
pub const DP_MAX_SIGMA_EFF_V2: f64 = 16_777_216.0;

/// Minimum admitted target failure probability $\delta_{\min} = 2^{-100}$
/// (IEEE-754 bits `0x39b0_0000_0000_0000`).
pub const DP_MIN_TARGET_DELTA_V2: f64 = 7.888609052210118e-31;

/// Maximum admitted target failure probability $\delta_{\max} = 1 - 2^{-53}$
/// (IEEE-754 bits `0x3fef_ffff_ffff_ffff`).
pub const DP_MAX_TARGET_DELTA_V2: f64 = 0.9999999999999999;

/// Maximum charged attempts $T_{\max} = 2^{32}$ per lineage (including crash-abandoned attempts).
pub const DP_MAX_CHARGED_ATTEMPTS_V2: u64 = 1u64 << 32;

/// Certified 2-limb split of $\ln 2$: `LN2_HI` has 20 trailing zero mantissa bits so
/// `m * LN2_HI` is bit-exact for all integer $|m| \le 2^{20}$, and
/// `LN2_HI + LN2_LO_DOWN <= ln(2) <= LN2_HI + LN2_LO_UP` (verified at 260 decimal digits).
const LN2_HI: f64 = 0.6931471803691238; // 0x3fe6_2e42_fee0_0000
const LN2_LO_DOWN: f64 = 1.9082149292705877e-10; // 0x3dea_39ef_3579_3c76
const LN2_LO_UP: f64 = 1.908214929270588e-10; // 0x3dea_39ef_3579_3c77

/// Certified 260-digit interval enclosures `[lo, hi]` for $1/n!$, $n = 1..=19$.
const INV_FACTORIAL_BOUNDS: [(u64, u64); 19] = [
    (0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000), // 1/1!
    (0x3fe0_0000_0000_0000, 0x3fe0_0000_0000_0000), // 1/2!
    (0x3fc5_5555_5555_5555, 0x3fc5_5555_5555_5556), // 1/3!
    (0x3fa5_5555_5555_5555, 0x3fa5_5555_5555_5556), // 1/4!
    (0x3f81_1111_1111_1111, 0x3f81_1111_1111_1112), // 1/5!
    (0x3f56_c16c_16c1_6c16, 0x3f56_c16c_16c1_6c17), // 1/6!
    (0x3f2a_01a0_1a01_a01a, 0x3f2a_01a0_1a01_a01b), // 1/7!
    (0x3efa_01a0_1a01_a01a, 0x3efa_01a0_1a01_a01b), // 1/8!
    (0x3ec7_1de3_a556_c733, 0x3ec7_1de3_a556_c734), // 1/9!
    (0x3e92_7e4f_b778_9f5c, 0x3e92_7e4f_b778_9f5d), // 1/10!
    (0x3e5a_e645_67f5_44e3, 0x3e5a_e645_67f5_44e4), // 1/11!
    (0x3e21_eed8_eff8_d897, 0x3e21_eed8_eff8_d898), // 1/12!
    (0x3de6_1246_13a8_6d09, 0x3de6_1246_13a8_6d0a), // 1/13!
    (0x3da9_3974_a8c0_7c9d, 0x3da9_3974_a8c0_7c9e), // 1/14!
    (0x3d6a_e7f3_e733_b81f, 0x3d6a_e7f3_e733_b820), // 1/15!
    (0x3d2a_e7f3_e733_b81f, 0x3d2a_e7f3_e733_b820), // 1/16!
    (0x3ce9_52c7_7030_ad4a, 0x3ce9_52c7_7030_ad4b), // 1/17!
    (0x3ca6_8278_63b9_7d97, 0x3ca6_8278_63b9_7d98), // 1/18!
    (0x3c62_f49b_4681_4157, 0x3c62_f49b_4681_4158), // 1/19!
];

/// Certified 260-digit interval enclosures `[lo, hi]` for $1/(2j+1)$, $j = 0..=12$.
const INV_ODD_BOUNDS: [(u64, u64); 13] = [
    (0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000), // 1/1
    (0x3fd5_5555_5555_5555, 0x3fd5_5555_5555_5556), // 1/3
    (0x3fc9_9999_9999_9999, 0x3fc9_9999_9999_999a), // 1/5
    (0x3fc2_4924_9249_2492, 0x3fc2_4924_9249_2493), // 1/7
    (0x3fbc_71c7_1c71_c71c, 0x3fbc_71c7_1c71_c71d), // 1/9
    (0x3fb7_45d1_745d_1745, 0x3fb7_45d1_745d_1746), // 1/11
    (0x3fb3_b13b_13b1_3b13, 0x3fb3_b13b_13b1_3b14), // 1/13
    (0x3fb1_1111_1111_1111, 0x3fb1_1111_1111_1112), // 1/15
    (0x3fae_1e1e_1e1e_1e1e, 0x3fae_1e1e_1e1e_1e1f), // 1/17
    (0x3faa_f286_bca1_af28, 0x3faa_f286_bca1_af29), // 1/19
    (0x3fa8_6186_1861_8618, 0x3fa8_6186_1861_8619), // 1/21
    (0x3fa6_42c8_590b_2164, 0x3fa6_42c8_590b_2165), // 1/23
    (0x3fa4_7ae1_47ae_147a, 0x3fa4_7ae1_47ae_147b), // 1/25
];

/// Certified 260-digit least binary64 upper bounds for the Balle et al. (AISTATS 2020
/// Theorem 20 / arXiv:1905.09982 Theorem 21) conversion constants
/// $c_\alpha = \ln\left(\frac{\alpha - 1}{\alpha}\right) - \frac{\ln \alpha}{\alpha - 1}$
/// across [`RDP_ALPHA_GRID_V1`].
pub const BALLE_C_ALPHA_UPPER_V2: [f64; RDP_GRID_LEN] = [
    -2.5020121176909393,  // 1.25 -> 0xc004_041e_eddd_6d22
    -1.9095425048844383,  // 1.5  -> 0xbffe_8d7c_710c_cf30
    -1.5934522443011003,  // 1.75 -> 0xbff9_7ec7_c7d0_2d2c
    -1.3862943611198906,  // 2.0  -> 0xbff6_2e42_fefa_39ef
    -1.121686111682094,   // 2.5  -> 0xbff1_f26d_22e0_d4fb
    -0.9547712524422192,  // 3.0  -> 0xbfee_8d7c_710c_cf30
    -0.7497801928250778,  // 4.0  -> 0xbfe7_fe33_07eb_e9be
    -0.6255030294227348,  // 5.0  -> 0xbfe4_041e_eddd_6d22
    -0.5406734506395656,  // 6.0  -> 0xbfe1_4d32_6889_ff38
    -0.4305944700073563,  // 8.0  -> 0xbfdb_8edc_1ba1_4878
    -0.31291198151581157, // 12.0 -> 0xbfd4_06bf_f9c8_c412
    -0.2493777692868899,  // 16.0 -> 0xbfcf_eb9c_59b7_e357
    -0.18073586791218485, // 24.0 -> 0xbfc7_225a_58f2_d137
    -0.14354663066295856, // 32.0 -> 0xbfc2_5fbc_6a12_feb3
    -0.10341938815331937, // 48.0 -> 0xbfba_79b1_69e4_0ddd
    -0.08176237416432443, // 64.0 -> 0xbfb4_ee61_0314_3f29
];

/// Validate a declared DP numerical contract version identifier (Amendment C Case 12).
#[inline]
pub fn validate_dp_numerical_contract_version_v2(version: &str) -> Result<(), CryptoError> {
    if version == DP_NUMERICAL_CONTRACT_VERSION_V2 {
        Ok(())
    } else {
        Err(CryptoError::UnsupportedPrivacyContractVersion)
    }
}

/// Method used to produce a certified upper RDP bound at a given Rényi order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "alloc", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "alloc", serde(rename_all = "snake_case"))]
pub enum DpBoundMethodV2 {
    /// Exact full-participation Gaussian upper bound ($q = 1.0$): $\alpha / (2\sigma_{\mathrm{eff}}^2)$.
    ExactFullParticipation,
    /// Direct positive-term Mironov–Talwar–Zhang §3.3 SGM outward enclosure.
    DirectPositiveTermOutward,
    /// Scaled log-domain positive-term SGM outward enclosure (large exponent / tiny $q^k$).
    ScaledLogDomainOutward,
    /// Fractional-order monotonicity / convexity outward interpolation from integer grid orders.
    FractionalOrderOutward,
    /// Separately proved conservative full-participation fallback ($\alpha / (2\sigma_{\mathrm{eff}}^2)$).
    ConservativeFullParticipationFallback,
}

/// Certified upper bound and provenance method for one Rényi order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpOrderUpperBoundV2 {
    /// Proven finite upper bound on $\rho_\alpha(q, \sigma_{\mathrm{eff}})$.
    pub upper: f64,
    /// Evaluation path / theorem that produced `upper`.
    pub method: DpBoundMethodV2,
}

/// Certified 16-order Rényi divergence round increment with per-order method tags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpRoundScheduleEnclosureV2 {
    /// Proven finite upper bounds across [`RDP_ALPHA_GRID_V1`].
    pub orders: [f64; RDP_GRID_LEN],
    /// Evaluation method per grid slot.
    pub methods: [DpBoundMethodV2; RDP_GRID_LEN],
    /// Numerical contract version identifier.
    pub contract_version: &'static str,
}

/// Certified outward-enclosure $(\varepsilon, \delta)$-DP conversion output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpApproxConversionV2 {
    /// Proven conservative upper bound on $\varepsilon(\delta)$ (may be `0.0` under Balle 2020).
    pub epsilon_upper: f64,
    /// Optimal order $\alpha^* \in \Lambda$ achieving `epsilon_upper`.
    pub optimal_alpha: f64,
    /// Deterministic grid index in `0..RDP_GRID_LEN` (earliest index wins exact ties).
    pub optimal_order_index: usize,
    /// Numerical contract version identifier.
    pub contract_version: &'static str,
}

/// Bit-level IEEE-754 `next_up` compatible with Rust `1.75` (`no_std`).
///
/// Matches IEEE-754 `nextUp` semantics:
/// - `NaN` -> `NaN`
/// - `+inf` -> `+inf`
/// - `-inf` -> `-f64::MAX`
/// - `+0.0` or `-0.0` -> `+2^-1074` (`f64::from_bits(1)`)
/// - `-2^-1074` -> `+0.0` (canonicalized non-negative zero)
/// - `f64::MAX` -> `+inf`
#[inline]
pub fn next_up_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    // +inf
    if bits == 0x7ff0_0000_0000_0000 {
        return x;
    }
    // +0.0 or -0.0
    if (bits & 0x7fff_ffff_ffff_ffff) == 0 {
        return f64::from_bits(1);
    }
    if (bits >> 63) == 0 {
        // Positive finite
        f64::from_bits(bits + 1)
    } else {
        // Negative finite or -inf
        let next = bits - 1;
        if next == 0x8000_0000_0000_0000 {
            0.0
        } else {
            f64::from_bits(next)
        }
    }
}

/// Bit-level IEEE-754 `next_down` compatible with Rust `1.75` (`no_std`).
#[inline]
pub fn next_down_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let up = next_up_f64(-x);
    let res = -up;
    if res == 0.0 {
        0.0
    } else {
        res
    }
}

/// Software-controlled outward-rounded addition upper bound: `add_up_f64(a, b) >= a + b`.
#[inline]
pub fn add_up_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    if a == 0.0 {
        return if b == 0.0 { 0.0 } else { b };
    }
    if b == 0.0 {
        return a;
    }
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    next_up_f64(sum)
}

/// Software-controlled outward-rounded addition lower bound: `add_down_f64(a, b) <= a + b`.
#[inline]
pub fn add_down_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    if a == 0.0 {
        return if b == 0.0 { 0.0 } else { b };
    }
    if b == 0.0 {
        return a;
    }
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    next_down_f64(sum)
}

/// Software-controlled outward-rounded subtraction upper bound: `sub_up_f64(a, b) >= a - b`.
#[inline]
pub fn sub_up_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a - b;
    }
    if b == 0.0 {
        return if a == 0.0 { 0.0 } else { a };
    }
    if a == b {
        return 0.0;
    }
    let diff = a - b;
    if !diff.is_finite() {
        return diff;
    }
    next_up_f64(diff)
}

/// Software-controlled outward-rounded subtraction lower bound: `sub_down_f64(a, b) <= a - b`.
#[inline]
pub fn sub_down_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a - b;
    }
    if b == 0.0 {
        return if a == 0.0 { 0.0 } else { a };
    }
    if a == b {
        return 0.0;
    }
    let diff = a - b;
    if !diff.is_finite() {
        return diff;
    }
    next_down_f64(diff)
}

/// Software-controlled outward-rounded multiplication upper bound: `mul_up_f64(a, b) >= a * b`.
#[inline]
pub fn mul_up_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if a == 1.0 {
        return b;
    }
    if b == 1.0 {
        return a;
    }
    let prod = a * b;
    if !prod.is_finite() {
        return prod;
    }
    next_up_f64(prod)
}

/// Software-controlled outward-rounded multiplication lower bound: `mul_down_f64(a, b) <= a * b`.
#[inline]
pub fn mul_down_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if a == 1.0 {
        return b;
    }
    if b == 1.0 {
        return a;
    }
    let prod = a * b;
    if !prod.is_finite() {
        return prod;
    }
    next_down_f64(prod)
}

/// Software-controlled outward-rounded division upper bound: `div_up_f64(a, b) >= a / b` (`b != 0`).
#[inline]
pub fn div_up_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a / b;
    }
    if a == 0.0 && b != 0.0 {
        return 0.0;
    }
    if b == 1.0 {
        return a;
    }
    let quot = a / b;
    if !quot.is_finite() {
        return quot;
    }
    next_up_f64(quot)
}

/// Software-controlled outward-rounded division lower bound: `div_down_f64(a, b) <= a / b` (`b != 0`).
#[inline]
pub fn div_down_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a / b;
    }
    if a == 0.0 && b != 0.0 {
        return 0.0;
    }
    if b == 1.0 {
        return a;
    }
    let quot = a / b;
    if !quot.is_finite() {
        return quot;
    }
    next_down_f64(quot)
}

/// Closed outward-rounded IEEE-754 binary64 interval `[lo, hi]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervalF64 {
    /// Certified lower bound.
    pub lo: f64,
    /// Certified upper bound.
    pub hi: f64,
}

impl IntervalF64 {
    /// Degenerate exact binary64 point interval `[x, x]`.
    #[inline]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Construct from explicit `(lo, hi)` bounds.
    #[inline]
    pub const fn from_bounds(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }

    /// Exact interval enclosure of any `u64` integer (handles values $> 2^{53}$ such as $\binom{64}{32}$).
    #[inline]
    pub fn from_u64(v: u64) -> Self {
        let f = v as f64;
        if v <= (1u64 << 53) {
            return Self::point(f);
        }
        // `v as f64` rounds to nearest binary64; exact integer differs by <= 0.5 ULP < 1 ULP.
        let lo = next_down_f64(f);
        let hi = next_up_f64(f);
        Self { lo, hi }
    }

    /// True iff both endpoints are finite and `lo <= hi`.
    #[inline]
    pub fn is_finite_valid(&self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }

    /// Outward interval negation `[-hi, -lo]`.
    #[inline]
    pub fn neg_outward(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    /// Outward interval addition.
    #[inline]
    pub fn add_outward(self, rhs: Self) -> Self {
        Self {
            lo: add_down_f64(self.lo, rhs.lo),
            hi: add_up_f64(self.hi, rhs.hi),
        }
    }

    /// Outward interval subtraction.
    #[inline]
    pub fn sub_outward(self, rhs: Self) -> Self {
        Self {
            lo: sub_down_f64(self.lo, rhs.hi),
            hi: sub_up_f64(self.hi, rhs.lo),
        }
    }

    /// Outward interval multiplication (handles arbitrary endpoint signs).
    #[inline]
    pub fn mul_outward(self, rhs: Self) -> Self {
        let p00_d = mul_down_f64(self.lo, rhs.lo);
        let p01_d = mul_down_f64(self.lo, rhs.hi);
        let p10_d = mul_down_f64(self.hi, rhs.lo);
        let p11_d = mul_down_f64(self.hi, rhs.hi);

        let p00_u = mul_up_f64(self.lo, rhs.lo);
        let p01_u = mul_up_f64(self.lo, rhs.hi);
        let p10_u = mul_up_f64(self.hi, rhs.lo);
        let p11_u = mul_up_f64(self.hi, rhs.hi);

        let lo = min4_f64(p00_d, p01_d, p10_d, p11_d);
        let hi = max4_f64(p00_u, p01_u, p10_u, p11_u);
        Self { lo, hi }
    }

    /// Outward interval division requiring strictly positive denominator `rhs.lo > 0.0`.
    #[inline]
    pub fn div_positive(self, rhs: Self) -> Result<Self, CryptoError> {
        if !self.is_finite_valid() || !rhs.is_finite_valid() || rhs.lo <= 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let q00_d = div_down_f64(self.lo, rhs.lo);
        let q01_d = div_down_f64(self.lo, rhs.hi);
        let q10_d = div_down_f64(self.hi, rhs.lo);
        let q11_d = div_down_f64(self.hi, rhs.hi);

        let q00_u = div_up_f64(self.lo, rhs.lo);
        let q01_u = div_up_f64(self.lo, rhs.hi);
        let q10_u = div_up_f64(self.hi, rhs.lo);
        let q11_u = div_up_f64(self.hi, rhs.hi);

        let res = Self {
            lo: min4_f64(q00_d, q01_d, q10_d, q11_d),
            hi: max4_f64(q00_u, q01_u, q10_u, q11_u),
        };
        if !res.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        Ok(res)
    }

    /// Outward non-negative integer power `self^exp` for `self.lo >= 0.0`.
    #[inline]
    pub fn pow_u32_nonneg(self, mut exp: u32) -> Result<Self, CryptoError> {
        if !self.is_finite_valid() || self.lo < 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let mut base = self;
        let mut acc = Self::point(1.0);
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = acc.mul_outward(base);
                if acc.lo < 0.0 {
                    acc.lo = 0.0;
                }
                if !acc.is_finite_valid() {
                    return Err(CryptoError::PrivacyNumericalEnclosureFailed);
                }
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul_outward(base);
                if base.lo < 0.0 {
                    base.lo = 0.0;
                }
                if !base.is_finite_valid() {
                    return Err(CryptoError::PrivacyNumericalEnclosureFailed);
                }
            }
        }
        Ok(acc)
    }
}

#[inline]
fn min4_f64(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() || d.is_nan() {
        return f64::NAN;
    }
    let m1 = if a <= b { a } else { b };
    let m2 = if c <= d { c } else { d };
    if m1 <= m2 {
        m1
    } else {
        m2
    }
}

#[inline]
fn max4_f64(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() || d.is_nan() {
        return f64::NAN;
    }
    let m1 = if a >= b { a } else { b };
    let m2 = if c >= d { c } else { d };
    if m1 >= m2 {
        m1
    } else {
        m2
    }
}

/// Exact integer binomial coefficient $\binom{k}{j}$ for $0 \le j \le k \le 64$.
///
/// Computed in exact `u128` arithmetic without float rounding; the maximum value
/// $\binom{64}{32} = 1{,}832{,}624{,}140{,}942{,}590{,}534 < 2^{61}$ fits cleanly in `u64`.
pub fn exact_binomial_u64(k: u32, j: u32) -> Result<u64, CryptoError> {
    if k > DP_MAX_INTEGER_RENYI_ORDER_V2 || j > k {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let j_sym = if j > k - j { k - j } else { j };
    let mut acc: u128 = 1;
    for i in 1..=j_sym {
        let num = (k - j_sym + i) as u128;
        let den = i as u128;
        acc = acc
            .checked_mul(num)
            .ok_or(CryptoError::PrivacyNumericalEnclosureFailed)?;
        acc /= den;
    }
    u64::try_from(acc).map_err(|_| CryptoError::PrivacyNumericalEnclosureFailed)
}

/// Multiply a non-negative interval by exact $2^m$ (`m` in `[-1075, 1024]`) with outward rounding
/// when subnormal scaling is required.
fn scale_by_pow2_nonneg(val: IntervalF64, m: i32) -> Result<IntervalF64, CryptoError> {
    if !val.is_finite_valid() || val.lo < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if m == 0 {
        return Ok(val);
    }
    if m >= 1024 {
        let s1 = IntervalF64::point(f64::from_bits(((512i64 + 1023) as u64) << 52));
        let rem = m - 512;
        if rem >= 1024 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let s2 = IntervalF64::point(f64::from_bits((((rem as i64) + 1023) as u64) << 52));
        let out = val.mul_outward(s1).mul_outward(s2);
        if !out.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(out);
    }
    if m <= -1022 {
        let s1 = IntervalF64::point(f64::from_bits(((-1022i64 + 1023) as u64) << 52));
        let rem = m + 1022;
        if rem < -1022 {
            // 2^m < 2^-2044; for val.hi <= 2.0, product lies strictly in [0, 2^-1074].
            if val.hi <= 2.0 {
                return Ok(IntervalF64::from_bounds(0.0, f64::from_bits(1)));
            }
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let s2 = IntervalF64::point(f64::from_bits((((rem as i64) + 1023) as u64) << 52));
        let mut out = val.mul_outward(s1).mul_outward(s2);
        if out.lo < 0.0 {
            out.lo = 0.0;
        }
        if !out.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(out);
    }
    let scale = IntervalF64::point(f64::from_bits((((m as i64) + 1023) as u64) << 52));
    let mut out = val.mul_outward(scale);
    if out.lo < 0.0 {
        out.lo = 0.0;
    }
    if !out.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(out)
}

/// Proved interval enclosure of $\exp(x)$ at a single exact `f64` point `x`.
fn exp_point_interval(x: f64) -> Result<IntervalF64, CryptoError> {
    if !x.is_finite() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if x == 0.0 {
        return Ok(IntervalF64::point(1.0));
    }
    if x >= 709.782_712_893_384 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if x <= -745.2 {
        // 0 < exp(-745.2) < 2^-1075 < 2^-1074 = f64::from_bits(1).
        return Ok(IntervalF64::from_bounds(0.0, f64::from_bits(1)));
    }

    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let m_i64 = if x >= 0.0 {
        (x * INV_LN2 + 0.5) as i64
    } else {
        (x * INV_LN2 - 0.5) as i64
    };
    let m = m_i64 as i32;
    let m_f = m_i64 as f64;

    // `m_f * LN2_HI` is bit-exact because |m| <= 1076 < 2^20 and LN2_HI has 20 trailing zero bits.
    let m_ln2_hi = IntervalF64::point(m_f * LN2_HI);
    let m_ln2_lo =
        IntervalF64::point(m_f).mul_outward(IntervalF64::from_bounds(LN2_LO_DOWN, LN2_LO_UP));
    let r = IntervalF64::point(x)
        .sub_outward(m_ln2_hi)
        .sub_outward(m_ln2_lo);

    // Horner evaluation of sum_{n=0}^{18} r^n / n! in IntervalF64.
    let mut poly = IntervalF64::from_bounds(
        f64::from_bits(INV_FACTORIAL_BOUNDS[17].0),
        f64::from_bits(INV_FACTORIAL_BOUNDS[17].1),
    );
    let mut n = 17usize;
    while n >= 1 {
        let coeff = IntervalF64::from_bounds(
            f64::from_bits(INV_FACTORIAL_BOUNDS[n - 1].0),
            f64::from_bits(INV_FACTORIAL_BOUNDS[n - 1].1),
        );
        poly = poly.mul_outward(r).add_outward(coeff);
        n -= 1;
    }
    poly = poly.mul_outward(r).add_outward(IntervalF64::point(1.0));

    // Exact remainder bound: |R_18(r)| <= 2 * |r|^19 / 19! for |r| <= 0.5 (since 1 / (1 - |r|/20) < 2).
    let r_abs_max = {
        let a = abs_f64(r.lo);
        let b = abs_f64(r.hi);
        if a >= b {
            a
        } else {
            b
        }
    };
    let r19_hi = IntervalF64::point(r_abs_max).pow_u32_nonneg(19)?.hi;
    let inv19_hi = f64::from_bits(INV_FACTORIAL_BOUNDS[18].1);
    let rem_hi = mul_up_f64(2.0, mul_up_f64(r19_hi, inv19_hi));

    let mut exp_r =
        IntervalF64::from_bounds(sub_down_f64(poly.lo, rem_hi), add_up_f64(poly.hi, rem_hi));
    if exp_r.lo < 0.0 {
        exp_r.lo = 0.0;
    }
    scale_by_pow2_nonneg(exp_r, m)
}

/// Proved interval enclosure of $\exp(x)$ for any finite interval `x`.
pub fn exp_interval(x: IntervalF64) -> Result<IntervalF64, CryptoError> {
    if !x.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    let lo_iv = exp_point_interval(x.lo)?;
    let hi_iv = if x.hi == x.lo {
        lo_iv
    } else {
        exp_point_interval(x.hi)?
    };
    let res = IntervalF64::from_bounds(lo_iv.lo, hi_iv.hi);
    if !res.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(res)
}

/// Proved interval enclosure of $\operatorname{expm1}(x) = e^x - 1$ for non-negative `x` (`x.lo >= 0.0`).
pub fn expm1_nonneg_interval(x: IntervalF64) -> Result<IntervalF64, CryptoError> {
    if !x.is_finite_valid() || x.lo < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if x.hi == 0.0 {
        return Ok(IntervalF64::point(0.0));
    }
    if x.hi <= 0.5 {
        // Positive-term Horner evaluation of sum_{n=1}^{18} x^n / n! (zero cancellation).
        let mut poly = IntervalF64::from_bounds(
            f64::from_bits(INV_FACTORIAL_BOUNDS[17].0),
            f64::from_bits(INV_FACTORIAL_BOUNDS[17].1),
        );
        let mut n = 17usize;
        while n >= 1 {
            let coeff = IntervalF64::from_bounds(
                f64::from_bits(INV_FACTORIAL_BOUNDS[n - 1].0),
                f64::from_bits(INV_FACTORIAL_BOUNDS[n - 1].1),
            );
            poly = poly.mul_outward(x).add_outward(coeff);
            n -= 1;
        }
        let main = poly.mul_outward(x);
        // Remainder: 0 <= R_18(x) <= 2 * x^19 / 19! for x in [0, 0.5].
        let x19_hi = IntervalF64::point(x.hi).pow_u32_nonneg(19)?.hi;
        let inv19_hi = f64::from_bits(INV_FACTORIAL_BOUNDS[18].1);
        let rem_hi = mul_up_f64(2.0, mul_up_f64(x19_hi, inv19_hi));
        let lo = if main.lo < 0.0 { 0.0 } else { main.lo };
        let hi = add_up_f64(main.hi, rem_hi);
        let out = IntervalF64::from_bounds(lo, hi);
        if !out.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(out);
    }

    let exp_x = exp_interval(x)?;
    let mut out = exp_x.sub_outward(IntervalF64::point(1.0));
    if out.lo < 0.0 {
        out.lo = 0.0;
    }
    if !out.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(out)
}

/// Proved interval enclosure of $\ln(z)$ at a single exact positive `f64` point `z > 0.0`.
fn ln_point_interval(z: f64) -> Result<IntervalF64, CryptoError> {
    if !z.is_finite() || z <= 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if z == 1.0 {
        return Ok(IntervalF64::point(0.0));
    }

    // Exact subnormal normalization by 2^54.
    let (z_norm, exp_offset) = if z < f64::MIN_POSITIVE {
        (z * f64::from_bits(0x4350_0000_0000_0000), -54i64)
    } else {
        (z, 0i64)
    };

    let bits = z_norm.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i64 - 1023 + exp_offset;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000;
    let mut m = f64::from_bits(mant_bits); // exact in [1.0, 2.0)

    if m > core::f64::consts::SQRT_2 {
        m *= 0.5; // exact power-of-two exponent decrement
        exp += 1;
    }

    // u = (m - 1) / (m + 1), monotone in m, |u| <= (sqrt(2) - 1)/(sqrt(2) + 1) < 0.1716.
    let num = IntervalF64::point(m).sub_outward(IntervalF64::point(1.0));
    let den = IntervalF64::point(m).add_outward(IntervalF64::point(1.0));
    let u = num.div_positive(den)?;
    let u2 = u.mul_outward(u);

    // 12-term odd-power Horner series: 2 * u * sum_{j=0}^{11} u^(2j) / (2j + 1).
    let mut series = IntervalF64::from_bounds(
        f64::from_bits(INV_ODD_BOUNDS[11].0),
        f64::from_bits(INV_ODD_BOUNDS[11].1),
    );
    let mut j = 11usize;
    while j >= 1 {
        let coeff = IntervalF64::from_bounds(
            f64::from_bits(INV_ODD_BOUNDS[j - 1].0),
            f64::from_bits(INV_ODD_BOUNDS[j - 1].1),
        );
        series = series.mul_outward(u2).add_outward(coeff);
        j -= 1;
    }
    let ln_m_main = IntervalF64::point(2.0).mul_outward(u).mul_outward(series);

    // Exact tail bound: |R_11(u)| <= 2 * |u|^25 / (25 * (1 - u^2)).
    let u_abs_max = {
        let a = abs_f64(u.lo);
        let b = abs_f64(u.hi);
        if a >= b {
            a
        } else {
            b
        }
    };
    let u25_hi = IntervalF64::point(u_abs_max).pow_u32_nonneg(25)?.hi;
    let one_minus_u2_lo = sub_down_f64(1.0, mul_up_f64(u_abs_max, u_abs_max));
    if one_minus_u2_lo <= 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    let inv25_hi = f64::from_bits(INV_ODD_BOUNDS[12].1);
    let rem_hi = div_up_f64(
        mul_up_f64(2.0, mul_up_f64(u25_hi, inv25_hi)),
        one_minus_u2_lo,
    );

    let ln_m = IntervalF64::from_bounds(
        sub_down_f64(ln_m_main.lo, rem_hi),
        add_up_f64(ln_m_main.hi, rem_hi),
    );

    // Add exp * ln(2) using exact 2-limb split (`exp * LN2_HI` is bit-exact for |exp| <= 1075).
    let exp_f = exp as f64;
    let exp_ln2_hi = IntervalF64::point(exp_f * LN2_HI);
    let exp_ln2_lo =
        IntervalF64::point(exp_f).mul_outward(IntervalF64::from_bounds(LN2_LO_DOWN, LN2_LO_UP));
    let out = exp_ln2_hi.add_outward(exp_ln2_lo).add_outward(ln_m);
    if !out.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(out)
}

/// Proved interval enclosure of $\ln(z)$ for strictly positive `z` (`z.lo > 0.0`).
pub fn ln_positive_interval(z: IntervalF64) -> Result<IntervalF64, CryptoError> {
    if !z.is_finite_valid() || z.lo <= 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    let lo_iv = ln_point_interval(z.lo)?;
    let hi_iv = if z.hi == z.lo {
        lo_iv
    } else {
        ln_point_interval(z.hi)?
    };
    let out = IntervalF64::from_bounds(lo_iv.lo, hi_iv.hi);
    if !out.is_finite_valid() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(out)
}

/// Proved interval enclosure of $\operatorname{log1p}(y) = \ln(1 + y)$ for non-negative `y` (`y.lo >= 0.0`).
pub fn log1p_nonneg_interval(y: IntervalF64) -> Result<IntervalF64, CryptoError> {
    if !y.is_finite_valid() || y.lo < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    if y.hi == 0.0 {
        return Ok(IntervalF64::point(0.0));
    }
    if y.hi <= 0.5 {
        // u = y / (y + 2) is strictly increasing on y >= 0, u in [0, 0.2].
        let u_lo = div_down_f64(y.lo, add_up_f64(y.lo, 2.0));
        let u_hi = div_up_f64(y.hi, add_down_f64(y.hi, 2.0));
        let u = IntervalF64::from_bounds(if u_lo < 0.0 { 0.0 } else { u_lo }, u_hi);
        let u2 = u.mul_outward(u);

        let mut series = IntervalF64::from_bounds(
            f64::from_bits(INV_ODD_BOUNDS[11].0),
            f64::from_bits(INV_ODD_BOUNDS[11].1),
        );
        let mut j = 11usize;
        while j >= 1 {
            let coeff = IntervalF64::from_bounds(
                f64::from_bits(INV_ODD_BOUNDS[j - 1].0),
                f64::from_bits(INV_ODD_BOUNDS[j - 1].1),
            );
            series = series.mul_outward(u2).add_outward(coeff);
            j -= 1;
        }
        let main = IntervalF64::point(2.0).mul_outward(u).mul_outward(series);

        // Positive geometric remainder: 0 <= R_11(u) <= 2 * u^25 / (25 * (1 - u^2)).
        let u25_hi = IntervalF64::point(u.hi).pow_u32_nonneg(25)?.hi;
        let one_minus_u2_lo = sub_down_f64(1.0, mul_up_f64(u.hi, u.hi));
        if one_minus_u2_lo <= 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let inv25_hi = f64::from_bits(INV_ODD_BOUNDS[12].1);
        let rem_hi = div_up_f64(
            mul_up_f64(2.0, mul_up_f64(u25_hi, inv25_hi)),
            one_minus_u2_lo,
        );

        let lo = if main.lo < 0.0 { 0.0 } else { main.lo };
        let hi = add_up_f64(main.hi, rem_hi);
        let out = IntervalF64::from_bounds(lo, hi);
        if !out.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(out);
    }

    let z = y.add_outward(IntervalF64::point(1.0));
    let mut out = ln_positive_interval(z)?;
    if out.lo < 0.0 {
        out.lo = 0.0;
    }
    Ok(out)
}

/// Proved interval enclosure of $\ln(1 - q)$ for exact `q` in $(0, 1)$, avoiding `1.0 - q`
/// cancellation for small $q$ (down to $2^{-76}$).
pub fn ln_one_minus_q_interval(q: f64) -> Result<IntervalF64, CryptoError> {
    if !q.is_finite() || q <= 0.0 || q >= 1.0 {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    if q <= 0.25 {
        // v = q / (2 - q) in (0, 1/7]; ln(1 - q) = -2 * sum_{j=0}^{11} v^(2j+1)/(2j+1) - R_11(v).
        let v_lo = div_down_f64(q, sub_up_f64(2.0, q));
        let v_hi = div_up_f64(q, sub_down_f64(2.0, q));
        let v = IntervalF64::from_bounds(if v_lo < 0.0 { 0.0 } else { v_lo }, v_hi);
        let v2 = v.mul_outward(v);

        let mut series = IntervalF64::from_bounds(
            f64::from_bits(INV_ODD_BOUNDS[11].0),
            f64::from_bits(INV_ODD_BOUNDS[11].1),
        );
        let mut j = 11usize;
        while j >= 1 {
            let coeff = IntervalF64::from_bounds(
                f64::from_bits(INV_ODD_BOUNDS[j - 1].0),
                f64::from_bits(INV_ODD_BOUNDS[j - 1].1),
            );
            series = series.mul_outward(v2).add_outward(coeff);
            j -= 1;
        }
        let mag_main = IntervalF64::point(2.0).mul_outward(v).mul_outward(series);
        let v25_hi = IntervalF64::point(v.hi).pow_u32_nonneg(25)?.hi;
        let one_minus_v2_lo = sub_down_f64(1.0, mul_up_f64(v.hi, v.hi));
        if one_minus_v2_lo <= 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        let inv25_hi = f64::from_bits(INV_ODD_BOUNDS[12].1);
        let rem_hi = div_up_f64(
            mul_up_f64(2.0, mul_up_f64(v25_hi, inv25_hi)),
            one_minus_v2_lo,
        );

        let mag = IntervalF64::from_bounds(
            if mag_main.lo < 0.0 { 0.0 } else { mag_main.lo },
            add_up_f64(mag_main.hi, rem_hi),
        );
        let out = mag.neg_outward();
        if !out.is_finite_valid() || out.hi > 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(out);
    }

    // For q in (0.25, 1.0): 1 - q is bit-exact for q >= 0.5 (Sterbenz) and within 1 ULP for (0.25, 0.5).
    let one_minus_q = IntervalF64::point(1.0).sub_outward(IntervalF64::point(q));
    ln_positive_interval(one_minus_q)
}

/// Proved conservative upper bound on full-participation Gaussian RDP $\frac{\alpha}{2\sigma_{\mathrm{eff}}^2}$.
pub fn full_gaussian_rdp_upper_v2(alpha: f64, sigma_eff: f64) -> Result<f64, CryptoError> {
    if !alpha.is_finite()
        || alpha <= 1.0
        || !sigma_eff.is_finite()
        || !(DP_MIN_SIGMA_EFF_V2..=DP_MAX_SIGMA_EFF_V2).contains(&sigma_eff)
    {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let sigma_sq_lo = mul_down_f64(sigma_eff, sigma_eff);
    let denom_lo = mul_down_f64(2.0, sigma_sq_lo);
    if !denom_lo.is_finite() || denom_lo <= 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    let upper = div_up_f64(alpha, denom_lo);
    if !upper.is_finite() || upper < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(upper)
}

/// Validate the complete SGM integer-order domain **before** entering any fast path.
#[inline]
fn validate_sgm_integer_domain_v2(k: u32, q: f64, sigma_eff: f64) -> Result<(), CryptoError> {
    if !(DP_MIN_INTEGER_RENYI_ORDER_V2..=DP_MAX_INTEGER_RENYI_ORDER_V2).contains(&k)
        || !q.is_finite()
        || !(DP_MIN_SUBSAMPLING_Q_V2..=DP_MAX_SUBSAMPLING_Q_V2).contains(&q)
        || !sigma_eff.is_finite()
        || !(DP_MIN_SIGMA_EFF_V2..=DP_MAX_SIGMA_EFF_V2).contains(&sigma_eff)
    {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    Ok(())
}

/// Compute a certified outward-enclosure upper bound on integer-order Poisson-subsampled
/// Gaussian Rényi divergence $\rho_k(q, \sigma_{\mathrm{eff}})$ (`Wave 17B-1`, Amendment C).
///
/// Guarantees `mathematical_rdp <= out.upper < inf` across the entire frozen domain
/// $2 \le k \le 64$, $q \in [2^{-76}, 1.0]$, $\sigma_{\mathrm{eff}} \in [2^{-17}, 2^{24}]$.
pub fn compute_sgm_rdp_integer_order_enclosure_v2(
    k: u32,
    q: f64,
    sigma_eff: f64,
) -> Result<DpOrderUpperBoundV2, CryptoError> {
    validate_sgm_integer_domain_v2(k, q, sigma_eff)?;

    let full_upper = full_gaussian_rdp_upper_v2(k as f64, sigma_eff)?;
    if q == 1.0 {
        return Ok(DpOrderUpperBoundV2 {
            upper: full_upper,
            method: DpBoundMethodV2::ExactFullParticipation,
        });
    }

    let sigma_iv = IntervalF64::point(sigma_eff);
    let two_sigma_sq = IntervalF64::point(2.0).mul_outward(sigma_iv.mul_outward(sigma_iv));
    if !two_sigma_sq.is_finite_valid() || two_sigma_sq.lo <= 0.0 {
        return Ok(DpOrderUpperBoundV2 {
            upper: full_upper,
            method: DpBoundMethodV2::ConservativeFullParticipationFallback,
        });
    }

    let x_k_hi = div_up_f64((k * (k - 1)) as f64, two_sigma_sq.lo);
    let ln_q = ln_positive_interval(IntervalF64::point(q))?;
    let ln_1mq = ln_one_minus_q_interval(q)?;
    let min_log_qk_lo = IntervalF64::point(k as f64).mul_outward(ln_q).lo;

    // Path 1: Direct positive-term Mironov-Talwar-Zhang §3.3 summation when exponents and q^k stay
    // safely inside normal binary64 range without overflow or subnormal underflow loss.
    if x_k_hi.is_finite() && x_k_hi <= 600.0 && min_log_qk_lo >= -650.0 {
        if let Ok(direct_upper) = compute_sgm_direct_positive_term_upper(k, q, two_sigma_sq) {
            if direct_upper <= full_upper {
                return Ok(DpOrderUpperBoundV2 {
                    upper: direct_upper,
                    method: DpBoundMethodV2::DirectPositiveTermOutward,
                });
            }
            return Ok(DpOrderUpperBoundV2 {
                upper: full_upper,
                method: DpBoundMethodV2::ConservativeFullParticipationFallback,
            });
        }
    }

    // Path 2: Proved scaled log-domain positive-term evaluation (handles large x_j = 2016 and
    // tiny q^64 = 2^-1920 cleanly without overflow or underflow).
    if let Ok(scaled_upper) = compute_sgm_scaled_log_domain_upper(k, ln_q, ln_1mq, two_sigma_sq) {
        if scaled_upper <= full_upper {
            return Ok(DpOrderUpperBoundV2 {
                upper: scaled_upper,
                method: DpBoundMethodV2::ScaledLogDomainOutward,
            });
        }
        return Ok(DpOrderUpperBoundV2 {
            upper: full_upper,
            method: DpBoundMethodV2::ConservativeFullParticipationFallback,
        });
    }

    // Path 3: Separately proved conservative full-participation fallback.
    Ok(DpOrderUpperBoundV2 {
        upper: full_upper,
        method: DpBoundMethodV2::ConservativeFullParticipationFallback,
    })
}

fn compute_sgm_direct_positive_term_upper(
    k: u32,
    q: f64,
    two_sigma_sq: IntervalF64,
) -> Result<f64, CryptoError> {
    let q_iv = IntervalF64::point(q);
    let one_minus_q_iv = IntervalF64::point(1.0).sub_outward(q_iv);
    if !one_minus_q_iv.is_finite_valid() || one_minus_q_iv.lo < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }

    let mut sum_iv = IntervalF64::point(0.0);
    for j in 2..=k {
        let comb_iv = IntervalF64::from_u64(exact_binomial_u64(k, j)?);
        let q_pow = q_iv.pow_u32_nonneg(j)?;
        let omq_pow = one_minus_q_iv.pow_u32_nonneg(k - j)?;
        let w_j = comb_iv.mul_outward(q_pow).mul_outward(omq_pow);

        let x_j = IntervalF64::point((j * (j - 1)) as f64).div_positive(two_sigma_sq)?;
        let em1_j = expm1_nonneg_interval(x_j)?;

        let term_j = w_j.mul_outward(em1_j);
        if !term_j.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        sum_iv = sum_iv.add_outward(term_j);
        if !sum_iv.is_finite_valid() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
    }

    let log_moment = log1p_nonneg_interval(sum_iv)?;
    let upper = div_up_f64(log_moment.hi, (k - 1) as f64);
    if !upper.is_finite() || upper < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(upper)
}

fn compute_sgm_scaled_log_domain_upper(
    k: u32,
    ln_q: IntervalF64,
    ln_1mq: IntervalF64,
    two_sigma_sq: IntervalF64,
) -> Result<f64, CryptoError> {
    let mut log_terms_hi = [f64::NEG_INFINITY; (DP_MAX_INTEGER_RENYI_ORDER_V2 as usize) + 1];
    let mut max_log = f64::NEG_INFINITY;

    for j in 2..=k {
        let comb_iv = IntervalF64::from_u64(exact_binomial_u64(k, j)?);
        let ln_comb_hi = ln_positive_interval(comb_iv)?.hi;
        let ln_q_hi = IntervalF64::point(j as f64).mul_outward(ln_q).hi;
        let ln_1mq_hi = IntervalF64::point((k - j) as f64).mul_outward(ln_1mq).hi;

        let x_j = IntervalF64::point((j * (j - 1)) as f64).div_positive(two_sigma_sq)?;
        // For x_j > 40, ln(expm1(x_j)) = x_j + ln(1 - e^-x_j) < x_j (within < 2^-57 < 1 ULP).
        let ln_expm1_hi = if x_j.hi <= 40.0 {
            let em1 = expm1_nonneg_interval(x_j)?;
            ln_positive_interval(em1)?.hi
        } else {
            x_j.hi
        };

        let log_w_hi = add_up_f64(add_up_f64(ln_comb_hi, ln_q_hi), ln_1mq_hi);
        let log_t_hi = add_up_f64(log_w_hi, ln_expm1_hi);
        if !log_t_hi.is_finite() {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        log_terms_hi[j as usize] = log_t_hi;
        if log_t_hi > max_log {
            max_log = log_t_hi;
        }
    }

    if !max_log.is_finite() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }

    if max_log >= 0.0 {
        // ln(1 + sum_{j=2}^k exp(l_j)) <= M + ln(exp(-M) + sum_{j=2}^k exp(l_j - M)).
        let mut scaled_sum_hi = exp_point_interval(-max_log)?.hi;
        for &lt in &log_terms_hi[2..=(k as usize)] {
            let diff = sub_up_f64(lt, max_log);
            let clamped_diff = if diff > 0.0 { 0.0 } else { diff };
            let term_hi = exp_point_interval(clamped_diff)?.hi;
            scaled_sum_hi = add_up_f64(scaled_sum_hi, term_hi);
            if !scaled_sum_hi.is_finite() {
                return Err(CryptoError::PrivacyNumericalEnclosureFailed);
            }
        }
        let ln_scaled_hi = ln_positive_interval(IntervalF64::point(scaled_sum_hi))?.hi;
        let log_moment_hi = add_up_f64(max_log, ln_scaled_hi);
        let upper = div_up_f64(log_moment_hi, (k - 1) as f64);
        if !upper.is_finite() || upper < 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(upper);
    }

    // max_log < 0: all terms T_j < 1.
    if max_log >= -600.0 {
        let mut sum_hi = 0.0f64;
        for &lt in &log_terms_hi[2..=(k as usize)] {
            let term_hi = exp_point_interval(lt)?.hi;
            sum_hi = add_up_f64(sum_hi, term_hi);
            if !sum_hi.is_finite() {
                return Err(CryptoError::PrivacyNumericalEnclosureFailed);
            }
        }
        let log_moment_hi = log1p_nonneg_interval(IntervalF64::point(sum_hi))?.hi;
        let upper = div_up_f64(log_moment_hi, (k - 1) as f64);
        if !upper.is_finite() || upper < 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        return Ok(upper);
    }

    // Extreme small regime (max_log < -600): sum_{j=2}^k T_j <= (k - 1) * exp(M), so
    // ln(1 + sum T_j) / (k - 1) <= exp(M) <= exp_point_interval(M).hi (strictly > 0, finite).
    let upper = exp_point_interval(max_log)?.hi;
    if !upper.is_finite() || upper <= 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(upper)
}

/// Compute the certified outward-enclosure 16-order Rényi divergence schedule across
/// [`RDP_ALPHA_GRID_V1`] (`Wave 17B-1`, Amendment C).
pub fn compute_round_rdp_schedule_enclosure_v2(
    q: f64,
    sigma_eff: f64,
) -> Result<DpRoundScheduleEnclosureV2, CryptoError> {
    if !q.is_finite()
        || !(DP_MIN_SUBSAMPLING_Q_V2..=DP_MAX_SUBSAMPLING_Q_V2).contains(&q)
        || !sigma_eff.is_finite()
        || !(DP_MIN_SIGMA_EFF_V2..=DP_MAX_SIGMA_EFF_V2).contains(&sigma_eff)
    {
        return Err(CryptoError::InvalidPrivacyParameter);
    }

    let mut orders = [0.0f64; RDP_GRID_LEN];
    let mut methods = [DpBoundMethodV2::ExactFullParticipation; RDP_GRID_LEN];

    if q == 1.0 {
        for (i, &alpha) in RDP_ALPHA_GRID_V1.iter().enumerate() {
            orders[i] = full_gaussian_rdp_upper_v2(alpha, sigma_eff)?;
            methods[i] = DpBoundMethodV2::ExactFullParticipation;
        }
        return Ok(DpRoundScheduleEnclosureV2 {
            orders,
            methods,
            contract_version: DP_NUMERICAL_CONTRACT_VERSION_V2,
        });
    }

    let integer_slots: [(usize, u32); 12] = [
        (3, 2),
        (5, 3),
        (6, 4),
        (7, 5),
        (8, 6),
        (9, 8),
        (10, 12),
        (11, 16),
        (12, 24),
        (13, 32),
        (14, 48),
        (15, 64),
    ];
    for &(slot, k) in &integer_slots {
        let bound = compute_sgm_rdp_integer_order_enclosure_v2(k, q, sigma_eff)?;
        orders[slot] = bound.upper;
        methods[slot] = bound.method;
    }

    // Fractional orders via monotonicity of rho(alpha) and convexity of the cumulant generating
    // function K(alpha) = (alpha - 1) * rho(alpha):
    // - alpha in {1.25, 1.5, 1.75}: rho(alpha) <= min(rho(2), alpha / (2*sigma_eff^2)).
    let rho_2 = orders[3];
    let rho_3 = orders[5];
    for slot in 0..3 {
        let alpha = RDP_ALPHA_GRID_V1[slot];
        let full_gauss = full_gaussian_rdp_upper_v2(alpha, sigma_eff)?;
        if rho_2 <= full_gauss {
            orders[slot] = rho_2;
            methods[slot] = DpBoundMethodV2::FractionalOrderOutward;
        } else {
            orders[slot] = full_gauss;
            methods[slot] = DpBoundMethodV2::ConservativeFullParticipationFallback;
        }
    }

    // - alpha = 2.5 in (2, 3): convexity of K gives K(2.5) <= 0.5*K(2) + 0.5*K(3), hence
    //   1.5 * rho(2.5) <= 0.5 * rho(2) + 1.0 * rho(3) => rho(2.5) <= (rho(2) + 2*rho(3)) / 3.
    let interp_num = add_up_f64(rho_2, mul_up_f64(2.0, rho_3));
    let interp_2_5 = div_up_f64(interp_num, 3.0);
    let full_2_5 = full_gaussian_rdp_upper_v2(2.5, sigma_eff)?;
    if interp_2_5.is_finite() && interp_2_5 <= full_2_5 {
        orders[4] = interp_2_5;
        methods[4] = DpBoundMethodV2::FractionalOrderOutward;
    } else {
        orders[4] = full_2_5;
        methods[4] = DpBoundMethodV2::ConservativeFullParticipationFallback;
    }

    Ok(DpRoundScheduleEnclosureV2 {
        orders,
        methods,
        contract_version: DP_NUMERICAL_CONTRACT_VERSION_V2,
    })
}

/// Outward composition recurrence `AddUpper_v(cumulative, step)` (`Wave 17B-1`, Amendment C).
///
/// Guarantees a tiny positive step added to a large cumulative value strictly advances by at
/// least 1 ULP rather than absorbing into `0.0`.
#[inline]
pub fn add_rdp_upper_v2(cumulative: f64, step: f64) -> Result<f64, CryptoError> {
    if !cumulative.is_finite() || cumulative < 0.0 || !step.is_finite() || step < 0.0 {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    if step == 0.0 {
        return Ok(if cumulative == 0.0 { 0.0 } else { cumulative });
    }
    let next = add_up_f64(cumulative, step);
    if !next.is_finite() {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }
    Ok(next)
}

/// Compose two 16-order Rényi schedules componentwise using [`add_rdp_upper_v2`].
pub fn compose_rdp_schedules_upper_v2(
    cumulative: &[f64; RDP_GRID_LEN],
    step: &[f64; RDP_GRID_LEN],
) -> Result<[f64; RDP_GRID_LEN], CryptoError> {
    let mut out = [0.0f64; RDP_GRID_LEN];
    for i in 0..RDP_GRID_LEN {
        out[i] = add_rdp_upper_v2(cumulative[i], step[i])?;
    }
    Ok(out)
}

/// Certified outward-enclosure conversion `ConvertUpper_v(rdp_orders, delta, formula)`
/// (`Wave 17B-1`, Amendment C).
///
/// Validates all 16 orders and `target_delta` **before** minimizing, computes direction-aware
/// $\operatorname{upper}(-\ln\delta) = -\operatorname{lower}(\ln\delta)$, uses precomputed
/// 260-digit certified [`BALLE_C_ALPHA_UPPER_V2`] constants, breaks ties deterministically by
/// smallest grid index, and permits legitimate converted $\varepsilon = 0.0$ under Balle 2020.
pub fn convert_rdp_to_approx_dp_enclosure_v2(
    rdp_orders: &[f64; RDP_GRID_LEN],
    target_delta: f64,
    formula: DpConversionFormulaV1,
) -> Result<DpApproxConversionV2, CryptoError> {
    if !target_delta.is_finite()
        || !(DP_MIN_TARGET_DELTA_V2..=DP_MAX_TARGET_DELTA_V2).contains(&target_delta)
    {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    for &rho in rdp_orders {
        if !rho.is_finite() || rho < 0.0 {
            return Err(CryptoError::InvalidPrivacyParameter);
        }
    }

    // Direction-aware polarity: upper(-ln(delta)) = -lower(ln(delta)).
    let ln_delta = ln_positive_interval(IntervalF64::point(target_delta))?;
    let ln_inv_delta_upper = -ln_delta.lo;
    if !ln_inv_delta_upper.is_finite() || ln_inv_delta_upper < 0.0 {
        return Err(CryptoError::PrivacyNumericalEnclosureFailed);
    }

    // Evaluate all 16 candidates first so any numerical failure is rejected before minimizing.
    let mut candidates = [0.0f64; RDP_GRID_LEN];
    for (i, &alpha) in RDP_ALPHA_GRID_V1.iter().enumerate() {
        let rho = rdp_orders[i];
        // Every alpha in RDP_ALPHA_GRID_V1 is an exact dyadic multiple of 0.25, so (alpha - 1.0) is exact.
        let alpha_minus_one = alpha - 1.0;
        let scaled_delta_term = div_up_f64(ln_inv_delta_upper, alpha_minus_one);
        let cand = match formula {
            DpConversionFormulaV1::Mironov2017 => add_up_f64(rho, scaled_delta_term),
            DpConversionFormulaV1::Balle2020Tight => {
                let term = add_up_f64(scaled_delta_term, BALLE_C_ALPHA_UPPER_V2[i]);
                let raw = add_up_f64(rho, term);
                if raw <= 0.0 {
                    0.0
                } else {
                    raw
                }
            }
        };
        if !cand.is_finite() || cand < 0.0 {
            return Err(CryptoError::PrivacyNumericalEnclosureFailed);
        }
        candidates[i] = cand;
    }

    let mut best_eps = candidates[0];
    let mut best_idx = 0usize;
    for (i, &cand) in candidates.iter().enumerate().skip(1) {
        if cand < best_eps {
            best_eps = cand;
            best_idx = i;
        }
    }

    Ok(DpApproxConversionV2 {
        epsilon_upper: best_eps,
        optimal_alpha: RDP_ALPHA_GRID_V1[best_idx],
        optimal_order_index: best_idx,
        contract_version: DP_NUMERICAL_CONTRACT_VERSION_V2,
    })
}

/// Format a non-negative finite `f64` privacy parameter (such as $\varepsilon$ or $\delta$) to a
/// decimal string with `frac_digits` fractional digits rounded strictly **upward** (exact dyadic
/// ceiling in `u128` for values $< 10^{15}$; finite outward scientific notation for values
/// $\ge 10^{15}$, never emitting `"inf"`), so displayed reports never understate expenditure
/// (`Wave 17B-1` / `17B-2`, Amendment C).
#[cfg(feature = "alloc")]
pub fn format_outward_decimal_upper_v2(val: f64, frac_digits: usize) -> Option<String> {
    if !val.is_finite() || val < 0.0 || frac_digits > 12 {
        return None;
    }
    if val == 0.0 {
        let mut s = String::from("0");
        if frac_digits > 0 {
            s.push('.');
            for _ in 0..frac_digits {
                s.push('0');
            }
        }
        return Some(s);
    }

    // For large finite values >= 1e15, emit a finite scientific upper bound strictly > val in real
    // arithmetic (stepping 2 ULPs so shortest round-trip decimal never rounds below `val`, and
    // using the exact finite ceiling of `f64::MAX` when near `f64::MAX`).
    if val >= 1.0e15 {
        let u1 = next_up_f64(val);
        let u2 = if u1.is_finite() {
            next_up_f64(u1)
        } else {
            f64::INFINITY
        };
        if u2.is_finite() {
            return Some(alloc::format!("{u2:e}"));
        }
        return Some(String::from("1.7976931348623158e308"));
    }

    // Exact dyadic ceiling in pure `u128` arithmetic for all positive `val < 1e15 < 2^50`:
    //   val = mantissa * 2^exp2 with exp2 <= -3, shift = -exp2 >= 3,
    //   num = mantissa * 10^frac_digits < 2^53 * 10^12 < 2^93 < u128::MAX.
    // Very small positive values below 10^-frac_digits round upward to 10^-frac_digits (e.g.
    // `"0.0001"` for `frac_digits == 4`), never displaying a positive spend as zero.
    let mut pow10: u128 = 1;
    for _ in 0..frac_digits {
        pow10 = pow10.checked_mul(10)?;
    }
    let bits = val.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let raw_mant = bits & 0x000f_ffff_ffff_ffff;
    let (mantissa, exp2) = if raw_exp == 0 {
        (raw_mant, -1074i32)
    } else {
        (raw_mant | (1u64 << 52), raw_exp - 1023 - 52)
    };
    let shift = (-exp2) as u32;
    let num = (mantissa as u128) * pow10;
    let int_scaled: u128 = if shift >= 128 {
        1
    } else {
        let q = num >> shift;
        let rem = num & ((1u128 << shift) - 1);
        q + u128::from(rem != 0)
    };
    Some(format_scaled_u128(int_scaled, pow10, frac_digits))
}

#[cfg(feature = "alloc")]
fn format_scaled_u128(int_scaled: u128, pow10: u128, frac_digits: usize) -> String {
    if frac_digits == 0 {
        return alloc::format!("{int_scaled}");
    }
    let whole = int_scaled / pow10;
    let frac = int_scaled % pow10;
    let mut frac_buf = Vec::with_capacity(frac_digits);
    let mut rem = frac;
    for _ in 0..frac_digits {
        frac_buf.push(b'0' + (rem % 10) as u8);
        rem /= 10;
    }
    frac_buf.reverse();
    let mut out = alloc::format!("{whole}.");
    for b in frac_buf {
        out.push(b as char);
    }
    out
}

/// Encode a finite `f64` as a canonical 16-char lowercase little-endian IEEE-754 hex string
/// (canonicalizing `-0.0` to `+0.0`, rejecting `NaN`/`Inf`).
#[cfg(feature = "alloc")]
pub fn encode_f64_canonical_le_hex(val: f64) -> Result<String, CryptoError> {
    if !val.is_finite() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let canon = if val == 0.0 { 0.0f64 } else { val };
    Ok(hex_lower_bytes(&canon.to_bits().to_le_bytes()))
}

/// Decode a canonical 16-char lowercase little-endian IEEE-754 hex string into a finite `f64`
/// (rejecting uppercase hex, wrong length, `-0.0`, `NaN`, and `Inf`).
#[cfg(feature = "alloc")]
pub fn decode_f64_canonical_le_hex(hex: &str) -> Result<f64, CryptoError> {
    let bytes = decode_hex_lower_exact::<8>(hex)?;
    let bits = u64::from_le_bytes(bytes);
    if bits == (-0.0f64).to_bits() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let val = f64::from_bits(bits);
    if !val.is_finite() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    Ok(val)
}

/// Encode a finite `f32` as a canonical 8-char lowercase little-endian IEEE-754 hex string
/// (canonicalizing `-0.0` to `+0.0`, rejecting `NaN`/`Inf`).
#[cfg(feature = "alloc")]
pub fn encode_f32_canonical_le_hex(val: f32) -> Result<String, CryptoError> {
    if !val.is_finite() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let canon = if val == 0.0 { 0.0f32 } else { val };
    Ok(hex_lower_bytes(&canon.to_bits().to_le_bytes()))
}

/// Decode a canonical 8-char lowercase little-endian IEEE-754 hex string into a finite `f32`
/// (rejecting uppercase hex, wrong length, `-0.0`, `NaN`, and `Inf`).
#[cfg(feature = "alloc")]
pub fn decode_f32_canonical_le_hex(hex: &str) -> Result<f32, CryptoError> {
    let bytes = decode_hex_lower_exact::<4>(hex)?;
    let bits = u32::from_le_bytes(bytes);
    if bits == (-0.0f32).to_bits() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let val = f32::from_bits(bits);
    if !val.is_finite() {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    Ok(val)
}

#[cfg(feature = "alloc")]
fn hex_lower_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(feature = "alloc")]
fn decode_hex_lower_exact<const N: usize>(s: &str) -> Result<[u8; N], CryptoError> {
    if s.len() != N * 2 {
        return Err(CryptoError::InvalidPrivacyParameter);
    }
    let raw = s.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = match raw[i * 2] {
            b'0'..=b'9' => raw[i * 2] - b'0',
            b'a'..=b'f' => raw[i * 2] - b'a' + 10,
            _ => return Err(CryptoError::InvalidPrivacyParameter),
        };
        let lo = match raw[i * 2 + 1] {
            b'0'..=b'9' => raw[i * 2 + 1] - b'0',
            b'a'..=b'f' => raw[i * 2 + 1] - b'a' + 10,
            _ => return Err(CryptoError::InvalidPrivacyParameter),
        };
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

#[cfg(test)]
mod internal_tests {
    use super::*;

    #[test]
    fn certified_ln2_constants_nan_inf_propagation_and_pow2_defense() {
        assert_eq!(LN2_HI.to_bits(), 0x3fe6_2e42_fee0_0000);
        assert_eq!(LN2_LO_DOWN.to_bits(), 0x3dea_39ef_3579_3c76);
        assert_eq!(LN2_LO_UP.to_bits(), 0x3dea_39ef_3579_3c77);

        // NaN propagation through min4/max4 and IntervalF64::mul_outward.
        let nan_iv = IntervalF64::from_bounds(f64::NAN, 1.0).mul_outward(IntervalF64::point(2.0));
        assert!(nan_iv.lo.is_nan() && nan_iv.hi.is_nan());
        assert!(!nan_iv.is_finite_valid());

        // Sticky infinities / overflow never collapse to finite f64::MAX / -f64::MAX.
        assert_eq!(add_down_f64(f64::INFINITY, 1.0), f64::INFINITY);
        assert_eq!(add_up_f64(f64::NEG_INFINITY, 1.0), f64::NEG_INFINITY);
        assert_eq!(add_down_f64(f64::MAX, f64::MAX), f64::INFINITY);
        assert_eq!(mul_down_f64(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(mul_up_f64(f64::NEG_INFINITY, 2.0), f64::NEG_INFINITY);
        assert_eq!(div_down_f64(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(sub_up_f64(f64::NEG_INFINITY, 1.0), f64::NEG_INFINITY);

        // Defense-in-depth on scale_by_pow2_nonneg for rem < -1022 with large val.hi.
        assert_eq!(
            scale_by_pow2_nonneg(IntervalF64::point(1.0e100), -2050).unwrap_err(),
            CryptoError::PrivacyNumericalEnclosureFailed
        );
        let tiny = scale_by_pow2_nonneg(IntervalF64::point(1.5), -2050).unwrap();
        assert_eq!(tiny, IntervalF64::from_bounds(0.0, f64::from_bits(1)));
    }
}
