//! Isolated Embassy async runtime adapter for SwarmTorch (`ADR-0002`, `ADR-0003`, `Wave 17A-2`).
//!
//! ## Ownership & Dependency Boundary
//! - `swarm-torch-runtime` owns portable [`SwarmClock`], [`SwarmRuntime`], [`SpawnError`],
//!   Tokio, and mock runtime infrastructure, with zero dependency on Embassy crates.
//! - `swarm-torch-runtime-embassy` owns `embassy-executor 0.10` static task admission,
//!   `embassy-time 0.5` overflow-safe absolute deadlines, and adapter conformance tests.
//! - Firmware applications own the Embassy executor platform (`platform-cortex-m`,
//!   `platform-riscv32`, etc.), hardware timer driver, tick frequency, timer queue capacity,
//!   and `critical-section` implementation.
//!
//! ## Timer & Deadline Semantics
//! - Positive `core::time::Duration` values smaller than one `embassy_time::TICK_HZ` tick round
//!   **upward** to `1` tick (never truncated to zero ticks). `Duration::ZERO` maps to `0` ticks.
//! - `embassy_time::Timer::after(duration)` computes `Instant::now() + duration` and panics on
//!   tick overflow. This adapter constructs absolute deadlines explicitly via
//!   [`checked_deadline_from`] / [`saturating_deadline_from`] and `embassy_time::Timer::at(...)`:
//!   - [`EmbassyRuntime::try_sleep`] fails closed with [`DeadlineOverflowError`] when the
//!     requested deadline exceeds [`embassy_time::Instant::MAX`].
//!   - [`SwarmClock::sleep`] saturates safely at [`embassy_time::Instant::MAX`] without panicking.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

use core::future::Future;
use core::time::Duration;

pub use embassy_executor;
pub use embassy_time;
pub use embassy_time_driver;
#[cfg(feature = "queue-utils")]
pub use embassy_time_queue_utils;
pub use swarm_torch_runtime::{SpawnError, SwarmClock, SwarmRuntime};

const NANOS_PER_SEC: u128 = 1_000_000_000;

/// Error returned when a requested sleep duration or absolute deadline exceeds
/// [`embassy_time::Instant::MAX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadlineOverflowError {
    /// Current Embassy instant at deadline computation time (ticks).
    pub now_ticks: u64,
    /// Requested duration in seconds.
    pub requested_secs: u64,
    /// Requested sub-second nanoseconds.
    pub requested_subsec_nanos: u32,
}

impl core::fmt::Display for DeadlineOverflowError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "embassy deadline overflow: now_ticks={} + {}.{:09}s exceeds Instant::MAX",
            self.now_ticks, self.requested_secs, self.requested_subsec_nanos
        )
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DeadlineOverflowError {}

/// Outcome of resolving an absolute Embassy deadline from `(now, duration)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedDeadline {
    /// Absolute target instant passed to [`embassy_time::Timer::at`].
    pub deadline: embassy_time::Instant,
    /// `true` if either tick conversion or `now + ticks` exceeded [`embassy_time::Instant::MAX`]
    /// and saturated at the representable horizon.
    pub saturated_at_horizon: bool,
}

/// Convert `duration` into exact `embassy_time::TICK_HZ` ticks using upward (ceiling) rounding
/// for positive sub-tick durations, returning `None` if the tick count exceeds `u64::MAX`.
///
/// Exact integer arithmetic in `u128` avoids intermediate overflow across the full
/// `core::time::Duration` range `[Duration::ZERO, Duration::MAX]` and any `TICK_HZ >= 1`.
///
/// ```
/// use core::time::Duration;
/// use swarm_torch_runtime_embassy::checked_duration_to_ticks_ceil;
///
/// assert_eq!(checked_duration_to_ticks_ceil(Duration::ZERO), Some(0));
/// assert!(checked_duration_to_ticks_ceil(Duration::from_nanos(1)).unwrap() >= 1);
/// assert_eq!(checked_duration_to_ticks_ceil(Duration::MAX), None);
/// ```
#[inline]
pub const fn checked_duration_to_ticks_ceil(duration: Duration) -> Option<u64> {
    let secs = duration.as_secs() as u128;
    let subsec_nanos = duration.subsec_nanos() as u128;
    let tick_hz = embassy_time::TICK_HZ as u128;

    let whole_ticks = secs * tick_hz;
    let subsec_ticks = if subsec_nanos == 0 {
        0
    } else {
        // `subsec_nanos < 10^9` and `tick_hz <= u64::MAX`, so `subsec_nanos * tick_hz < 2^94`.
        let scaled = subsec_nanos * tick_hz;
        scaled.div_ceil(NANOS_PER_SEC)
    };

    let Some(total_ticks) = whole_ticks.checked_add(subsec_ticks) else {
        return None;
    };
    if total_ticks > (u64::MAX as u128) {
        None
    } else {
        Some(total_ticks as u64)
    }
}

/// Convert `duration` into an [`embassy_time::Duration`] with upward sub-tick rounding,
/// saturating at [`embassy_time::Duration::MAX`]. Returns `(duration, saturated)`.
#[inline]
pub const fn duration_to_embassy_ceil_saturating(
    duration: Duration,
) -> (embassy_time::Duration, bool) {
    match checked_duration_to_ticks_ceil(duration) {
        Some(ticks) => (embassy_time::Duration::from_ticks(ticks), false),
        None => (embassy_time::Duration::MAX, true),
    }
}

/// Compute a checked absolute [`embassy_time::Instant`] deadline from `(now, duration)`.
///
/// Returns `Err`([`DeadlineOverflowError`]) if either tick conversion overflows `u64` or
/// `now + duration_ticks` exceeds [`embassy_time::Instant::MAX`].
#[inline]
pub fn checked_deadline_from(
    now: embassy_time::Instant,
    duration: Duration,
) -> Result<embassy_time::Instant, DeadlineOverflowError> {
    let overflow = || DeadlineOverflowError {
        now_ticks: now.as_ticks(),
        requested_secs: duration.as_secs(),
        requested_subsec_nanos: duration.subsec_nanos(),
    };
    let ticks = checked_duration_to_ticks_ceil(duration).ok_or_else(overflow)?;
    now.checked_add(embassy_time::Duration::from_ticks(ticks))
        .ok_or_else(overflow)
}

/// Compute an overflow-safe absolute [`embassy_time::Instant`] deadline from `(now, duration)`,
/// saturating at [`embassy_time::Instant::MAX`] if the target lies past the representable horizon.
#[inline]
pub fn saturating_deadline_from(
    now: embassy_time::Instant,
    duration: Duration,
) -> ResolvedDeadline {
    match checked_deadline_from(now, duration) {
        Ok(deadline) => ResolvedDeadline {
            deadline,
            saturated_at_horizon: false,
        },
        Err(_) => ResolvedDeadline {
            deadline: embassy_time::Instant::MAX,
            saturated_at_horizon: true,
        },
    }
}

/// Embassy runtime adapter supporting `embassy-time 0.5` overflow-safe absolute timers and
/// `embassy-executor 0.10` static task admission (`ADR-0003`, `Wave 17A-2`).
#[derive(Clone)]
pub struct EmbassyRuntime {
    aligned_clock_fn: Option<fn() -> u64>,
    spawner: Option<embassy_executor::SendSpawner>,
}

impl core::fmt::Debug for EmbassyRuntime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EmbassyRuntime")
            .field("has_aligned_clock", &self.aligned_clock_fn.is_some())
            .field("has_spawner", &self.spawner.is_some())
            .finish()
    }
}

impl Default for EmbassyRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbassyRuntime {
    /// Create an Embassy runtime adapter backed directly by the active `embassy_time_driver`
    /// clock and timers, without an attached executor spawner.
    pub const fn new() -> Self {
        Self {
            aligned_clock_fn: None,
            spawner: None,
        }
    }

    /// Create an Embassy runtime adapter attached to an [`embassy_executor::SendSpawner`].
    pub const fn with_spawner(spawner: embassy_executor::SendSpawner) -> Self {
        Self {
            aligned_clock_fn: None,
            spawner: Some(spawner),
        }
    }

    /// Create an Embassy runtime adapter with an application-supplied millisecond clock function
    /// that MUST share the exact monotonic epoch and tick rate of the active `embassy_time_driver`.
    ///
    /// `sleep()` and `try_sleep()` schedule wakeups through `embassy_time::Timer::at(...)` on the
    /// global `embassy_time_driver`; callers requiring an independent deterministic fake clock
    /// should use `swarm_torch_runtime::mock_runtime::MockRuntime`.
    pub const fn with_aligned_clock(clock_fn: fn() -> u64) -> Self {
        Self {
            aligned_clock_fn: Some(clock_fn),
            spawner: None,
        }
    }

    /// Create an Embassy runtime adapter with both an [`embassy_executor::SendSpawner`] and an
    /// epoch/rate-aligned millisecond clock hook.
    pub const fn with_spawner_and_aligned_clock(
        spawner: embassy_executor::SendSpawner,
        clock_fn: fn() -> u64,
    ) -> Self {
        Self {
            aligned_clock_fn: Some(clock_fn),
            spawner: Some(spawner),
        }
    }

    /// Returns `true` if a [`embassy_executor::SendSpawner`] is attached.
    pub const fn has_spawner(&self) -> bool {
        self.spawner.is_some()
    }

    /// Attempt to admit a static `#[embassy_executor::task]` into the attached
    /// [`embassy_executor::SendSpawner`].
    ///
    /// Follows `embassy-executor 0.10` ownership rules:
    /// 1. Verify a spawner is attached before invoking `make_token` (preventing orphaned
    ///    [`embassy_executor::SpawnToken`] drops, which panic upstream).
    /// 2. Invoke the fallible task constructor (`Result<SpawnToken<S>, embassy_executor::SpawnError>`).
    /// 3. Map `embassy_executor::SpawnError::Busy` to [`SpawnError::CapacityExhausted`].
    /// 4. Immediately consume the admitted token via `SendSpawner::spawn(token)`.
    pub fn try_spawn_task<S: Send>(
        &self,
        make_token: impl FnOnce()
            -> Result<embassy_executor::SpawnToken<S>, embassy_executor::SpawnError>,
    ) -> Result<(), SpawnError> {
        let Some(ref spawner) = self.spawner else {
            return Err(SpawnError::ExecutorSpawnerRequired);
        };
        let token = make_token().map_err(|err| match err {
            embassy_executor::SpawnError::Busy => SpawnError::CapacityExhausted,
        })?;
        spawner.spawn(token);
        Ok(())
    }

    /// Attempt to admit a `!Send` static `#[embassy_executor::task]` directly into a local
    /// single-threaded [`embassy_executor::Spawner`], mapping pool exhaustion to
    /// [`SpawnError::CapacityExhausted`] without dropping an admitted token.
    pub fn try_spawn_local_task<S>(
        spawner: &embassy_executor::Spawner,
        make_token: impl FnOnce()
            -> Result<embassy_executor::SpawnToken<S>, embassy_executor::SpawnError>,
    ) -> Result<(), SpawnError> {
        let token = make_token().map_err(|err| match err {
            embassy_executor::SpawnError::Busy => SpawnError::CapacityExhausted,
        })?;
        spawner.spawn(token);
        Ok(())
    }

    /// Construct a fallible [`embassy_time::Timer`] using a checked absolute deadline,
    /// returning `Err`([`DeadlineOverflowError`]) instead of saturating or panicking if
    /// `Instant::now() + ceil_ticks(duration)` exceeds [`embassy_time::Instant::MAX`].
    pub fn try_sleep(
        &self,
        duration: Duration,
    ) -> Result<embassy_time::Timer, DeadlineOverflowError> {
        let deadline = checked_deadline_from(embassy_time::Instant::now(), duration)?;
        Ok(embassy_time::Timer::at(deadline))
    }
}

impl SwarmClock for EmbassyRuntime {
    type SleepFuture<'a> = embassy_time::Timer;

    fn now(&self) -> u64 {
        match self.aligned_clock_fn {
            Some(f) => f(),
            None => embassy_time::Instant::now().as_millis(),
        }
    }

    /// Sleep for at least `duration` (rounding positive sub-tick durations upward to `1` tick).
    ///
    /// Computes an overflow-safe absolute deadline via [`saturating_deadline_from`] and schedules
    /// [`embassy_time::Timer::at`]. If `Instant::now() + ceil_ticks(duration)` exceeds
    /// [`embassy_time::Instant::MAX`], the deadline saturates at `Instant::MAX` without panicking.
    /// Callers requiring explicit horizon overflow errors should call [`EmbassyRuntime::try_sleep`].
    fn sleep(&self, duration: Duration) -> Self::SleepFuture<'_> {
        let resolved = saturating_deadline_from(embassy_time::Instant::now(), duration);
        embassy_time::Timer::at(resolved.deadline)
    }
}

impl SwarmRuntime for EmbassyRuntime {
    type TaskHandle = ();

    fn try_spawn<F>(&self, _future: F) -> Result<Self::TaskHandle, SpawnError>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        Err(SpawnError::ExecutorSpawnerRequired)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_tick_conversion_rounds_positive_sub_tick_upward_and_checks_overflow() {
        assert_eq!(checked_duration_to_ticks_ceil(Duration::ZERO), Some(0));

        // 1 nanosecond is strictly positive and smaller than 1 tick (at any TICK_HZ <= 1 GHz);
        // upward rounding guarantees at least 1 tick (never truncated to 0).
        let one_ns = checked_duration_to_ticks_ceil(Duration::from_nanos(1)).unwrap();
        assert!(
            one_ns >= 1,
            "positive sub-tick duration must round up to >= 1 tick"
        );

        // Exact 1 ms should round to exact ticks for standard TICK_HZ >= 1_000, or >= 1 for slower clocks.
        let one_ms = checked_duration_to_ticks_ceil(Duration::from_millis(1)).unwrap();
        assert!(one_ms >= 1);

        // Duration::MAX exceeds u64 ticks for all TICK_HZ >= 1 -> checked returns None, saturating clamps.
        assert_eq!(checked_duration_to_ticks_ceil(Duration::MAX), None);
        let (clamped, saturated) = duration_to_embassy_ceil_saturating(Duration::MAX);
        assert_eq!(clamped, embassy_time::Duration::MAX);
        assert!(saturated);
    }

    #[test]
    fn absolute_deadline_handles_nonzero_and_near_max_instants_without_panic() {
        let nonzero = embassy_time::Instant::from_ticks(1_000_000);
        let ok = checked_deadline_from(nonzero, Duration::from_millis(25))
            .expect("normal deadline from nonzero instant must succeed");
        assert!(ok > nonzero);

        // `Instant::MAX` + `Duration::ZERO` stays exact (not overflowed).
        let exact_max = checked_deadline_from(embassy_time::Instant::MAX, Duration::ZERO)
            .expect("zero duration at Instant::MAX must not overflow");
        assert_eq!(exact_max, embassy_time::Instant::MAX);

        // Near `Instant::MAX` + positive sub-tick duration overflows checked, saturates safely.
        let near_max = embassy_time::Instant::from_ticks(u64::MAX - 1);
        let near_ok = checked_deadline_from(near_max, Duration::from_nanos(1));
        if checked_duration_to_ticks_ceil(Duration::from_nanos(1)) == Some(1) {
            assert_eq!(near_ok, Ok(embassy_time::Instant::MAX));
        }

        let at_max_err = checked_deadline_from(embassy_time::Instant::MAX, Duration::from_nanos(1));
        assert!(at_max_err.is_err());

        let resolved = saturating_deadline_from(nonzero, Duration::MAX);
        assert_eq!(resolved.deadline, embassy_time::Instant::MAX);
        assert!(resolved.saturated_at_horizon);

        let resolved_near = saturating_deadline_from(near_max, Duration::from_secs(10));
        assert_eq!(resolved_near.deadline, embassy_time::Instant::MAX);
        assert!(resolved_near.saturated_at_horizon);
    }

    #[test]
    fn embassy_runtime_without_spawner_never_invokes_token_constructor() {
        let rt = EmbassyRuntime::new();
        assert!(!rt.has_spawner());
        assert_eq!(
            rt.try_spawn(async {}),
            Err(SpawnError::ExecutorSpawnerRequired)
        );
        let mut called = false;
        let res = rt.try_spawn_task::<()>(|| {
            called = true;
            Err(embassy_executor::SpawnError::Busy)
        });
        assert_eq!(res, Err(SpawnError::ExecutorSpawnerRequired));
        assert!(
            !called,
            "make_token must not execute when no spawner is attached"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn aligned_clock_hook_is_invoked_by_now() {
        fn aligned_now() -> u64 {
            embassy_time::Instant::now().as_millis()
        }
        let rt = EmbassyRuntime::with_aligned_clock(aligned_now);
        let t0 = rt.now();
        let t1 = rt.now();
        assert!(t1 >= t0);
    }

    #[cfg(all(feature = "std", feature = "queue-utils"))]
    #[test]
    fn generic_timer_queue_pressure_below_at_and_over_capacity() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::task::{Wake, Waker};

        struct CountingWake(AtomicUsize);
        impl Wake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let mut queue: embassy_time_queue_utils::queue_generic::ConstGenericQueue<8> =
            embassy_time_queue_utils::queue_generic::ConstGenericQueue::new();
        let wake_counts: std::vec::Vec<Arc<CountingWake>> = (0..10)
            .map(|_| Arc::new(CountingWake(AtomicUsize::new(0))))
            .collect();
        let wakers: std::vec::Vec<Waker> = wake_counts
            .iter()
            .map(|c| Waker::from(Arc::clone(c)))
            .collect();

        // 1. Below capacity (4/8): zero premature evictions.
        for (idx, waker) in wakers.iter().take(4).enumerate() {
            assert!(queue.schedule_wake(100 + idx as u64, waker));
        }
        let total_wakes_below: usize = wake_counts.iter().map(|c| c.0.load(Ordering::SeqCst)).sum();
        assert_eq!(total_wakes_below, 0);

        // 2. At capacity (8/8): still zero premature evictions.
        for (idx, waker) in wakers.iter().enumerate().skip(4).take(4) {
            assert!(queue.schedule_wake(100 + idx as u64, waker));
        }
        let total_wakes_at: usize = wake_counts.iter().map(|c| c.0.load(Ordering::SeqCst)).sum();
        assert_eq!(total_wakes_at, 0);

        // 3. Over capacity (9th and 10th distinct timers): bounded storage stays <= 8 by
        //    evicting and waking an existing entry per overflow insertion.
        assert!(queue.schedule_wake(200, &wakers[8]));
        assert!(queue.schedule_wake(201, &wakers[9]));
        let total_wakes_over: usize = wake_counts.iter().map(|c| c.0.load(Ordering::SeqCst)).sum();
        assert_eq!(
            total_wakes_over, 2,
            "each over-capacity insertion must evict and wake exactly one timer"
        );

        // 4. Advancing past all deadlines wakes all remaining 8 queued timers cleanly.
        assert_eq!(queue.next_expiration(300), u64::MAX);
        let total_wakes_final: usize = wake_counts.iter().map(|c| c.0.load(Ordering::SeqCst)).sum();
        assert_eq!(total_wakes_final, 10);
    }
}
