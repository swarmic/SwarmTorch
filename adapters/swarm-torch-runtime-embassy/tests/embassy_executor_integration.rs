use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use core::time::Duration;
use std::sync::{mpsc, Arc};
use std::task::{Wake, Waker};

use swarm_torch_runtime_embassy::{
    embassy_executor, embassy_time, EmbassyRuntime, SpawnError, SwarmClock,
};

struct NoopWake;
// Separate allocations preserve distinct timer-queue identities.
#[allow(unknown_lints, clippy::manual_noop_waker)]
impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

#[embassy_executor::task]
async fn sleep_and_report_worker(rt: EmbassyRuntime, tx: mpsc::SyncSender<(u64, u64)>) {
    let t0 = rt.now();
    // Exercise both positive sub-tick upward rounding and millisecond sleep on real executor.
    rt.sleep(Duration::from_nanos(1)).await;
    rt.sleep(Duration::from_millis(10)).await;
    let t1 = rt.now();
    let _ = tx.send((t0, t1));
}

#[embassy_executor::task]
async fn local_not_send_worker(tx: mpsc::SyncSender<u32>) {
    let _not_send = std::rc::Rc::new(7u32);
    let _ = tx.send(*_not_send);
}

#[test]
fn embassy_executor_010_spawns_via_send_and_local_spawners_and_maps_busy_capacity() {
    let (res_tx, res_rx) = mpsc::sync_channel(1);
    let (busy_tx, busy_rx) = mpsc::sync_channel(1);
    let (local_tx, local_rx) = mpsc::sync_channel(1);

    std::thread::spawn(move || {
        let executor: &'static mut embassy_executor::Executor =
            Box::leak(Box::new(embassy_executor::Executor::new()));
        executor.run(move |spawner| {
            let rt = EmbassyRuntime::with_spawner(spawner.make_send());

            // 1. Static task admission consumes SpawnToken cleanly.
            let first = rt.try_spawn_task(|| sleep_and_report_worker(rt.clone(), res_tx.clone()));
            assert_eq!(first, Ok(()));

            // 2. Pool exhaustion (default pool_size = 1) maps to SpawnError::CapacityExhausted
            //    without dropping a SpawnToken or panicking.
            let second = rt.try_spawn_task(|| sleep_and_report_worker(rt.clone(), res_tx));
            let _ = busy_tx.send(second);

            // 3. `!Send` task admission works via local `Spawner`, and pool exhaustion maps
            //    to `SpawnError::CapacityExhausted` without dropping an admitted `SpawnToken`.
            let local_first = EmbassyRuntime::try_spawn_local_task(&spawner, || {
                local_not_send_worker(local_tx.clone())
            });
            assert_eq!(local_first, Ok(()));
            let local_second =
                EmbassyRuntime::try_spawn_local_task(&spawner, || local_not_send_worker(local_tx));
            assert_eq!(local_second, Err(SpawnError::CapacityExhausted));
        });
    });

    let second_spawn = busy_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Embassy Executor init must report second spawn result");
    assert_eq!(second_spawn, Err(SpawnError::CapacityExhausted));

    let local_val = local_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("local !Send task must execute");
    assert_eq!(local_val, 7);

    let (t0, t1) = res_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("Embassy task timer must wake and finish");
    assert!(
        t1 >= t0,
        "Embassy clock must progress monotonically across Timer::at sleeps (t0={t0}, t1={t1})"
    );
}

#[test]
fn embassy_sleep_and_try_sleep_handle_nonzero_instant_overflow_and_max_horizon_without_panic() {
    let rt = EmbassyRuntime::new();
    // Ensure Instant::now() is strictly nonzero before constructing a Duration::MAX sleep.
    while embassy_time::Instant::now().as_ticks() == 0 {
        std::thread::sleep(Duration::from_micros(50));
    }
    assert!(embassy_time::Instant::now().as_ticks() > 0);

    // `try_sleep(Duration::MAX)` must fail closed with DeadlineOverflowError rather than panicking.
    let overflow = rt.try_sleep(Duration::MAX);
    assert!(overflow.is_err());

    // `SwarmClock::sleep(Duration::MAX)` must construct and poll cleanly at nonzero time without
    // triggering `embassy_time::Timer::after`'s `Instant::now() + duration` overflow panic.
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut max_sleep = rt.sleep(Duration::MAX);
    assert!(matches!(
        Pin::new(&mut max_sleep).poll(&mut cx),
        Poll::Pending
    ));
    // Re-polling still returns Pending cleanly without panicking.
    assert!(matches!(
        Pin::new(&mut max_sleep).poll(&mut cx),
        Poll::Pending
    ));

    // Zero-duration sleep completes after Embassy Timer's single-yield contract (distinct waker
    // avoids `Waker::will_wake` collision with `max_sleep` in the host generic timer queue).
    let zero_waker = Waker::from(Arc::new(NoopWake));
    assert!(!waker.will_wake(&zero_waker));
    let mut zero_cx = Context::from_waker(&zero_waker);
    let mut zero_sleep = rt
        .try_sleep(Duration::ZERO)
        .expect("zero-duration try_sleep must succeed");
    assert!(matches!(
        Pin::new(&mut zero_sleep).poll(&mut zero_cx),
        Poll::Pending
    ));
    assert!(matches!(
        Pin::new(&mut zero_sleep).poll(&mut zero_cx),
        Poll::Ready(())
    ));
}
