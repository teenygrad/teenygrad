/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! A thread pool for back-to-back short jobs: workers spin between jobs, and sleep
//! only after a spell with none.
//!
//! A model step is thousands of kernel launches, many of them a few microseconds of
//! work on a tensor that fits in cache. Handing each to threads that sleep between
//! jobs costs an OS wake-up per thread per launch, tens of microseconds, which is
//! more than the work. Here a job is published by bumping an epoch counter that idle
//! workers are already watching, so a launch reaches them in well under a
//! microsecond while launches keep coming. A worker that has seen no job for
//! [`SpinPool::new`]'s `spin` sleeps on a condvar, so an idle process does not keep
//! its cores busy.
//!
//! With [`SpinPool::run`] the calling thread runs the job too, then waits for the
//! workers to finish it, so a pool [`SpinPool::new`] makes for `n` threads has `n - 1`
//! workers. It waits even while unwinding from a panic in its own share of the job,
//! and a worker that panics still counts itself out; `run` then panics too, so no
//! panic is lost and no job outlives the borrow it was handed.
//!
//! With [`SpinPool::run_on_workers`] the caller only publishes the job and waits: it
//! runs on the workers alone. A thread that drives several pools, or that must stay
//! off the cores a pool is pinned to, uses this, and makes its pool with
//! [`SpinPool::with_workers`], which counts workers rather than threads.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The job in flight: a type-erased `&(dyn Fn() + Sync)`, valid while it runs.
///
/// [`SpinPool::run`] does not return until every worker has finished with it, which
/// is what makes handing a borrowed closure to other threads sound.
#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn() + Sync));

// Safety: the pointee is `Sync`, and `SpinPool::run` keeps it alive until every
// worker is done with it.
unsafe impl Send for JobPtr {}

struct Shared {
    /// Bumped once per job; a worker runs the job when it sees a new value.
    epoch: AtomicU64,
    /// The current job. Written before `epoch` is bumped and read after a worker
    /// sees the bump.
    job: Mutex<Option<JobPtr>>,
    /// Workers yet to finish the current job.
    pending: AtomicUsize,
    /// Workers asleep on `wake`, so a job knows whether to notify.
    sleepers: AtomicUsize,
    /// Guards the sleep/wake handshake.
    lock: Mutex<()>,
    wake: Condvar,
    /// How long a worker spins without a job before sleeping.
    spin: Duration,
    /// Set when the pool is dropped.
    shutdown: std::sync::atomic::AtomicBool,
    /// Set by a worker whose run of the current job panicked.
    panicked: std::sync::atomic::AtomicBool,
}

/// Waits, when dropped, until every worker has finished the current job. Dropped on
/// every way out of [`SpinPool::run`], unwinding included, so the job's borrow cannot
/// end while a worker still runs it.
struct WaitForWorkers<'a>(&'a Shared);

impl Drop for WaitForWorkers<'_> {
    fn drop(&mut self) {
        while self.0.pending.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

/// See the module docs.
pub struct SpinPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// One job at a time: the epoch and the pending count describe a single job.
    running: Mutex<()>,
}

impl SpinPool {
    /// A pool of `threads` threads counting the caller, so `threads - 1` workers.
    /// `start` runs first on each worker, with its index. Workers are named `<name>-<index>`.
    pub fn new(
        name: &str,
        threads: usize,
        spin: Duration,
        start: impl Fn(usize) + Send + Sync + 'static,
    ) -> Self {
        Self::spawn(name, threads.saturating_sub(1), spin, start)
    }

    /// A pool of `workers` workers, not counting the caller: what
    /// [`SpinPool::run_on_workers`] runs a job on. `start` runs first on each worker,
    /// with its index. Workers are named `<name>-<index>`.
    ///
    /// # Panics
    /// If `workers` is zero: such a pool could run no job without its caller.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the per-group pools (#362) are the first callers")
    )]
    pub fn with_workers(
        name: &str,
        workers: usize,
        spin: Duration,
        start: impl Fn(usize) + Send + Sync + 'static,
    ) -> Self {
        assert!(
            workers > 0,
            "SpinPool::with_workers(\"{name}\", 0, ..): a pool that runs jobs without its caller needs at least one worker"
        );
        Self::spawn(name, workers, spin, start)
    }

    fn spawn(
        name: &str,
        workers: usize,
        spin: Duration,
        start: impl Fn(usize) + Send + Sync + 'static,
    ) -> Self {
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            job: Mutex::new(None),
            pending: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            spin,
            shutdown: std::sync::atomic::AtomicBool::new(false),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let start = Arc::new(start);
        let workers = (0..workers)
            .map(|i| {
                let shared = Arc::clone(&shared);
                let start = Arc::clone(&start);
                std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || {
                        start(i);
                        worker(&shared);
                    })
                    .expect("spawning a launcher thread")
            })
            .collect();
        Self {
            shared,
            workers,
            running: Mutex::new(()),
        }
    }

    /// Threads a [`SpinPool::run`] job runs on, counting the caller.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Threads a [`SpinPool::run_on_workers`] job runs on: the workers alone.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the per-group pools (#362) are the first callers")
    )]
    pub fn workers(&self) -> usize {
        self.workers.len()
    }

    /// Runs `job` on every thread of the pool, the caller included, and returns once
    /// all of them have finished it.
    ///
    /// # Panics
    /// If `job` panics on any thread: on the caller, once the workers have finished;
    /// on a worker, after the job is done everywhere.
    pub fn run(&self, job: &(dyn Fn() + Sync)) {
        let _one_job = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        if self.workers.is_empty() {
            job();
            return;
        }
        let wait = self.publish(job);
        job();
        drop(wait);
        self.report_worker_panic();
    }

    /// Runs `job` on every worker, not on the caller, and returns once all of them
    /// have finished it. The caller spins until then.
    ///
    /// # Panics
    /// If the pool has no workers, which only [`SpinPool::new`] with one thread
    /// makes; or, after the job is done everywhere, if it panicked on a worker.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the per-group pools (#362) are the first callers")
    )]
    pub fn run_on_workers(&self, job: &(dyn Fn() + Sync)) {
        assert!(
            !self.workers.is_empty(),
            "SpinPool::run_on_workers on a pool with no workers: make it with SpinPool::with_workers, or use SpinPool::run"
        );
        let _one_job = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        drop(self.publish(job));
        self.report_worker_panic();
    }

    /// Hands `job` to every worker. The returned guard waits for them to finish it
    /// when dropped; the caller must hold `running` and keep `job` borrowed until then.
    fn publish(&self, job: &(dyn Fn() + Sync)) -> WaitForWorkers<'_> {
        let shared = &*self.shared;
        // Safety: erases the borrow's lifetime. The pointer is only dereferenced by
        // workers that count themselves out through `pending`, even when the job
        // panics, and the returned `WaitForWorkers` waits for `pending` to reach zero
        // before `job`'s borrow ends, on every way out of the caller.
        let ptr: *const (dyn Fn() + Sync + 'static) =
            unsafe { std::mem::transmute(job as *const (dyn Fn() + Sync)) };
        *shared.job.lock().unwrap_or_else(PoisonError::into_inner) = Some(JobPtr(ptr));
        shared.pending.store(self.workers.len(), Ordering::SeqCst);
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        if shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = shared.lock.lock().unwrap_or_else(PoisonError::into_inner);
            shared.wake.notify_all();
        }
        WaitForWorkers(shared)
    }

    fn report_worker_panic(&self) {
        assert!(
            !self.shared.panicked.swap(false, Ordering::SeqCst),
            "a launcher thread panicked while running a job"
        );
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.wake.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker(shared: &Shared) {
    // The epoch the pool was created with, not whatever it reads now: a job published
    // before this thread got here would otherwise look already seen, and its caller
    // would wait for this worker forever.
    let mut seen = 0;
    loop {
        // Spin for a new epoch, then sleep until one arrives.
        let spun_from = Instant::now();
        let mut polls = 0u32;
        loop {
            if shared.epoch.load(Ordering::Acquire) != seen {
                break;
            }
            std::hint::spin_loop();
            polls = polls.wrapping_add(1);
            // Reading the clock every poll would cost more than the poll.
            if polls.is_multiple_of(1024) && spun_from.elapsed() >= shared.spin {
                let guard = shared.lock.lock().unwrap_or_else(PoisonError::into_inner);
                shared.sleepers.fetch_add(1, Ordering::SeqCst);
                // The epoch is re-read under the lock, after counting this worker as
                // a sleeper: a job bumped before the count is seen here, and one
                // bumped after it sees the count and notifies under the same lock.
                let guard = shared
                    .wake
                    .wait_while(guard, |_| shared.epoch.load(Ordering::SeqCst) == seen)
                    .unwrap_or_else(PoisonError::into_inner);
                shared.sleepers.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                break;
            }
        }
        seen = shared.epoch.load(Ordering::Acquire);
        if shared.shutdown.load(Ordering::SeqCst) {
            return;
        }
        let job = *shared.job.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(JobPtr(ptr)) = job {
            // Caught, so this worker still counts itself out below: otherwise the
            // caller would wait for it forever. `run` reports the panic.
            // Safety: see `SpinPool::run`.
            let ran =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*ptr)() }));
            if ran.is_err() {
                shared.panicked.store(true, Ordering::SeqCst);
            }
        }
        shared.pending.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn test_every_thread_runs_every_job() {
        let pool = SpinPool::new("test", 4, Duration::from_micros(50), |_| {});
        let count = AtomicU64::new(0);
        for _ in 0..1000 {
            pool.run(&|| {
                count.fetch_add(1, Ordering::Relaxed);
            });
        }
        assert_eq!(count.load(Ordering::Relaxed), 4 * 1000);
    }

    #[test]
    fn test_panic_on_the_caller_waits_for_the_workers() {
        let pool = SpinPool::new("test", 4, Duration::from_micros(50), |_| {});
        let caller = std::thread::current().id();
        let finished = AtomicU64::new(0);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(&|| {
                if std::thread::current().id() == caller {
                    panic!("the caller's share");
                }
                // Outlast the caller's panic, so an early return would be seen.
                std::thread::sleep(Duration::from_millis(20));
                finished.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(unwound.is_err());
        assert_eq!(finished.load(Ordering::SeqCst), 3);
        // The pool still works afterwards.
        let count = AtomicU64::new(0);
        pool.run(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn test_panic_on_a_worker_is_reported_not_hung_on() {
        let pool = SpinPool::new("test", 4, Duration::from_micros(50), |_| {});
        let caller = std::thread::current().id();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(&|| {
                if std::thread::current().id() != caller {
                    panic!("a worker's share");
                }
            });
        }));
        assert!(unwound.is_err());
        let count = AtomicU64::new(0);
        pool.run(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn test_workers_wake_after_sleeping() {
        // A spin budget far shorter than the pause, so the workers are asleep when
        // the second job arrives.
        let pool = SpinPool::new("test", 3, Duration::from_micros(1), |_| {});
        let count = AtomicU64::new(0);
        pool.run(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        std::thread::sleep(Duration::from_millis(20));
        pool.run(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn test_job_sees_writes_made_before_it_and_the_caller_sees_its_writes() {
        let pool = SpinPool::new("test", 4, Duration::from_micros(50), |_| {});
        let slots: Vec<AtomicU64> = (0..4).map(|_| AtomicU64::new(0)).collect();
        let next = AtomicUsize::new(0);
        for round in 1..=200u64 {
            next.store(0, Ordering::Relaxed);
            pool.run(&|| {
                let i = next.fetch_add(1, Ordering::Relaxed);
                slots[i].store(round, Ordering::Relaxed);
            });
            assert!(slots.iter().all(|s| s.load(Ordering::Relaxed) == round));
        }
    }

    /// The thread ids that ran one job.
    fn ran_on(pool: &SpinPool, on_workers: bool) -> Vec<std::thread::ThreadId> {
        let ids = Mutex::new(Vec::new());
        let job = || ids.lock().unwrap().push(std::thread::current().id());
        if on_workers {
            pool.run_on_workers(&job);
        } else {
            pool.run(&job);
        }
        ids.into_inner().unwrap()
    }

    #[test]
    fn test_run_on_workers_excludes_the_caller() {
        let pool = SpinPool::with_workers("test", 4, Duration::from_micros(50), |_| {});
        assert_eq!(pool.workers(), 4);
        let caller = std::thread::current().id();
        for _ in 0..20 {
            let mut ids = ran_on(&pool, true);
            assert!(
                !ids.contains(&caller),
                "the caller ran a run_on_workers job"
            );
            assert_eq!(ids.len(), 4);
            ids.sort_by_key(|id| format!("{id:?}"));
            ids.dedup();
            assert_eq!(ids.len(), 4, "each of the 4 workers runs the job once");
        }
    }

    #[test]
    fn test_run_still_includes_the_caller() {
        let pool = SpinPool::new("test", 4, Duration::from_micros(50), |_| {});
        assert_eq!(pool.threads(), 4);
        let caller = std::thread::current().id();
        let mut ids = ran_on(&pool, false);
        assert!(
            ids.contains(&caller),
            "the caller ran no share of a run job"
        );
        assert_eq!(ids.len(), 4);
        ids.sort_by_key(|id| format!("{id:?}"));
        ids.dedup();
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn test_run_on_a_with_workers_pool_adds_the_caller() {
        let pool = SpinPool::with_workers("test", 2, Duration::from_micros(50), |_| {});
        assert_eq!(pool.threads(), 3);
        assert!(ran_on(&pool, false).contains(&std::thread::current().id()));
        assert_eq!(ran_on(&pool, true).len(), 2);
    }

    #[test]
    fn test_run_on_workers_reports_a_worker_panic_and_recovers() {
        let pool = SpinPool::with_workers("test", 3, Duration::from_micros(50), |_| {});
        let first = AtomicUsize::new(0);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_on_workers(&|| {
                if first.fetch_add(1, Ordering::SeqCst) == 0 {
                    panic!("one worker's share");
                }
            });
        }));
        assert!(unwound.is_err());
        assert_eq!(first.load(Ordering::SeqCst), 3);
        let count = AtomicU64::new(0);
        pool.run_on_workers(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_run_on_workers_wakes_sleeping_workers() {
        let pool = SpinPool::with_workers("test", 2, Duration::from_micros(1), |_| {});
        let count = AtomicU64::new(0);
        pool.run_on_workers(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        std::thread::sleep(Duration::from_millis(20));
        pool.run_on_workers(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 4);
    }

    #[test]
    #[should_panic(expected = "needs at least one worker")]
    fn test_with_workers_refuses_zero_workers() {
        SpinPool::with_workers("test", 0, Duration::from_micros(50), |_| {});
    }

    #[test]
    #[should_panic(expected = "pool with no workers")]
    fn test_run_on_workers_refuses_a_pool_with_no_workers() {
        let pool = SpinPool::new("test", 1, Duration::from_micros(50), |_| {});
        pool.run_on_workers(&|| {});
    }

    #[test]
    fn test_one_thread_pool_runs_on_the_caller() {
        let pool = SpinPool::new("test", 1, Duration::from_micros(50), |_| {});
        let count = AtomicU64::new(0);
        pool.run(&|| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 1);
    }
}
