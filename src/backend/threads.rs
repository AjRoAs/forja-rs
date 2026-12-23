//! Threads for short parallel loops: the products and attention of one token take 20 to 100 us each,
//! and waking Rayon's sleeping threads for every one costs a good part of that.
//!
//! The threads here keep looking for work for a moment after a loop, and then sleep. The caller
//! works too and only waits for tasks that another thread has already taken, so that on a loaded
//! machine a thread without a core does not hold up the loop.

use rayon::prelude::*;
use std::sync::Mutex;

/// Runs `f(i)` for `0..tasks` on several threads.
///
/// Inside a Rayon pool the loop runs on that pool, which the caller chose; also when another
/// thread is already running a loop here.
pub(super) fn run(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    if tasks <= 1 || rayon::current_num_threads() == 1 {
        return (0..tasks).for_each(f);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if rayon::current_thread_index().is_none() && pool::run(tasks, f) {
        return;
    }
    (0..tasks).into_par_iter().for_each(f);
}

/// [`run`] with memory for each task, made by `init` or left by a task that has ended.
pub(super) fn run_with<T: Send>(
    tasks: usize,
    init: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, usize) + Sync,
) {
    let idle = Mutex::new(Vec::new());
    run(tasks, &|i| {
        let free = idle.lock().unwrap().pop();
        let mut memory = free.unwrap_or_else(&init);
        f(&mut memory, i);
        idle.lock().unwrap().push(memory);
    });
}

#[cfg(not(target_arch = "wasm32"))]
mod pool {
    use std::any::Any;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// How long an idle thread looks for work before it sleeps: longer than what a model does
    /// between two loops, short enough not to be noticed when nothing runs.
    const SPIN: Duration = Duration::from_micros(200);

    struct Job<'a> {
        f: &'a (dyn Fn(usize) + Sync),
        done: AtomicUsize,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
    }

    struct Pool {
        /// Threads besides the caller.
        helpers: usize,
        /// Held by the thread whose loop is running.
        owner: Mutex<()>,
        /// The number of the loop in the high half and its next task in the low one.
        next: AtomicU64,
        tasks: AtomicU64,
        job: AtomicPtr<Job<'static>>,
        sleeping: Mutex<usize>,
        /// The same count, to read without the lock.
        sleepers: AtomicUsize,
        wake: Condvar,
    }

    /// One thread per physical core this process may use: the products are bound by memory and by
    /// the vector units, which the two threads of a core share.
    fn cores() -> usize {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let siblings = |i: usize| {
            let path = format!("/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list");
            std::fs::read_to_string(path).ok()
        };
        let mut all: Vec<String> = (0..1024).map_while(siblings).collect();
        let logical = all.len();
        all.sort();
        all.dedup();
        if all.is_empty() || threads < logical {
            // Unknown, or limited to some processors, which may well be cores of their own.
            return threads;
        }
        all.len()
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<&'static Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let pool: &'static Pool = Box::leak(Box::new(Pool {
                helpers: cores().min(rayon::current_num_threads()) - 1,
                owner: Mutex::new(()),
                next: AtomicU64::new(0),
                tasks: AtomicU64::new(0),
                job: AtomicPtr::new(std::ptr::null_mut()),
                sleeping: Mutex::new(0),
                sleepers: AtomicUsize::new(0),
                wake: Condvar::new(),
            }));
            for i in 0..pool.helpers {
                std::thread::Builder::new()
                    .name(format!("forja-{i}"))
                    .spawn(|| pool.help())
                    .expect("starting a thread");
            }
            pool
        })
    }

    impl Pool {
        /// Takes and runs one task. False if there is none.
        fn step(&self) -> bool {
            let at = self.next.load(SeqCst);
            let (tasks, job) = (self.tasks.load(SeqCst), self.job.load(SeqCst));
            if at & 0xffff_ffff >= tasks
                || self
                    .next
                    .compare_exchange(at, at + 1, SeqCst, SeqCst)
                    .is_err()
            {
                // Also when another thread took this task first: look again.
                return at & 0xffff_ffff < tasks;
            }
            // SAFETY: the exchange proves that loop `at >> 32` was still open, so `tasks` and `job`
            // are its own, and its caller keeps the job alive until this task counts as done.
            let job = unsafe { &*job };
            let i = (at & 0xffff_ffff) as usize;
            if let Err(e) = catch_unwind(AssertUnwindSafe(|| (job.f)(i))) {
                job.panic.lock().unwrap().get_or_insert(e);
            }
            job.done.fetch_add(1, Release);
            true
        }

        fn open(&self) -> bool {
            self.next.load(SeqCst) & 0xffff_ffff < self.tasks.load(SeqCst)
        }

        fn help(&self) {
            loop {
                let idle = Instant::now();
                let mut spins = 0u32;
                while !self.step() {
                    std::hint::spin_loop();
                    spins += 1;
                    if spins.is_multiple_of(64) && idle.elapsed() > SPIN {
                        let mut sleeping = self.sleeping.lock().unwrap();
                        *sleeping += 1;
                        self.sleepers.store(*sleeping, SeqCst);
                        // A loop opened before the count went up did not see this thread.
                        while !self.open() {
                            sleeping = self.wake.wait(sleeping).unwrap();
                        }
                        *sleeping -= 1;
                        self.sleepers.store(*sleeping, SeqCst);
                        break;
                    }
                }
            }
        }
    }

    /// False when there is no pool to use or another thread is using it.
    pub fn run(tasks: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
        let pool = pool();
        if pool.helpers == 0 || tasks > u32::MAX as usize {
            return false;
        }
        let Ok(owner) = pool.owner.try_lock() else {
            return false;
        };
        let job = Job {
            f,
            done: AtomicUsize::new(0),
            panic: Mutex::new(None),
        };
        // Close the last loop before changing what its number stands for: with no tasks, nothing
        // can be taken until the new number is in place.
        pool.tasks.store(0, SeqCst);
        pool.job.store((&raw const job).cast_mut().cast(), SeqCst);
        let turn = (pool.next.load(SeqCst) >> 32).wrapping_add(1) << 32;
        pool.next.store(turn, SeqCst);
        pool.tasks.store(tasks as u64, SeqCst);
        if pool.sleepers.load(SeqCst) > 0 {
            // The lock orders this with a thread that is about to sleep.
            drop(pool.sleeping.lock().unwrap());
            pool.wake.notify_all();
        }
        while pool.step() {}
        let mut spins = 0u32;
        while job.done.load(Acquire) < tasks {
            std::hint::spin_loop();
            spins += 1;
            if spins > 4096 {
                // Whoever has the last task may need this core.
                std::thread::yield_now();
            }
        }
        drop(owner);
        let panic = job.panic.lock().unwrap().take();
        if let Some(e) = panic {
            resume_unwind(e);
        }
        true
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Many short loops in a row, from several threads at once: every task runs exactly once, and
    /// only while its loop does.
    #[test]
    fn every_task_runs_once() {
        std::thread::scope(|s| {
            for t in 0..3 {
                s.spawn(move || {
                    for round in 0..4000 {
                        let tasks = 1 + (round * 7 + t) % 40;
                        let seen: Vec<AtomicUsize> =
                            (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                        run(tasks, &|i| {
                            seen[i].fetch_add(1, Ordering::Relaxed);
                        });
                        assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1));
                        if round % 1000 == 999 {
                            // Long enough for the threads to go to sleep.
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let r = std::panic::catch_unwind(|| run(64, &|i| assert!(i != 40, "task 40")));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        run(64, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.into_inner(), 64);
    }
}
