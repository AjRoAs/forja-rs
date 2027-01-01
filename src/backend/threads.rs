//! Threads for short parallel loops: the products and attention of one token take 20 to 100 us each,
//! and waking Rayon's sleeping threads for every one costs a good part of that.
//!
//! The threads here keep looking for work for a moment after a loop, and then sleep. The caller
//! works too and only waits for tasks that another thread has already taken, so that on a loaded
//! machine a thread without a core does not hold up the loop.

use std::prelude::v1::*;
use crate::rayon::prelude::*;

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
/// What each thread runs: a loop over the tasks it gets, with memory of its own around it.
type Body<'a> = dyn Fn(&mut dyn Iterator<Item = usize>) + Sync + 'a;

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
thread_local!(static WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Whether this thread has a task of [`whole`]: then it does all of its loops.
fn alone() -> bool {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    return WHOLE.get();
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    false
}

/// [`run`] for tasks with loops of their own, which each thread does without the others. False, with nothing done, if there
/// are no other threads or they are at work.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) fn whole(tasks: usize, init: impl Fn() + Sync, f: impl Fn(usize) + Sync) -> bool {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            WHOLE.set(false);
        }
    }
    if alone() || crate::rayon::current_num_threads() == 1 || crate::rayon::current_thread_index().is_some() {
        return false;
    }
    pool::run(tasks, &|tasks: &mut dyn Iterator<Item = usize>| {
        WHOLE.set(true);
        let _restore = Restore;
        init();
        tasks.for_each(&f);
    })
}

/// Runs `f(i)` for `0..tasks` on several threads.
///
/// Inside a Rayon pool the loop runs on that pool, which the caller chose; also when another
/// thread is already running a loop here.
pub(crate) fn run(tasks: usize, f: impl Fn(usize) + Sync) {
    run_with(tasks, || (), |_, i| f(i));
}

/// Threads that [`run`] takes from here.
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn count() -> usize {
    if alone() {
        return 1;
    }
    let rayon = crate::rayon::current_num_threads();
    if rayon == 1 || crate::rayon::current_thread_index().is_some() {
        return rayon;
    }
    pool::threads()
}

/// [`run`] for loops of 5 to 50 us, which gain nothing from Rayon: the calling thread does all of it
/// inside a Rayon pool, or while another one runs a loop here.
pub(super) fn few(tasks: usize, f: impl Fn(usize) + Sync) {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    if tasks > 1
        && !alone()
        && crate::rayon::current_num_threads() > 1
        && crate::rayon::current_thread_index().is_none()
        && pool::run(tasks, &|tasks: &mut dyn Iterator<Item = usize>| tasks.for_each(&f))
    {
        return;
    }
    (0..tasks).for_each(f);
}

/// [`run`] with memory that `init` makes once for each thread that takes part.
pub(super) fn run_with<T>(
    tasks: usize,
    init: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, usize) + Sync,
) {
    let body = |tasks: &mut dyn Iterator<Item = usize>| {
        let mut memory = init();
        tasks.for_each(|i| f(&mut memory, i));
    };
    if tasks <= 1 || alone() || crate::rayon::current_num_threads() == 1 {
        return body(&mut (0..tasks));
    }
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    if crate::rayon::current_thread_index().is_none() && pool::run(tasks, &body) {
        return;
    }
    (0..tasks)
        .into_par_iter()
        .for_each_init(&init, |memory, i| f(memory, i));
}

/// Runs `f(i)` for `0..tasks` on Rayon's threads, each starting at its own part of the tasks, the
/// same one in every loop, and then helping the others from the end of theirs.
///
/// For loops over large tensors, which are bound by memory. Rayon alone hands the tasks to
/// whichever thread asks first, so the values that one operation left in the caches of a core
/// are read by another core in the next one; with groups of cores that share no cache, that
/// means from memory. `add` of 4 M values took 1.6 times as long that way.
pub(super) fn spread(tasks: usize, f: impl Fn(usize) + Sync) {
    let threads = crate::rayon::current_num_threads();
    if tasks <= 1 || alone() || threads == 1 {
        return (0..tasks).for_each(f);
    }
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    if tasks <= u32::MAX as usize {
        let start = |i: usize| (i as u64 * tasks as u64).div_ceil(threads as u64) as usize;
        let parts: Vec<pool::Part> = (0..threads)
            .map(|i| pool::Part::new(start(i), start(i + 1)))
            .collect();
        // One entry per thread. A thread that gets several finds its part done and helps.
        return (0..threads).into_par_iter().for_each(|entry| {
            let me = crate::rayon::current_thread_index().unwrap_or(entry) % threads;
            let others = || (1..threads).map(|i| &parts[(me + i) % threads]);
            let next = || parts[me].take(false).or_else(|| others().find_map(|p| p.take(true)));
            while let Some(i) = next() {
                f(i);
            }
        });
    }
    (0..tasks).into_par_iter().for_each(&f);
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod pool {
    use super::Body;
    use std::any::Any;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// How long an idle thread looks for work before it sleeps: longer than what a model does
    /// between two loops, short enough not to be noticed when nothing runs.
    const SPIN: Duration = Duration::from_micros(200);

    struct Job<'a> {
        body: &'a Body<'a>,
        /// Tasks of the threads that have left the loop.
        done: AtomicUsize,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
    }

    /// Tasks `from..to` of a loop that nobody has taken: `from` in the low half and `to` in the high
    /// one. In a cache line of its own, because its thread writes it in every task.
    #[repr(align(128))]
    pub(super) struct Part(AtomicU64);

    impl Part {
        pub(super) fn new(from: usize, to: usize) -> Part {
            Part(AtomicU64::new(from as u64 | (to as u64) << 32))
        }

        fn set(&self, from: usize, to: usize) {
            self.0.store(from as u64 | (to as u64) << 32, SeqCst);
        }

        /// Takes the first task, or the last one.
        pub(super) fn take(&self, last: bool) -> Option<usize> {
            let mut now = self.0.load(SeqCst);
            loop {
                let (from, to) = (now & 0xffff_ffff, now >> 32);
                if from >= to {
                    return None;
                }
                let (next, task) = if last {
                    (from | (to - 1) << 32, to - 1)
                } else {
                    (now + 1, from)
                };
                match self.0.compare_exchange(now, next, SeqCst, SeqCst) {
                    Ok(_) => return Some(task as usize),
                    Err(other) => now = other,
                }
            }
        }
    }

    struct Pool {
        /// The tasks of every thread, the caller's first. Each does its own part and then helps the
        /// others from their end. So a loop that is repeated gives most tasks to the same thread,
        /// which may still have their data in its caches.
        parts: Vec<Part>,
        /// Held by the thread whose loop is running.
        owner: Mutex<()>,
        /// Goes up with every loop, once its tasks are in `parts`.
        turn: AtomicUsize,
        job: AtomicPtr<Job<'static>>,
        sleeping: Mutex<usize>,
        /// The same count, to read without the lock.
        sleepers: AtomicUsize,
        wake: Condvar,
    }

    /// The tasks one thread gets from a loop.
    struct Taken<'a> {
        pool: &'a Pool,
        thread: usize,
        first: Option<usize>,
        /// Tasks handed out here, which the loop waits for.
        count: usize,
    }

    impl Iterator for Taken<'_> {
        type Item = usize;
        fn next(&mut self) -> Option<usize> {
            let i = self.first.take().or_else(|| self.pool.take(self.thread))?;
            self.count += 1;
            Some(i)
        }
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
            let threads = cores().min(crate::rayon::current_num_threads());
            let pool: &'static Pool = Box::leak(Box::new(Pool {
                parts: (0..threads).map(|_| Part(AtomicU64::new(0))).collect(),
                owner: Mutex::new(()),
                turn: AtomicUsize::new(0),
                job: AtomicPtr::new(std::ptr::null_mut()),
                sleeping: Mutex::new(0),
                sleepers: AtomicUsize::new(0),
                wake: Condvar::new(),
            }));
            for i in 1..threads {
                std::thread::Builder::new()
                    .name(format!("forja-{i}"))
                    .spawn(move || pool.help(i))
                    .expect("starting a thread");
            }
            pool
        })
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(super) fn threads() -> usize {
        pool().parts.len()
    }

    impl Pool {
        /// A task for `thread`, if any is left.
        fn take(&self, thread: usize) -> Option<usize> {
            let count = self.parts.len();
            let others = (1..count).map(|i| &self.parts[(thread + i) % count]);
            self.parts[thread]
                .take(false)
                .or_else(|| others.into_iter().find_map(|p| p.take(true)))
        }

        /// Takes part in the loop that is running. False if it has no tasks left.
        fn join(&self, thread: usize) -> bool {
            let Some(first) = self.take(thread) else {
                return false;
            };
            // SAFETY: a loop puts its job here before its tasks, and does not end until they are
            // done. So this is the job of the task just taken, and it stays valid, as does the
            // loop that any further task comes from, until the tasks count as done below.
            let job = unsafe { &*self.job.load(SeqCst) };
            let mut tasks = Taken {
                pool: self,
                thread,
                first: Some(first),
                count: 0,
            };
            if let Err(e) = catch_unwind(AssertUnwindSafe(|| (job.body)(&mut tasks))) {
                job.panic.lock().unwrap().get_or_insert(e);
            }
            // `first` is still there if making the memory failed.
            let count = tasks.count + tasks.first.is_some() as usize;
            job.done.fetch_add(count, Release);
            true
        }

        fn help(&self, thread: usize) {
            let mut seen = 0;
            loop {
                let idle = Instant::now();
                let mut spins = 0u32;
                while self.turn.load(SeqCst) == seen {
                    std::hint::spin_loop();
                    spins += 1;
                    if spins.is_multiple_of(64) && idle.elapsed() > SPIN {
                        let mut sleeping = self.sleeping.lock().unwrap();
                        *sleeping += 1;
                        self.sleepers.store(*sleeping, SeqCst);
                        // A loop opened before the count went up did not see this thread.
                        while self.turn.load(SeqCst) == seen {
                            sleeping = self.wake.wait(sleeping).unwrap();
                        }
                        *sleeping -= 1;
                        self.sleepers.store(*sleeping, SeqCst);
                    }
                }
                seen = self.turn.load(SeqCst);
                while self.join(thread) {}
            }
        }
    }

    /// False when there is no pool to use or another thread is using it.
    pub fn run(tasks: usize, body: &Body) -> bool {
        let pool = pool();
        let threads = pool.parts.len();
        if threads == 1 || tasks > u32::MAX as usize {
            return false;
        }
        let Ok(owner) = pool.owner.try_lock() else {
            return false;
        };
        let job = Job {
            body,
            done: AtomicUsize::new(0),
            panic: Mutex::new(None),
        };
        // The last loop has no tasks left, so nobody reads the job until there are some.
        pool.job.store((&raw const job).cast_mut().cast(), SeqCst);
        let start = |i: usize| (i as u64 * tasks as u64).div_ceil(threads as u64) as usize;
        for (i, part) in pool.parts.iter().enumerate() {
            part.set(start(i), start(i + 1));
        }
        pool.turn.fetch_add(1, SeqCst);
        if pool.sleepers.load(SeqCst) > 0 {
            // The lock orders this with a thread that is about to sleep.
            drop(pool.sleeping.lock().unwrap());
            pool.wake.notify_all();
        }
        while pool.join(0) {}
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

#[cfg(all(test, feature = "std", not(target_arch = "wasm32")))]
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
                        run(tasks, |i: usize| {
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

    /// Loops with fewer tasks than threads and with more, from outside Rayon and from pools of 1
    /// and 3 threads, several at once: every task runs exactly once.
    #[test]
    fn spread_runs_every_task_once() {
        let rounds = || {
            for tasks in (0..70).chain([257, 1000]) {
                let seen: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                spread(tasks, |i| {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1), "{tasks} tasks");
            }
        };
        std::thread::scope(|s| {
            s.spawn(rounds);
            s.spawn(rounds);
            for threads in [1, 3] {
                s.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
                    pool.unwrap().install(rounds)
                });
            }
        });
    }

    /// The loops inside a task stay in its thread, and afterwards they are shared again. A panic leaves nothing set.
    #[test]
    fn whole_tasks_keep_their_loops() {
        let sums: Vec<AtomicUsize> = (0..50).map(|_| AtomicUsize::new(0)).collect();
        let task = |i: usize| {
            let me = std::thread::current().id();
            let add = |j: usize| {
                assert!(std::thread::current().id() == me);
                sums[i].fetch_add(j, Ordering::Relaxed);
            };
            run(40, add);
            few(40, add);
            spread(40, add);
        };
        // The pool may be at work for another test.
        while !whole(50, || (), task) {
            if crate::rayon::current_num_threads() == 1 || pool::threads() == 1 {
                return;
            }
            std::thread::yield_now();
        }
        assert!(sums.iter().all(|s| s.load(Ordering::Relaxed) == 3 * 780));
        let r = std::panic::catch_unwind(|| while !whole(8, || (), |i| assert!(i != 5, "task 5")) {});
        assert!(r.is_err() && !alone());
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let r = std::panic::catch_unwind(|| run(64, |i| assert!(i != 40, "task 40")));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        run(64, |_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.into_inner(), 64);
    }
}
