//! Stopping from outside.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Asks a training or an evaluation to stop, from any thread. The training ends the optimizer step
/// it is in, saves a checkpoint from which it continues at the next batch, and returns.
#[derive(Clone, Default)]
pub struct Interrupter(Arc<State>);

#[derive(Default)]
struct State {
    stop: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl Interrupter {
    /// A handle that has not asked for anything. Its clones are the same handle.
    pub fn new() -> Interrupter {
        Interrupter::default()
    }

    /// The first reason given is the one that stays.
    pub fn stop(&self, reason: &str) {
        let mut slot = self.0.reason.lock().unwrap_or_else(PoisonError::into_inner);
        slot.get_or_insert_with(|| reason.into());
        self.0.stop.store(true, Ordering::Release);
    }

    /// Whether somebody asked to stop.
    pub fn should_stop(&self) -> bool {
        self.0.stop.load(Ordering::Acquire)
    }

    /// Why, if somebody asked to stop and said it.
    pub fn reason(&self) -> Option<String> {
        let reason = self.0.reason.lock().unwrap_or_else(PoisonError::into_inner);
        reason.clone().filter(|_| self.should_stop())
    }

    /// Forgets the request, to run again.
    pub fn reset(&self) {
        self.0.stop.store(false, Ordering::Release);
        *self.0.reason.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Stops on Ctrl-C, and on SIGTERM and SIGHUP where they exist. A second signal ends the
    /// process at once. The handler belongs to the whole process: the last interrupter to call this
    /// is the one that gets the signal, and it fails if the program had a handler of its own.
    #[cfg(feature = "ctrlc")]
    pub fn on_ctrl_c(&self) -> crate::Result<()> {
        static TARGET: Mutex<Option<Interrupter>> = Mutex::new(None);
        let mut target = TARGET.lock().unwrap_or_else(PoisonError::into_inner);
        if target.is_none() {
            let handler = || {
                let target = TARGET.lock().unwrap_or_else(PoisonError::into_inner);
                match &*target {
                    Some(t) if !t.should_stop() => t.stop("interrupted by a signal"),
                    _ => std::process::exit(130),
                }
            };
            ctrlc::set_handler(handler)
                .map_err(|e| crate::Error::Config(format!("cannot handle Ctrl-C: {e}")))?;
        }
        *target = Some(self.clone());
        Ok(())
    }
}
