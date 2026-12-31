//! Runs the model load on a thread of its own, so that waiting for it needs no particular async
//! runtime.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Wake, Waker};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The load that is running, if one is.
#[derive(Clone, Default)]
pub(super) struct Loading(Arc<Mutex<Option<Attempt>>>);

impl Loading {
    /// Joins the running attempt, or starts `work` on a new thread. The work runs to its end even
    /// when nobody waits for it any more.
    pub(super) fn run(&self, work: impl FnOnce() + Send + 'static) -> Attempt {
        let mut running = lock(&self.0);
        if let Some(attempt) = &*running {
            return attempt.clone();
        }
        let attempt = Attempt::default();
        let (loading, current) = (self.clone(), attempt.clone());
        let thread = std::thread::Builder::new().name("lattice-load".into());
        match thread.spawn(move || {
            let outcome = catch_unwind(AssertUnwindSafe(work)).map_err(|panic| {
                let reason = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str));
                format!("loading panicked: {}", reason.unwrap_or("no message"))
            });
            *lock(&loading.0) = None;
            current.finish(outcome);
        }) {
            Ok(_) => *running = Some(attempt.clone()),
            Err(error) => attempt.finish(Err(format!("no thread to load on: {error}"))),
        }
        attempt
    }
}

#[derive(Default)]
struct State {
    outcome: Option<Result<(), String>>,
    waiting: BTreeMap<u64, Waker>,
    tickets: u64,
}

/// Resolves when the work has ended, with the reason if it panicked or never started.
#[derive(Default)]
pub(super) struct Attempt {
    state: Arc<Mutex<State>>,
    /// This waiter's place in `State::waiting`, taken at its first poll.
    ticket: Option<u64>,
}

impl Attempt {
    fn finish(&self, outcome: Result<(), String>) {
        let waiting = {
            let mut state = lock(&self.state);
            state.outcome = Some(outcome);
            std::mem::take(&mut state.waiting)
        };
        waiting.into_values().for_each(Waker::wake);
    }
}

impl Clone for Attempt {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            ticket: None,
        }
    }
}

impl Future for Attempt {
    type Output = Result<(), String>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let mut state = lock(&this.state);
        if let Some(outcome) = &state.outcome {
            return Poll::Ready(outcome.clone());
        }
        let ticket = *this.ticket.get_or_insert_with(|| {
            state.tickets += 1;
            state.tickets
        });
        let replaced = state.waiting.insert(ticket, context.waker().clone());
        // Dropping a waker can run a task's own drop code, so never under the lock.
        drop(state);
        drop(replaced);
        Poll::Pending
    }
}

impl Drop for Attempt {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket {
            let waker = lock(&self.state).waiting.remove(&ticket);
            drop(waker);
        }
    }
}

struct Unpark(std::thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Runs a future to its end on this thread. For the command-line tools of this crate, which have
/// no async runtime. Not part of the public API.
#[doc(hidden)]
pub fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        std::thread::park();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc::channel;

    #[test]
    fn callers_during_a_load_share_it_and_a_later_one_starts_again() {
        let loading = Loading::default();
        let runs = Arc::new(AtomicUsize::new(0));
        let (release, wait) = channel::<()>();
        let count = runs.clone();
        let first = loading.run(move || {
            wait.recv().unwrap();
            count.fetch_add(1, SeqCst);
        });
        let waiters: Vec<_> = (0..8)
            .map(|_| {
                let attempt = loading.run(|| panic!("a second load started"));
                std::thread::spawn(move || block_on(attempt))
            })
            .collect();
        assert_eq!(runs.load(SeqCst), 0);
        release.send(()).unwrap();
        assert_eq!(block_on(first), Ok(()));
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), Ok(()));
        }
        assert_eq!(runs.load(SeqCst), 1);
        let count = runs.clone();
        let again = loading.run(move || {
            count.fetch_add(1, SeqCst);
        });
        assert_eq!(block_on(again), Ok(()));
        assert_eq!(runs.load(SeqCst), 2);
    }

    #[test]
    fn a_dropped_waiter_leaves_nothing_behind_and_does_not_stop_the_load() {
        let loading = Loading::default();
        let (release, wait) = channel::<()>();
        let (done, ended) = channel();
        let mut attempt = loading.run(move || {
            wait.recv().unwrap();
            done.send(()).unwrap();
        });
        let mut context = Context::from_waker(Waker::noop());
        assert!(Pin::new(&mut attempt).poll(&mut context).is_pending());
        assert!(Pin::new(&mut attempt).poll(&mut context).is_pending());
        let state = attempt.state.clone();
        assert_eq!(lock(&state).waiting.len(), 1);
        drop(attempt);
        assert!(lock(&state).waiting.is_empty());
        release.send(()).unwrap();
        ended.recv().unwrap();
    }

    #[test]
    fn the_end_of_a_load_wakes_the_last_waker_of_each_waiter() {
        struct Count(AtomicUsize);
        impl Wake for Count {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, SeqCst);
            }
        }
        let wakers: Vec<_> = (0..3)
            .map(|_| Arc::new(Count(AtomicUsize::new(0))))
            .collect();
        let mut waiter = Attempt::default();
        let mut other = waiter.clone();
        let poll = |attempt: &mut Attempt, index: usize| {
            let waker = Waker::from(wakers[index].clone());
            Pin::new(attempt).poll(&mut Context::from_waker(&waker))
        };
        assert!(poll(&mut waiter, 0).is_pending());
        assert!(poll(&mut waiter, 1).is_pending());
        assert!(poll(&mut other, 2).is_pending());
        waiter.clone().finish(Ok(()));
        let woken: Vec<_> = wakers.iter().map(|waker| waker.0.load(SeqCst)).collect();
        assert_eq!(woken, [0, 1, 1]);
        assert_eq!(poll(&mut waiter, 1), Poll::Ready(Ok(())));
        assert_eq!(poll(&mut other, 2), Poll::Ready(Ok(())));
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_next_load_can_run() {
        let loading = Loading::default();
        let failed = block_on(loading.run(|| panic!("no {}", "weights")));
        assert_eq!(failed, Err("loading panicked: no weights".into()));
        assert_eq!(block_on(loading.run(|| ())), Ok(()));
    }
}
