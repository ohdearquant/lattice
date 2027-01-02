//! Ordered access to a shared value, with optional bounded fallback.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A plain `Mutex` can be taken again by the thread that has just released it, before the threads
/// that wait for it. One thread with batch after batch then keeps every other one waiting.
pub struct Turns<T> {
    value: Mutex<T>,
    tickets: Mutex<Tickets>,
    called: Condvar,
}

#[derive(Default)]
struct Tickets {
    next: u64,
    now: u64,
    issued: u64,
    admitted: u64,
    active: usize,
}

impl<T> From<T> for Turns<T> {
    fn from(value: T) -> Self {
        Self {
            value: Mutex::new(value),
            tickets: Mutex::default(),
            called: Condvar::new(),
        }
    }
}

impl<T> Turns<T> {
    /// Waits behind earlier requests for the value, then runs `work`.
    pub fn run<R>(&self, work: impl FnOnce(&mut T) -> R) -> R {
        self.wait_for_value().run(work)
    }

    fn wait_for_value(&self) -> End<'_, T> {
        let mut tickets = lock(&self.tickets);
        let mine = tickets.next;
        tickets.next += 1;
        while tickets.now != mine {
            tickets = self
                .called
                .wait(tickets)
                .unwrap_or_else(PoisonError::into_inner);
        }
        End(self, Slot::Value)
    }

    /// A caller that can use either route waits behind earlier such callers. The value goes
    /// first to any callers already waiting for that value alone.
    ///
    /// If `work` returns `None`, release the value before waiting for one of the N fallback slots.
    pub fn run_or<const N: usize, R>(
        &self,
        either: bool,
        work: impl FnOnce(&mut T) -> Option<R>,
        fallback: impl FnOnce() -> R,
    ) -> R {
        const {
            assert!(N > 0);
        }
        let turn = if either {
            self.claim::<N>(true)
        } else {
            self.wait_for_value()
        };
        let _slot = match turn.1 {
            Slot::Fallback => turn,
            Slot::Value => {
                if let Some(out) = turn.run(work) {
                    return out;
                }
                self.claim::<N>(false)
            }
        };
        fallback()
    }

    fn claim<const N: usize>(&self, either: bool) -> End<'_, T> {
        let mut t = lock(&self.tickets);
        let mine = t.issued;
        t.issued += 1;
        while mine != t.admitted || ((!either || t.next != t.now) && t.active >= N) {
            t = self.called.wait(t).unwrap_or_else(PoisonError::into_inner);
        }
        let slot = if either && t.next == t.now {
            t.next += 1;
            Slot::Value
        } else {
            t.active += 1;
            Slot::Fallback
        };
        t.admitted += 1;
        // Multiple completions can wake the next caller before it is at the front.
        let more = t.admitted < t.issued && (t.active < N || t.now == t.next);
        drop(t);
        if more {
            self.called.notify_all();
        }
        End(self, slot)
    }
}

enum Slot {
    Value,
    Fallback,
}

struct End<'a, T>(&'a Turns<T>, Slot);

impl<T> End<'_, T> {
    fn run<R>(self, work: impl FnOnce(&mut T) -> R) -> R {
        // Release the value before the next turn, even when work panics.
        let mut value = lock(&self.0.value);
        work(&mut value)
    }
}

impl<T> Drop for End<'_, T> {
    fn drop(&mut self) {
        let mut t = lock(&self.0.tickets);
        match self.1 {
            Slot::Value => t.now += 1,
            Slot::Fallback => t.active -= 1,
        }
        let waiting = t.now != t.next || t.issued != t.admitted;
        drop(t);
        if waiting {
            self.0.called.notify_all();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::{scope, yield_now};

    #[test]
    fn callers_run_in_the_order_they_asked() {
        let turns = Turns::from(Vec::new());
        scope(|scope| {
            turns.run(|_| {
                for name in 1..=5 {
                    let turns = &turns;
                    scope.spawn(move || turns.run(|order| order.push(name)));
                    wait_for(turns, |q| q.next > name);
                }
            });
            // This thread has just had its turn and asks again at once.
            turns.run(|order| order.push(6));
        });
        turns.run(|order| assert_eq!(*order, [1, 2, 3, 4, 5, 6]));
    }

    fn wait_for<T>(t: &Turns<T>, ready: impl Fn(&Tickets) -> bool) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready(&lock(&t.tickets)) {
            assert!(std::time::Instant::now() < until, "ticket not issued");
            yield_now();
        }
    }

    #[test]
    fn two_fallbacks_can_run_and_the_next_two_wait_in_order() {
        let turns = Turns::from(());
        let t = &turns;
        let _gpu = t.wait_for_value();
        let first = t.claim::<2>(true);
        let second = t.claim::<2>(true);
        assert_eq!(lock(&t.tickets).active, 2);
        let (send, recv) = std::sync::mpsc::channel();
        scope(|s| {
            for i in 3..=4 {
                let tx = send.clone();
                s.spawn(move || t.run_or::<2, _>(true, |_| unreachable!(), || tx.send(i).unwrap()));
                wait_for(t, |q| q.issued == i);
            }
            assert_eq!(lock(&t.tickets).admitted, 2);
            assert!(recv.try_recv().is_err());
            drop(second);
            for i in 3..=4 {
                assert_eq!(
                    recv.recv_timeout(std::time::Duration::from_secs(10))
                        .unwrap(),
                    i
                );
            }
        });
        drop(first);
        assert_eq!(lock(&t.tickets).active, 0);
    }

    #[test]
    fn a_waiting_long_call_precedes_a_short_call_already_in_line() {
        let t = Turns::from(Vec::new());
        let _busy = [(); 2].map(|()| t.claim::<2>(false));
        let record = |either, id| {
            t.run_or::<2, _>(
                either,
                |v| {
                    v.push(id);
                    Some(())
                },
                || unreachable!(),
            )
        };
        scope(|s| {
            let _gpu = t.wait_for_value();
            s.spawn(|| record(true, 2));
            wait_for(&t, |q| q.issued == 3);
            s.spawn(|| record(false, 1));
            wait_for(&t, |q| q.next == 2);
        });
        t.run(|v| assert_eq!(*v, [1, 2]));
    }

    #[test]
    fn both_routes_release_their_slot_on_failure_or_panic() {
        let t = Turns::from(0);
        for either in [true, false] {
            let result = t.run_or::<2, _>(
                either,
                |_| None,
                || {
                    assert!(t.value.try_lock().is_ok());
                    let q = lock(&t.tickets);
                    assert_eq!(q.next, q.now);
                    assert_eq!(q.active, 1);
                    Err::<(), _>("CPU error")
                },
            );
            assert_eq!(result, Err("CPU error"));
            assert_eq!(lock(&t.tickets).active, 0);
        }
        let failed = std::panic::catch_unwind(|| {
            t.run_or::<2, ()>(true, |_| panic!("GPU"), || unreachable!());
        });
        assert!(failed.is_err());
        t.run(|_| {
            let failed = std::panic::catch_unwind(|| {
                t.run_or::<2, ()>(true, |_| unreachable!(), || panic!("CPU"));
            });
            assert!(failed.is_err());
        });
        assert_eq!(lock(&t.tickets).active, 0);
        assert_eq!(t.run_or::<2, _>(true, |v| Some(*v), || unreachable!()), 0);
    }

    #[test]
    fn a_panic_passes_the_turn_on() {
        let turns = Turns::from(0);
        scope(|scope| {
            let failed = scope.spawn(|| turns.run(|_| panic!("expected")));
            assert!(failed.join().is_err());
        });
        assert_eq!(turns.run(|value| *value), 0);
    }
}
