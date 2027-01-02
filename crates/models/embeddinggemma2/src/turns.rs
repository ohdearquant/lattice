//! A value that callers use one at a time, in the order in which they asked.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A plain `Mutex` can be taken again by the thread that has just released it, before the threads
/// that wait for it. One thread with batch after batch then keeps every other one waiting.
pub(crate) struct Turns<T> {
    value: Mutex<T>,
    tickets: Mutex<Tickets>,
    called: Condvar,
}

#[derive(Default)]
struct Tickets {
    next: u64,
    now: u64,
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
    /// Waits until every caller that came before has finished, then runs `work`.
    pub(crate) fn run<R>(&self, work: impl FnOnce(&mut T) -> R) -> R {
        let mut tickets = lock(&self.tickets);
        let mine = tickets.next;
        tickets.next += 1;
        while tickets.now != mine {
            tickets = self
                .called
                .wait(tickets)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(tickets);
        // Dropped after `value`, also when `work` panics.
        let _end = End(self);
        let mut value = lock(&self.value);
        work(&mut value)
    }
}

struct End<'a, T>(&'a Turns<T>);

impl<T> Drop for End<'_, T> {
    fn drop(&mut self) {
        lock(&self.0.tickets).now += 1;
        self.0.called.notify_all();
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
        let asked = |n| {
            while lock(&turns.tickets).next < n {
                yield_now();
            }
        };
        scope(|scope| {
            turns.run(|_| {
                for name in 1..=5 {
                    let turns = &turns;
                    scope.spawn(move || turns.run(|order| order.push(name)));
                    asked(name + 1);
                }
            });
            // This thread has just had its turn and asks again at once.
            turns.run(|order| order.push(6));
        });
        turns.run(|order| assert_eq!(*order, [1, 2, 3, 4, 5, 6]));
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
