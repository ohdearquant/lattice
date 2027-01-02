//! One text on several threads, for a processor without a matrix unit.
//!
//! The rows of the text are cut into blocks. A layer has two steps: every block makes its queries,
//! keys and values, and once all of them are there every block attends to them and finishes its
//! rows. A thread takes the next block when it is done with one, so a slow or late thread delays
//! only the block it took. Each sum has one owner, which adds its terms in the order of the plain
//! form, so the bits are the same.
use super::attention::{Store, WINDOW, keys};
use super::{
    Cursor, Encode, Error, F, GROUP, H, LAYERS, MAX_TOKENS, OUT, PANEL, Positions, Sme2, TILE,
    Tower, W, Workspace, add_rows, finite, heads_of, require, slots, space, valid_rows,
};
use lattice_encoder::lanes::{Lanes, has_matrix_unit, without_matrix};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError, RwLock};
use std::thread;

/// Threads and a stop check lent by the application for one call.
pub trait Workers: Sync {
    /// Maximum number of threads including the submitter. Zero stops the call.
    /// One uses the plain form. At most eight threads can be used here.
    fn width(&self) -> usize;
    /// A false value on any participating thread stops the whole batch.
    fn running(&self) -> bool;
    /// Start a separate thread and return immediately. On refusal leave the action
    /// untouched. The caller will do the remaining work. Do not run it inline.
    fn start<'s, 'e: 's>(
        &self,
        scope: &'s thread::Scope<'s, 'e>,
        action: &'s mut (dyn FnMut() + Send),
    ) -> std::io::Result<thread::ScopedJoinHandle<'s, ()>>;
}

/// Extra numerical working storage in bytes, beyond the plain call.
/// Excludes scheduling records, allocator overhead and thread stacks supplied by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra {
    /// Maximum number of additional simultaneous workers.
    pub helpers: usize,
    /// Shared arrays, counted once.
    pub shared: usize,
    /// Private arrays of each additional worker.
    pub each: usize,
}

const MAX_HELPERS: usize = 7;
/// The rows that the loops compute together.
const TOGETHER: usize = 6;
/// Blocks for each thread, so that threads of different speeds end a step together.
const SHARE: usize = 3;

/// Rows of a block. Where the window cuts off earlier rows a block starts with a whole panel.
fn block_rows(m: usize, threads: usize) -> usize {
    let unit = if m <= WINDOW { TOGETHER } else { 3 * PANEL };
    m.div_ceil(SHARE * threads)
        .next_multiple_of(unit)
        .min(TILE / unit * unit)
}

/// The threads beyond the caller's that can find a block to do.
fn helpers(m: usize, width: usize) -> usize {
    let wanted = width.clamp(1, MAX_HELPERS + 1);
    (m.div_ceil(block_rows(m, wanted)) - 1).min(wanted - 1)
}

/// Values of the private arrays for a block of `rows` rows in a text of `m`.
fn private(rows: usize, m: usize) -> usize {
    let global = slots(rows, m, false);
    global.attention.max(global.steps)
}

/// Additional array sizes for a single wrapped text at the requested width.
/// For a batch take the maximum across its texts. Invalid lengths or zero width return None.
///
/// A matrix unit does the work of several threads, so a processor that has one needs no helper.
pub fn extra_workspace(tokens: usize, width: usize) -> Option<Extra> {
    if !(2..=MAX_TOKENS).contains(&tokens) || width == 0 {
        return None;
    }
    let helpers = if has_matrix_unit() {
        0
    } else {
        helpers(tokens, width)
    };
    Some(extra(tokens, helpers))
}

fn extra(m: usize, helpers: usize) -> Extra {
    let private = private(block_rows(m, helpers + 1), m) + F * GROUP;
    Extra {
        helpers,
        // The blocks replace the hidden and projected rows of the plain call.
        shared: if helpers == 0 {
            0
        } else {
            2 * m * W * size_of::<f32>()
        },
        each: if helpers == 0 {
            0
        } else {
            private * size_of::<f32>()
        },
    }
}

struct Block {
    hidden: Vec<f32>,
    /// The queries, later the other rows that a step makes, at last the output rows.
    first: Vec<f32>,
}

pub(super) struct Team<'a> {
    host: &'a dyn Workers,
    tower: &'a Tower,
    scaled: &'a [f32],
    positions: &'a Positions,
    columns: usize,
    /// Rows of every block but the last.
    rows: usize,
    blocks: Vec<Mutex<Block>>,
    /// The keys, then the values, of each block.
    stored: Vec<RwLock<Vec<f32>>>,
    /// Where the matrices and the gains of each step start.
    steps: Vec<[usize; 2]>,
    /// Blocks taken and blocks done, over all steps.
    taken: AtomicUsize,
    done: AtomicUsize,
    ended: AtomicBool,
    error: Mutex<Option<Error>>,
    changed: Condvar,
}

// Wakes the others if this thread panics.
struct Alarm<'a, 'b>(&'a Team<'b>);
impl Drop for Alarm<'_, '_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.end(Error::Stopped);
        }
    }
}

impl<'a> Team<'a> {
    fn new(
        tower: &'a Tower,
        scaled: &'a [f32],
        columns: usize,
        positions: &'a Positions,
        host: &'a dyn Workers,
        rows: usize,
    ) -> Self {
        let mut at = [0, W];
        let mut steps = Vec::with_capacity(2 * LAYERS);
        for layer in 0..LAYERS {
            let d = heads_of(layer).dim;
            steps.push(at);
            at = [at[0] + W * (H * d + 2 * W), at[1] + W + 2 * d];
            steps.push(at);
            at = [at[0] + W * (H * d + 3 * F + 3 * W), at[1] + 4 * W + 1];
        }
        let parts = || scaled.chunks(rows * W);
        Self {
            host,
            tower,
            scaled,
            positions,
            columns,
            rows,
            blocks: parts()
                .map(|hidden| {
                    Mutex::new(Block {
                        hidden: hidden.to_vec(),
                        first: vec![0.; hidden.len() / W * F],
                    })
                })
                .collect(),
            stored: parts()
                .map(|part| RwLock::new(vec![0.; 2 * part.len()]))
                .collect(),
            steps,
            taken: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            ended: AtomicBool::new(false),
            error: Mutex::new(None),
            changed: Condvar::new(),
        }
    }

    fn end(&self, error: Error) {
        let mut first = self.error.lock().unwrap_or_else(PoisonError::into_inner);
        first.get_or_insert(error);
        self.ended.store(true, Ordering::Release);
        self.changed.notify_all();
    }

    /// Waits until `count` blocks are done. False if the call has ended before.
    fn reached(&self, count: usize) -> bool {
        let waiting =
            || !self.ended.load(Ordering::Acquire) && self.done.load(Ordering::Acquire) < count;
        for _ in 0..4096 {
            if !waiting() {
                break;
            }
            std::hint::spin_loop();
        }
        if waiting() {
            let lock = self.error.lock().unwrap_or_else(PoisonError::into_inner);
            let _lock = self
                .changed
                .wait_while(lock, |_| waiting())
                .unwrap_or_else(PoisonError::into_inner);
        }
        !self.ended.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub(super) fn take_part<L: Lanes>(
        &self,
        hardware: Option<&Sme2>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(), Error> {
        let count = self.blocks.len();
        let mut work = Workspace::default();
        let mut asked = 0;
        loop {
            let next = self.taken.fetch_add(1, Ordering::Relaxed);
            let (step, block) = (next / count, next % count);
            if step >= self.steps.len() {
                return Ok(());
            }
            if !self.reached(step * count) || !self.host.running() {
                return Err(Error::Stopped);
            }
            // Once for each layer, as in the plain form.
            while asked <= step / 2 {
                if stop() {
                    return Err(Error::Stopped);
                }
                asked += 1;
            }
            self.advance::<L>(step, block, &mut work, hardware)?;
            if (self.done.fetch_add(1, Ordering::AcqRel) + 1).is_multiple_of(count) {
                let _lock = self.error.lock().unwrap_or_else(PoisonError::into_inner);
                self.changed.notify_all();
            }
        }
    }

    #[inline(always)]
    fn advance<L: Lanes>(
        &self,
        step: usize,
        index: usize,
        work: &mut Workspace,
        hardware: Option<&Sme2>,
    ) -> Result<(), Error> {
        let count = self.scaled.len() / W;
        let start = index * self.rows;
        let scaled = &self.scaled[start * W..];
        let mut block = self.blocks[index]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Block { hidden, first } = &mut *block;
        let m = hidden.len() / W;
        let heads = heads_of(step / 2);
        let width = H * heads.dim;
        let [weights, gains] = self.steps[step];
        let mut at = Cursor {
            rows: m,
            weights: &self.tower.matrices()[weights..],
            gains: &self.tower.gains[gains..],
            panel: (space(&mut work.panel, F * GROUP), hardware),
        };
        let need = slots(m, count, L::MATRIX);
        let shared = space(&mut work.shared, need.attention.max(need.steps));
        if step.is_multiple_of(2) {
            let mut kv = self.stored[index]
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let query = &mut first[..m * width];
            return at.heads::<L>(hidden, query, &mut kv, shared, (self.positions, start));
        }
        let span = keys(heads.local, start..start + m, count);
        let near = span.start / self.rows..span.end.div_ceil(self.rows);
        let guards: Vec<_> = self.stored[near.clone()]
            .iter()
            .map(|part| part.read().unwrap_or_else(PoisonError::into_inner))
            .collect();
        let parts: Vec<&[f32]> = guards.iter().map(|part| part.as_slice()).collect();
        let store = Store {
            parts: &parts,
            rows: self.rows,
            first: near.start * self.rows,
        };
        heads.apply::<L>(&mut first[..m * width], (start, count), &store, shared)?;
        let ple_norm = &self.tower.gains[..W];
        let scaled = &scaled[..m * W];
        at.finish::<L>(scaled, ple_norm, hidden, (first, width), shared)?;
        if step + 1 == self.steps.len() {
            at.output::<L>(hidden, &mut first[..m * self.columns], shared)?;
        }
        Ok(())
    }

    fn work(&self, stop: &mut dyn FnMut() -> bool) {
        let alarm = Alarm(self);
        if let Err(error) = without_matrix(Encode::Blocks { team: self, stop }) {
            self.end(error);
        }
        drop(alarm);
    }

    /// The output rows of each block. The thread of the caller asks `stop`.
    fn run(self, helpers: usize, stop: &mut dyn FnMut() -> bool) -> Result<Vec<Vec<f32>>, Error> {
        let mut actions = (0..helpers)
            .map(|_| || self.work(&mut || false))
            .collect::<Vec<_>>();
        thread::scope(|scope| {
            let _alarm = Alarm(&self);
            let mut handles = Vec::with_capacity(helpers);
            for action in &mut actions {
                if let Ok(handle) = self.host.start(scope, action) {
                    handles.push(handle);
                }
            }
            self.work(stop);
            for handle in handles {
                if let Err(payload) = handle.join() {
                    std::panic::resume_unwind(payload);
                }
            }
        });
        if let Some(error) = *self.error.lock().unwrap_or_else(PoisonError::into_inner) {
            return Err(error);
        }
        Ok(self
            .blocks
            .into_iter()
            .map(|block| {
                let Block { hidden, mut first } =
                    block.into_inner().unwrap_or_else(PoisonError::into_inner);
                first.truncate(hidden.len() / W * self.columns);
                first
            })
            .collect())
    }
}

impl Tower {
    /// As [`Tower::sum`], with the threads that `workers` lends.
    pub(crate) fn sum_parallel(
        &self,
        scaled: &[f32],
        columns: usize,
        workers: &dyn Workers,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        match threads_to_add(scaled, workers)? {
            0 => {
                let stop = &mut || !workers.running() || stop();
                self.sum(scaled, columns, &mut Workspace::default(), stop)
            }
            helpers => self.sum_blocks(scaled, columns, workers, helpers, stop),
        }
    }

    /// As [`Tower::states`], with the threads that `workers` lends.
    pub(crate) fn states_parallel(
        &self,
        scaled: &[f32],
        workers: &dyn Workers,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        match threads_to_add(scaled, workers)? {
            0 => {
                let stop = &mut || !workers.running() || stop();
                self.states(scaled, &mut Workspace::default(), stop)
            }
            helpers => {
                let states = self.blocks(scaled, OUT, workers, helpers, stop)?.concat();
                require(finite(&states))?;
                Ok(states)
            }
        }
    }

    fn sum_blocks(
        &self,
        scaled: &[f32],
        columns: usize,
        workers: &dyn Workers,
        helpers: usize,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>, Error> {
        let mut sum = vec![0.; columns];
        for rows in self.blocks(scaled, columns, workers, helpers, stop)? {
            add_rows(&mut sum, &rows);
        }
        require(finite(&sum))?;
        Ok(sum)
    }

    fn blocks(
        &self,
        scaled: &[f32],
        columns: usize,
        workers: &dyn Workers,
        helpers: usize,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>, Error> {
        let m = scaled.len() / W;
        let longer;
        let positions = if m <= MAX_TOKENS {
            self.positions()
        } else {
            longer = Positions::new(m);
            &longer
        };
        let rows = block_rows(m, helpers + 1);
        Team::new(self, scaled, columns, positions, workers, rows).run(helpers, stop)
    }
}

/// None where the caller's own thread has a matrix unit.
fn threads_to_add(scaled: &[f32], workers: &dyn Workers) -> Result<usize, Error> {
    let m = valid_rows(scaled)?;
    match workers.width() {
        0 => Err(Error::Stopped),
        _ if has_matrix_unit() => Ok(0),
        width => Ok(helpers(m, width)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::tests::{rows, tower};
    use std::thread::{Scope, ScopedJoinHandle};

    #[derive(Default)]
    struct Host {
        refuse: usize,
        stop_worker: bool,
        panic_worker: bool,
        starts: AtomicUsize,
        caller: Option<thread::ThreadId>,
    }
    impl Workers for Host {
        fn width(&self) -> usize {
            4
        }
        fn running(&self) -> bool {
            if self.caller.is_some_and(|id| id != thread::current().id()) {
                if self.panic_worker {
                    std::panic::panic_any("worker panic");
                }
                return !self.stop_worker;
            }
            true
        }
        fn start<'s, 'e: 's>(
            &self,
            scope: &'s Scope<'s, 'e>,
            action: &'s mut (dyn FnMut() + Send),
        ) -> std::io::Result<ScopedJoinHandle<'s, ()>> {
            if self.starts.fetch_add(1, Ordering::Relaxed) < self.refuse {
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            thread::Builder::new().spawn_scoped(scope, action)
        }
    }

    fn same_bits(lengths: &[usize], columns: usize) {
        let tower = tower();
        for &m in lengths {
            let input = rows(m);
            let mut work = Workspace::default();
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let plain = tower.sum(&input, columns, &mut work, &mut || false);
            let want = bits(plain.unwrap());
            for (width, refuse) in [(2, 0), (4, 0), (4, 2), (4, 3), (8, 0)] {
                let host = Host {
                    refuse,
                    ..Host::default()
                };
                let count = helpers(m, width);
                assert!(count > 0, "{m} rows at width {width}");
                let got = tower.sum_blocks(&input, columns, &host, count, &mut || false);
                assert_eq!(bits(got.unwrap()), want, "{m} rows at width {width}");
                assert_eq!(host.starts.load(Ordering::Relaxed), count);
            }
            let plain = tower.states(&input, &mut work, &mut || false).unwrap();
            let (host, mut asked) = (Host::default(), 0);
            let parts = tower.blocks(&input, OUT, &host, helpers(m, 4), &mut || {
                asked += 1;
                false
            });
            assert_eq!(bits(parts.unwrap().concat()), bits(plain), "{m} rows");
            assert!(asked <= LAYERS);
        }
    }

    #[test]
    fn blocks_of_rows_give_the_bits_of_the_plain_form() {
        same_bits(&[13], W);
    }

    #[test]
    #[ignore = "texts beyond the window and the position tables, run in release mode"]
    fn blocks_beyond_the_window_give_the_bits_of_the_plain_form() {
        same_bits(&[100, 513, 1023, 1025, 1601, MAX_TOKENS + 7], OUT);
    }

    #[test]
    fn worker_stop_and_panic_reach_the_submitter() {
        let tower = tower();
        let input = rows(13);
        let host = Host {
            caller: Some(thread::current().id()),
            stop_worker: true,
            ..Host::default()
        };
        let stopped = tower.sum_blocks(&input, W, &host, 2, &mut || false);
        assert_eq!(stopped, Err(Error::Stopped));
        let stopped = tower.sum_blocks(&input, W, &Host::default(), 2, &mut || true);
        assert_eq!(stopped, Err(Error::Stopped));
        let fail = Host {
            caller: host.caller,
            panic_worker: true,
            ..Host::default()
        };
        let call = || tower.sum_blocks(&input, W, &fail, 2, &mut || false);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"worker panic"));
    }

    #[test]
    fn blocks_cover_every_length() {
        for m in 1..=4 * MAX_TOKENS {
            for threads in 1..=MAX_HELPERS + 1 {
                let rows = block_rows(m, threads);
                assert!(rows > 0 && rows <= TILE);
                // The keys of a block start with a whole panel once the window cuts them.
                assert!(m <= WINDOW || rows.is_multiple_of(PANEL));
                assert!(helpers(m, threads) < m.div_ceil(rows));
            }
        }
        assert_eq!(helpers(6, 8), 0);
        assert_eq!(helpers(12, 8), 1);
        assert_eq!(helpers(2048, usize::MAX), MAX_HELPERS);
    }

    #[test]
    fn array_budget_is_bounded_for_every_request_length() {
        for m in 2..=MAX_TOKENS {
            let none = extra(m, 0);
            assert_eq!((none.helpers, none.shared, none.each), (0, 0, 0));
            let all = extra(m, helpers(m, usize::MAX));
            assert!(all.each <= 12 * 1024 * 1024, "{m}: {}", all.each);
            assert!(all.shared <= 8 * 1024 * 1024);
        }
        assert_eq!(extra_workspace(12, 0), None);
        assert_eq!(extra_workspace(MAX_TOKENS + 1, 2), None);
    }
}
