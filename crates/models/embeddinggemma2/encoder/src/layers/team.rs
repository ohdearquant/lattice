//! The caller publishes one turned input and independent groups of output columns.
//! A claim covers every term of a sum, so a late worker cannot change the rounding.
use super::{Encode, Error, F, GROUP, MAX_TOKENS, PANEL, Tower, Workspace, chunk, valid_rows};
use lattice_encoder::kernels::Rows;
use lattice_encoder::lanes::{Lanes, dispatch};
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
    /// Shared input and output arrays, counted once.
    pub shared: usize,
    /// One private panel per additional worker.
    pub each: usize,
}

const MAX_HELPERS: usize = 7;
const PANEL_WORDS: usize = F * GROUP;

fn blocks(m: usize) -> usize {
    // Bound the output staging area at four MiB, even for long passages.
    (2 * F / GROUP).min((1 << 20) / (m * GROUP))
}

fn shared_words(m: usize, slots: usize) -> (usize, usize) {
    (m.next_multiple_of(PANEL) * F, m * GROUP * slots)
}

/// Additional array sizes for a single wrapped text at the requested width.
/// For a batch take the maximum across its texts. Invalid lengths or zero width return None.
pub fn extra_workspace(tokens: usize, width: usize) -> Option<Extra> {
    if !(2..=MAX_TOKENS).contains(&tokens) || width == 0 {
        return None;
    }
    let helpers = (width - 1).min(MAX_HELPERS);
    let (input, output) = shared_words(tokens, blocks(tokens));
    Some(Extra {
        helpers,
        shared: if helpers == 0 {
            0
        } else {
            (input + output) * size_of::<f32>()
        },
        each: if helpers == 0 {
            0
        } else {
            PANEL_WORDS * size_of::<f32>()
        },
    })
}

#[derive(Default)]
struct Bell {
    epoch: AtomicUsize,
    sleep: Mutex<()>,
    changed: Condvar,
}
const END: usize = usize::MAX;

impl Bell {
    fn ring(&self, epoch: usize) {
        let _lock = self.sleep.lock().unwrap_or_else(PoisonError::into_inner);
        self.epoch.store(epoch, Ordering::Release);
        self.changed.notify_all();
    }
    fn next(&self, seen: usize) -> usize {
        for _ in 0..512 {
            let current = self.epoch.load(Ordering::Acquire);
            if current != seen {
                return current;
            }
            std::hint::spin_loop();
        }
        let lock = self.sleep.lock().unwrap_or_else(PoisonError::into_inner);
        let _wait = self
            .changed
            .wait_while(lock, |_| self.epoch.load(Ordering::Acquire) == seen)
            .unwrap_or_else(PoisonError::into_inner);
        self.epoch.load(Ordering::Acquire)
    }
}

// Also wake sleepers if the host panics during start or a caller unwinds inside a layer.
struct Close<'a>(&'a Bell);
impl Drop for Close<'_> {
    fn drop(&mut self) {
        self.0.ring(END);
    }
}

struct Job<'a, 'buf> {
    output: Vec<Mutex<&'buf mut [f32]>>,
    input: Vec<f32>,
    matrix: bool,
    weights: &'a [u16],
    inner: usize,
}

pub(super) struct Team<'a, 'buf> {
    host: &'a dyn Workers,
    job: RwLock<Job<'a, 'buf>>,
    next: AtomicUsize,
    stopped: AtomicBool,
    bell: Bell,
}

impl<'a> Team<'a, '_> {
    #[inline(always)]
    fn claim<L: Lanes>(&self, panel: &mut [f32]) {
        let job = self.job.read().unwrap_or_else(PoisonError::into_inner);
        if job.matrix != L::MATRIX {
            return;
        }
        let step = job.inner * GROUP;
        let cols = job.weights.len() / step;
        let input = Rows {
            data: &job.input,
            stride: job.inner,
        };
        loop {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= cols {
                return;
            }
            if self.stopped.load(Ordering::Acquire) || !self.host.running() {
                self.stopped.store(true, Ordering::Release);
                return;
            }
            let mut dst = job.output[idx]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            chunk::<L>(
                input,
                &job.input,
                &job.weights[idx * step..][..step],
                panel,
                &mut dst,
                GROUP,
            );
        }
    }

    #[inline(always)]
    pub(super) fn columns<L: Lanes>(
        &self,
        row: Rows<'_>,
        weights: &'a [u16],
        panel: &mut [f32],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), Error> {
        let m = row.data.len() / row.stride;
        let step = row.stride * GROUP;
        let mut job = self.job.write().unwrap_or_else(PoisonError::into_inner);
        job.inner = row.stride;
        job.matrix = L::MATRIX;
        if L::MATRIX {
            L::turn(row, m, row.stride, &mut job.input)
        } else {
            job.input[..row.data.len()].copy_from_slice(row.data)
        }
        let mut target = 0;
        let mut offset = 0;
        for wave in weights.chunks(step * job.output.len()) {
            job.weights = wave;
            self.next.store(0, Ordering::Relaxed);
            drop(job);
            self.bell.ring(self.bell.epoch.load(Ordering::Relaxed) + 1);
            self.claim::<L>(panel);
            // Every claim holds a read guard through its last store. The writer cannot
            // gather until all those stores have completed, even if a worker ran late.
            job = self.job.write().unwrap_or_else(PoisonError::into_inner);
            if self.stopped.load(Ordering::Acquire) {
                return Err(Error::Stopped);
            }
            for block in &job.output[..wave.len() / step] {
                let dst = &mut *outputs[target];
                let stride = dst.len() / m;
                let src = block.lock().unwrap_or_else(PoisonError::into_inner);
                for (x, y) in dst.chunks_exact_mut(stride).zip(src.chunks_exact(GROUP)) {
                    x[offset..offset + GROUP].copy_from_slice(y);
                }
                offset += GROUP;
                if offset == stride {
                    offset = 0;
                    target += 1;
                }
            }
        }
        debug_assert_eq!((target, offset), (outputs.len(), 0));
        Ok(())
    }

    #[inline(always)]
    pub(super) fn help<L: Lanes>(&self) -> Result<(), Error> {
        if !self.host.running() {
            return Err(Error::Stopped);
        }
        let mut seen = 0;
        let mut panel = vec![0.; PANEL_WORDS];
        loop {
            seen = self.bell.next(seen);
            if seen == END {
                return Ok(());
            }
            self.claim::<L>(&mut panel)
        }
    }
}

impl Tower {
    pub(crate) fn sum_parallel<'a>(
        &'a self,
        scaled: &[f32],
        workers: &'a dyn Workers,
    ) -> Result<Vec<f32>, Error> {
        let m = valid_rows(scaled)?;
        let extra = extra_workspace(m, workers.width()).ok_or(Error::Stopped)?;
        let work = &mut Workspace::default();
        let stop = &mut || !workers.running();
        if extra.helpers == 0 {
            return self.encode(scaled, work, stop, None);
        }
        let mut output = Vec::new();
        Team::new(workers).lend(extra.helpers, m, blocks(m), &mut output, |team| {
            self.encode(scaled, work, stop, team)
        })
    }
}

impl<'a, 'b> Team<'a, 'b> {
    fn new(workers: &'a dyn Workers) -> Self {
        Self {
            host: workers,
            job: RwLock::new(Job {
                input: Vec::new(),
                output: Vec::new(),
                matrix: false,
                weights: &[],
                inner: 1,
            }),
            next: AtomicUsize::new(0),
            stopped: AtomicBool::new(false),
            bell: Bell::default(),
        }
    }
    fn lend<T>(
        &self,
        helpers: usize,
        m: usize,
        slots: usize,
        output: &'b mut Vec<f32>,
        run: impl FnOnce(Option<&Self>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut actions = (0..helpers)
            .map(|_| {
                move || {
                    if dispatch(Encode::Help(self)).is_err() {
                        self.stopped.store(true, Ordering::Release)
                    }
                }
            })
            .collect::<Vec<_>>();
        let actions = &mut actions;
        thread::scope(move |scope| {
            let mut handles = Vec::with_capacity(helpers);
            let close = Close(&self.bell);
            for action in actions {
                if let Ok(h) = self.host.start(scope, action) {
                    handles.push(h)
                }
            }
            if handles.is_empty() {
                return run(None);
            }
            // Helpers wait for the first wave. A host that refuses every start needs no staging.
            {
                let (input, total) = shared_words(m, slots);
                let mut job = self.job.write().unwrap_or_else(PoisonError::into_inner);
                job.input = vec![0.; input];
                *output = vec![0.; total];
                job.output = output.chunks_exact_mut(m * GROUP).map(Mutex::new).collect();
            }
            let value = run(Some(self));
            drop(close);
            for handle in handles {
                if let Err(payload) = handle.join() {
                    std::panic::resume_unwind(payload)
                }
            }
            if self.stopped.load(Ordering::Acquire) {
                Err(Error::Stopped)
            } else {
                value
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Matrices;
    use lattice_encoder::lanes::Pass;
    use std::thread::{Scope, ScopedJoinHandle};

    #[derive(Default)]
    struct Host {
        refuse: usize,
        stop_worker: bool,
        panic_worker: bool,
        starts: AtomicUsize,
        calls: AtomicUsize,
        caller: Option<thread::ThreadId>,
    }
    impl Workers for Host {
        fn width(&self) -> usize {
            4
        }
        fn running(&self) -> bool {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.caller != Some(thread::current().id()) {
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

    struct Run<'a, 'p, 'b> {
        team: Option<&'p Team<'a, 'b>>,
        input: &'p [f32],
        weights: &'a [u16],
    }
    impl Pass for Run<'_, '_, '_> {
        type Out = Result<Vec<u32>, Error>;
        #[inline(always)]
        fn run<L: Lanes>(self) -> Self::Out {
            let m = self.input.len() / GROUP;
            let mut wide = vec![0.; GROUP * GROUP];
            let mut room = vec![0.; m.next_multiple_of(PANEL) * GROUP];
            let mut w = Matrices {
                rows: m,
                weights: self.weights,
                panel: &mut wide,
                team: self.team,
            };
            let mut one = vec![f32::NAN; m * GROUP];
            let mut two = vec![f32::NAN; m * GROUP * 2];
            let mut bits = Vec::new();
            for _ in 0..4 {
                w.columns::<L>(self.input, &mut [&mut one, &mut two], &mut room)?;
                bits.extend(one.iter().chain(&two).map(|x| {
                    assert!(x.is_finite());
                    x.to_bits()
                }));
            }
            assert!(w.weights.is_empty());
            Ok(bits)
        }
    }
    fn exercise(host: &Host) -> Result<Vec<u32>, Error> {
        let m = 17;
        let input = (0..m * GROUP)
            .map(|i| ((i * 13) % 501) as f32 / 216. - 1.)
            .collect::<Vec<_>>();
        let weights = (0..12 * GROUP * GROUP)
            .map(|i| ((((i * 57) % 111) as f32 / 39. - 1.).to_bits() >> 16) as u16)
            .collect::<Vec<_>>();
        let ordinary = dispatch(Run {
            input: &input,
            weights: &weights,
            team: None,
        })?;
        // Two slots for three groups force a wave boundary and repeated input publication.
        let mut buf = Vec::new();
        let team = Team::new(host);
        let parallel = team.lend(host.width() - 1, m, 2, &mut buf, |team| {
            assert_eq!(team.is_none(), host.refuse >= 3);
            dispatch(Run {
                input: &input,
                weights: &weights,
                team,
            })
        })?;
        let job = team.job.into_inner().unwrap();
        if host.refuse >= 3 {
            assert_eq!(job.input.capacity(), 0);
            assert_eq!(job.output.capacity(), 0);
            drop(job);
            assert_eq!(buf.capacity(), 0);
        } else {
            assert_eq!(job.input.len(), m.next_multiple_of(PANEL) * F);
            assert_eq!(job.output.len(), 2);
            assert!(
                job.output
                    .iter()
                    .all(|block| block.lock().unwrap().len() == m * GROUP)
            );
        }
        assert_eq!(ordinary, parallel);
        assert_eq!(host.starts.load(Ordering::Relaxed), 3);
        if host.refuse < 3 {
            assert_eq!(host.calls.load(Ordering::Relaxed), 12 + 3 - host.refuse);
        }
        Ok(parallel)
    }
    #[test]
    fn one_sum_per_column_through_partial_or_total_refusal() {
        for refuse in [0, 1, 3] {
            exercise(&Host {
                refuse,
                ..Host::default()
            })
            .unwrap();
        }
    }
    #[test]
    fn worker_stop_and_panic_reach_the_submitter() {
        let host = Host {
            caller: Some(thread::current().id()),
            stop_worker: true,
            ..Host::default()
        };
        assert_eq!(exercise(&host), Err(Error::Stopped));
        let fail = Host {
            caller: host.caller,
            panic_worker: true,
            refuse: 2,
            ..Host::default()
        };
        let panic = std::panic::catch_unwind(|| exercise(&fail)).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"worker panic"));
    }
    #[test]
    fn array_budget_is_bounded_for_every_request_length() {
        for m in 2..=MAX_TOKENS {
            let no = extra_workspace(m, 1).unwrap();
            assert_eq!((no.helpers, no.shared, no.each), (0, 0, 0));
            let all = extra_workspace(m, usize::MAX).unwrap();
            assert_eq!((all.helpers, all.each), (7, 524288));
            assert!(blocks(m) >= 8 && blocks(m) <= 64);
            assert_eq!(
                all.shared,
                4 * (m.next_multiple_of(PANEL) * F + m * GROUP * blocks(m))
            );
            assert!(all.shared <= 20 * 1024 * 1024);
        }
        assert_eq!(extra_workspace(12, 2).unwrap().shared, 327680);
        assert_eq!(extra_workspace(12, 0), None);
        assert_eq!(extra_workspace(MAX_TOKENS + 1, 2), None);
    }
}
