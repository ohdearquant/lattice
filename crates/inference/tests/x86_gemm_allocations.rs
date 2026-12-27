//! ADR-099 F1: what a `matmul_bt` call may allocate. The default kernels allocate nothing. With the
//! target's `gemm` feature a call makes at most one packing buffer and one small table; `expected`
//! says for which shapes. A single-row call keeps the existing kernel and still allocates nothing.
//! Besides, each thread keeps one buffer the size of the L2 cache from its first product with more
//! output columns than two cache blocks.
//! The counts and the table's size belong to `gemm` 0.18.2, the version `lattice-compute` pins:
//! measure them again before that pin moves.
//!
//! Only the thread that asks for the products is counted: the test harness and idle Rayon workers
//! allocate for themselves at any time. The products run on one thread of a pool of two whose other
//! thread is kept busy. If a product were handed to the pool, this thread would have to run all of
//! it and would make the table of every worker.
#![cfg(all(
    not(target_os = "macos"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::mpsc::channel;

use lattice_compute::forward::cpu::matmul_bt;

const GEMM: bool = cfg!(any(
    all(target_arch = "aarch64", feature = "aarch64-gemm"),
    all(target_arch = "x86_64", feature = "x86-gemm")
));

/// Largest table `gemm` 0.18.2 may make: one flag for each 16-row panel of a cache block. A block
/// has at most 8 panels once either output dimension is above 64. Below that it is sized from the
/// L2 cache alone, `l2 / (64 * k)` flags; this allows 16 MiB of L2 per core.
fn table_limit(m: usize, k: usize, n: usize) -> usize {
    if m > 64 || n > 64 {
        8
    } else {
        (16 << 20) / (64 * k.clamp(1, 512))
    }
}

/// Packing buffers and tables for one call of the NEON or FMA kernel of `gemm` 0.18.2, for the shapes
/// below. It makes neither for one output column, for `k` up to 2, and on x86_64 for up to 256
/// outputs, which it computes as dot products. Every other multi-row call makes a table. It also
/// makes a buffer: always on AArch64, on x86_64 up to two cache blocks of output columns and again
/// above 2,048. Two blocks are 256 columns at the `k` used below with so few columns, and less for a
/// larger `k` on a small L2 cache.
fn expected(m: usize, k: usize, n: usize) -> (usize, usize) {
    let x86 = cfg!(target_arch = "x86_64");
    if !GEMM || m == 1 || n == 1 || k <= 2 || (x86 && m * n <= 256) {
        return (0, 0);
    }
    (usize::from(!x86 || n <= 256 || n > 2048), 1)
}

/// Without FMA `gemm` runs a scalar kernel with other block sizes, so only the limit of one buffer
/// and one table is checked.
#[cfg(target_arch = "x86_64")]
fn exact_counts() -> bool {
    !GEMM || std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "aarch64")]
fn exact_counts() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default)]
struct Allocations {
    buffers: usize,
    tables: usize,
    table_bytes: usize,
}

thread_local! {
    static SEEN: Cell<Option<Allocations>> = const { Cell::new(None) };
}

/// The packing buffer is aligned for SIMD loads; the table is a `Vec<bool>`.
fn record(layout: Layout, size: usize) {
    let Some(mut seen) = SEEN.get() else {
        return;
    };
    if layout.align() == 1 {
        seen.tables += 1;
        seen.table_bytes = seen.table_bytes.max(size);
    } else {
        seen.buffers += 1;
    }
    SEEN.set(Some(seen));
}

struct Counting;

// SAFETY: every call is forwarded unchanged to the system allocator; the counter is a side
// effect only.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout, layout.size());
        // SAFETY: forwarded with the caller's layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr came from System.alloc with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(layout, new_size);
        // SAFETY: forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counted(products: impl FnOnce()) -> Allocations {
    SEEN.set(Some(Allocations::default()));
    products();
    SEEN.take().unwrap()
}

/// What the first call allocates and what the next `calls` do.
fn allocations(m: usize, k: usize, n: usize, calls: usize) -> ([Allocations; 2], Vec<f32>) {
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
    let mut c = vec![0.0f32; m * n];
    let first = counted(|| matmul_bt(&a, &b, &mut c, m, k, n));
    let next = counted(|| {
        for _ in 0..calls {
            matmul_bt(&a, &b, &mut c, m, k, n);
        }
    });
    ([first, next], c)
}

fn scalar(m: usize, k: usize, n: usize) -> Vec<f32> {
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for p in 0..k {
                s += a[i * k + p] as f64 * b[j * k + p] as f64;
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

fn check_all_shapes() {
    let calls = 4;
    // The first product of a process also reads the cache sizes.
    allocations(16, 37, 17, 1);
    let mut kept = 0;
    for &(m, k, n) in &[
        // Up to 256 outputs and one more row of them, then the two sides of the k = 2 limit.
        (2, 37, 19),
        (16, 37, 16),
        (16, 37, 17),
        (16, 2, 17),
        (16, 3, 17),
        (16, 37, 1),
        // Attention scores with a head width of 32: the table is sized from the L2 cache up to
        // 64 by 64 and from the shape above that.
        (24, 32, 24),
        (64, 32, 64),
        (65, 32, 65),
        (2, 0, 19),
        (22, 384, 384),
        (22, 384, 1536),
        (22, 1536, 384),
        (176, 384, 1152),
        (512, 384, 1536),
        // Above 2,048 output columns, as in a feed-forward layer of BGE-base.
        (4, 768, 3072),
        // A single row keeps the existing kernel.
        (1, 384, 384),
    ] {
        let ([first, seen], c) = allocations(m, k, n, calls);
        let reference = scalar(m, k, n);
        assert!(c.iter().all(|x| x.is_finite()), "m={m} k={k} n={n}");
        let max_err = c
            .iter()
            .zip(&reference)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!(
            "shape m={m} k={k} n={n} gemm={GEMM} threads={} calls={calls} {seen:?} max_err={max_err:e}",
            rayon::current_num_threads()
        );
        assert!(max_err < 1e-4, "m={m} k={k} n={n}: max error {max_err}");
        if !exact_counts() {
            assert!(
                seen.buffers <= calls && seen.tables <= calls,
                "m={m} k={k} n={n}: {seen:?} over {calls} calls"
            );
            continue;
        }
        let (buffers, tables) = expected(m, k, n);
        let limit = table_limit(m, k, n);
        assert_eq!(
            (seen.buffers, seen.tables),
            (buffers * calls, tables * calls),
            "m={m} k={k} n={n}: buffers and tables over {calls} calls"
        );
        assert!(
            seen.table_bytes <= limit,
            "m={m} k={k} n={n}: a table of {} bytes, above {limit}",
            seen.table_bytes
        );
        assert!(
            first.tables == tables && first.buffers >= buffers,
            "m={m} k={k} n={n}: first call {first:?}"
        );
        kept += first.buffers - buffers;
    }
    if exact_counts() {
        assert_eq!(kept, usize::from(GEMM), "buffers the thread keeps");
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn matmul_bt_allocates_within_the_limits_of_gemm_0_18_2() {
    if GEMM {
        let pool = pool(2);
        let (started, busy) = channel();
        let (release, wait) = channel::<()>();
        pool.spawn(move || {
            started.send(()).unwrap();
            let _ = wait.recv();
        });
        busy.recv().unwrap();
        pool.install(check_all_shapes);
        drop(release);
    } else {
        // One thread: the row split of the default x86_64 path hands work to the pool, and what the
        // pool allocates is not part of a kernel.
        pool(1).install(check_all_shapes);
    }
}
