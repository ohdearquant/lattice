//! Rayon's shared thread pool, or the same calls on the calling thread without the `parallel` feature.

#[cfg(feature = "parallel")]
pub use rayon::{current_num_threads, current_thread_index, join, prelude};
#[cfg(not(feature = "parallel"))]
pub use serial::{current_num_threads, current_thread_index, join, prelude};

/// The part of Rayon that Lattice crates call, for a pool whose only worker is the calling thread.
#[cfg(any(test, not(feature = "parallel")))]
mod serial {
    pub fn current_num_threads() -> usize {
        1
    }

    pub fn current_thread_index() -> Option<usize> {
        Some(0)
    }

    pub fn join<A, B>(a: impl FnOnce() -> A, b: impl FnOnce() -> B) -> (A, B) {
        (a(), b())
    }

    pub mod prelude {
        use std::slice::{Chunks, ChunksMut, Iter};

        pub trait ParallelSlice<T> {
            fn par_iter(&self) -> Iter<'_, T>;
            fn par_chunks(&self, size: usize) -> Chunks<'_, T>;
            fn par_chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T>;
        }

        impl<T> ParallelSlice<T> for [T] {
            fn par_iter(&self) -> Iter<'_, T> {
                self.iter()
            }

            fn par_chunks(&self, size: usize) -> Chunks<'_, T> {
                self.chunks(size)
            }

            fn par_chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T> {
                self.chunks_mut(size)
            }
        }

        pub trait IntoParallelIterator: IntoIterator + Sized {
            fn into_par_iter(self) -> Self::IntoIter {
                self.into_iter()
            }
        }

        impl<I: IntoIterator> IntoParallelIterator for I {}
    }
}

#[cfg(test)]
mod tests {
    macro_rules! results {
        ($pool:ident) => {{
            use $pool::prelude::*;
            let input: Vec<u32> = (0..23).collect();
            let mut output = vec![0; 23];
            output
                .par_chunks_mut(5)
                .zip(input.par_chunks(5))
                .enumerate()
                .for_each(|(chunk, (out, values))| {
                    for (slot, value) in out.iter_mut().zip(values) {
                        *slot = value * 10 + chunk as u32;
                    }
                });
            let squares: Vec<u32> = input.par_iter().map(|x| x * x).collect();
            let even: Vec<usize> = (0..9_usize)
                .into_par_iter()
                .filter(|x| x % 2 == 0)
                .collect();
            (output, squares, even, $pool::join(|| 1, || "two"))
        }};
    }

    #[test]
    fn the_calling_thread_gives_what_rayon_gives() {
        use super::serial;
        assert_eq!(results!(serial), results!(rayon));
    }

    #[test]
    fn the_calling_thread_is_the_only_worker() {
        use super::serial::{current_num_threads, current_thread_index};
        let alone = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let one = alone.install(|| (rayon::current_num_threads(), rayon::current_thread_index()));
        assert_eq!((current_num_threads(), current_thread_index()), one);
    }
}
