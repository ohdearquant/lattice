//! Four `f32` lanes, and all unsafe code of this crate.
//!
//! The kernels are written once over [`Lanes`]. Both implementations give the same bits for the
//! same input, so a vector does not depend on the processor that made it.
#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use crate::kernels::Block;
use crate::kernels::{Gate, Rows};

/// Where [`Lanes::multiply`] writes a product, for the `size` it gets.
#[derive(Clone, Copy)]
pub enum Layout {
    /// Rows that start `size` values apart.
    Rows,
    /// [`crate::kernels::PANEL`] columns of all `size` rows, then the next columns, as a second factor.
    Panels,
    /// The first `size` columns, as [`Lanes::turn`] writes the rows of a first factor. The rows that it
    /// added are written too.
    Turned,
}

pub trait Lanes: Copy {
    /// Whether [`Lanes::multiply`] computes the products, from rows that [`Lanes::turn`] wrote as
    /// columns. Neither is called elsewhere.
    const MATRIX: bool = false;
    fn turn(_a: Rows<'_>, _count: usize, _inner: usize, _to: &mut [f32]) {}
    fn multiply(
        _a: &[f32],
        _b: &[f32],
        _inner: usize,
        _start: Option<&[f32]>,
        _out: &mut [f32],
        _layout: Layout,
        _size: usize,
    ) {
    }
    #[cfg(target_arch = "x86_64")]
    fn wide_tile<const R: usize>(
        rows: [&[f32]; R],
        panel: &[Block],
        start: &Block,
        out: &mut [f32],
        stride: usize,
    ) -> bool;

    /// Return the four sums of the processed prefix and the remaining blocks.
    #[inline(always)]
    fn weigh_pairs(blocks: &mut [[f32; 4]], _max: Self, _scale: f32) -> (Self, &mut [[f32; 4]]) {
        (Self::splat(0.0), blocks)
    }
    #[inline(always)]
    fn gelu_pairs<'a>(blocks: &'a mut [[f32; 4]], _gate: &Gate) -> &'a mut [[f32; 4]] {
        blocks
    }
    fn splat(x: f32) -> Self;
    fn load(x: &[f32; 4]) -> Self;
    fn store(self, out: &mut [f32; 4]);
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// `self + a * b`, rounded once.
    fn plus_product(self, a: Self, b: Self) -> Self;
    /// The larger of the two. A NaN on either side stays.
    fn max(self, other: Self) -> Self;
    /// The smaller of the two. A NaN on either side stays.
    fn min(self, other: Self) -> Self;
    /// `2^n` for integers from -126 to 127. In `exp`, n is in -126..=0 or NaN.
    /// A NaN gives an unspecified value. The polynomial is then NaN, so the product stays NaN.
    fn power_of_two(self) -> Self;
    /// `(lane 0 + lane 1) + (lane 2 + lane 3)`
    fn sum(self) -> f32;
}

/// Processor capability observed by dispatch. Only a borrow reaches the current pass.
pub struct Sme2(std::marker::PhantomData<*mut ()>);

/// Work that is written once for all kinds of lanes.
pub trait Pass {
    type Out;
    /// Mark it `#[inline(always)]`, and every function that it calls for its lanes as well: see
    /// [`dispatch`]. It stays on its thread, because the matrix unit was checked for that one.
    fn run<L: Lanes>(self) -> Self::Out;

    /// A dispatch that has checked SME2 on this thread. The unit can still become busy.
    #[inline(always)]
    fn run_probed<L: Lanes>(self, _hardware: Option<&Sme2>) -> Self::Out
    where
        Self: Sized,
    {
        self.run::<L>()
    }
}

/// Runs `pass`, compiled for this processor.
pub fn dispatch<P: Pass>(pass: P) -> P::Out {
    #[cfg(target_arch = "aarch64")]
    {
        if has_matrix_unit() {
            let hardware = Sme2(std::marker::PhantomData);
            return pass.run_probed::<Neon<true>>(Some(&hardware));
        }
        pass.run::<Neon<false>>()
    }
    #[cfg(target_arch = "x86_64")]
    {
        // A function or closure that is not inlined here is built without these two features and
        // calls the C library for each `mul_add`. `scripts/check-encoder-fma.sh` looks for one.
        #[target_feature(enable = "avx2,fma")]
        fn fused<P: Pass>(pass: P) -> P::Out {
            pass.run::<array::Quad<true>>()
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has both features.
            unsafe { fused(pass) }
        } else {
            pass.run::<Plain>()
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        pass.run::<Plain>()
    }
}

/// Runs `pass` on plain arrays. A test compares the other lanes with them.
pub fn plain<P: Pass>(pass: P) -> P::Out {
    pass.run::<Plain>()
}

/// Runs `pass` as [`dispatch`] does on a processor without a matrix unit. A test compares the two.
pub fn without_matrix<P: Pass>(pass: P) -> P::Out {
    #[cfg(target_arch = "aarch64")]
    {
        pass.run::<Neon<false>>()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dispatch(pass)
    }
}

/// Whether [`dispatch`] uses a matrix unit on this thread now.
pub fn has_matrix_unit() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        matrix::free()
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;

// SAFETY, for every block below: NEON is part of the aarch64 targets this crate builds for, and
// the load and the store cover exactly the array they are given.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lanes;
    #[cfg(target_os = "macos")]
    use super::{Layout, Rows, matrix};
    use std::arch::aarch64::*;

    /// `Neon<true>` leaves the matrix products to the matrix unit.
    #[derive(Clone, Copy)]
    pub(crate) struct Neon<const MATRIX: bool>(float32x4_t);

    impl<const MATRIX: bool> Lanes for Neon<MATRIX> {
        #[cfg(target_os = "macos")]
        const MATRIX: bool = MATRIX;
        #[cfg(target_os = "macos")]
        fn turn(a: Rows<'_>, count: usize, inner: usize, to: &mut [f32]) {
            matrix::turn(a, count, inner, to);
        }
        #[cfg(target_os = "macos")]
        fn multiply(
            a: &[f32],
            b: &[f32],
            inner: usize,
            start: Option<&[f32]>,
            out: &mut [f32],
            layout: Layout,
            size: usize,
        ) {
            matrix::multiply(a, b, inner, start, out, layout, size);
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(unsafe { vdupq_n_f32(x) })
        }
        #[inline(always)]
        fn load(x: &[f32; 4]) -> Self {
            Self(unsafe { vld1q_f32(x.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, out: &mut [f32; 4]) {
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, other: Self) -> Self {
            Self(unsafe { vaddq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            Self(unsafe { vsubq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(unsafe { vmulq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn plus_product(self, a: Self, b: Self) -> Self {
            Self(unsafe { vfmaq_f32(self.0, a.0, b.0) })
        }
        #[inline(always)]
        fn max(self, other: Self) -> Self {
            Self(unsafe { vmaxq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn min(self, other: Self) -> Self {
            Self(unsafe { vminq_f32(self.0, other.0) })
        }
        #[inline(always)]
        fn power_of_two(self) -> Self {
            Self(unsafe {
                let exponent = vaddq_s32(vcvtq_s32_f32(self.0), vdupq_n_s32(127));
                vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent))
            })
        }
        #[inline(always)]
        fn sum(self) -> f32 {
            unsafe { vaddvq_f32(self.0) }
        }
    }
}

/// Matrix products on the matrix unit of Apple processors, from the M4 on (SME2).
/// Fixed instruction words leave the assembler features of surrounding code unchanged.
///
/// The unit adds one product to each of 16 by 16 sums at a time, in a single rounding. The sums see
/// their products in the order of the lanes, so the bits are the same.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) mod matrix {
    use super::Layout;
    use crate::kernels::{PANEL, Rows};
    use std::arch::asm;
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr::null_mut;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }

    /// Whether the processor has the unit.
    pub(crate) fn present() -> bool {
        #[cfg(all(test, target_endian = "little"))]
        if crate::tests::probe_observer::absent() {
            return false;
        }
        let mut value: c_int = 0;
        let mut len = size_of::<c_int>();
        // SAFETY: the name ends with a zero byte, and the call writes at most `len` bytes to `value`.
        let status = unsafe {
            sysctlbyname(
                c"hw.optional.arm.FEAT_SME2".as_ptr(),
                (&raw mut value).cast(),
                &raw mut len,
                null_mut(),
                0,
            )
        };
        status == 0 && len == size_of::<c_int>() && value == 1
    }

    /// Whether this thread can use the unit now. Its vectors must hold [`PANEL`] values. A caller can
    /// have its own sums in it, or have left some there to be saved by whoever needs the unit next.
    pub(crate) fn free() -> bool {
        available(None)
    }

    pub(super) fn available(hardware: Option<&super::Sme2>) -> bool {
        if hardware.is_none() && !present() {
            return false;
        }
        #[cfg(all(test, target_endian = "little"))]
        let mask = crate::tests::probe_observer::refusal();
        let (mode, saved, bytes): (u64, u64, usize);
        // SAFETY: a processor with SME has both registers and the length, and reading them changes
        // nothing.
        unsafe {
            asm!(
                ".inst 0xd53b4248", // mrs x8, svcr
                ".inst 0xd53bd0a9", // mrs x9, tpidr2_el0
                ".inst 0x04bf582a", // rdsvl x10, #1
                out("x8") mode,
                out("x9") saved,
                out("x10") bytes,
                options(nomem, nostack, preserves_flags),
            );
        }
        #[cfg(all(test, target_endian = "little"))]
        let (mode, saved, bytes) = (mode | mask.0, saved | mask.1, bytes & mask.2);
        mode == 0 && saved == 0 && bytes == size_of::<[f32; PANEL]>()
    }

    /// Writes each group of 16 rows of `a` as `inner` columns of 16. Missing rows become zeros,
    /// because the unit starts with them.
    #[inline(never)]
    pub(crate) fn turn(a: Rows<'_>, count: usize, inner: usize, to: &mut [f32]) {
        assert_ne!(inner, 0);
        for (group, to) in to
            .chunks_exact_mut(inner * PANEL)
            .take(count.div_ceil(PANEL))
            .enumerate()
        {
            let rows = (count - group * PANEL).min(PANEL);
            let from = &a.data[group * PANEL * a.stride..][..(rows - 1) * a.stride + inner];
            // SAFETY: `dispatch` runs with this type only where `free` was true. The loads cover
            // `inner` values of each of `rows` rows, all in `from`, and the stores all of `to`. The
            // unit is on only inside this block, which has one way out, so no compiled code runs in
            // its mode. Both switches clear the vector and predicate registers. All of them are
            // declared as changed, v8 to v15 by name because the C ABI keeps their lower halves.
            unsafe {
                asm!(
                    ".inst 0xd503477f", // smstart
                    ".inst 0x2598e3e0", // ptrue p0.s
                    ".inst 0x25a07810", // ptrue pn8.s
                    "mov x8, #0",
                    "2:", // 16 columns
                    ".inst 0x25a31d01", // whilelo p1.s, x8, x3
                    "add x9, x0, x8, lsl #2",
                    "mov w12, #0",
                    "3:",
                    ".inst 0xe09f0520", // ld1w {za0h.s[w12, 0]}, p1/z, [x9]
                    "add x9, x9, x1",
                    "add w12, w12, #1",
                    "cmp w12, w2",
                    "b.lo 3b",
                    "mov w12, #0",
                    "4:",
                    "sub x9, x3, x8",
                    "cmp x9, #4",
                    "b.lo 6f",
                    ".inst 0xc0868400", // mova {z0.s-z3.s}, za0v.s[w12, 0:3]
                    ".inst 0xa060c080", // st1w {z0.s-z3.s}, pn8, [x4]
                    "add x4, x4, #256",
                    "add w12, w12, #4",
                    "add x8, x8, #4",
                    "cmp x8, x3",
                    "b.hs 5f",
                    "cmp w12, #16",
                    "b.lo 4b",
                    "b 2b",
                    "6:", // the last one to three columns
                    ".inst 0xe0bf8080", // st1w {za0v.s[w12, 0]}, p0, [x4]
                    "add x4, x4, #64",
                    "add w12, w12, #1",
                    "add x8, x8, #1",
                    "cmp x8, x3",
                    "b.lo 6b",
                    "5:",
                    ".inst 0xd503467f", // smstop
                    inout("x0") from.as_ptr() => _,
                    inout("x1") a.stride * size_of::<f32>() => _,
                    inout("x2") rows => _,
                    inout("x3") inner => _,
                    inout("x4") to.as_mut_ptr() => _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    clobber_abi("C"),
                    options(nostack),
                );
            }
        }
    }

    static ZEROS: [f32; PANEL] = [0.0; PANEL];

    /// 16 by 16 sums: `rows` of them go to `out`, or as many columns of a [`Layout::Turned`].
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Tile {
        columns: *const f32,
        panel: *const f32,
        start: *const f32,
        out: *mut f32,
        rows: usize,
    }

    // The four tiles in `sums` use byte offsets from the start of the first one.
    const _: () = {
        use std::mem::offset_of;
        assert!(offset_of!(Tile, columns) == 0);
        assert!(offset_of!(Tile, panel) == 8);
        assert!(offset_of!(Tile, start) == 16);
        assert!(offset_of!(Tile, out) == 24);
        assert!(offset_of!(Tile, rows) == 32);
        assert!(size_of::<Tile>() == 40);
    };

    /// `out = start + a · b` as in [`crate::kernels::product`], for an `a` from [`turn`].
    pub(crate) fn multiply(
        a: &[f32],
        b: &[f32],
        inner: usize,
        start: Option<&[f32]>,
        out: &mut [f32],
        layout: Layout,
        size: usize,
    ) {
        assert_ne!(inner, 0);
        assert_ne!(size, 0);
        let factor = inner * PANEL;
        let (rows, columns) = match layout {
            Layout::Rows => (out.len().div_ceil(size), b.len() / factor * PANEL),
            Layout::Panels => (size, b.len() / factor * PANEL),
            Layout::Turned => (out.len() / size, size),
        };
        let (groups, panels) = (rows.div_ceil(PANEL), columns.div_ceil(PANEL));
        let turned = matches!(layout, Layout::Turned);
        // Values between two rows of a tile in `out`, or between two columns of a turned one.
        let step = if matches!(layout, Layout::Rows) {
            size
        } else {
            PANEL
        };
        let (out, len) = (out.as_mut_ptr(), out.len());
        let tile = |index: usize| {
            let (p, g) = (index / groups, index % groups);
            let at = match layout {
                Layout::Rows => g * PANEL * size + p * PANEL,
                Layout::Panels => (p * size + g * PANEL) * PANEL,
                Layout::Turned => (g * size + p * PANEL) * PANEL,
            };
            let left = if turned {
                columns - p * PANEL
            } else {
                rows - g * PANEL
            };
            let rows = left.min(PANEL);
            assert!(at + (rows - 1) * step + PANEL <= len);
            Tile {
                columns: a[g * factor..][..factor].as_ptr(),
                panel: b[p * factor..][..factor].as_ptr(),
                start: start
                    .map_or(&ZEROS[..], |row| &row[p * PANEL..][..PANEL])
                    .as_ptr(),
                out: out.wrapping_add(at),
                rows,
            }
        };
        // The unit starts a sum in each cycle and needs four for one, so four tiles keep it busy.
        for first in (0..groups * panels).step_by(4) {
            let tiles: [Tile; 4] = std::array::from_fn(|i| {
                if first + i < groups * panels {
                    tile(first + i)
                } else {
                    Tile {
                        rows: 0,
                        ..tile(first)
                    }
                }
            });
            // SAFETY: `free` was true, as in `turn`. Each tile was checked for `inner` blocks of 16
            // values on both sides, 16 values at `start` and 16 in each of its rows of `out`.
            unsafe { sums(&tiles, inner, step, turned) }
        }
    }

    /// # Safety
    ///
    /// [`free`] was true on this thread, and the pointers of each tile are valid: `inner` blocks of 16
    /// values at `columns` and `panel`, 16 values at `start`, and 16 at each of `rows` rows of `out`,
    /// which start `step` values apart. With `turned` they are columns, and `step` is 16.
    #[inline(never)]
    unsafe fn sums(tiles: &[Tile; 4], inner: usize, step: usize, turned: bool) {
        macro_rules! store {
            ($tile:literal, $out:literal, $rows:literal, $transfer:literal, $single:literal) => {
                concat!(
                    "ldr x14, [x0, #",
                    $out,
                    "]\n ldr x15, [x0, #",
                    $rows,
                    "]\n mov w12, #0\n subs x15, x15, #4\n b.lo 7f\n 6:\n",
                    $transfer,
                    " // mova {{z0.s-z3.s}}, za",
                    $tile,
                    "h.s[w12, 0:3]\n",
                    ".inst 0xe540e1c0 // st1w {{z0.s}}, p0, [x14]\n add x14, x14, x2\n",
                    ".inst 0xe540e1c1 // st1w {{z1.s}}, p0, [x14]\n add x14, x14, x2\n",
                    ".inst 0xe540e1c2 // st1w {{z2.s}}, p0, [x14]\n add x14, x14, x2\n",
                    ".inst 0xe540e1c3 // st1w {{z3.s}}, p0, [x14]\n add x14, x14, x2\n",
                    "add w12, w12, #4\n subs x15, x15, #4\n b.hs 6b\n 7:\n",
                    "adds x15, x15, #4\n b.eq 9f\n 6:\n ",
                    $single,
                    " // st1w {{za",
                    $tile,
                    "h.s[w12, 0]}}, p0, [x14]\n",
                    "add x14, x14, x2\n add w12, w12, #1\n subs x15, x15, #1\n b.ne 6b\n 9:",
                )
            };
        }
        macro_rules! store_columns {
            ($tile:literal, $out:literal, $rows:literal, $transfer:literal, $single:literal) => {
                concat!(
                    "ldr x14, [x0, #",
                    $out,
                    "]\n ldr x15, [x0, #",
                    $rows,
                    "]\n mov w12, #0\n subs x15, x15, #4\n b.lo 7f\n 6:\n",
                    $transfer,
                    " // mova {{z0.s-z3.s}}, za",
                    $tile,
                    "v.s[w12, 0:3]\n .inst 0xa060c1c0 // st1w {{z0.s-z3.s}}, pn8, [x14]\n",
                    "add x14, x14, #256\n add w12, w12, #4\n subs x15, x15, #4\n b.hs 6b\n 7:\n",
                    "adds x15, x15, #4\n b.eq 9f\n 6:\n ",
                    $single,
                    " // st1w {{za",
                    $tile,
                    "v.s[w12, 0]}}, p0, [x14]\n",
                    "add x14, x14, #64\n add w12, w12, #1\n subs x15, x15, #1\n b.ne 6b\n 9:",
                )
            };
        }
        // SAFETY: the caller checked the pointers. The unit is on only inside this block, as in `turn`.
        unsafe {
            asm!(
                ".inst 0xd503477f", // smstart
                ".inst 0x2598e3e0", // ptrue p0.s
                ".inst 0x25a07810", // ptrue pn8.s
                "ldr x13, [x0, #16]",
                ".inst 0xa540a1a0", // ld1w {z0.s}, p0/z, [x13]
                "ldr x13, [x0, #56]",
                ".inst 0xa540a1a1", // ld1w {z1.s}, p0/z, [x13]
                "ldr x13, [x0, #96]",
                ".inst 0xa540a1a2", // ld1w {z2.s}, p0/z, [x13]
                "ldr x13, [x0, #136]",
                ".inst 0xa540a1a3", // ld1w {z3.s}, p0/z, [x13]
                "mov w12, #0",
                "2:",
                ".inst 0xc0800000", // mov za0h.s[w12, 0], p0/m, z0.s
                ".inst 0xc0800024", // mov za1h.s[w12, 0], p0/m, z1.s
                ".inst 0xc0800048", // mov za2h.s[w12, 0], p0/m, z2.s
                ".inst 0xc080006c", // mov za3h.s[w12, 0], p0/m, z3.s
                "add w12, w12, #1",
                "cmp w12, #16",
                "b.lo 2b",
                "ldp x3, x7, [x0]",
                "ldp x4, x8, [x0, #40]",
                "ldp x5, x9, [x0, #80]",
                "ldp x6, x10, [x0, #120]",
                "subs x1, x1, #4",
                "b.lo 4f",
                "3:", // four terms of each sum
                ".inst 0xa040c060", // ld1w {z0.s-z3.s}, pn8/z, [x3]
                ".inst 0xa040c084", // ld1w {z4.s-z7.s}, pn8/z, [x4]
                ".inst 0xa040c0a8", // ld1w {z8.s-z11.s}, pn8/z, [x5]
                ".inst 0xa040c0cc", // ld1w {z12.s-z15.s}, pn8/z, [x6]
                ".inst 0xa040c0f0", // ld1w {z16.s-z19.s}, pn8/z, [x7]
                ".inst 0xa040c114", // ld1w {z20.s-z23.s}, pn8/z, [x8]
                ".inst 0xa040c138", // ld1w {z24.s-z27.s}, pn8/z, [x9]
                ".inst 0xa040c15c", // ld1w {z28.s-z31.s}, pn8/z, [x10]
                "add x3, x3, #256",
                "add x4, x4, #256",
                "add x5, x5, #256",
                "add x6, x6, #256",
                "add x7, x7, #256",
                "add x8, x8, #256",
                "add x9, x9, #256",
                "add x10, x10, #256",
                ".inst 0x80900000", // fmopa za0.s, p0/m, p0/m, z0.s, z16.s
                ".inst 0x80940081", // fmopa za1.s, p0/m, p0/m, z4.s, z20.s
                ".inst 0x80980102", // fmopa za2.s, p0/m, p0/m, z8.s, z24.s
                ".inst 0x809c0183", // fmopa za3.s, p0/m, p0/m, z12.s, z28.s
                ".inst 0x80910020", // fmopa za0.s, p0/m, p0/m, z1.s, z17.s
                ".inst 0x809500a1", // fmopa za1.s, p0/m, p0/m, z5.s, z21.s
                ".inst 0x80990122", // fmopa za2.s, p0/m, p0/m, z9.s, z25.s
                ".inst 0x809d01a3", // fmopa za3.s, p0/m, p0/m, z13.s, z29.s
                ".inst 0x80920040", // fmopa za0.s, p0/m, p0/m, z2.s, z18.s
                ".inst 0x809600c1", // fmopa za1.s, p0/m, p0/m, z6.s, z22.s
                ".inst 0x809a0142", // fmopa za2.s, p0/m, p0/m, z10.s, z26.s
                ".inst 0x809e01c3", // fmopa za3.s, p0/m, p0/m, z14.s, z30.s
                ".inst 0x80930060", // fmopa za0.s, p0/m, p0/m, z3.s, z19.s
                ".inst 0x809700e1", // fmopa za1.s, p0/m, p0/m, z7.s, z23.s
                ".inst 0x809b0162", // fmopa za2.s, p0/m, p0/m, z11.s, z27.s
                ".inst 0x809f01e3", // fmopa za3.s, p0/m, p0/m, z15.s, z31.s
                "subs x1, x1, #4",
                "b.hs 3b",
                "4:",
                "adds x1, x1, #4",
                "b.eq 8f",
                "5:", // one term
                ".inst 0xa540a060", // ld1w {z0.s}, p0/z, [x3]
                ".inst 0xa540a084", // ld1w {z4.s}, p0/z, [x4]
                ".inst 0xa540a0a8", // ld1w {z8.s}, p0/z, [x5]
                ".inst 0xa540a0cc", // ld1w {z12.s}, p0/z, [x6]
                ".inst 0xa540a0f0", // ld1w {z16.s}, p0/z, [x7]
                ".inst 0xa540a114", // ld1w {z20.s}, p0/z, [x8]
                ".inst 0xa540a138", // ld1w {z24.s}, p0/z, [x9]
                ".inst 0xa540a15c", // ld1w {z28.s}, p0/z, [x10]
                "add x3, x3, #64",
                "add x4, x4, #64",
                "add x5, x5, #64",
                "add x6, x6, #64",
                "add x7, x7, #64",
                "add x8, x8, #64",
                "add x9, x9, #64",
                "add x10, x10, #64",
                ".inst 0x80900000", // fmopa za0.s, p0/m, p0/m, z0.s, z16.s
                ".inst 0x80940081", // fmopa za1.s, p0/m, p0/m, z4.s, z20.s
                ".inst 0x80980102", // fmopa za2.s, p0/m, p0/m, z8.s, z24.s
                ".inst 0x809c0183", // fmopa za3.s, p0/m, p0/m, z12.s, z28.s
                "subs x1, x1, #1",
                "b.ne 5b",
                "8:",
                "cbnz x17, 20f",
                store!(0, 24, 32, ".inst 0xc0860400", ".inst 0xe0bf01c0"),
                store!(1, 64, 72, ".inst 0xc0860420", ".inst 0xe0bf01c4"),
                store!(2, 104, 112, ".inst 0xc0860440", ".inst 0xe0bf01c8"),
                store!(3, 144, 152, ".inst 0xc0860460", ".inst 0xe0bf01cc"),
                "b 21f",
                "20:",
                store_columns!(0, 24, 32, ".inst 0xc0868400", ".inst 0xe0bf81c0"),
                store_columns!(1, 64, 72, ".inst 0xc0868420", ".inst 0xe0bf81c4"),
                store_columns!(2, 104, 112, ".inst 0xc0868440", ".inst 0xe0bf81c8"),
                store_columns!(3, 144, 152, ".inst 0xc0868460", ".inst 0xe0bf81cc"),
                "21:",
                ".inst 0xd503467f", // smstop
                inout("x0") tiles.as_ptr() => _,
                inout("x1") inner => _,
                inout("x2") step * size_of::<f32>() => _,
                inout("x17") usize::from(turned) => _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                clobber_abi("C"),
                options(nostack),
            );
        }
    }
}

#[cfg(any(
    test,
    all(target_arch = "aarch64", target_os = "macos", target_endian = "little")
))]
/// Multiply turned f32 rows by panels of BF16 words, in increasing inner order.
/// Both inputs are packed in groups of 16. Row `i` of the left input at step `k` is
/// at `(i / 16 * inner + k) * 16 + i % 16`. Column `j` of the right input uses
/// the same index with `j` in place of `i`. A BF16 word holds the upper 16 bits
/// of the f32 value. The output stride counts f32 values.
///
/// Returns true if this thread used the matrix unit. Otherwise the same turned
/// operands are multiplied with scalar f32 fused operations.
///
/// # Panics
///
/// The row count must be in 1..=32. The supported inner sizes are 4, 8, 64,
/// 256, 512, 1024 and 2048. Column counts are 64, 128, 512, 768, 1024 or 2048.
/// The stride must be between the column count and 4096. The left slice must
/// cover the rows rounded up to 16, the right slice exactly one matrix and
/// the output through the last column of the last row.
pub fn multiply_bf16(
    a: &[f32],
    b: &[u16],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    stride: usize,
) -> bool {
    bf16_product::<true>((None, a), b, out, rows, inner, cols, stride)
}

#[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
/// Same packing and bounds as [`multiply_bf16`]. Check this thread's state at every use.
pub fn multiply_bf16_probed(
    left: (Option<&Sme2>, &[f32]),
    b: &[u16],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    stride: usize,
) -> bool {
    bf16_product::<true>(left, b, out, rows, inner, cols, stride)
}

#[cfg(any(
    test,
    all(target_arch = "aarch64", target_os = "macos", target_endian = "little")
))]
#[inline(never)]
pub(crate) fn bf16_product<const TRY_UNIT: bool>(
    (_hardware, a): (Option<&Sme2>, &[f32]),
    b: &[u16],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    stride: usize,
) -> bool {
    use crate::kernels::PANEL;
    const _: () = assert!(PANEL == 16);
    assert!((1..=32).contains(&rows));
    assert!(matches!(inner, 4 | 8 | 64 | 256 | 512 | 1024 | 2048));
    assert!(matches!(cols, 64 | 128 | 512 | 768 | 1024 | 2048));
    assert!(a.len() >= inner * rows.next_multiple_of(16));
    assert_eq!(b.len(), inner * cols);
    assert!((cols..=4096).contains(&stride));
    assert!(out.len() >= (rows - 1) * stride + cols);
    #[cfg(all(target_arch = "aarch64", target_os = "macos", target_endian = "little"))]
    if TRY_UNIT && matrix::available(_hardware) {
        use std::arch::asm;
        if rows > 16 {
            // SAFETY: SME2 is free on this thread with 64-byte streaming vectors. The bounded
            // multiples above give four inner steps per iteration, reading 256 bytes per A group
            // and 128 per B panel. As in turn, all vector registers are declared clobbered.
            // The final row ends at (rows-1)*stride + cols. smstop leaves SM and ZA off as checked.
            unsafe {
                asm!(
                    ".inst 0xd503477f", // smstart
                    ".inst 0x2598e3e0", // ptrue p0.s
                    ".inst 0x25a07810", // ptrue pn8.s
                    ".inst 0x25607811", // ptrue pn9.h
                    ".inst 0x2538c01f", // mov z31.b, #0
                    "2:",
                    ".inst 0xc00800ff", // zero {za}
                    "mov x8, x0",
                    "add x9, x1, x4",
                    "add x10, x0, x4, lsl #1",
                    "mov x13, x3",
                    "3:",
                    ".inst 0xa040c100", // ld1w {z0.s-z3.s}, pn8/z, [x8]
                    ".inst 0xa040c144", // ld1w {z4.s-z7.s}, pn8/z, [x10]
                    ".inst 0xa0402428", // ld1h {z8.h, z9.h}, pn9/z, [x1]
                    ".inst 0xa040252a", // ld1h {z10.h, z11.h}, pn9/z, [x9]
                    "add x8, x8, #256",
                    "add x10, x10, #256",
                    "add x1, x1, #128",
                    "add x9, x9, #128",
                    ".inst 0x056863ec", // zip1 z12.h, z31.h, z8.h
                    ".inst 0x056a63ed", // zip1 z13.h, z31.h, z10.h
                    ".inst 0x056867ee", // zip2 z14.h, z31.h, z8.h
                    ".inst 0x056a67ef", // zip2 z15.h, z31.h, z10.h
                    ".inst 0x808c0000", // fmopa za0.s, p0/m, p0/m, z0.s, z12.s
                    ".inst 0x808d0001", // fmopa za1.s, p0/m, p0/m, z0.s, z13.s
                    ".inst 0x808c0082", // fmopa za2.s, p0/m, p0/m, z4.s, z12.s
                    ".inst 0x808d0083", // fmopa za3.s, p0/m, p0/m, z4.s, z13.s
                    ".inst 0x056963f0", // zip1 z16.h, z31.h, z9.h
                    ".inst 0x056b63f1", // zip1 z17.h, z31.h, z11.h
                    ".inst 0x808e0020", // fmopa za0.s, p0/m, p0/m, z1.s, z14.s
                    ".inst 0x808f0021", // fmopa za1.s, p0/m, p0/m, z1.s, z15.s
                    ".inst 0x808e00a2", // fmopa za2.s, p0/m, p0/m, z5.s, z14.s
                    ".inst 0x808f00a3", // fmopa za3.s, p0/m, p0/m, z5.s, z15.s
                    ".inst 0x056967f2", // zip2 z18.h, z31.h, z9.h
                    ".inst 0x056b67f3", // zip2 z19.h, z31.h, z11.h
                    ".inst 0x80900040", // fmopa za0.s, p0/m, p0/m, z2.s, z16.s
                    ".inst 0x80910041", // fmopa za1.s, p0/m, p0/m, z2.s, z17.s
                    ".inst 0x809000c2", // fmopa za2.s, p0/m, p0/m, z6.s, z16.s
                    ".inst 0x809100c3", // fmopa za3.s, p0/m, p0/m, z6.s, z17.s
                    ".inst 0x80920060", // fmopa za0.s, p0/m, p0/m, z3.s, z18.s
                    ".inst 0x80930061", // fmopa za1.s, p0/m, p0/m, z3.s, z19.s
                    ".inst 0x809200e2", // fmopa za2.s, p0/m, p0/m, z7.s, z18.s
                    ".inst 0x809300e3", // fmopa za3.s, p0/m, p0/m, z7.s, z19.s
                    "subs x13, x13, #4",
                    "b.ne 3b",
                    "mov x1, x9",
                    "mov w12, #0",
                    "mov x14, x2",
                    "4:",
                    ".inst 0xe0bf01c0", // st1w {za0h.s[w12, 0]}, p0, [x14]
                    "add x15, x14, #64",
                    ".inst 0xe0bf01e4", // st1w {za1h.s[w12, 0]}, p0, [x15]
                    "add x14, x14, x6",
                    "add w12, w12, #1",
                    "cmp w12, #16",
                    "b.lo 4b",
                    "mov w12, #0",
                    "5:",
                    ".inst 0xe0bf01c8", // st1w {za2h.s[w12, 0]}, p0, [x14]
                    "add x15, x14, #64",
                    ".inst 0xe0bf01ec", // st1w {za3h.s[w12, 0]}, p0, [x15]
                    "add x14, x14, x6",
                    "add w12, w12, #1",
                    "cmp x12, x5",
                    "b.lo 5b",
                    "add x2, x2, #128",
                    "subs x7, x7, #1",
                    "b.ne 2b",
                    ".inst 0xd503467f", // smstop
                    in("x0") a.as_ptr(),
                    inout("x1") b.as_ptr()=>_,
                    inout("x2") out.as_mut_ptr()=>_,
                    in("x3") inner,
                    in("x4") inner*32,
                    in("x5") rows-16,
                    in("x6") stride*4,
                    inout("x7") cols/32=>_,
                    out("v8") _,out("v9") _,out("v10") _,out("v11") _,
                    out("v12") _,out("v13") _,out("v14") _,out("v15") _,
                    clobber_abi("C"),
                    options(nostack)
                );
            }
            return true;
        }
        // SAFETY: SME2 is free with the same vector length and clobbers. Four inner
        // steps read 256 bytes from the only A group and 128 from each of four B panels.
        // The final row ends at (rows-1)*stride + cols. smstop leaves SM and ZA off as checked.
        unsafe {
            asm!(
                ".inst 0xd503477f", // smstart
                ".inst 0x2598e3e0", // ptrue p0.s
                ".inst 0x25a07810", // ptrue pn8.s
                ".inst 0x25607811", // ptrue pn9.h
                ".inst 0x2538c01f", // mov z31.b, #0
                "2:",
                ".inst 0xc00800ff", // zero {za}
                "mov x8, x0",
                "add x9, x1, x4",
                "add x10, x9, x4",
                "add x11, x10, x4",
                "mov x13, x3",
                "3:",
                ".inst 0xa040c100", // ld1w {z0.s-z3.s}, pn8/z, [x8]
                ".inst 0xa0402424", // ld1h {z4.h, z5.h}, pn9/z, [x1]
                ".inst 0xa0402526", // ld1h {z6.h, z7.h}, pn9/z, [x9]
                ".inst 0xa0402548", // ld1h {z8.h, z9.h}, pn9/z, [x10]
                ".inst 0xa040256a", // ld1h {z10.h, z11.h}, pn9/z, [x11]
                "add x8, x8, #256",
                "add x1, x1, #128",
                "add x9, x9, #128",
                "add x10, x10, #128",
                "add x11, x11, #128",
                ".inst 0x056463ec", // zip1 z12.h, z31.h, z4.h
                ".inst 0x056663ed", // zip1 z13.h, z31.h, z6.h
                ".inst 0x056863ee", // zip1 z14.h, z31.h, z8.h
                ".inst 0x056a63ef", // zip1 z15.h, z31.h, z10.h
                ".inst 0x056467f0", // zip2 z16.h, z31.h, z4.h
                ".inst 0x056667f1", // zip2 z17.h, z31.h, z6.h
                ".inst 0x056867f2", // zip2 z18.h, z31.h, z8.h
                ".inst 0x056a67f3", // zip2 z19.h, z31.h, z10.h
                ".inst 0x808c0000", // fmopa za0.s, p0/m, p0/m, z0.s, z12.s
                ".inst 0x808d0001", // fmopa za1.s, p0/m, p0/m, z0.s, z13.s
                ".inst 0x808e0002", // fmopa za2.s, p0/m, p0/m, z0.s, z14.s
                ".inst 0x808f0003", // fmopa za3.s, p0/m, p0/m, z0.s, z15.s
                ".inst 0x056563f4", // zip1 z20.h, z31.h, z5.h
                ".inst 0x056763f5", // zip1 z21.h, z31.h, z7.h
                ".inst 0x056963f6", // zip1 z22.h, z31.h, z9.h
                ".inst 0x056b63f7", // zip1 z23.h, z31.h, z11.h
                ".inst 0x80900020", // fmopa za0.s, p0/m, p0/m, z1.s, z16.s
                ".inst 0x80910021", // fmopa za1.s, p0/m, p0/m, z1.s, z17.s
                ".inst 0x80920022", // fmopa za2.s, p0/m, p0/m, z1.s, z18.s
                ".inst 0x80930023", // fmopa za3.s, p0/m, p0/m, z1.s, z19.s
                ".inst 0x056567f8", // zip2 z24.h, z31.h, z5.h
                ".inst 0x056767f9", // zip2 z25.h, z31.h, z7.h
                ".inst 0x056967fa", // zip2 z26.h, z31.h, z9.h
                ".inst 0x056b67fb", // zip2 z27.h, z31.h, z11.h
                ".inst 0x80940040", // fmopa za0.s, p0/m, p0/m, z2.s, z20.s
                ".inst 0x80950041", // fmopa za1.s, p0/m, p0/m, z2.s, z21.s
                ".inst 0x80960042", // fmopa za2.s, p0/m, p0/m, z2.s, z22.s
                ".inst 0x80970043", // fmopa za3.s, p0/m, p0/m, z2.s, z23.s
                ".inst 0x80980060", // fmopa za0.s, p0/m, p0/m, z3.s, z24.s
                ".inst 0x80990061", // fmopa za1.s, p0/m, p0/m, z3.s, z25.s
                ".inst 0x809a0062", // fmopa za2.s, p0/m, p0/m, z3.s, z26.s
                ".inst 0x809b0063", // fmopa za3.s, p0/m, p0/m, z3.s, z27.s
                "subs x13, x13, #4",
                "b.ne 3b",
                "mov x1, x11",
                "mov w12, #0",
                "mov x14, x2",
                "4:",
                ".inst 0xe0bf01c0", // st1w {za0h.s[w12, 0]}, p0, [x14]
                "add x15, x14, #64",
                ".inst 0xe0bf01e4", // st1w {za1h.s[w12, 0]}, p0, [x15]
                "add x15, x14, #128",
                ".inst 0xe0bf01e8", // st1w {za2h.s[w12, 0]}, p0, [x15]
                "add x15, x14, #192",
                ".inst 0xe0bf01ec", // st1w {za3h.s[w12, 0]}, p0, [x15]
                "add x14, x14, x6",
                "add w12, w12, #1",
                "cmp x12, x5",
                "b.lo 4b",
                "add x2, x2, #256",
                "subs x7, x7, #1",
                "b.ne 2b",
                ".inst 0xd503467f", // smstop
                in("x0") a.as_ptr(),
                inout("x1") b.as_ptr()=>_,
                inout("x2") out.as_mut_ptr()=>_,
                in("x3") inner,
                in("x4") inner*32,
                in("x5") rows,
                in("x6") stride*4,
                inout("x7") cols/64=>_,
                out("v8") _,out("v9") _,out("v10") _,out("v11") _,
                out("v12") _,out("v13") _,out("v14") _,out("v15") _,
                clobber_abi("C"),
                options(nostack)
            );
        }
        return true;
    }
    // The unit can become unavailable after the rows were turned.
    // In that layout the lanes of a group are adjacent for each inner position.
    for i in 0..rows {
        for j in 0..cols {
            let mut sum = 0.0f32;
            for k in 0..inner {
                let x = a[(i / PANEL * inner + k) * PANEL + i % PANEL];
                let y = b[(j / PANEL * inner + k) * PANEL + j % PANEL];
                sum = x.mul_add(f32::from_bits(u32::from(y) << 16), sum);
            }
            out[i * stride + j] = sum;
        }
    }
    false
}

mod array {
    // Only the feature-checked dispatch in this module may select the wide implementation.
    #[derive(Clone, Copy)]
    pub(crate) struct Quad<const WIDE: bool>(pub(super) [f32; 4]);
}

pub(crate) type Plain = array::Quad<false>;

impl<const WIDE: bool> array::Quad<WIDE> {
    #[inline(always)]
    fn each(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

impl<const WIDE: bool> Lanes for array::Quad<WIDE> {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn wide_tile<const R: usize>(
        rows: [&[f32]; R],
        panel: &[Block],
        start: &Block,
        out: &mut [f32],
        stride: usize,
    ) -> bool {
        if WIDE {
            // SAFETY: Quad<true> is private to lanes and used only after checking AVX2 and FMA.
            unsafe { avx_tile(rows, panel, start, out, stride) }
        }
        WIDE
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn weigh_pairs(blocks: &mut [[f32; 4]], max: Self, scale: f32) -> (Self, &mut [[f32; 4]]) {
        if !WIDE {
            return (Self::splat(0.0), blocks);
        }
        let (pairs, tail) = blocks.as_chunks_mut::<2>();
        // SAFETY: as in wide_tile, only the AVX2 and FMA path uses Quad<true>.
        (Self(unsafe { avx_weigh(pairs, max.0[0], scale) }), tail)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn gelu_pairs<'a>(blocks: &'a mut [[f32; 4]], gate: &Gate) -> &'a mut [[f32; 4]] {
        if !WIDE {
            return blocks;
        }
        let (pairs, tail) = blocks.as_chunks_mut::<2>();
        // SAFETY: as in wide_tile, only the AVX2 and FMA path uses Quad<true>.
        unsafe { avx_gelu(pairs, gate) };
        tail
    }

    #[inline(always)]
    fn splat(x: f32) -> Self {
        Self([x; 4])
    }
    #[inline(always)]
    fn load(x: &[f32; 4]) -> Self {
        Self(*x)
    }
    #[inline(always)]
    fn store(self, out: &mut [f32; 4]) {
        *out = self.0;
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.each(other, |a, b| a + b)
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.each(other, |a, b| a - b)
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.each(other, |a, b| a * b)
    }
    #[inline(always)]
    fn plus_product(self, a: Self, b: Self) -> Self {
        let mut sum = self.0;
        for i in 0..4 {
            sum[i] = a.0[i].mul_add(b.0[i], sum[i]);
        }
        Self(sum)
    }
    // For equal lanes the two comparisons below choose +0 as the larger and -0 as the smaller.
    // They use | and & on purpose: with || and && the x86-64 compiler tests one lane at a time.
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() | (a > b) | ((a == b) & b.is_sign_negative()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        self.each(other, |a, b| {
            if a.is_nan() | (a < b) | ((a == b) & b.is_sign_positive()) {
                a
            } else {
                b
            }
        })
    }
    #[inline(always)]
    fn power_of_two(self) -> Self {
        // At 1.5 * 2^23, adding 127 and n puts the biased exponent in the low bits.
        Self(
            self.0
                .map(|n| f32::from_bits((n + 12_583_039.0).to_bits() << 23)),
        )
    }
    #[inline(always)]
    fn sum(self) -> f32 {
        let [a, b, c, d] = self.0;
        (a + b) + (c + d)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn avx_weigh(pairs: &mut [[[f32; 4]; 2]], max: f32, scale: f32) -> [f32; 4] {
    use std::arch::x86_64::*;
    let max = _mm256_set1_ps(max);
    let scale = _mm256_set1_ps(scale);
    let whole = _mm256_set1_ps(12_582_912.0);
    let mut sum = _mm_setzero_ps();
    for pair in pairs {
        let ptr = pair.as_flattened_mut().as_mut_ptr();
        // SAFETY: the pair contains exactly eight contiguous floats, with no alignment requirement.
        let v = unsafe { _mm256_loadu_ps(ptr) };
        let x = _mm256_mul_ps(_mm256_sub_ps(v, max), scale);
        // max and min return their second operand for an unordered comparison.
        let x = _mm256_max_ps(_mm256_set1_ps(-87.33), x);
        let z = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E));
        let n = _mm256_sub_ps(_mm256_add_ps(z, whole), whole);
        let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693_145_75), x);
        let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.428_606_8e-6), r);
        let [start, terms @ ..] = crate::kernels::EXP;
        let mut e = _mm256_set1_ps(start);
        for c in terms {
            e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(c));
        }
        let bits = _mm256_castps_si256(_mm256_add_ps(n, _mm256_set1_ps(12_583_039.0)));
        let e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(bits)));
        // SAFETY: the pair is still exclusively borrowed and has room for all eight weights.
        unsafe { _mm256_storeu_ps(ptr, e) };
        // Keep the four running sums in row order, including when a final block is left over.
        sum = _mm_add_ps(sum, _mm256_castps256_ps128(e));
        sum = _mm_add_ps(sum, _mm256_extractf128_ps::<1>(e));
    }
    let mut lanes = [0.0; 4];
    // SAFETY: the four sums fill the array exactly.
    unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), sum) };
    lanes
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn avx_gelu(pairs: &mut [[[f32; 4]; 2]], gate: &Gate) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    for pair in pairs {
        let ptr = pair.as_flattened_mut().as_mut_ptr();
        // SAFETY: each pair contains exactly eight contiguous floats.
        let v = unsafe { _mm256_loadu_ps(ptr) };
        // The second operand wins ties, so either signed zero becomes positive zero.
        let a = _mm256_max_ps(v, _mm256_sub_ps(zero, v));
        let a = _mm256_min_ps(_mm256_set1_ps(gate.end), a);
        let [start, terms @ ..] = gate.terms;
        let mut root = _mm256_set1_ps(start);
        for c in terms {
            root = _mm256_fmadd_ps(root, a, _mm256_set1_ps(c));
        }
        let square = _mm256_mul_ps(root, root);
        let fourth = _mm256_mul_ps(square, square);
        let above = _mm256_mul_ps(fourth, fourth);
        let positive = _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v, zero), v);
        let result = _mm256_fmadd_ps(a, _mm256_sub_ps(zero, above), positive);
        // SAFETY: the pair is still exclusively borrowed and holds all eight results.
        unsafe { _mm256_storeu_ps(ptr, result) };
    }
}

/// The tile of [`crate::kernels::product`] with two registers of eight lanes per row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx_tile<const R: usize>(
    rows: [&[f32]; R],
    panel: &[Block],
    start: &Block,
    out: &mut [f32],
    stride: usize,
) {
    use std::arch::x86_64::*;
    assert!(rows.iter().all(|row| row.len() >= panel.len()));
    // SAFETY: the caller checked AVX2 and FMA. Each block and destination slice has 16 floats.
    // Unaligned loads and stores cover [0, 8) and [8, 16). The row check covers every k.
    unsafe {
        let bias = start.as_flattened().as_ptr();
        let mut sums = [[_mm256_loadu_ps(bias), _mm256_loadu_ps(bias.add(8))]; R];
        for (k, block) in panel.iter().enumerate() {
            let p = block.as_flattened().as_ptr();
            let lo = _mm256_loadu_ps(p);
            let hi = _mm256_loadu_ps(p.add(8));
            for i in 0..R {
                let x = _mm256_broadcast_ss(rows[i].get_unchecked(k));
                sums[i][0] = _mm256_fmadd_ps(lo, x, sums[i][0]);
                sums[i][1] = _mm256_fmadd_ps(hi, x, sums[i][1]);
            }
        }
        for (i, [lo, hi]) in sums.into_iter().enumerate() {
            let p = out[i * stride..][..16].as_mut_ptr();
            _mm256_storeu_ps(p, lo);
            _mm256_storeu_ps(p.add(8), hi);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn wide_weights_and_gelu_keep_the_four_lane_order() {
    use crate::kernels::{gelu, weigh};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return;
    }
    type Wide = array::Quad<true>;
    let gate = crate::kernels::Gate {
        terms: [
            -2.9588153e-07,
            7.4795475e-06,
            -6.0257604e-05,
            3.4294928e-05,
            1.5043626e-03,
            -6.719559e-04,
            -3.1928077e-02,
            -9.145741e-02,
            9.17004e-01,
        ],
        end: 5.5,
    };
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let check = |input: &[f32], scale: f32| {
        for weights in [false, true] {
            let mut a = input.to_vec();
            a.insert(0, -42.25);
            a.push(0.75);
            let mut b = a.clone();
            let part = 1..1 + input.len();
            if weights {
                let left = weigh::<Plain>(&mut a[part.clone()], scale);
                let right = weigh::<Wide>(&mut b[part], scale);
                assert!(same(left, right), "sum at length {}", input.len());
            } else {
                gelu::<Plain>(&mut a[part.clone()], &gate);
                gelu::<Wide>(&mut b[part], &gate);
            }
            for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
                assert!(
                    same(x, y),
                    "weights={weights} length={} at {i}",
                    input.len()
                );
            }
        }
    };
    let data: Vec<_> = (0..1536)
        .map(|i| ((i * 379 % 991) as f32 - 495.0) / 23.0)
        .collect();
    for n in (0..=33).chain([63, 64, 127, 255, 256, 511, 512, 1536]) {
        check(&data[..n], 0.125);
    }
    let mut edge = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        -1.0,
        -5.5,
        f32::MIN,
        f32::NEG_INFINITY,
        -87.33,
        (-87.33_f32).next_down(),
        (-87.33_f32).next_up(),
        -std::f32::consts::LN_2 / 2.0,
    ];
    for _ in 0..edge.len() {
        check(&edge, 1.0);
        edge.rotate_left(1);
    }
    check(
        &[
            5.5,
            -5.5,
            5.5_f32.next_up(),
            5.5_f32.next_down(),
            f32::MAX,
            f32::MIN,
            0.0,
            -0.0,
        ],
        1.0,
    );
    for bad in [f32::INFINITY, f32::NAN] {
        for i in 0..edge.len() {
            let mut row = edge;
            row[i] = bad;
            check(&row, 1.0);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn wide_tiles_match_every_bit_and_keep_the_stride() {
    use crate::kernels::{PANEL, Rows, product};

    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        // `scripts/check-encoder-fma.sh` fails on a CI machine that would skip this.
        return;
    }
    let (columns, stride) = (3 * PANEL, 3 * PANEL + 5);
    let mut seed = 793_u32;
    let mut values = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 as f32) * (1.0 / 2_147_483_648.0)
            })
            .collect::<Vec<_>>()
    };
    for inner in [1, 3, 37, 64, 384, 512, 1536] {
        let left = values((inner + 3) * 21 + 1);
        let right = values(inner * columns + 1);
        let bias = values(columns + 1);
        let rows = Rows {
            data: &left[1..],
            stride: inner + 3,
        };
        for count in 1..=21 {
            for start in [None, Some(&bias[1..])] {
                let mut a = vec![-0.0; count * stride + 1];
                let mut b = a.clone();
                product::<Plain>(
                    rows,
                    &right[1..],
                    inner,
                    start,
                    &mut a[1..],
                    stride,
                    &mut [],
                );
                product::<array::Quad<true>>(
                    rows,
                    &right[1..],
                    inner,
                    start,
                    &mut b[1..],
                    stride,
                    &mut [],
                );
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "rows={count} inner={inner} bias={}",
                    start.is_some()
                );
                for row in a[1..].chunks_exact(stride) {
                    assert!(
                        row[columns..]
                            .iter()
                            .all(|v| v.to_bits() == (-0.0f32).to_bits())
                    );
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
#[test]
fn a_thread_that_uses_the_matrix_unit_gets_the_lanes() {
    use std::arch::asm;

    if !matrix::present() {
        eprintln!("skipped: this processor has no matrix unit");
        return;
    }
    assert!(matrix::free());
    // SAFETY: the unit is present. Turning its sums on and off changes no register of the lanes.
    unsafe { asm!(".inst 0xd503457f // smstart za", options(nostack)) };
    let while_on = matrix::free();
    // SAFETY: as above.
    unsafe { asm!(".inst 0xd503447f // smstop za", options(nostack)) };
    let mark = 1_u64;
    // SAFETY: the pointer in this register is only compared with 0 before it is reset.
    unsafe { asm!(".inst 0xd51bd0a8 // msr tpidr2_el0, x8", in("x8") &raw const mark) };
    let while_owed = matrix::free();
    // SAFETY: as above.
    unsafe { asm!(".inst 0xd51bd0bf // msr tpidr2_el0, xzr") };
    assert!(!while_on && !while_owed && matrix::free());
}
