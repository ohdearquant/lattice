//! The text layers over input rows the caller prepared, for a program that reads the published
//! checkpoint itself or puts other rows, such as image rows, between the words.
use crate::layers::{F, GAINS, MATRICES, OUT, Tower, W, Workspace, positions};
use crate::tensors;
use crate::{Error, Workers, model_result};
use lattice_encoder::kernels::PANEL;

const MEMORY: &str = "wrong length of the memory for the matrices";

/// Every layer of the text model without its word rows.
///
/// [`StrictEncoder`](crate::StrictEncoder) runs the same layers, so equal rows give equal bits.
/// Input rows hold 512 values each, already multiplied by the square root of 512. The model is
/// published for up to 8,192 of them. A call sets no limit: its time grows with the square of the
/// length in four of the 24 layers.
pub struct TextLayers {
    tower: Tower,
}

impl TextLayers {
    /// The BF16 values of all matrices: the length of [`TextLayers::matrices`].
    pub const MATRIX_VALUES: usize = MATRICES;

    /// Reads the layers of the published checkpoint. `tensor` gets a name without the prefix
    /// `language_model.`, the shape of that tensor, a place in it, and the memory for the BF16
    /// values from that place on. One tensor is read in 24 parts, every other one whole.
    ///
    /// # Errors
    /// Passes on an error of `tensor`. Refuses a value that is not finite.
    pub fn read<E: From<Error>>(
        tensor: impl FnMut(&str, &[usize], usize, &mut [u16]) -> Result<(), E>,
    ) -> Result<Self, E> {
        Self::read_into(vec![0u16; MATRICES], tensor)
    }

    /// As [`TextLayers::read`], with the matrices in `memory`, which holds
    /// [`TextLayers::MATRIX_VALUES`] values. The layers keep it, so another processor can read the
    /// same copy.
    ///
    /// # Errors
    /// As [`TextLayers::read`]. Refuses memory of another length.
    pub fn read_into<E: From<Error>>(
        mut memory: impl AsRef<[u16]> + AsMut<[u16]> + Send + Sync + 'static,
        mut tensor: impl FnMut(&str, &[usize], usize, &mut [u16]) -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut gains = Vec::with_capacity(GAINS);
        for (name, count) in tensors::gains() {
            let from = gains.len();
            gains.resize(from + count, 0);
            tensor(&name, &[count], 0, &mut gains[from..])?;
        }
        let mut rest = memory.as_mut();
        let mut panel = Vec::new();
        // One buffer for all of them: freed blocks of this size can stay with the process.
        let mut values = Vec::with_capacity(W * F);
        for matrix in tensors::matrices() {
            let part = matrix.values();
            values.resize(part.len(), 0);
            let shape = [matrix.outer, matrix.inner];
            tensor(&matrix.name, &shape, part.start, &mut values)?;
            panel.resize(matrix.inner * PANEL, 0);
            tensors::pack(&values, matrix.inner, &mut panel, |turned| {
                let (panel, later) = std::mem::take(&mut rest)
                    .split_at_mut_checked(turned.len())
                    .ok_or(Error::File(MEMORY))?;
                panel.copy_from_slice(turned);
                rest = later;
                Ok::<_, E>(())
            })?;
        }
        if !rest.is_empty() {
            return Err(Error::File(MEMORY).into());
        }
        let tower = Tower::new(memory, &gains)
            .map_err(|_| Error::File("invalid weights of the text layers"))?;
        Ok(Self { tower })
    }

    /// Every matrix, in the order of the layers, in panels of 16 output columns by the whole input:
    /// one input value of all 16 columns, then the next.
    pub fn matrices(&self) -> &[u16] {
        self.tower.matrices()
    }

    /// The factors of the normalizations and the scale of each layer, in the order of their use.
    pub fn gains(&self) -> &[f32] {
        self.tower.gains()
    }

    /// The rotations of `rows` positions: 256 values each for the layers that see a window, then
    /// 512 values each for the others, the cosines of a row before its sines.
    pub fn positions(rows: usize) -> Vec<f32> {
        positions(rows)
    }

    /// The sum of the output rows, in the first `width` of their 768 columns. Divide by the
    /// number of rows for their mean. `None` means that `stop` answered true before a layer.
    ///
    /// # Errors
    /// Refuses a width outside 1 to 768, no rows, a part of a row, and a value that is not finite.
    pub fn sums(
        &self,
        rows: &[f32],
        width: usize,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let columns = columns(width)?;
        let sums = self
            .tower
            .sum(rows, columns, &mut Workspace::default(), stop);
        first(sums, width)
    }

    /// As [`TextLayers::sums`], with the threads that `workers` lends where a processor has no
    /// matrix unit. The bits are the same. The caller's thread asks `stop`, and `None` means that
    /// it or `workers` stopped the call.
    ///
    /// # Errors
    /// As [`TextLayers::sums`].
    pub fn sums_parallel(
        &self,
        rows: &[f32],
        width: usize,
        workers: &dyn Workers,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let columns = columns(width)?;
        first(self.tower.sum_parallel(rows, columns, workers, stop), width)
    }

    /// Every output row, 768 values each. `None` means that `stop` answered true before a layer.
    ///
    /// # Errors
    /// Refuses no rows, a part of a row, and a value that is not finite.
    pub fn states(
        &self,
        rows: &[f32],
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        model_result(self.tower.states(rows, &mut Workspace::default(), stop))
    }

    /// As [`TextLayers::states`], with threads as in [`TextLayers::sums_parallel`].
    ///
    /// # Errors
    /// As [`TextLayers::states`].
    pub fn states_parallel(
        &self,
        rows: &[f32],
        workers: &dyn Workers,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        model_result(self.tower.states_parallel(rows, workers, stop))
    }
}

/// The layers add up 512 or all 768 columns.
fn columns(width: usize) -> Result<usize, Error> {
    match width {
        1..=W => Ok(W),
        ..=OUT if width > 0 => Ok(OUT),
        _ => Err(Error::File("the width of a text vector is 1 to 768")),
    }
}

fn first(
    sums: Result<Vec<f32>, crate::layers::Error>,
    width: usize,
) -> Result<Option<Vec<f32>>, Error> {
    Ok(model_result(sums)?.map(|mut sums| {
        sums.truncate(width);
        sums
    }))
}
