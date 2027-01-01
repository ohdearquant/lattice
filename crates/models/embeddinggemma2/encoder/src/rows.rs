//! The text layers over input rows the caller prepared, for a program that reads the published
//! checkpoint itself or puts other rows, such as image rows, between the words.
use crate::layers::{GAINS, MATRICES, OUT, Tower, W, Workspace};
use crate::tensors::{self, PER_LAYER};
use crate::{Error, model_result};
use lattice_encoder::kernels::PANEL;

/// Every layer of the text model without its word rows.
///
/// [`StrictEncoder`](crate::StrictEncoder) runs the same layers, so equal rows give equal bits.
/// Input rows hold 512 values each, already multiplied by the square root of 512. The model is
/// published for up to 8,192 of them. A call runs on its caller's thread and sets no limit: its
/// time grows with the square of the length in four of the 24 layers.
pub struct TextLayers {
    tower: Tower,
}

impl TextLayers {
    /// Reads the layers of the published checkpoint. `tensor` gets a name without the prefix
    /// `language_model.` and the shape of that tensor, and returns its BF16 values.
    ///
    /// # Errors
    /// Passes on an error of `tensor`. Refuses a wrong length and a value that is not finite.
    pub fn read<E: From<Error>>(
        mut tensor: impl FnMut(&str, &[usize]) -> Result<Vec<u16>, E>,
    ) -> Result<Self, E> {
        let mut get = |name: &str, shape: &[usize]| {
            let values = tensor(name, shape)?;
            if values.len() == shape.iter().product::<usize>() {
                Ok(values)
            } else {
                Err(E::from(Error::File("wrong length of a text tensor")))
            }
        };
        let mut gains = Vec::with_capacity(GAINS);
        for (name, count) in tensors::gains() {
            gains.extend(get(&name, &[count])?);
        }
        let mut matrices = Vec::with_capacity(MATRICES);
        let mut panel = Vec::new();
        let mut per_layer = Vec::new();
        for matrix in tensors::matrices() {
            let shape = [matrix.outer, matrix.inner];
            let own;
            let values = if matrix.name == PER_LAYER {
                if per_layer.is_empty() {
                    per_layer = get(&matrix.name, &shape)?;
                }
                &per_layer
            } else {
                own = get(&matrix.name, &shape)?;
                &own
            };
            panel.resize(matrix.inner * PANEL, 0);
            tensors::pack(
                &values[matrix.values()],
                matrix.inner,
                &mut panel,
                |turned| {
                    matrices.extend_from_slice(turned);
                    Ok::<_, E>(())
                },
            )?;
        }
        let tower = Tower::new(matrices, &gains)
            .map_err(|_| Error::File("invalid weights of the text layers"))?;
        Ok(Self { tower })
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
        if !(1..=OUT).contains(&width) {
            return Err(Error::File("the width of a text vector is 1 to 768"));
        }
        let columns = if width <= W { W } else { OUT };
        let sums = self
            .tower
            .sum(rows, columns, &mut Workspace::default(), stop);
        Ok(model_result(sums)?.map(|mut sums| {
            sums.truncate(width);
            sums
        }))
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
}
