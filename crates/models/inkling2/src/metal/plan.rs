//! Which stored layer runs when for one token, and which state each run reads and writes.
//!
//! A state is a row of one buffer. A row is used again as soon as nothing reads it any more, so
//! the buffer stays as small as the blocks and one kept pass allow.

use lattice_arch::inkling2_config::Inkling2TextConfig;

/// One run of a stored layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Application {
    pub(super) layer: usize,
    /// Row of the state that enters the layer.
    pub(super) input: usize,
    /// Rows of the states that entered the blocks so far, oldest first.
    pub(super) blocks: Vec<usize>,
    /// Rows of the previous pass that the messages are made of. A first pass has none.
    pub(super) sources: Vec<usize>,
    pub(super) output: usize,
    /// The layer starts a block, so `input` is one of the blocks of the runs after it.
    pub(super) opens: bool,
}

/// All runs for one token. The embedded token is in row 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plan {
    /// Rows in use.
    pub(super) rows: usize,
    pub(super) applications: Vec<Application>,
    /// Rows of all states that the output head mixes, oldest first.
    pub(super) head: Vec<usize>,
}

impl Plan {
    pub(super) fn new(config: &Inkling2TextConfig) -> Self {
        let looped = config.loop_config;
        let core = looped.core_start..looped.core_end;
        let schedule = (0..core.end)
            .chain((1..looped.num_passes).flat_map(|_| core.clone()))
            .chain(core.end..config.num_hidden_layers);
        // The state and the blocks that every pass starts from.
        let mut start: Option<(usize, Vec<usize>)> = None;
        let (mut x, mut rows) = (0, 1);
        let (mut blocks, mut sources) = (Vec::new(), Vec::new());
        let mut applications = Vec::new();
        for layer in schedule {
            if layer == core.start {
                if let Some((first, before)) = &start {
                    // The first block that a pass opens starts with the state before the loop.
                    sources = blocks.iter().skip(before.len() + 1).copied().collect();
                    sources.push(x);
                    x = *first;
                    blocks.clone_from(before);
                } else {
                    start = Some((x, blocks.clone()));
                }
            } else if layer == core.end {
                start = None;
                sources.clear();
            }
            let opens = config.starts_attention_residual_block(layer);
            // Every pass opens a block with the state before the loop, so that one is in `blocks`.
            let held =
                |row: usize| blocks.contains(&row) || sources.contains(&row) || (opens && row == x);
            let mut output = 0;
            while held(output) {
                output += 1;
            }
            rows = rows.max(output + 1);
            applications.push(Application {
                layer,
                input: x,
                blocks: blocks.clone(),
                sources: sources.clone(),
                output,
                opens,
            });
            if opens {
                blocks.push(x);
            }
            x = output;
        }
        blocks.push(x);
        Self {
            rows,
            applications,
            head: blocks,
        }
    }

    /// The most states that one mixture reads.
    pub(super) fn widest_mixture(&self) -> usize {
        self.applications
            .iter()
            .map(|run| {
                let feed_forward = run.blocks.len() + 1 + usize::from(run.opens);
                feed_forward.max(run.sources.len())
            })
            .fold(self.head.len(), usize::max)
    }
}
