//! A decode command and the device routes written by its encoder (ADR-053 D3′).

use super::layers::moe_device_route::MoeRouteLayout;
use super::{MOE_ROUTING_TRACE, MoeRoutingTraceRecord};
use crate::forward::signpost::{Label, Scope, interval_in};
use metal::{
    Buffer, CommandBufferRef, CommandQueueRef, ComputeCommandEncoderRef, DeviceRef,
    MTLCommandBufferStatus, MTLResourceOptions,
};

/// Only `run` constructs a command. An encoder borrow cannot outlive its
/// command or span a split. A return from the encoding closure still submits
/// the last buffer and publishes its trace before the caller reads results.
pub(super) struct StepCommand<'q> {
    queue: &'q CommandQueueRef,
    buffer: &'q CommandBufferRef,
    encoder: &'q ComputeCommandEncoderRef,
    scope: Scope,
    profile: bool,
    routes: Vec<(usize, usize, MoeRouteLayout, Buffer)>,
}

impl<'q> StepCommand<'q> {
    pub(super) fn run<T>(
        queue: &'q CommandQueueRef,
        scope: Scope,
        profile: bool,
        encode: impl FnOnce(&mut Self) -> T,
    ) -> (T, u128) {
        let buffer = queue.new_command_buffer();
        let mut command = Self {
            queue,
            buffer,
            encoder: buffer.new_compute_command_encoder(),
            scope,
            profile,
            routes: Vec::new(),
        };
        let result = encode(&mut command);
        (result, command.complete())
    }

    pub(super) fn encoder(&self) -> &ComputeCommandEncoderRef {
        self.encoder
    }

    /// Finish a profiling group or make the current norm visible to the CPU router.
    pub(super) fn split(&mut self) -> u128 {
        let elapsed = self.complete();
        self.buffer = self.queue.new_command_buffer();
        self.encoder = self.buffer.new_compute_command_encoder();
        elapsed
    }

    /// Give each traced route its own buffer so a later token cannot overwrite it.
    /// When disarmed, use the layer's existing buffer without allocating.
    pub(super) fn device_route<'a>(
        &'a mut self,
        device: &DeviceRef,
        reusable: &'a Buffer,
        layer_idx: usize,
        token_idx: usize,
        layout: MoeRouteLayout,
    ) -> (&'a ComputeCommandEncoderRef, &'a Buffer) {
        if !MOE_ROUTING_TRACE.with(|trace| trace.borrow().is_some()) {
            return (self.encoder, reusable);
        }
        let index = self.routes.len();
        let route = device.new_buffer(layout.byte_len(), MTLResourceOptions::StorageModeShared);
        self.routes.push((layer_idx, token_idx, layout, route));
        (self.encoder, &self.routes[index].3)
    }

    #[cfg(test)]
    pub(super) fn pending_routes(&self) -> impl ExactSizeIterator<Item = &Buffer> {
        self.routes.iter().map(|route| &route.3)
    }

    fn complete(&mut self) -> u128 {
        self.encoder.end_encoding();
        let start = self.profile.then(std::time::Instant::now);
        {
            let _signpost_commit = interval_in(self.scope, Label::DecodeCbCommit);
            self.buffer.commit();
        }
        {
            let _signpost_wait = interval_in(self.scope, Label::DecodeCbWait);
            self.buffer.wait_until_completed();
        }
        let elapsed = start.map_or(0, |t| t.elapsed().as_micros());
        if self.routes.is_empty() {
            return elapsed;
        }
        let status = self.buffer.status();
        if status != MTLCommandBufferStatus::Completed {
            eprintln!(
                "Metal MoE trace skipped {} routes after command failure ({status:?})",
                self.routes.len()
            );
            self.routes.clear();
            return elapsed;
        }
        MOE_ROUTING_TRACE.with(|c| {
            let mut armed = c.borrow_mut();
            for (layer_idx, token_idx, layout, route) in self.routes.drain(..) {
                let Some(trace) = armed.as_mut() else {
                    break;
                };
                // SAFETY: device_route allocated the full layout in shared memory.
                // The command that wrote this buffer has completed successfully.
                let words = unsafe {
                    std::slice::from_raw_parts(route.contents() as *const u32, layout.weights().end)
                };
                trace.push(MoeRoutingTraceRecord {
                    layer_idx,
                    token_idx,
                    selected_ids: words[layout.ids()].iter().map(|&id| id as usize).collect(),
                    gate_weights: words[layout.weights()]
                        .iter()
                        .map(|&w| f32::from_bits(w))
                        .collect(),
                });
            }
        });
        elapsed
    }
}
