//! How long the GPU takes over a span of render passes, from timestamp
//! queries, natively and in browsers that offer them (Chrome). Ask for
//! `wgpu::Features::TIMESTAMP_QUERY` in [`crate::shell::wgpu_setup`]; where
//! the device lacks it, [`GpuTimer::new`] gives `None`.
//!
//! Readings come back a few frames late, through buffers mapped without
//! waiting, so it never stalls the page's one thread.
//!
//! ```ignore
//! timer.begin();                                       // each frame, first
//! // first pass:  timestamp_writes: timer.writes(true)
//! // last pass:   timestamp_writes: timer.writes(false)
//! timer.end(&mut encoder);                             // before finish()
//! queue.submit([encoder.finish()]);
//! timer.submitted();
//! let ms = timer.last_ms;
//! ```
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const SLOTS: usize = 4;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;

pub struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    /// Nanoseconds per tick.
    period: f32,
    /// The slot this frame's reading goes to.
    current: Option<usize>,
    /// The latest reading, milliseconds.
    pub last_ms: Option<f32>,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu timer"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..SLOTS)
            .map(|_| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu timer readback"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (buffer, Arc::new(AtomicU8::new(FREE)))
            })
            .collect();
        Some(Self {
            queries,
            resolve,
            slots,
            period: queue.get_timestamp_period(),
            current: None,
            last_ms: None,
        })
    }

    /// Takes in finished readings and picks a slot for this frame's.
    pub fn begin(&mut self) {
        for (buffer, state) in &self.slots {
            if state.load(Ordering::Acquire) != READY {
                continue;
            }
            let ticks = {
                let range = buffer.slice(..).get_mapped_range();
                let tick = |at: usize| u64::from_le_bytes(range[at..at + 8].try_into().unwrap());
                [tick(0), tick(8)]
            };
            buffer.unmap();
            state.store(FREE, Ordering::Release);
            if ticks[1] > ticks[0] {
                self.last_ms = Some((ticks[1] - ticks[0]) as f32 * self.period / 1e6);
            }
        }
        self.current = self
            .slots
            .iter()
            .position(|(_, s)| s.load(Ordering::Acquire) == FREE);
    }

    /// The timestamp to write at the start of the first timed pass
    /// (`start`) or at the end of the last. `None` when every slot is busy.
    pub fn writes(&self, start: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.current?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: start.then_some(0),
            end_of_pass_write_index: (!start).then_some(1),
        })
    }

    /// Copies this frame's timestamps out, before the encoder is finished.
    pub fn end(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(k) = self.current {
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.slots[k].0, 0, 16);
        }
    }

    /// Asks for this frame's reading, after the encoder is submitted.
    pub fn submitted(&mut self) {
        if let Some(k) = self.current.take() {
            let (buffer, state) = &self.slots[k];
            state.store(PENDING, Ordering::Release);
            let state = state.clone();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    state.store(if result.is_ok() { READY } else { FREE }, Ordering::Release);
                });
        }
    }
}
