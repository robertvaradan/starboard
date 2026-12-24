//! How long the GPU takes over render and compute passes, from timestamp
//! queries, natively and in browsers that offer them (Chrome). Ask for
//! `wgpu::Features::TIMESTAMP_QUERY` in [`crate::shell::wgpu_setup`]; where
//! the device lacks it, [`GpuTimer::new`] gives `None`.
//!
//! Readings come back a few frames late, through buffers mapped without
//! waiting, so it never stalls the page's one thread. Natively the device has
//! to be polled for the mapping to finish; eframe's renderer does so every
//! frame.
//!
//! # One span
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
//!
//! # Several spans
//!
//! [`GpuTimer::with_timestamps`] gives a timer with as many timestamp slots
//! as you need, and the passes say which one they write: render passes take
//! [`GpuTimer::writes_at`], compute passes [`GpuTimer::compute_writes_at`]. A
//! slot may be written by whichever pass the frame happens to have first or
//! last, as long as exactly one pass writes it. After the readback the raw
//! ticks are in [`GpuTimer::last_ticks`], and [`GpuTimer::span_ms`] adds up
//! the spans between pairs of slots, skipping what lies between them.
//!
//! ```ignore
//! let mut timer = GpuTimer::with_timestamps(&device, &queue, 4)?;
//! // each frame:
//! timer.begin_sampled(frame, 30);                      // every 30th frame
//! // pass A: timer.writes_at(Some(0), Some(1))         // None when idle
//! // pass B: timer.writes_at(Some(2), Some(3))
//! timer.end(&mut encoder);
//! queue.submit([encoder.finish()]);
//! timer.submitted();
//! let ms = timer.span_ms(&[[0, 1], [2, 3]]);           // (t1 - t0) + (t3 - t2)
//! ```
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Readings in flight at once.
const SLOTS: usize = 4;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
/// The mapping failed. wgpu still counts the buffer as mapped and would panic
/// on mapping it again, so it is replaced before the slot is free.
const FAILED: u8 = 3;

/// A set of GPU timestamps, read back a few frames after they are written.
pub struct GpuTimer {
    /// For replacing a readback buffer whose mapping failed.
    device: wgpu::Device,
    queries: wgpu::QuerySet,
    /// How many timestamps a reading holds.
    count: u32,
    resolve: wgpu::Buffer,
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    /// Nanoseconds per tick.
    period: f32,
    /// The slot this frame's reading goes to.
    current: Option<usize>,
    /// The latest reading in ticks, one per timestamp; empty before the first.
    ticks: Vec<u64>,
    /// The latest reading, milliseconds, from the first timestamp to the
    /// second. Set only by a timer of two timestamps (see [`GpuTimer::new`]);
    /// use [`GpuTimer::span_ms`] with more.
    pub last_ms: Option<f32>,
}

impl GpuTimer {
    /// A timer of two timestamps, the start of one span and its end, which
    /// [`GpuTimer::last_ms`] reports. `None` without `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        Self::with_timestamps(device, queue, 2)
    }

    /// A timer of `count` timestamps (at least 1), numbered from 0, which
    /// passes write by [`GpuTimer::writes_at`] and
    /// [`GpuTimer::compute_writes_at`]. `None` without `TIMESTAMP_QUERY`.
    pub fn with_timestamps(device: &wgpu::Device, queue: &wgpu::Queue, count: u32) -> Option<Self> {
        if count == 0 || !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu timer"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let bytes = u64::from(count) * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..SLOTS)
            .map(|_| {
                let buffer = readback_buffer(device, bytes);
                (buffer, Arc::new(AtomicU8::new(FREE)))
            })
            .collect();
        Some(Self {
            device: device.clone(),
            queries,
            count,
            resolve,
            slots,
            period: queue.get_timestamp_period(),
            current: None,
            ticks: Vec::new(),
            last_ms: None,
        })
    }

    /// Takes in finished readings and picks a slot for this frame's.
    pub fn begin(&mut self) {
        self.begin_if(true);
    }

    /// [`GpuTimer::begin`] when `measure`; otherwise only takes in finished
    /// readings, and this frame's passes write no timestamps (their
    /// `writes_at` give `None`) and cost nothing.
    pub fn begin_if(&mut self, measure: bool) {
        self.collect();
        self.current = if measure {
            self.slots
                .iter()
                .position(|(_, s)| s.load(Ordering::Acquire) == FREE)
        } else {
            None
        };
    }

    /// Measures only every `every`th frame (those where `frame % every` is
    /// 0), and only when the previous reading has arrived, so at most one is
    /// in flight. Otherwise like [`GpuTimer::begin_if`].
    pub fn begin_sampled(&mut self, frame: u64, every: u64) {
        self.collect();
        let measure = every != 0
            && frame.is_multiple_of(every)
            && self
                .slots
                .iter()
                .all(|(_, s)| s.load(Ordering::Acquire) == FREE);
        self.begin_if(measure);
    }

    /// Whether this frame is being measured: `begin*` found a free slot to
    /// measure into. When it is not, the frame's passes need no timestamps.
    pub fn measuring(&self) -> bool {
        self.current.is_some()
    }

    /// The timestamp to write at the start of the first timed pass
    /// (`start`) or at the end of the last. `None` when every slot is busy.
    /// For a timer of two timestamps.
    pub fn writes(&self, start: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.writes_at(start.then_some(0), (!start).then_some(1))
    }

    /// For a render pass: the timestamp numbers it writes when it begins and
    /// when it ends, either or both. `None` when this frame is not measured
    /// (see [`GpuTimer::measuring`]) or both are `None`.
    pub fn writes_at(
        &self,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.indices(begin, end)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: begin,
            end_of_pass_write_index: end,
        })
    }

    /// [`GpuTimer::writes_at`] for a compute pass.
    pub fn compute_writes_at(
        &self,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.indices(begin, end)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: begin,
            end_of_pass_write_index: end,
        })
    }

    /// `Some` when a pass writing these timestamps should do so.
    fn indices(&self, begin: Option<u32>, end: Option<u32>) -> Option<()> {
        self.current?;
        debug_assert!(
            begin.into_iter().chain(end).all(|i| i < self.count),
            "timestamp {begin:?}/{end:?} is outside a timer of {}",
            self.count
        );
        (begin.is_some() || end.is_some()).then_some(())
    }

    /// Copies this frame's timestamps out, before the encoder is finished.
    pub fn end(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(k) = self.current {
            let bytes = u64::from(self.count) * 8;
            encoder.resolve_query_set(&self.queries, 0..self.count, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.slots[k].0, 0, bytes);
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
                    state.store(
                        if result.is_ok() { READY } else { FAILED },
                        Ordering::Release,
                    );
                });
        }
    }

    /// The latest reading, in ticks, one per timestamp in order; empty until
    /// the first arrives. A timestamp no pass wrote in that frame holds
    /// whatever the GPU left there.
    pub fn last_ticks(&self) -> &[u64] {
        &self.ticks
    }

    /// Nanoseconds per tick of the timestamps.
    pub fn period_ns(&self) -> f32 {
        self.period
    }

    /// The latest reading in milliseconds, summing the time from the first
    /// to the second timestamp of each pair in `spans` ([`span_ticks`],
    /// [`ticks_to_ms`]). `None` until the first reading arrives.
    pub fn span_ms(&self, spans: &[[u32; 2]]) -> Option<f32> {
        if self.ticks.is_empty() {
            return None;
        }
        Some(ticks_to_ms(span_ticks(&self.ticks, spans), self.period))
    }

    /// Takes in every finished reading, and replaces the buffer of every
    /// failed one.
    fn collect(&mut self) {
        let bytes = u64::from(self.count) * 8;
        for (buffer, state) in &mut self.slots {
            match state.load(Ordering::Acquire) {
                READY => {}
                FAILED => {
                    // No `unmap`: nothing was mapped, and native wgpu reports
                    // that as an error.
                    *buffer = readback_buffer(&self.device, bytes);
                    state.store(FREE, Ordering::Release);
                    continue;
                }
                _ => continue,
            }
            self.ticks = {
                let range = buffer.slice(..).get_mapped_range();
                range
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| u64::from_le_bytes(*b))
                    .collect()
            };
            buffer.unmap();
            state.store(FREE, Ordering::Release);
            if let [start, end] = self.ticks[..]
                && end > start
            {
                self.last_ms = Some(((end - start) as f32 * self.period) / 1e6);
            }
        }
    }
}

/// A buffer a reading of `bytes` bytes is copied to and mapped from.
fn readback_buffer(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu timer readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The ticks between the two timestamps of each pair in `spans` (the second
/// less the first, 0 where it is not later), added up.
pub fn span_ticks(ticks: &[u64], spans: &[[u32; 2]]) -> u64 {
    spans
        .iter()
        .map(|&[from, to]| ticks[to as usize].saturating_sub(ticks[from as usize]))
        .sum()
}

/// `ticks` in milliseconds, at `period_ns` nanoseconds a tick.
pub fn ticks_to_ms(ticks: u64, period_ns: f32) -> f32 {
    ticks as f32 * period_ns * 0.000001
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One timed frame as an app that times two passes reads it.
    fn frame(values: &[u64], period_ns: f32) -> f32 {
        let ticks = values[1].saturating_sub(values[0]) + values[3].saturating_sub(values[2]);
        ticks as f32 * period_ns * 0.000001
    }

    #[test]
    fn spans_sum_in_ticks_then_convert() {
        let readings: [[u64; 4]; 5] = [
            [100, 400, 450, 900],
            [1_000_000, 1_500_000, 1_500_000, 1_500_001],
            [5, 3, 10, 12], // a span that ends before it began counts as 0
            [10, 20, 30, 20],
            [u64::MAX - 10, u64::MAX, 7, 7],
        ];
        for values in readings {
            for period in [1.0, 0.5, 1.0 / 3.0, 10.0, 41.6667, 83.333336] {
                let sum = ticks_to_ms(span_ticks(&values, &[[0, 1], [2, 3]]), period);
                assert_eq!(sum.to_bits(), frame(&values, period).to_bits());
            }
        }
    }

    #[test]
    fn one_span_ignores_the_others() {
        let values = [10, 30, 1000, 2000];
        assert_eq!(span_ticks(&values, &[[0, 1]]), 20);
        assert_eq!(span_ticks(&values, &[[2, 3]]), 1000);
        assert_eq!(span_ticks(&values, &[[0, 3]]), 1990);
        assert_eq!(span_ticks(&values, &[]), 0);
        assert_eq!(span_ticks(&values, &[[1, 0]]), 0);
    }

    #[test]
    fn conversion_uses_the_product_not_a_quotient() {
        // ticks * period * 0.000001, in f32 as written, not / 1e6.
        let ms = ticks_to_ms(12_345_678, 41.5);
        assert_eq!(ms, 12_345_678u64 as f32 * 41.5f32 * 0.000001f32);
    }

    /// A device that can time, or `None` where this machine cannot.
    #[cfg(not(target_arch = "wasm32"))]
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .ok()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn times_passes_on_a_device() {
        let Some((device, queue)) = device() else {
            eprintln!("skipped: no GPU adapter with timestamp queries");
            return;
        };
        let mut timer = GpuTimer::with_timestamps(&device, &queue, 4).unwrap();
        assert!(timer.last_ticks().is_empty() && timer.span_ms(&[[0, 1]]).is_none());
        // Frame 1 is not on the schedule: nothing is written or read back.
        timer.begin_sampled(1, 30);
        assert!(!timer.measuring());
        assert!(timer.writes_at(Some(0), Some(1)).is_none());
        assert!(timer.compute_writes_at(Some(0), None).is_none());
        // Frame 30 is.
        timer.begin_sampled(30, 30);
        assert!(timer.measuring());
        assert!(timer.writes_at(None, None).is_none());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: timer.compute_writes_at(Some(0), None),
            });
        }
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        for (begin, end) in [(None, Some(1)), (Some(2), Some(3))] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                timestamp_writes: timer.writes_at(begin, end),
                ..Default::default()
            });
        }
        timer.end(&mut encoder);
        queue.submit([encoder.finish()]);
        timer.submitted();
        // While the reading is in flight no other is started.
        timer.begin_sampled(60, 30);
        assert!(!timer.measuring());
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll");
        timer.begin_if(false);
        assert_eq!(timer.last_ticks().len(), 4);
        assert!(timer.last_ms.is_none(), "only two-timestamp timers set it");
        let ms = timer.span_ms(&[[0, 1], [2, 3]]).unwrap();
        assert!(ms.is_finite() && ms >= 0.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_failed_map_gets_a_fresh_buffer() {
        let Some((device, queue)) = device() else {
            eprintln!("skipped: no GPU adapter with timestamp queries");
            return;
        };
        let mut timer = GpuTimer::new(&device, &queue).unwrap();
        let submit = |timer: &mut GpuTimer| {
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: timer.compute_writes_at(Some(0), Some(1)),
                });
            }
            timer.end(&mut encoder);
            queue.submit([encoder.finish()]);
            timer.submitted();
        };
        let poll = || {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("GPU poll");
        };

        timer.begin();
        submit(&mut timer);
        let failed = timer.slots[0].0.clone();
        // Destroying a buffer while its mapping is pending fails the mapping.
        failed.destroy();
        poll();
        assert_eq!(timer.slots[0].1.load(Ordering::Acquire), FAILED);

        // Every later frame takes the first free slot: the replaced one.
        for _ in 0..3 {
            timer.begin();
            assert!(timer.measuring());
            assert!(timer.slots[0].0 != failed);
            submit(&mut timer);
            poll();
        }
        timer.begin_if(false);
        assert_eq!(timer.last_ticks().len(), 2);
        assert!(
            timer
                .slots
                .iter()
                .all(|(_, s)| s.load(Ordering::Acquire) == FREE)
        );
    }
}
