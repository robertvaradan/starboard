//! Sound output through the system's default device (cpal). The mixer runs
//! on the device's thread; commands reach it through a bounded channel.
use crate::mix::{Command, Extension, Mixer};
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    Arc,
    atomic::{AtomicU32, AtomicU64, Ordering},
    mpsc::{self, Receiver, SyncSender, TryRecvError},
};

/// Commands waiting for the device; more are dropped.
const QUEUE: usize = 1024;

/// What the sound thread reports back.
#[derive(Default)]
struct Meter {
    frames: AtomicU64,
    /// Loudest sample since last read, as f32 bits.
    peak: AtomicU32,
}

pub struct Device<M> {
    _stream: cpal::Stream,
    commands: SyncSender<Command<M>>,
    failures: Receiver<String>,
    meter: Arc<Meter>,
    rate: f32,
}

impl<M: Send + 'static> Device<M> {
    /// Opens the default output and starts mixing with the mixer `make`
    /// builds for its sample rate.
    pub fn open<X: Extension<Message = M>>(make: impl FnOnce(f32) -> Mixer<X>) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("No sound output device")?;
        let supported = device
            .default_output_config()
            .context("Read default sound output configuration")?;
        let config: cpal::StreamConfig = supported.clone().into();
        let (commands, inbox) = mpsc::sync_channel(QUEUE);
        // Only the first stream failure matters: the owner retires this stream on
        // receipt. A repeated callback cannot accumulate an unbounded error queue.
        let (failure_sender, failures) = mpsc::sync_channel(1);
        let rate = config.sample_rate.0 as f32;
        let mixer = make(rate);
        let meter = Arc::new(Meter::default());
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => build::<f32, X>(
                &device,
                &config,
                mixer,
                inbox,
                meter.clone(),
                failure_sender,
            )?,
            cpal::SampleFormat::I16 => build::<i16, X>(
                &device,
                &config,
                mixer,
                inbox,
                meter.clone(),
                failure_sender,
            )?,
            cpal::SampleFormat::U16 => build::<u16, X>(
                &device,
                &config,
                mixer,
                inbox,
                meter.clone(),
                failure_sender,
            )?,
            other => anyhow::bail!("Unsupported output sample format: {other:?}"),
        };
        stream.play().context("Start sound output stream")?;
        Ok(Self {
            _stream: stream,
            commands,
            failures,
            meter,
            rate,
        })
    }
    /// Queues a command; dropped if the device has fallen far behind.
    pub fn send(&self, command: Command<M>) {
        let _ = self.commands.try_send(command);
    }
    /// The first failure of the stream, once. Drop the device on receipt.
    pub fn take_error(&self) -> Option<String> {
        match self.failures.try_recv() {
            Ok(error) => Some(error),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some("Sound output error channel disconnected".into())
            }
        }
    }
    pub fn rate(&self) -> f32 {
        self.rate
    }
    /// Frames mixed so far.
    pub fn frames(&self) -> u64 {
        self.meter.frames.load(Ordering::Relaxed)
    }
    /// The loudest sample played since the last call.
    pub fn take_peak(&self) -> f32 {
        f32::from_bits(self.meter.peak.swap(0, Ordering::Relaxed))
    }
}

fn build<T: cpal::SizedSample + cpal::FromSample<f32>, X: Extension>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut mixer: Mixer<X>,
    commands: Receiver<Command<X::Message>>,
    meter: Arc<Meter>,
    failures: SyncSender<String>,
) -> Result<cpal::Stream> {
    let channels = config.channels as usize;
    // Grown only if the device asks for a larger buffer than any before.
    let mut stereo = vec![0.0_f32; 4096 * 2];
    device
        .build_output_stream(
            config,
            move |buffer: &mut [T], _| {
                while let Ok(command) = commands.try_recv() {
                    mixer.apply(command);
                }
                let frames = buffer.len() / channels;
                if stereo.len() < frames * 2 {
                    stereo.resize(frames * 2, 0.0);
                }
                let stereo = &mut stereo[..frames * 2];
                mixer.render(stereo);
                meter.frames.store(mixer.frames(), Ordering::Relaxed);
                // Peaks are positive, so their bits order as the numbers do.
                meter
                    .peak
                    .fetch_max(mixer.take_peak().to_bits(), Ordering::Relaxed);
                for (frame, lr) in buffer.chunks_mut(channels).zip(stereo.as_chunks::<2>().0) {
                    match frame {
                        [mono] => *mono = T::from_sample((lr[0] + lr[1]) * 0.5),
                        [left, right, rest @ ..] => {
                            *left = T::from_sample(lr[0]);
                            *right = T::from_sample(lr[1]);
                            for value in rest {
                                *value = T::from_sample(0.0);
                            }
                        }
                        [] => {}
                    }
                }
            },
            move |error| {
                // The first diagnostic is retained for the owner. Full means an earlier
                // failure is waiting; disconnected means the owner already shut down.
                let _ = failures.try_send(format!("Sound output failed: {error}"));
            },
            None,
        )
        .context("Create sound output stream")
}
