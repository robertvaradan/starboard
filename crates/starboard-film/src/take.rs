//! One recording, as a state machine: hand out a frame, take its sound and
//! its picture, then hand out the next.
use crate::clock::{Fps, Frame};
use crate::report::{Report, TickMismatch};
use crate::sink::Sink;
use starboard_audio::Audio;
use starboard_audio::mix::{Extension, Mixer};
use starboard_audio::output::Recorder;

/// Waits for one picture before the frame is given up, unless set otherwise.
const MAX_WAITS: u32 = 600;

/// What a take records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Pictures a second of game time.
    pub fps: Fps,
    /// Every picture's width and height in pixels.
    pub size: [u32; 2],
    /// The game's fixed simulation rate, if it has one: each [`Frame`] then
    /// says how many ticks to run.
    pub ticks_per_second: Option<Fps>,
    /// The sound's sample rate in Hz; `None` records no sound.
    pub sample_rate: Option<u32>,
    /// Frames after which the take ends by itself.
    pub frames: Option<u64>,
    /// [`Take::step`] calls that may return [`Step::Wait`] for one picture
    /// before the frame is given up as missing.
    pub max_waits: u32,
}

impl Settings {
    /// Pictures only, until stopped.
    pub fn new(fps: Fps, size: [u32; 2]) -> Settings {
        Settings {
            fps,
            size,
            ticks_per_second: None,
            sample_rate: None,
            frames: None,
            max_waits: MAX_WAITS,
        }
    }

    /// With sound at `sample_rate` Hz.
    pub fn sound(mut self, sample_rate: u32) -> Settings {
        self.sample_rate = Some(sample_rate);
        self
    }

    /// With a fixed simulation rate.
    pub fn ticks(mut self, per_second: Fps) -> Settings {
        self.ticks_per_second = Some(per_second);
        self
    }

    /// Ending after `frames` frames.
    pub fn frames(mut self, frames: u64) -> Settings {
        self.frames = Some(frames);
        self
    }
}

/// What the game should do with this engine frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Advance the game by this frame, mix its sound and draw it.
    Advance(Frame),
    /// The last frame's picture has not come back: leave game time alone.
    Wait,
    /// The take is over: call [`Take::finish`].
    Done,
}

/// Where a take's sound comes from.
pub trait Mix {
    /// Samples a second, or `None` if this cannot be mixed on demand (a
    /// sound device or page output, or none at all).
    fn sample_rate(&self) -> Option<f32>;
    /// Fills `out`, interleaved stereo, from the start; returns the stereo
    /// frames filled.
    fn mix(&mut self, out: &mut [f32]) -> usize;
}

impl<X: Extension> Mix for Mixer<X> {
    fn sample_rate(&self) -> Option<f32> {
        Some(self.rate())
    }
    fn mix(&mut self, out: &mut [f32]) -> usize {
        self.render(out);
        out.len() / 2
    }
}

/// Renders from the recorder's mixer, without adding to
/// [`Recorder::samples`].
impl<X: Extension> Mix for Recorder<X> {
    fn sample_rate(&self) -> Option<f32> {
        Some(self.mixer.rate())
    }
    fn mix(&mut self, out: &mut [f32]) -> usize {
        self.mixer.mix(out)
    }
}

/// An [`Audio::recorder`]. Call [`Audio::update`] each frame as usual.
impl Mix for Audio {
    fn sample_rate(&self) -> Option<f32> {
        self.recording().map(|r| r.mixer.rate())
    }
    fn mix(&mut self, out: &mut [f32]) -> usize {
        if self.recording().is_none() {
            return 0;
        }
        self.render(out);
        out.len() / 2
    }
}

struct Pending {
    frame: Frame,
    /// Its sound, held until the picture settles the frame.
    sound: Option<Vec<f32>>,
    ticks: Option<u64>,
    waits: u32,
}

/// One recording into a [`Sink`].
///
/// Each frame: [`Take::step`] gives a [`Frame`]; advance the game, call
/// [`Take::sound`] (and [`Take::ticked`]), and when the frame's picture is
/// ready, now or some engine frames later, [`Take::picture`]. Call the sound
/// and tick methods before the picture, which commits the frame.
pub struct Take<S: Sink> {
    settings: Settings,
    sink: S,
    /// Frames handed out.
    next: u64,
    pending: Option<Pending>,
    stopping: bool,
    /// Interleaved stereo committed so far.
    sound: Vec<f32>,
    report: Report,
}

impl<S: Sink> Take<S> {
    /// A take into `sink`. Native games usually use `Take::png` or
    /// `Take::ffmpeg`.
    pub fn new(settings: Settings, sink: S) -> Take<S> {
        Take {
            settings,
            sink,
            next: 0,
            pending: None,
            stopping: false,
            sound: Vec::new(),
            report: Report::default(),
        }
    }

    /// The settings the take was made with.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Whether a frame is waiting for its picture.
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Call once per engine frame.
    pub fn step(&mut self) -> Step {
        if let Some(pending) = &mut self.pending {
            if pending.waits < self.settings.max_waits {
                pending.waits += 1;
                return Step::Wait;
            }
            let (index, waits) = (pending.frame.index, pending.waits);
            self.report
                .fail(Some(index), format!("no picture after {waits} waits"));
            self.settle(None);
        }
        if self.stopping || self.settings.frames.is_some_and(|n| self.next >= n) {
            return Step::Done;
        }
        let Settings {
            fps,
            ticks_per_second,
            sample_rate,
            ..
        } = self.settings;
        let index = self.next;
        let frame = Frame {
            index,
            time: fps.seconds_at(index),
            dt: fps.frame_seconds(),
            ticks: ticks_per_second.map_or(0, |rate| fps.count_in(index, rate)),
            samples: sample_rate.map_or(0, |rate| fps.samples_in(index, rate)),
        };
        self.next += 1;
        self.pending = Some(Pending {
            frame,
            sound: None,
            ticks: None,
            waits: 0,
        });
        Step::Advance(frame)
    }

    /// Ends the take at the next frame boundary: a pending frame still takes
    /// its picture, then [`Take::step`] returns [`Step::Done`].
    pub fn stop(&mut self) {
        self.stopping = true;
    }

    /// Records ticks the game ran for the pending frame (calls add up). A
    /// frame whose total differs from [`Frame::ticks`] is reported.
    pub fn ticked(&mut self, ticks: u64) {
        if let Some(pending) = &mut self.pending {
            *pending.ticks.get_or_insert(0) += ticks;
        }
    }

    /// Mixes exactly the pending frame's samples from `source`. Does nothing
    /// without sound, without a pending frame, or a second time for one.
    pub fn sound(&mut self, source: &mut impl Mix) {
        let Some(rate) = self.settings.sample_rate else {
            return;
        };
        let Some(pending) = self.pending.as_ref().filter(|p| p.sound.is_none()) else {
            return;
        };
        let (index, wanted) = (pending.frame.index, pending.frame.samples as usize);
        let mut block = vec![0.0; wanted * 2];
        let filled = match source.sample_rate() {
            Some(got) if got == rate as f32 => source.mix(&mut block).min(wanted),
            got => {
                // Once is enough; every such frame is listed in `bad_sound`.
                if self.report.bad_sound.is_empty() {
                    let what = match got {
                        Some(got) => format!("the mixer runs at {got} Hz, the take at {rate} Hz"),
                        None => "the sound source cannot be mixed on demand".to_owned(),
                    };
                    self.report.fail(Some(index), what);
                }
                0
            }
        };
        block.truncate(filled * 2);
        self.sound_samples(&block);
    }

    /// The pending frame's sound, from a mixer of the game's own: interleaved
    /// stereo, [`Frame::samples`] per channel. A short block is padded with
    /// silence and a long one cut, and either is reported.
    pub fn sound_samples(&mut self, stereo: &[f32]) {
        if self.settings.sample_rate.is_none() {
            return;
        }
        let Some(pending) = self.pending.as_mut().filter(|p| p.sound.is_none()) else {
            return;
        };
        let wanted = pending.frame.samples as usize * 2;
        if stereo.len() != wanted {
            self.report.bad_sound.push(pending.frame.index);
        }
        let mut block = stereo[..stereo.len().min(wanted)].to_vec();
        block.resize(wanted, 0.0);
        pending.sound = Some(block);
    }

    /// The picture of frame `index`: `size[0] * size[1] * 4` bytes of RGBA,
    /// top row first, as `starboard::capture::read_rgba8` returns.
    pub fn picture(&mut self, index: u64, rgba: &[u8], size: [u32; 2]) {
        if self.pending.as_ref().is_none_or(|p| p.frame.index != index) {
            self.report.unexpected += 1;
            return;
        }
        let [width, height] = self.settings.size;
        let bytes = width as usize * height as usize * 4;
        if size != self.settings.size || rgba.len() != bytes {
            let what = format!(
                "a {}x{} picture of {} bytes, not {width}x{height}",
                size[0],
                size[1],
                rgba.len()
            );
            self.report.fail(Some(index), what);
            self.settle(None);
        } else {
            self.settle(Some(rgba));
        }
    }

    /// The pending frame's picture cannot be had: count it missing and let
    /// the clock go on.
    pub fn skip(&mut self, why: &str) {
        if let Some(pending) = &self.pending {
            let index = pending.frame.index;
            self.report.fail(Some(index), why.to_owned());
            self.settle(None);
        }
    }

    /// Commits the pending frame: its picture (or a stand-in), ticks and
    /// sound.
    fn settle(&mut self, rgba: Option<&[u8]>) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let index = pending.frame.index;
        let written = match rgba.map(|rgba| self.sink.picture(index, rgba)) {
            Some(Ok(())) => {
                self.report.pictures += 1;
                true
            }
            Some(Err(what)) => {
                self.report.fail(Some(index), what);
                false
            }
            None => false,
        };
        if !written {
            self.report.missing.push(index);
            match self.sink.stand_in(index) {
                Ok(true) => self.report.repeated.push(index),
                Ok(false) => {}
                Err(what) => self.report.fail(Some(index), what),
            }
        }
        if let Some(got) = pending.ticks
            && self.settings.ticks_per_second.is_some()
        {
            self.report.ticks_checked += 1;
            let expected = pending.frame.ticks;
            if got != expected {
                self.report.irregular.push(TickMismatch {
                    frame: index,
                    expected,
                    got,
                });
            }
        }
        if self.settings.sample_rate.is_some() {
            match pending.sound {
                Some(block) => self.sound.extend_from_slice(&block),
                None => {
                    self.report.bad_sound.push(index);
                    let silence = pending.frame.samples as usize * 2;
                    self.sound.resize(self.sound.len() + silence, 0.0);
                }
            }
        }
    }

    /// Closes the output, writing the sound, and accounts for the take. A
    /// frame still waiting for its picture counts as missing: to end cleanly,
    /// call [`Take::stop`] and finish after [`Step::Done`].
    pub fn finish(mut self) -> Report {
        self.settle(None);
        let sound = self
            .settings
            .sample_rate
            .map(|rate| (rate, self.sound.as_slice()));
        for what in self.sink.close(sound) {
            self.report.fail(None, what);
        }
        self.report.frames = self.next;
        self.report.samples = self.sound.len() as u64 / 2;
        if let Some(rate) = self.settings.sample_rate.and_then(Fps::whole) {
            self.report.expected_samples = self.settings.fps.count_through(self.next, rate);
        }
        self.report
    }
}
