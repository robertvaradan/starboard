//! An [`Extension`] of steerable clips: each started into a numbered slot,
//! then moved, re-pitched or faded out until it ends. A clip goes to the main
//! mix or through the speaker: one shared loudspeaker that band-limits,
//! distorts and adds a crackling noise bed, as a radio, intercom or console
//! speaker would, and is itself heard from one place.
//!
//! [`crate::Audio`] drives this from cue names and positions; use it directly
//! for a different front.
use crate::bank::ClipId;
use crate::mix::{Context, Extension, lowpass_coefficient, pan_gains};
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

/// Clips that may play at once.
pub const SOUNDS: usize = 48;
/// Frames processed at a time through the speaker's scratch buffer.
const CHUNK: usize = 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bus {
    #[default]
    Main,
    /// Through the loudspeaker; the clip's pan is ignored.
    Speaker,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundTarget {
    pub gain: f32,
    /// -1 left to 1 right.
    pub pan: f32,
    /// Playback rate: 1 as recorded, 2 an octave up.
    pub pitch: f32,
    /// Low-pass cutoff in Hz.
    pub cutoff: f32,
    pub bus: Bus,
}
impl Default for SoundTarget {
    fn default() -> Self {
        Self {
            gain: 1.0,
            pan: 0.0,
            pitch: 1.0,
            cutoff: 20_000.0,
            bus: Bus::Main,
        }
    }
}

/// What the loudspeaker sounds like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerTone {
    /// Lowest and highest frequency it passes, Hz.
    pub low: f32,
    pub high: f32,
    /// How hard it clips, 0 clean to 1 harsh.
    pub drive: f32,
    /// Level of the hiss under anything it plays.
    pub hiss: f32,
    /// Level of the pops and crackles, and how many a second.
    pub crackle: f32,
    pub crackles_per_second: f32,
}
impl Default for SpeakerTone {
    /// A small, cheap speaker: telephone band, lightly clipped, a little hiss.
    fn default() -> Self {
        Self {
            low: 380.0,
            high: 3_200.0,
            drive: 0.35,
            hiss: 0.012,
            crackle: 0.25,
            crackles_per_second: 6.0,
        }
    }
}

/// Where and how loud the speaker is heard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerTarget {
    pub gain: f32,
    pub pan: f32,
    pub cutoff: f32,
    pub tone: SpeakerTone,
}
impl Default for SpeakerTarget {
    fn default() -> Self {
        Self {
            gain: 1.0,
            pan: 0.0,
            cutoff: 20_000.0,
            tone: SpeakerTone::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoundMessage {
    /// Starts `clip` in `slot`, replacing whatever was there.
    Start {
        slot: u16,
        generation: u32,
        clip: ClipId,
        looped: bool,
        target: SoundTarget,
    },
    /// Steers the clip in `slot`, if it is still `generation`.
    Set {
        slot: u16,
        generation: u32,
        target: SoundTarget,
    },
    /// Fades the clip in `slot` out over `fade` seconds, then ends it.
    Stop {
        slot: u16,
        generation: u32,
        fade: f32,
    },
    Speaker(SpeakerTarget),
}

/// Each slot's last generation to end, shared with whoever started them so
/// it knows when a slot is free without asking the sound thread.
#[derive(Clone)]
pub struct Finished(Arc<[AtomicU32]>);
impl Finished {
    fn new() -> Self {
        Self((0..SOUNDS).map(|_| AtomicU32::new(0)).collect())
    }
    /// Whether the clip started as `generation` in `slot` has ended.
    pub fn ended(&self, slot: u16, generation: u32) -> bool {
        self.0[slot as usize].load(Ordering::Relaxed) == generation
    }
    fn end(&self, slot: usize, generation: u32) {
        self.0[slot].store(generation, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
struct Sound {
    active: bool,
    generation: u32,
    clip: ClipId,
    looped: bool,
    position: f64,
    target: SoundTarget,
    left: f32,
    right: f32,
    pitch: f32,
    filter: f32,
    lowpassed: f32,
    /// 1 while playing; falls by `fade_step` per sample once stopped.
    fade: f32,
    fade_step: f32,
}
impl Sound {
    const IDLE: Sound = Sound {
        active: false,
        generation: 0,
        clip: ClipId(0),
        looped: false,
        position: 0.0,
        target: SoundTarget {
            gain: 0.0,
            pan: 0.0,
            pitch: 1.0,
            cutoff: 20_000.0,
            bus: Bus::Main,
        },
        left: 0.0,
        right: 0.0,
        pitch: 1.0,
        filter: 1.0,
        lowpassed: 0.0,
        fade: 1.0,
        fade_step: 0.0,
    };
    /// Where its gains head: both ears for the main mix, the level alone into
    /// the speaker.
    fn target_gains(&self) -> (f32, f32) {
        match self.target.bus {
            Bus::Main => {
                let (l, r) = pan_gains(self.target.pan);
                (l * self.target.gain, r * self.target.gain)
            }
            Bus::Speaker => (self.target.gain, self.target.gain),
        }
    }
}

/// The loudspeaker's filters and noise, run on the mono sum sent to it.
struct Speaker {
    target: SpeakerTarget,
    left: f32,
    right: f32,
    filter: f32,
    lowpassed: f32,
    /// High-pass memory, two low-pass stages, and the output low-pass.
    below: f32,
    band: [f32; 2],
    /// How much is playing through it, smoothed: the noise bed follows it.
    activity: f32,
    crackle: f32,
    noise: u32,
    scratch: Box<[f32]>,
}
impl Speaker {
    fn white(&mut self) -> f32 {
        self.noise ^= self.noise << 13;
        self.noise ^= self.noise >> 17;
        self.noise ^= self.noise << 5;
        self.noise as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    fn render(&mut self, out: &mut [f32], busy: bool, mix: &Context) {
        let t = self.target;
        let (pan_left, pan_right) = pan_gains(t.pan);
        let (target_left, target_right) = (pan_left * t.gain, pan_right * t.gain);
        let quiet = self.activity < 1e-4 && !busy;
        if quiet {
            self.activity = 0.0;
            return;
        }
        let rate = mix.rate;
        let low = lowpass_coefficient(t.tone.low, rate);
        let high = lowpass_coefficient(t.tone.high, rate);
        let target_filter = lowpass_coefficient(t.cutoff, rate);
        let drive = 1.0 + 4.0 * t.tone.drive.clamp(0.0, 1.0);
        let pop_chance = t.tone.crackles_per_second.max(0.0) / rate;
        let pop_decay = (-1.0 / (0.0015 * rate)).exp();
        let activity_target = if busy { 1.0 } else { 0.0 };
        let activity_rate = if busy { mix.rise } else { mix.fall };
        let scratch = std::mem::take(&mut self.scratch);
        for (frame, &dry) in out.as_chunks_mut::<2>().0.iter_mut().zip(&*scratch) {
            self.activity += (activity_target - self.activity) * activity_rate;
            self.left += (target_left - self.left) * mix.rise;
            self.right += (target_right - self.right) * mix.rise;
            self.filter += (target_filter - self.filter) * mix.glide;
            let white = self.white();
            if (self.white() * 0.5 + 0.5) < pop_chance {
                self.crackle = white.signum() * (0.4 + 0.6 * self.white().abs());
            }
            self.crackle *= pop_decay;
            let noise = (white * t.tone.hiss + self.crackle * t.tone.crackle) * self.activity;
            let x = dry + noise;
            self.below += (x - self.below) * low;
            let x = x - self.below;
            self.band[0] += (x - self.band[0]) * high;
            self.band[1] += (self.band[0] - self.band[1]) * high;
            // Soft clip, at unity gain for quiet sound.
            let x = self.band[1] * drive;
            let x = x / (1.0 + x.abs()) / drive;
            self.lowpassed += (x - self.lowpassed) * self.filter;
            frame[0] += self.lowpassed * self.left;
            frame[1] += self.lowpassed * self.right;
        }
        self.scratch = scratch;
    }
}

/// Steerable clips and the loudspeaker.
pub struct Sounds {
    sounds: [Sound; SOUNDS],
    speaker: Speaker,
    finished: Finished,
}
impl Default for Sounds {
    fn default() -> Self {
        Self::new()
    }
}
impl Sounds {
    pub fn new() -> Self {
        Self {
            sounds: [Sound::IDLE; SOUNDS],
            speaker: Speaker {
                target: SpeakerTarget::default(),
                left: 0.0,
                right: 0.0,
                filter: 1.0,
                lowpassed: 0.0,
                below: 0.0,
                band: [0.0; 2],
                activity: 0.0,
                crackle: 0.0,
                noise: 0x51ea_c3e1,
                scratch: vec![0.0; CHUNK].into(),
            },
            finished: Finished::new(),
        }
    }
    /// Read by the sender to learn when clips end.
    pub fn finished(&self) -> Finished {
        self.finished.clone()
    }
    /// Clips playing, for tests and statistics.
    pub fn playing(&self) -> usize {
        self.sounds.iter().filter(|s| s.active).count()
    }

    fn render_chunk(&mut self, out: &mut [f32], mix: &Context) {
        let frames = out.len() / 2;
        let scratch = &mut self.speaker.scratch[..frames];
        scratch.fill(0.0);
        let mut busy = false;
        for (slot, sound) in self.sounds.iter_mut().enumerate() {
            if !sound.active {
                continue;
            }
            let clip = mix.bank.clip(sound.clip);
            let len = clip.samples.len() as f64;
            let base = (clip.rate / mix.rate) as f64;
            let (target_left, target_right) = sound.target_gains();
            let target_filter = lowpass_coefficient(sound.target.cutoff, mix.rate);
            let target_pitch = sound.target.pitch.max(0.05);
            let speaker = sound.target.bus == Bus::Speaker;
            busy |= speaker;
            for (index, frame) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                if !sound.looped && sound.position >= len {
                    sound.active = false;
                    break;
                }
                let left_rate = if target_left > sound.left {
                    mix.rise
                } else {
                    mix.fall
                };
                let right_rate = if target_right > sound.right {
                    mix.rise
                } else {
                    mix.fall
                };
                sound.left += (target_left - sound.left) * left_rate;
                sound.right += (target_right - sound.right) * right_rate;
                sound.pitch += (target_pitch - sound.pitch) * mix.glide;
                sound.filter += (target_filter - sound.filter) * mix.glide;
                let raw = clip.read(sound.position, sound.looped);
                sound.position += base * sound.pitch as f64;
                if sound.looped && sound.position >= len {
                    sound.position -= len;
                }
                sound.lowpassed += (raw - sound.lowpassed) * sound.filter;
                let mut s = sound.lowpassed;
                if sound.fade_step > 0.0 {
                    sound.fade -= sound.fade_step;
                    if sound.fade <= 0.0 {
                        sound.active = false;
                        break;
                    }
                    s *= sound.fade;
                }
                if speaker {
                    scratch[index] += s * sound.left;
                } else {
                    frame[0] += s * sound.left;
                    frame[1] += s * sound.right;
                }
            }
            if !sound.active {
                self.finished.end(slot, sound.generation);
            }
        }
        self.speaker.render(out, busy, mix);
    }
}

impl Extension for Sounds {
    type Message = SoundMessage;

    fn apply(&mut self, message: SoundMessage) {
        match message {
            SoundMessage::Start {
                slot,
                generation,
                clip,
                looped,
                target,
            } => {
                let Some(sound) = self.sounds.get_mut(slot as usize) else {
                    return;
                };
                if sound.active {
                    self.finished.end(slot as usize, sound.generation);
                }
                let mut started = Sound {
                    active: true,
                    generation,
                    clip,
                    looped,
                    target,
                    pitch: target.pitch.max(0.05),
                    // Set from the cutoff at the next render, which knows the rate.
                    filter: f32::NAN,
                    ..Sound::IDLE
                };
                // Starts at its level at once, so an attack stays sharp.
                (started.left, started.right) = started.target_gains();
                *sound = started;
            }
            SoundMessage::Set {
                slot,
                generation,
                target,
            } => {
                if let Some(sound) = self.sounds.get_mut(slot as usize)
                    && sound.active
                    && sound.generation == generation
                {
                    sound.target = target;
                }
            }
            SoundMessage::Stop {
                slot,
                generation,
                fade,
            } => {
                if let Some(sound) = self.sounds.get_mut(slot as usize)
                    && sound.active
                    && sound.generation == generation
                {
                    // At least a few milliseconds, so it never clicks. Kept
                    // as seconds (negative) until the next render knows the rate.
                    sound.fade_step = -fade.max(0.005);
                }
            }
            SoundMessage::Speaker(target) => self.speaker.target = target,
        }
    }

    fn render(&mut self, out: &mut [f32], mix: &Context) {
        // The filter and fade depend on the rate, known only here.
        for sound in self.sounds.iter_mut().filter(|s| s.active) {
            if sound.filter.is_nan() {
                sound.filter = lowpass_coefficient(sound.target.cutoff, mix.rate);
            }
            if sound.fade_step < 0.0 {
                sound.fade_step = 1.0 / (-sound.fade_step * mix.rate);
            }
        }
        for chunk in out.chunks_mut(CHUNK * 2) {
            self.render_chunk(chunk, mix);
        }
    }
}
