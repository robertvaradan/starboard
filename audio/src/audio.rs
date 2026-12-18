//! A front for games that start sounds by name and steer them by handle:
//! one listener, and emitters in the world, in a loudspeaker or all around.
use crate::bank::{Bank, ClipId};
use crate::mix::{Command, Mixer};
use crate::output::{Output, Recorder, Status};
use crate::sounds::{
    Bus, Finished, SOUNDS, SoundMessage, SoundTarget, Sounds, SpeakerTarget, SpeakerTone,
};
use crate::spatial::{Falloff, Listener, OPEN, place};
use anyhow::Result;
use std::sync::Arc;

/// A sound the game can start by name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cue {
    pub name: &'static str,
    /// Path the game's file reader is asked for.
    pub file: &'static str,
    /// Plays until stopped; otherwise once.
    pub looped: bool,
    /// Level relative to the file, before position and the handle's gain.
    pub gain: f32,
}

/// Where a sound is heard from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Emitter {
    /// At a point in the world: falls off with distance, pans, and is
    /// darker behind the listener.
    At([f32; 3]),
    /// Through the loudspeaker (see [`Audio::set_speaker`]): band-limited,
    /// clipped and crackly, heard from where the speaker is.
    Speaker,
    /// All around, in both ears equally: room tone, wind.
    Ambient,
}

/// One playing sound. Stale handles are ignored, so keeping one after its
/// sound ends is harmless.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Handle {
    slot: u16,
    generation: u32,
}
impl Handle {
    /// No sound: what [`Audio::play`] returns when nothing started.
    pub const NONE: Handle = Handle {
        slot: u16::MAX,
        generation: 0,
    };
    pub fn is_none(self) -> bool {
        self == Handle::NONE
    }
}

#[derive(Clone, Copy)]
struct Playing {
    cue: usize,
    generation: u32,
    emitter: Emitter,
    gain: f32,
    pitch: f32,
    sent: SoundTarget,
}

/// The loudspeaker every [`Emitter::Speaker`] sound plays through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speaker {
    pub position: [f32; 3],
    pub gain: f32,
    pub tone: SpeakerTone,
}
impl Default for Speaker {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            gain: 1.0,
            tone: SpeakerTone::default(),
        }
    }
}

pub struct Audio {
    output: Output<Sounds>,
    cues: Vec<Cue>,
    finished: Option<Finished>,
    slots: Vec<Option<Playing>>,
    generation: u32,
    listener: Listener,
    falloff: Falloff,
    speaker: Speaker,
    speaker_sent: Option<SpeakerTarget>,
    /// Things worth logging: missing files, unknown cues, device failures.
    warnings: Vec<String>,
    unknown: Vec<String>,
}

impl Audio {
    /// Plays through the sound device natively, or the page in the browser
    /// (from the first click or keypress). `files` reads a cue's file. If
    /// sound can't start, the game goes on silently; see [`Audio::take_warnings`].
    pub fn open<B: AsRef<[u8]>>(cues: &[Cue], files: impl Fn(&str) -> Option<B>) -> Audio {
        let mut warnings = Vec::new();
        let output = match decode(cues, files, &mut warnings) {
            Ok(bank) => {
                let sounds = Sounds::new();
                let finished = sounds.finished();
                match Output::open(|rate| Mixer::new(bank, rate, &[], 1.0, sounds)) {
                    Ok(output) => Some((output, finished)),
                    Err(error) => {
                        warnings.push(format!("No sound: {error:#}"));
                        None
                    }
                }
            }
            Err(error) => {
                warnings.push(format!("No sound: {error:#}"));
                None
            }
        };
        let mut audio = Audio::silent();
        audio.cues = cues.to_vec();
        audio.warnings = warnings;
        if let Some((output, finished)) = output {
            audio.output = output;
            audio.finished = Some(finished);
        }
        audio
    }

    /// Mixes without a device, at `rate`; advance it with [`Audio::advance`]
    /// or [`Audio::render`].
    pub fn recorder<B: AsRef<[u8]>>(
        cues: &[Cue],
        files: impl Fn(&str) -> Option<B>,
        rate: f32,
    ) -> Result<Audio> {
        let mut warnings = Vec::new();
        let bank = decode(cues, files, &mut warnings)?;
        let sounds = Sounds::new();
        let finished = sounds.finished();
        let mut audio = Audio::silent();
        audio.output = Output::Recorder(Box::new(Recorder::new(Mixer::new(
            bank,
            rate,
            &[],
            1.0,
            sounds,
        ))));
        audio.cues = cues.to_vec();
        audio.finished = Some(finished);
        audio.warnings = warnings;
        Ok(audio)
    }

    /// Plays nothing; every call is accepted.
    pub fn silent() -> Audio {
        Audio {
            output: Output::Silent,
            cues: Vec::new(),
            finished: None,
            slots: vec![None; SOUNDS],
            generation: 0,
            listener: Listener::default(),
            falloff: Falloff::default(),
            speaker: Speaker::default(),
            speaker_sent: None,
            warnings: Vec::new(),
            unknown: Vec::new(),
        }
    }

    /// Where the ears are; call every frame before [`Audio::update`].
    pub fn set_listener(&mut self, listener: Listener) {
        self.listener = listener;
    }
    pub fn listener(&self) -> Listener {
        self.listener
    }
    pub fn set_falloff(&mut self, falloff: Falloff) {
        self.falloff = falloff;
    }
    pub fn set_speaker(&mut self, speaker: Speaker) {
        self.speaker = speaker;
    }
    pub fn speaker(&self) -> Speaker {
        self.speaker
    }
    /// Overall level, 0 to 1.
    pub fn set_volume(&mut self, volume: f32) {
        self.output.send(Command::Gain(volume.clamp(0.0, 1.0)));
    }

    /// Starts the cue `name` from `emitter`. Returns [`Handle::NONE`] if it
    /// is unknown, if every slot is busy, if there is no output, or, for a
    /// cue that plays once, before the browser allows sound (it would
    /// otherwise sound late, at the first click). Loops started early begin
    /// at the first click.
    pub fn play(&mut self, name: &str, emitter: Emitter) -> Handle {
        let Some(cue) = self.cues.iter().position(|c| c.name == name) else {
            if !self.unknown.iter().any(|u| u == name) {
                self.unknown.push(name.to_owned());
                if !matches!(self.output, Output::Silent) {
                    self.warnings.push(format!("No sound cue named {name}"));
                }
            }
            return Handle::NONE;
        };
        if !self.output.ready() && !self.cues[cue].looped || matches!(self.output, Output::Silent) {
            return Handle::NONE;
        }
        self.sweep();
        let Some(slot) = self.slots.iter().position(Option::is_none) else {
            return Handle::NONE;
        };
        // 0 is every slot's "ended" mark before anything has played.
        self.generation = self.generation.wrapping_add(1).max(1);
        let mut playing = Playing {
            cue,
            generation: self.generation,
            emitter,
            gain: 1.0,
            pitch: 1.0,
            sent: SoundTarget::default(),
        };
        playing.sent = self.target(&playing);
        self.output.send(Command::Extension(SoundMessage::Start {
            slot: slot as u16,
            generation: playing.generation,
            clip: ClipId(cue as u32),
            looped: self.cues[cue].looped,
            target: playing.sent,
        }));
        self.slots[slot] = Some(playing);
        Handle {
            slot: slot as u16,
            generation: self.generation,
        }
    }

    fn get(&mut self, handle: Handle) -> Option<&mut Playing> {
        self.slots
            .get_mut(handle.slot as usize)?
            .as_mut()
            .filter(|p| p.generation == handle.generation)
    }
    /// Level relative to the cue's, from 0.
    pub fn set_gain(&mut self, handle: Handle, gain: f32) {
        if let Some(p) = self.get(handle) {
            p.gain = gain.max(0.0);
        }
    }
    /// Playback rate: 1 as recorded, 2 an octave up.
    pub fn set_pitch(&mut self, handle: Handle, pitch: f32) {
        if let Some(p) = self.get(handle) {
            p.pitch = pitch.max(0.05);
        }
    }
    /// Moves an [`Emitter::At`] sound (or makes it one).
    pub fn set_position(&mut self, handle: Handle, position: [f32; 3]) {
        self.set_emitter(handle, Emitter::At(position));
    }
    pub fn set_emitter(&mut self, handle: Handle, emitter: Emitter) {
        if let Some(p) = self.get(handle) {
            p.emitter = emitter;
        }
    }
    /// Fades out over `fade` seconds (at least 5 ms), then ends.
    pub fn stop(&mut self, handle: Handle, fade: f32) {
        if self.get(handle).is_some() {
            self.output.send(Command::Extension(SoundMessage::Stop {
                slot: handle.slot,
                generation: handle.generation,
                fade,
            }));
        }
    }
    /// Until it ends: a stopped sound plays on through its fade.
    pub fn is_playing(&mut self, handle: Handle) -> bool {
        self.sweep();
        self.get(handle).is_some()
    }

    /// Frees slots whose sounds have ended.
    fn sweep(&mut self) {
        let Some(finished) = &self.finished else {
            return;
        };
        for (slot, playing) in self.slots.iter_mut().enumerate() {
            if playing.is_some_and(|p| finished.ended(slot as u16, p.generation)) {
                *playing = None;
            }
        }
    }

    fn target(&self, p: &Playing) -> SoundTarget {
        let gain = self.cues[p.cue].gain * p.gain;
        let (placement, bus) = match p.emitter {
            Emitter::At(position) => (place(&self.listener, position, &self.falloff), Bus::Main),
            Emitter::Speaker => (crate::spatial::Placement::CENTRE, Bus::Speaker),
            Emitter::Ambient => (crate::spatial::Placement::CENTRE, Bus::Main),
        };
        SoundTarget {
            gain: gain * placement.gain,
            pan: placement.pan,
            pitch: p.pitch,
            cutoff: placement.cutoff,
            bus,
        }
    }

    /// Sends what changed this frame. Call once a frame, after moving things.
    pub fn update(&mut self) {
        if let Some(error) = self.output.take_error() {
            self.warnings.push(error);
            self.finished = None;
        }
        self.sweep();
        for slot in 0..self.slots.len() {
            let Some(playing) = self.slots[slot] else {
                continue;
            };
            let target = self.target(&playing);
            if target != playing.sent {
                self.output.send(Command::Extension(SoundMessage::Set {
                    slot: slot as u16,
                    generation: playing.generation,
                    target,
                }));
                if let Some(p) = &mut self.slots[slot] {
                    p.sent = target;
                }
            }
        }
        let at = place(&self.listener, self.speaker.position, &self.falloff);
        let speaker = SpeakerTarget {
            gain: at.gain * self.speaker.gain,
            pan: at.pan,
            cutoff: at.cutoff.min(OPEN),
            tone: self.speaker.tone,
        };
        if self.speaker_sent != Some(speaker) {
            self.output
                .send(Command::Extension(SoundMessage::Speaker(speaker)));
            self.speaker_sent = Some(speaker);
        }
    }

    /// Mixes `dt` seconds more of a [`Audio::recorder`]; nothing otherwise.
    pub fn advance(&mut self, dt: f32) {
        if let Output::Recorder(recorder) = &mut self.output {
            recorder.advance(dt);
        }
    }
    /// Mixes interleaved stereo frames from a [`Audio::recorder`]; silence otherwise.
    pub fn render(&mut self, out: &mut [f32]) {
        match &mut self.output {
            Output::Recorder(recorder) => recorder.mixer.render(out),
            _ => out.fill(0.0),
        }
    }
    /// A [`Audio::recorder`]'s mix so far.
    pub fn recording(&self) -> Option<&Recorder<Sounds>> {
        match &self.output {
            Output::Recorder(recorder) => Some(recorder),
            _ => None,
        }
    }
    /// Sounds playing now.
    pub fn playing(&mut self) -> usize {
        self.sweep();
        self.slots.iter().flatten().count()
    }
    /// Whether a cue that plays once would be heard if started now.
    pub fn ready(&self) -> bool {
        self.output.ready()
    }
    pub fn status(&mut self) -> Status {
        self.output.status()
    }
    /// Problems since the last call, to log.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }
}

/// Decodes each cue's file, in cue order. A missing or broken file becomes
/// a short silence, with a warning, so the rest still play.
fn decode<B: AsRef<[u8]>>(
    cues: &[Cue],
    files: impl Fn(&str) -> Option<B>,
    warnings: &mut Vec<String>,
) -> Result<Arc<Bank>> {
    let mut clips = Vec::with_capacity(cues.len());
    for cue in cues {
        let clip = match files(cue.file) {
            Some(bytes) => match crate::bank::parse(bytes.as_ref()) {
                Ok(clip) => Some(clip),
                Err(error) => {
                    warnings.push(format!("{}: {error:#}", cue.file));
                    None
                }
            },
            None => {
                warnings.push(format!(
                    "{} not found: cue {} is silent",
                    cue.file, cue.name
                ));
                None
            }
        };
        clips.push(clip.unwrap_or(crate::bank::Clip {
            rate: 8_000.0,
            samples: vec![0.0; 2].into(),
        }));
    }
    Ok(Arc::new(Bank::from_clips(clips)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    /// 16-bit mono WAV of `seconds` of `f(t)`.
    fn wav(seconds: f32, f: impl Fn(f32, usize) -> f32) -> Vec<u8> {
        let rate = 32_000_u32;
        let n = (seconds * rate as f32) as usize;
        let samples: Vec<f32> = (0..n).map(|i| f(i as f32 / rate as f32, i)).collect();
        let mut b = Vec::new();
        let data = (n * 2) as u32;
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * 2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data.to_le_bytes());
        for s in samples {
            b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        b
    }

    fn noise(i: usize) -> f32 {
        let mut x = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
        x ^= x >> 15;
        x = x.wrapping_mul(0x2c1b_3c6d);
        x ^= x >> 12;
        x as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    const CUES: [Cue; 3] = [
        Cue {
            name: "hiss",
            file: "hiss.wav",
            looped: true,
            gain: 0.5,
        },
        Cue {
            name: "hum",
            file: "hum.wav",
            looped: true,
            gain: 0.5,
        },
        Cue {
            name: "blip",
            file: "blip.wav",
            looped: false,
            gain: 0.5,
        },
    ];

    fn audio() -> Audio {
        let hiss = wav(1.0, |_, i| noise(i) * 0.5);
        let hum = wav(1.0, |t, _| (t * 100.0 * std::f32::consts::TAU).sin() * 0.5);
        let blip = wav(0.1, |t, _| {
            (t * 1_000.0 * std::f32::consts::TAU).sin() * 0.5
        });
        let files = move |name: &str| match name {
            "hiss.wav" => Some(hiss.clone()),
            "hum.wav" => Some(hum.clone()),
            "blip.wav" => Some(blip.clone()),
            _ => None,
        };
        let mut audio = Audio::recorder(&CUES, files, RATE).unwrap();
        assert!(audio.take_warnings().is_empty());
        audio
    }

    fn render(audio: &mut Audio, seconds: f32) -> Vec<f32> {
        let mut out = vec![0.0; (seconds * RATE) as usize * 2];
        for block in out.chunks_mut(1024) {
            audio.update();
            audio.render(block);
        }
        out
    }
    fn channel(x: &[f32], c: usize) -> Vec<f32> {
        x.iter().skip(c).step_by(2).copied().collect()
    }
    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }
    /// Level of the change from sample to sample: the treble.
    fn treble(x: &[f32]) -> f32 {
        let d: Vec<f32> = x.windows(2).map(|w| w[1] - w[0]).collect();
        rms(&d)
    }

    #[test]
    fn an_offline_mix_is_not_silent() {
        let mut a = audio();
        let h = a.play("hiss", Emitter::Ambient);
        assert!(!h.is_none());
        let out = render(&mut a, 0.5);
        assert!(rms(&out) > 0.05, "{}", rms(&out));
        assert_eq!(a.status().state, "recording");
    }

    #[test]
    fn a_sound_to_the_right_is_louder_in_the_right_ear() {
        let mut a = audio();
        a.play("hiss", Emitter::At([2.0, 0.0, 0.0]));
        let out = render(&mut a, 0.5);
        let (l, r) = (rms(&channel(&out, 0)), rms(&channel(&out, 1)));
        assert!(r > l * 3.0, "{l} {r}");
    }

    #[test]
    fn a_sound_behind_is_darker_than_the_same_sound_in_front() {
        let heard = |z: f32| {
            let mut a = audio();
            a.play("hiss", Emitter::At([0.0, 0.0, z]));
            let out = render(&mut a, 0.5);
            let tail = &out[out.len() / 2..];
            (rms(tail), treble(tail))
        };
        let (front, front_treble) = heard(-3.5);
        let (behind, behind_treble) = heard(3.5);
        // Quieter overall, and far less treble for its level.
        assert!(behind < front, "{behind} {front}");
        assert!(
            behind_treble / behind < front_treble / front * 0.6,
            "{} {}",
            behind_treble / behind,
            front_treble / front
        );
    }

    #[test]
    fn the_speaker_cuts_the_bass_and_adds_a_noise_bed() {
        let heard = |emitter: Emitter| {
            let mut a = audio();
            a.set_speaker(Speaker {
                position: [0.0, 0.0, -0.5],
                ..Speaker::default()
            });
            let h = a.play("hum", emitter);
            let out = render(&mut a, 0.5);
            let level = rms(&out[out.len() / 2..]);
            a.set_gain(h, 0.0);
            render(&mut a, 0.3);
            (level, a)
        };
        let (direct, _) = heard(Emitter::Ambient);
        let (speaker, mut a) = heard(Emitter::Speaker);
        // 100 Hz is below the speaker's band.
        assert!(speaker < direct * 0.4, "{speaker} vs {direct}");
        // With the hum turned down, the hiss and crackle remain.
        let bed = rms(&render(&mut a, 0.2));
        assert!(bed > 1e-4, "{bed}");
    }

    #[test]
    fn a_one_shot_ends_and_frees_its_handle() {
        let mut a = audio();
        let h = a.play("blip", Emitter::Ambient);
        assert!(a.is_playing(h));
        render(&mut a, 0.3);
        assert!(!a.is_playing(h));
        assert_eq!(a.playing(), 0);
    }

    #[test]
    fn stopping_fades_out_then_ends() {
        let mut a = audio();
        let h = a.play("hum", Emitter::Ambient);
        let on = rms(&render(&mut a, 0.3)[..]);
        a.stop(h, 0.2);
        let fading = render(&mut a, 0.1);
        assert!(a.is_playing(h));
        assert!(rms(&fading) > on * 0.2);
        render(&mut a, 0.2);
        assert!(!a.is_playing(h));
        let after = render(&mut a, 0.1);
        assert!(rms(&after) < 1e-4);
    }

    #[test]
    fn handles_steer_gain_and_pitch() {
        let mut a = audio();
        let h = a.play("hum", Emitter::Ambient);
        let full = rms(&render(&mut a, 0.5)[24_000..]);
        a.set_gain(h, 0.25);
        let quiet = rms(&render(&mut a, 1.0)[72_000..]);
        assert!((quiet / full - 0.25).abs() < 0.05, "{}", quiet / full);
        a.set_pitch(h, 2.0);
        let high = render(&mut a, 0.5);
        // An octave up crosses zero twice as often.
        let crossings = |x: &[f32]| {
            x.windows(2)
                .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
                .count()
        };
        let left = channel(&high[24_000..], 0);
        assert!(
            (crossings(&left) as f32 / 0.25 - 400.0).abs() < 20.0,
            "{}",
            crossings(&left)
        );
    }

    #[test]
    fn unknown_cues_and_missing_files_are_reported_not_fatal() {
        let mut a = Audio::recorder(&CUES, |_: &str| None::<Vec<u8>>, RATE).unwrap();
        assert_eq!(a.take_warnings().len(), 3);
        assert!(a.play("nothing", Emitter::Ambient).is_none());
        assert_eq!(a.take_warnings().len(), 1);
        assert!(!a.play("hum", Emitter::Ambient).is_none());
        render(&mut a, 0.1);
    }

    #[test]
    fn silent_audio_accepts_everything() {
        let mut a = Audio::silent();
        let h = a.play("anything", Emitter::Speaker);
        assert!(h.is_none());
        a.set_gain(h, 1.0);
        a.stop(h, 1.0);
        a.update();
        assert!(!a.is_playing(h));
        assert!(a.take_warnings().is_empty());
    }
}
