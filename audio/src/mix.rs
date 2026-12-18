//! Real-time mixer, run wherever the sound is made (the sound device's thread
//! natively, the page's one thread in the browser). It never allocates after
//! construction: voices live in a fixed pool, and every gain, pitch and
//! filter change is ramped per sample so nothing steps audibly.
//!
//! It mixes three kinds of sound, then limits the sum:
//! - **shots**: fire-and-forget clips, knocks and tones in a pool of
//!   [`VOICES`], each with its own gain, pan, pitch, low-pass and delay;
//! - **loops**: one voice per clip chosen at construction, always running,
//!   steered by a [`LoopTarget`];
//! - an [`Extension`]: the game's own voices (synthesis, buses, effects),
//!   rendered into the same buffer after the loops.
use crate::bank::{Bank, ClipId};
use std::sync::Arc;

/// Voices that may sound at once; a louder cue takes the quietest one's slot.
pub const VOICES: usize = 32;
/// Extra slots so a taken voice can fade out instead of being cut.
const SLOTS: usize = VOICES + 8;
const STEAL_FADE: f32 = 0.008;
/// Peak level the limiter holds the mix under.
pub const CEILING: f32 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    Clip(ClipId),
    /// Procedural knock: filtered noise with an exponential decay per second.
    Knock {
        decay: f32,
        tone: f32,
    },
    /// A sine at `freq` Hz with an exponential decay per second.
    Tone {
        freq: f32,
        decay: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub source: Source,
    pub gain: f32,
    /// -1 left to 1 right.
    pub pan: f32,
    pub pitch: f32,
    /// Low-pass cutoff in Hz.
    pub cutoff: f32,
    /// Seconds before the sound starts (travel time).
    pub delay: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoopTarget {
    pub gain: f32,
    pub pan: f32,
    pub pitch: f32,
    pub cutoff: f32,
}

/// What the game sends the mixer. `M` is its [`Extension`]'s message.
pub enum Command<M> {
    Play(Shot),
    /// Steers the loop at this index in the list given to [`Mixer::new`].
    Loop(usize, LoopTarget),
    /// Gain of everything mixed, glided to.
    Gain(f32),
    Extension(M),
}

/// Smoothing rates for one sample, as [`Mixer`] uses them, for extensions
/// that should glide the same way.
pub struct Context<'a> {
    pub bank: &'a Bank,
    /// Samples per second.
    pub rate: f32,
    /// Per-sample approach to a louder gain (0.06 s).
    pub rise: f32,
    /// Per-sample approach to a quieter gain (0.15 s).
    pub fall: f32,
    /// Per-sample approach of pitch and filters (0.08 s).
    pub glide: f32,
}

/// The game's own voices, mixed after the shots and loops and before the
/// overall gain and limiter. Spacesim's synthesised rotors are one.
pub trait Extension: Send + 'static {
    type Message: Send + 'static;
    fn apply(&mut self, message: Self::Message);
    /// Adds into interleaved stereo frames. Must not allocate.
    fn render(&mut self, out: &mut [f32], mix: &Context);
}

/// No extension.
impl Extension for () {
    type Message = ();
    fn apply(&mut self, _: ()) {}
    fn render(&mut self, _: &mut [f32], _: &Context) {}
}

/// Equal-power gains for a pan from -1 (left) to 1 (right).
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// One-pole low-pass coefficient; 1 passes everything.
pub fn lowpass_coefficient(cutoff: f32, rate: f32) -> f32 {
    if cutoff >= rate * 0.45 {
        1.0
    } else {
        1.0 - (-std::f32::consts::TAU * cutoff.max(20.0) / rate).exp()
    }
}

/// Per-sample coefficient that covers ~63% of a step in `seconds`.
pub fn time_coefficient(seconds: f32, rate: f32) -> f32 {
    1.0 - (-1.0 / (seconds * rate)).exp()
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    source: Source,
    position: f64,
    step: f64,
    left: f32,
    right: f32,
    filter: f32,
    lowpassed: f32,
    delay: u32,
    /// 1 while playing; ramps to 0 when the slot is taken.
    fade: f32,
    fading: bool,
    /// Knock envelope, decay per sample, and low-passed noise.
    envelope: f32,
    decay: f32,
    tone: f32,
    rumble: f32,
    loudness: f32,
}
impl Voice {
    const IDLE: Voice = Voice {
        active: false,
        source: Source::Knock {
            decay: 0.0,
            tone: 0.0,
        },
        position: 0.0,
        step: 0.0,
        left: 0.0,
        right: 0.0,
        filter: 1.0,
        lowpassed: 0.0,
        delay: 0,
        fade: 1.0,
        fading: false,
        envelope: 0.0,
        decay: 0.0,
        tone: 0.0,
        rumble: 0.0,
        loudness: 0.0,
    };
    /// What is left to hear, for choosing which voice to give up.
    fn remaining(&self, bank: &Bank) -> f32 {
        let left = match self.source {
            Source::Clip(id) => {
                let len = bank.clip(id).samples.len() as f64;
                (1.0 - self.position / len).max(0.0) as f32
            }
            Source::Knock { .. } | Source::Tone { .. } => self.envelope,
        };
        self.loudness * left
    }
}

#[derive(Clone, Copy, Default)]
struct LoopVoice {
    position: f64,
    left: f32,
    right: f32,
    pitch: f32,
    filter: f32,
    lowpassed: f32,
    target: LoopTarget,
}

pub struct Mixer<X: Extension = ()> {
    bank: Arc<Bank>,
    rate: f32,
    voices: [Voice; SLOTS],
    loop_clips: Box<[ClipId]>,
    loops: Box<[LoopVoice]>,
    extension: X,
    noise: u32,
    /// Gain of everything mixed, as it was asked for, and as it has glided to.
    gain: f32,
    gain_now: f32,
    limiter_envelope: f32,
    limiter_gain: f32,
    lookahead: Box<[[f32; 2]]>,
    lookahead_at: usize,
    rise: f32,
    fall: f32,
    glide: f32,
    steal: f32,
    release: f32,
    attack: f32,
    /// Frames mixed so far, and the loudest sample since [`Mixer::take_peak`].
    frames: u64,
    peak: f32,
}

impl<X: Extension> Mixer<X> {
    /// `loops` are the clips that run as loops, in [`Command::Loop`]'s index
    /// order; `gain` is the overall gain to start at.
    pub fn new(bank: Arc<Bank>, rate: f32, loops: &[ClipId], gain: f32, extension: X) -> Self {
        let loop_voices = loops
            .iter()
            .enumerate()
            .map(|(index, &clip)| {
                // Different starting points so layers never phase against each other.
                let len = bank.clip(clip).samples.len() as f64;
                LoopVoice {
                    position: len * (0.17 + 0.29 * index as f64) % len,
                    pitch: 1.0,
                    filter: 1.0,
                    ..LoopVoice::default()
                }
            })
            .collect();
        let lookahead = ((rate * 0.0015) as usize).max(1);
        Self {
            bank,
            rate,
            voices: [Voice::IDLE; SLOTS],
            loop_clips: loops.into(),
            loops: loop_voices,
            extension,
            noise: 0x9876_1234,
            gain,
            gain_now: gain,
            limiter_envelope: 0.0,
            limiter_gain: 1.0,
            lookahead: vec![[0.0; 2]; lookahead].into(),
            lookahead_at: 0,
            rise: time_coefficient(0.06, rate),
            fall: time_coefficient(0.15, rate),
            glide: time_coefficient(0.08, rate),
            steal: 1.0 / (STEAL_FADE * rate),
            release: (-1.0 / (0.25 * rate)).exp(),
            attack: time_coefficient(lookahead as f32 / 6.0 / rate, rate),
            frames: 0,
            peak: 0.0,
        }
    }

    pub fn rate(&self) -> f32 {
        self.rate
    }
    pub fn bank(&self) -> &Arc<Bank> {
        &self.bank
    }
    pub fn extension(&self) -> &X {
        &self.extension
    }
    pub fn extension_mut(&mut self) -> &mut X {
        &mut self.extension
    }
    /// Frames mixed since construction.
    pub fn frames(&self) -> u64 {
        self.frames
    }
    /// The loudest output sample since the last call.
    pub fn take_peak(&mut self) -> f32 {
        std::mem::take(&mut self.peak)
    }

    pub fn apply(&mut self, command: Command<X::Message>) {
        match command {
            Command::Loop(index, target) => {
                if let Some(voice) = self.loops.get_mut(index) {
                    voice.target = target;
                }
            }
            Command::Play(shot) => self.play(shot),
            Command::Gain(gain) => self.gain = gain,
            Command::Extension(message) => self.extension.apply(message),
        }
    }

    fn play(&mut self, shot: Shot) {
        let playing = self.voices.iter().filter(|v| v.active && !v.fading).count();
        if playing >= VOICES {
            let bank = &self.bank;
            let quietest = self
                .voices
                .iter_mut()
                .filter(|v| v.active && !v.fading)
                .min_by(|a, b| a.remaining(bank).total_cmp(&b.remaining(bank)))
                .expect("A full pool has a playing voice");
            if quietest.remaining(bank) >= shot.gain {
                return;
            }
            quietest.fading = true;
        }
        let Some(slot) = self.voices.iter_mut().find(|v| !v.active) else {
            return;
        };
        let (left, right) = pan_gains(shot.pan);
        let (step, decay, tone, envelope) = match shot.source {
            Source::Clip(id) => (
                (self.bank.clip(id).rate / self.rate * shot.pitch) as f64,
                0.0,
                0.0,
                1.0,
            ),
            Source::Knock { decay, tone } => (
                0.0,
                (-decay * shot.pitch / self.rate).exp(),
                tone.clamp(0.01, 1.0),
                1.0,
            ),
            Source::Tone { freq, decay } => (
                (std::f32::consts::TAU * freq * shot.pitch / self.rate) as f64,
                (-decay / self.rate).exp(),
                0.0,
                1.0,
            ),
        };
        *slot = Voice {
            active: true,
            source: shot.source,
            position: 0.0,
            step,
            left: left * shot.gain,
            right: right * shot.gain,
            filter: lowpass_coefficient(shot.cutoff, self.rate),
            lowpassed: 0.0,
            delay: (shot.delay.max(0.0) * self.rate) as u32,
            fade: 1.0,
            fading: false,
            envelope,
            decay,
            tone,
            rumble: 0.0,
            loudness: shot.gain,
        };
    }

    /// Fills interleaved stereo frames.
    pub fn render(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let bank = &*self.bank;
        for voice in self.voices.iter_mut().filter(|v| v.active) {
            for frame in out.as_chunks_mut::<2>().0.iter_mut() {
                if voice.delay > 0 {
                    voice.delay -= 1;
                    continue;
                }
                let raw = match voice.source {
                    Source::Clip(id) => {
                        let clip = bank.clip(id);
                        if voice.position >= clip.samples.len() as f64 {
                            voice.active = false;
                            break;
                        }
                        let s = clip.read(voice.position, false);
                        voice.position += voice.step;
                        s
                    }
                    Source::Knock { .. } => {
                        if voice.envelope < 1e-4 {
                            voice.active = false;
                            break;
                        }
                        self.noise ^= self.noise << 13;
                        self.noise ^= self.noise >> 17;
                        self.noise ^= self.noise << 5;
                        let white = self.noise as f32 / u32::MAX as f32 * 2.0 - 1.0;
                        voice.rumble += (white - voice.rumble) * voice.tone;
                        let s = voice.envelope * (voice.rumble * 1.6 + white * 0.25);
                        voice.envelope *= voice.decay;
                        s
                    }
                    Source::Tone { .. } => {
                        if voice.envelope < 1e-4 {
                            voice.active = false;
                            break;
                        }
                        let s = voice.envelope * voice.position.sin() as f32;
                        voice.position += voice.step;
                        voice.envelope *= voice.decay;
                        s
                    }
                };
                voice.lowpassed += (raw - voice.lowpassed) * voice.filter;
                let mut s = voice.lowpassed;
                if voice.fading {
                    voice.fade -= self.steal;
                    if voice.fade <= 0.0 {
                        voice.active = false;
                        break;
                    }
                    s *= voice.fade;
                }
                frame[0] += s * voice.left;
                frame[1] += s * voice.right;
            }
        }
        for (voice, &clip) in self.loops.iter_mut().zip(&*self.loop_clips) {
            let clip = bank.clip(clip);
            let len = clip.samples.len() as f64;
            let (target_left, target_right) = pan_gains(voice.target.pan);
            let target_left = target_left * voice.target.gain;
            let target_right = target_right * voice.target.gain;
            let target_filter = lowpass_coefficient(voice.target.cutoff, self.rate);
            let base = (clip.rate / self.rate) as f64;
            let silent = voice.left.max(voice.right) < 1e-5 && voice.target.gain < 1e-5;
            if silent {
                // Keep time so a layer fades back in mid-loop, at no mixing cost.
                voice.position = (voice.position + base * (out.len() / 2) as f64) % len;
                voice.left = 0.0;
                voice.right = 0.0;
                voice.pitch = voice.target.pitch.max(0.1);
                continue;
            }
            for frame in out.as_chunks_mut::<2>().0.iter_mut() {
                let left_rate = if target_left > voice.left {
                    self.rise
                } else {
                    self.fall
                };
                let right_rate = if target_right > voice.right {
                    self.rise
                } else {
                    self.fall
                };
                voice.left += (target_left - voice.left) * left_rate;
                voice.right += (target_right - voice.right) * right_rate;
                voice.pitch += (voice.target.pitch.max(0.1) - voice.pitch) * self.glide;
                voice.filter += (target_filter - voice.filter) * self.glide;
                let raw = clip.read(voice.position, true);
                voice.position += base * voice.pitch as f64;
                if voice.position >= len {
                    voice.position -= len;
                }
                voice.lowpassed += (raw - voice.lowpassed) * voice.filter;
                frame[0] += voice.lowpassed * voice.left;
                frame[1] += voice.lowpassed * voice.right;
            }
        }
        self.extension.render(
            out,
            &Context {
                bank,
                rate: self.rate,
                rise: self.rise,
                fall: self.fall,
                glide: self.glide,
            },
        );
        let lookahead = self.lookahead.len();
        let mut peak = self.peak;
        for frame in out.as_chunks_mut::<2>().0.iter_mut() {
            self.gain_now += (self.gain - self.gain_now) * self.glide;
            let left = frame[0] * self.gain_now;
            let right = frame[1] * self.gain_now;
            // Peak limiter: the gain settles within the 1.5 ms lookahead.
            let level = left.abs().max(right.abs());
            self.limiter_envelope = level.max(self.limiter_envelope * self.release);
            let target = (CEILING / self.limiter_envelope.max(1e-9)).min(1.0);
            self.limiter_gain += (target - self.limiter_gain)
                * if target < self.limiter_gain {
                    self.attack
                } else {
                    1.0
                };
            let delayed = std::mem::replace(&mut self.lookahead[self.lookahead_at], [left, right]);
            self.lookahead_at = (self.lookahead_at + 1) % lookahead;
            frame[0] = (delayed[0] * self.limiter_gain).clamp(-1.0, 1.0);
            frame[1] = (delayed[1] * self.limiter_gain).clamp(-1.0, 1.0);
            peak = peak.max(frame[0].abs()).max(frame[1].abs());
        }
        self.peak = peak;
        self.frames += (out.len() / 2) as u64;
    }

    #[cfg(test)]
    fn playing(&self) -> usize {
        self.voices.iter().filter(|v| v.active && !v.fading).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::Clip;

    const RATE: f32 = 48_000.0;

    /// A burst of noise that dies away (an "explosion"), and a steady hum.
    fn bank() -> Arc<Bank> {
        let mut noise = 0x1234_5678_u32;
        let mut white = || {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            noise as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let burst: Box<[f32]> = (0..32_000)
            .map(|i| white() * 0.8 * (-(i as f32) / 8_000.0).exp())
            .collect();
        let hum: Box<[f32]> = (0..32_000)
            .map(|i| 0.6 * (i as f32 * std::f32::consts::TAU * 110.0 / 32_000.0).sin())
            .collect();
        Arc::new(Bank::from_clips(vec![
            Clip {
                rate: 32_000.0,
                samples: burst,
            },
            Clip {
                rate: 32_000.0,
                samples: hum,
            },
        ]))
    }
    const BURST: ClipId = ClipId(0);
    const HUM: ClipId = ClipId(1);

    fn mixer() -> Mixer {
        Mixer::new(bank(), RATE, &[HUM], 0.8, ())
    }

    fn explosion(gain: f32) -> Shot {
        Shot {
            source: Source::Clip(BURST),
            gain,
            pan: 0.0,
            pitch: 1.0,
            cutoff: 20_000.0,
            delay: 0.0,
        }
    }

    fn engine(gain: f32) -> Command<()> {
        Command::Loop(
            0,
            LoopTarget {
                gain,
                pan: 0.0,
                pitch: 1.0,
                cutoff: 20_000.0,
            },
        )
    }

    pub(crate) fn render<X: Extension>(mixer: &mut Mixer<X>, seconds: f32) -> Vec<f32> {
        let mut all = Vec::new();
        let mut block = vec![0.0; 512 * 2];
        for _ in 0..(seconds * RATE / 512.0) as usize {
            mixer.render(&mut block);
            all.extend_from_slice(&block);
        }
        all
    }

    pub(crate) fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn the_overall_gain_sets_how_loud_everything_is() {
        let heard = |gain: Option<f32>| {
            let mut m = mixer();
            if let Some(g) = gain {
                m.apply(Command::Gain(g));
            }
            m.apply(Command::Play(explosion(0.3)));
            // Let the gain settle, then measure.
            render(&mut m, 0.5);
            m.apply(Command::Play(explosion(0.3)));
            rms(&render(&mut m, 0.3))
        };
        let default = heard(None);
        assert!(default > 0.0);
        let quiet = heard(Some(0.2));
        assert!((quiet / default - 0.25).abs() < 0.03, "{}", quiet / default);
        let silent = heard(Some(0.0));
        assert!(silent < default * 0.01, "{silent}");
    }

    #[test]
    fn switching_a_loop_on_and_off_ramps_instead_of_stepping() {
        let mut m = mixer();
        m.apply(engine(1.0));
        let on = render(&mut m, 0.5);
        // The first 5 ms are far quieter than steady state; switching off decays over ~0.15 s.
        let window = (RATE * 0.005) as usize * 2;
        let first = rms(&on[..window]);
        let steady = rms(&on[on.len() - window * 20..]);
        assert!(first < steady * 0.25, "{first} vs {steady}");
        m.apply(engine(0.0));
        let off = render(&mut m, 0.8);
        let early = rms(&off[..window * 6]);
        assert!(early > steady * 0.6, "{early} vs {steady}");
        assert!(rms(&off[off.len() - window * 4..]) < steady * 0.05);
    }

    #[test]
    fn a_full_pool_gives_the_quietest_voice_to_a_louder_cue_with_a_fade() {
        let mut m = mixer();
        for i in 0..VOICES {
            m.apply(Command::Play(explosion(0.01 + i as f32 * 0.001)));
        }
        assert_eq!(m.playing(), VOICES);
        m.apply(Command::Play(explosion(0.001)));
        assert_eq!(
            m.playing(),
            VOICES,
            "A quieter cue does not displace anything"
        );
        m.apply(Command::Play(explosion(0.5)));
        assert_eq!(m.playing(), VOICES);
        let fading: Vec<_> = m.voices.iter().filter(|v| v.active && v.fading).collect();
        assert_eq!(fading.len(), 1);
        assert_eq!(fading[0].loudness, 0.01);
        render(&mut m, STEAL_FADE * 2.0);
        assert!(m.voices.iter().all(|v| !v.fading || !v.active));
    }

    #[test]
    fn stacked_shots_stay_under_the_ceiling() {
        let mut m = mixer();
        for _ in 0..VOICES {
            m.apply(Command::Play(explosion(1.0)));
        }
        m.apply(engine(2.0));
        let out = render(&mut m, 1.0);
        let peak = out.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
        assert!(peak <= CEILING + 0.03, "{peak}");
        assert!(rms(&out) > 0.1);
        assert!(m.take_peak() > 0.5);
        assert_eq!(m.take_peak(), 0.0);
        assert_eq!(m.frames(), out.len() as u64 / 2);
    }

    #[test]
    fn a_delayed_shot_starts_after_its_travel_time() {
        let mut m = mixer();
        m.apply(Command::Play(Shot {
            delay: 0.1,
            ..explosion(1.0)
        }));
        let out = render(&mut m, 0.2);
        let split = (RATE * 0.095) as usize * 2;
        assert!(out[..split].iter().all(|s| s.abs() < 1e-6));
        assert!(rms(&out[split..]) > 0.01);
    }

    #[test]
    fn knocks_end_and_free_their_voice() {
        let mut m = mixer();
        m.apply(Command::Play(Shot {
            source: Source::Knock {
                decay: 20.0,
                tone: 0.1,
            },
            ..explosion(0.5)
        }));
        assert_eq!(m.playing(), 1);
        render(&mut m, 1.0);
        assert_eq!(m.playing(), 0);
    }

    #[test]
    fn tones_sound_then_free_their_voice() {
        let mut m = mixer();
        m.apply(Command::Play(Shot {
            source: Source::Tone {
                freq: 1_500.0,
                decay: 40.0,
            },
            ..explosion(0.5)
        }));
        assert!(rms(&render(&mut m, 0.02)) > 0.01);
        render(&mut m, 1.0);
        assert_eq!(m.playing(), 0);
    }

    /// An extension's sound is mixed, then goes through the overall gain.
    #[test]
    fn an_extension_is_mixed_under_the_overall_gain() {
        struct Dc(f32);
        impl Extension for Dc {
            type Message = f32;
            fn apply(&mut self, level: f32) {
                self.0 = level;
            }
            fn render(&mut self, out: &mut [f32], _: &Context) {
                for s in out {
                    *s += self.0;
                }
            }
        }
        let mut m = Mixer::new(bank(), RATE, &[], 0.5, Dc(0.0));
        m.apply(Command::Extension(0.4));
        let out = render(&mut m, 0.1);
        assert!(
            (out[out.len() - 1] - 0.2).abs() < 1e-4,
            "{}",
            out[out.len() - 1]
        );
    }

    /// Spacesim's measure, so games compare like with like:
    /// `cargo test --release -p starboard-audio mixer_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn mixer_cost() {
        let loops = [HUM; 8];
        let mut m = Mixer::new(bank(), RATE, &loops, 0.8, ());
        for i in 0..8 {
            m.apply(Command::Loop(
                i,
                LoopTarget {
                    gain: 0.3,
                    pan: 0.2,
                    pitch: 1.0,
                    cutoff: 8_000.0,
                },
            ));
        }
        for _ in 0..VOICES {
            m.apply(Command::Play(Shot {
                cutoff: 6_000.0,
                ..explosion(0.2)
            }));
        }
        let start = std::time::Instant::now();
        render(&mut m, 1.0);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        println!("{VOICES} voices + 8 loops: {ms:.2} ms per second of audio");
    }
}
