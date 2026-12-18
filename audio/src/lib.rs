//! Sound for starboard games, natively (cpal) and in the browser (Web Audio,
//! on the page's one thread, from the first click or keypress). Holds no
//! game's sounds: a game brings its own files and cue names, and its own
//! voices through [`mix::Extension`].
//!
//! Two levels:
//! - [`Audio`]: start cues by name from an [`Emitter`] (a point in the
//!   world, a loudspeaker, or all around), and steer each by [`Handle`]:
//!   gain, pitch, position, stop with a fade. One [`Listener`] per frame.
//! - [`mix::Mixer`] with an [`output::Output`]: fire-and-forget shots,
//!   fixed loops, the game's own extension, an overall gain and a peak
//!   limiter. Spacesim's sound runs on this.
//!
//! ```no_run
//! use starboard_audio::{Audio, Cue, Emitter, Listener};
//! const CUES: &[Cue] = &[Cue { name: "hum", file: "assets/audio/hum.ogg", looped: true, gain: 0.5 }];
//! let mut audio = Audio::open(CUES, |path| std::fs::read(path).ok());
//! let hum = audio.play("hum", Emitter::At([0.0, 1.0, 3.0]));
//! // Each frame:
//! audio.set_listener(Listener::default());
//! audio.update();
//! audio.stop(hum, 0.5);
//! ```
mod audio;
pub mod bank;
#[cfg(not(target_arch = "wasm32"))]
pub mod device;
pub mod mix;
pub mod output;
#[cfg(target_arch = "wasm32")]
pub mod page;
pub mod sounds;
pub mod spatial;

pub use audio::{Audio, Cue, Emitter, Handle, Speaker};
pub use output::Status;
pub use sounds::SpeakerTone;
pub use spatial::{Falloff, Listener};
