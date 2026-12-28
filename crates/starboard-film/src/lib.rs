//! Filming tools for games on starboard: record a shot frame by frame, with
//! picture and sound in lockstep, however long each frame takes to draw.
//!
//! - [`Fps`] and [`Frame`]: a fixed frame clock at any rational rate
//!   (60, 30000/1001, ...), with integer accounting of the simulation ticks
//!   and sound samples each frame owns, so nothing drifts.
//! - [`Take`]: one recording. It hands out one [`Frame`] at a time and holds
//!   the clock until that frame's picture arrives.
//! - [`Path`]: a smooth camera path through many [`Key`]s, or a two-point
//!   [`Path::dolly`]. Plain arrays; map a [`View`] onto your own camera.
//! - [`Mix`]: where a take's sound comes from; implemented for
//!   `starboard-audio`'s recording [`Audio`](starboard_audio::Audio),
//!   [`Mixer`](starboard_audio::mix::Mixer) and
//!   [`Recorder`](starboard_audio::output::Recorder).
//! - [`Sink`]: where pictures and sound go. Natively `PngSink` (a folder of
//!   PNGs and `audio.wav`) and `FfmpegSink` (frames piped to `ffmpeg`).
//! - [`Report`]: what went wrong, if anything did: missing or repeated
//!   pictures, failed writes, short sound, wrong tick counts.
//!
//! The clock, camera, sound accounting and reporting build for
//! `wasm32-unknown-unknown`; writing files and running `ffmpeg` is native
//! only. The crate draws nothing and knows nothing of a game: commands,
//! hiding the interface, following things and story cues stay in the game.
//! `docs/filming.md` in the repository shows how to adopt it.
//!
//! # A take
//!
//! ```no_run
//! # #[cfg(not(target_arch = "wasm32"))]
//! # fn main() -> anyhow::Result<()> {
//! use starboard_film::{Fps, Settings, Step, Take};
//! # let mut audio = starboard_audio::Audio::silent();
//! let settings = Settings::new(Fps::NTSC_30, [1280, 720])
//!     .sound(48_000)
//!     .frames(150);
//! let mut take = Take::png("shots/intro", settings)?;
//! loop {
//!     match take.step() {
//!         Step::Advance(frame) => {
//!             // Advance the game by frame.dt, then:
//!             audio.update();
//!             take.sound(&mut audio);
//!             let rgba = vec![0; 1280 * 720 * 4]; // draw the frame
//!             take.picture(frame.index, &rgba, [1280, 720]);
//!         }
//!         Step::Wait => {} // the picture is still coming: don't advance
//!         Step::Done => break,
//!     }
//! }
//! let report = take.finish();
//! println!("{report}");
//! assert!(report.is_clean());
//! # Ok(())
//! # }
//! # #[cfg(target_arch = "wasm32")]
//! # fn main() {}
//! ```
//!
//! # Switching capture on and off mid-run
//!
//! A take starts and ends on frame boundaries. [`Take::stop`] lets the frame
//! in flight finish, after which [`Take::step`] returns [`Step::Done`]; so
//! there is never half a frame, or sound without its picture. While no take
//! is running the game advances and mixes as it normally does (for a
//! recording `Audio`, with [`Audio::advance`](starboard_audio::Audio::advance)),
//! and the mixer carries on where the take left it, with nothing skipped or
//! mixed twice. Each take numbers its frames from 0. A PNG take needs a folder
//! of its own; an `ffmpeg` take overwrites the video and WAV it is given.

mod camera;
mod clock;
mod report;
mod sink;
mod take;

pub use camera::{Ease, Key, Path, PathError, View};
pub use clock::{Fps, Frame};
pub use report::{Failure, Report, TickMismatch};
pub use sink::Sink;
#[cfg(not(target_arch = "wasm32"))]
pub use sink::{Ffmpeg, FfmpegSink, PngSink};
pub use take::{Mix, Settings, Step, Take};
