//! Where a take's pictures and sound go.
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{Ffmpeg, FfmpegSink, PngSink};

/// An output for a [`Take`](crate::Take). A game can write its own (to send
/// frames elsewhere, or to test).
pub trait Sink {
    /// Writes frame `index`'s picture, RGBA rows of the take's size. An error
    /// is reported and the frame counted missing.
    fn picture(&mut self, index: u64, rgba: &[u8]) -> Result<(), String>;

    /// Called for a frame with no picture. A sink whose timing depends on
    /// every frame being there (a video stream) writes something and returns
    /// `true`; one with numbered frames leaves the gap.
    fn stand_in(&mut self, index: u64) -> Result<bool, String> {
        let _ = index;
        Ok(false)
    }

    /// Finishes the output, with the take's sample rate and interleaved
    /// stereo if it has sound. Returns everything that failed.
    fn close(&mut self, sound: Option<(u32, &[f32])>) -> Vec<String>;
}

impl<S: Sink + ?Sized> Sink for Box<S> {
    fn picture(&mut self, index: u64, rgba: &[u8]) -> Result<(), String> {
        (**self).picture(index, rgba)
    }
    fn stand_in(&mut self, index: u64) -> Result<bool, String> {
        (**self).stand_in(index)
    }
    fn close(&mut self, sound: Option<(u32, &[f32])>) -> Vec<String> {
        (**self).close(sound)
    }
}
