//! Where mixed sound goes: the sound device, the browser page, a recording
//! made in step with a game's frames, or nowhere.
use crate::mix::{Command, Extension, Mixer};
use anyhow::Result;

/// Mixes without a sound device, advanced by the game's frame time, so a
/// headless run gets the sound of exactly its frames; or rendered by hand.
pub struct Recorder<X: Extension> {
    pub mixer: Mixer<X>,
    /// Interleaved stereo mixed so far by [`Recorder::advance`].
    pub samples: Vec<f32>,
    /// Fraction of a sample carried between frames.
    owed: f64,
}
impl<X: Extension> Recorder<X> {
    pub fn new(mixer: Mixer<X>) -> Self {
        Self {
            mixer,
            samples: Vec::new(),
            owed: 0.0,
        }
    }
    /// Mixes `dt` seconds more onto `samples`.
    pub fn advance(&mut self, dt: f32) {
        let wanted = dt.max(0.0) as f64 * self.mixer.rate() as f64 + self.owed;
        let frames = wanted.floor();
        self.owed = wanted - frames;
        let start = self.samples.len();
        self.samples.resize(start + frames as usize * 2, 0.0);
        self.mixer.render(&mut self.samples[start..]);
    }
    /// `samples` as a 16-bit stereo WAV file.
    pub fn wav(&self) -> Vec<u8> {
        crate::bank::encode_wav(self.mixer.rate(), &self.samples)
    }
}

/// How the output is doing, for logs and checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Status {
    /// "running"; "suspended" in a browser before the first click or
    /// keypress; "recording"; or "silent" with no output.
    pub state: &'static str,
    /// Frames mixed so far.
    pub frames: u64,
    /// The loudest sample since the last status.
    pub peak: f32,
}

pub enum Output<X: Extension> {
    #[cfg(not(target_arch = "wasm32"))]
    Device(crate::device::Device<X::Message>),
    #[cfg(target_arch = "wasm32")]
    Page(crate::page::Page<X>),
    Recorder(Box<Recorder<X>>),
    Silent,
}

impl<X: Extension> Output<X> {
    /// The device natively, the page in the browser.
    pub fn open(make: impl FnOnce(f32) -> Mixer<X>) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        return Ok(Output::Device(crate::device::Device::open(make)?));
        #[cfg(target_arch = "wasm32")]
        return Ok(Output::Page(crate::page::Page::open(make)?));
    }
    pub fn send(&mut self, command: Command<X::Message>) {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Output::Device(device) => device.send(command),
            #[cfg(target_arch = "wasm32")]
            Output::Page(page) => page.apply(command),
            Output::Recorder(recorder) => recorder.mixer.apply(command),
            Output::Silent => {}
        }
    }
    /// Whether a sound started now is heard now (false in a browser before
    /// the first gesture, and with no output).
    pub fn ready(&self) -> bool {
        match self {
            #[cfg(target_arch = "wasm32")]
            Output::Page(page) => page.ready(),
            Output::Silent => false,
            _ => true,
        }
    }
    /// The first failure of the device, once; then it plays nothing.
    pub fn take_error(&mut self) -> Option<String> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Output::Device(device) = self
            && let Some(error) = device.take_error()
        {
            *self = Output::Silent;
            return Some(error);
        }
        None
    }
    pub fn status(&mut self) -> Status {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Output::Device(device) => Status {
                state: "running",
                frames: device.frames(),
                peak: device.take_peak(),
            },
            #[cfg(target_arch = "wasm32")]
            Output::Page(page) => {
                let state = page.state();
                let mut mixer = page.mixer();
                Status {
                    state,
                    frames: mixer.frames(),
                    peak: mixer.take_peak(),
                }
            }
            Output::Recorder(recorder) => Status {
                state: "recording",
                frames: recorder.mixer.frames(),
                peak: recorder.mixer.take_peak(),
            },
            Output::Silent => Status {
                state: "silent",
                frames: 0,
                peak: 0.0,
            },
        }
    }
}
