//! The fixed frame clock. All counting is in integers: what frame `n` owns is
//! the difference of two exact round-downs, so it never drifts.

/// A rate as a fraction `num/den` per second: frames a second, or simulation
/// ticks a second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fps {
    num: u32,
    den: u32,
}

impl Fps {
    /// 24000/1001, "23.976".
    pub const NTSC_24: Fps = Fps {
        num: 24_000,
        den: 1001,
    };
    /// 30000/1001, "29.97".
    pub const NTSC_30: Fps = Fps {
        num: 30_000,
        den: 1001,
    };
    /// 60000/1001, "59.94".
    pub const NTSC_60: Fps = Fps {
        num: 60_000,
        den: 1001,
    };

    /// `num/den` a second, or `None` if either is zero.
    pub const fn new(num: u32, den: u32) -> Option<Fps> {
        if num == 0 || den == 0 {
            None
        } else {
            Some(Fps { num, den })
        }
    }

    /// A whole number a second, or `None` for zero.
    pub const fn whole(fps: u32) -> Option<Fps> {
        Fps::new(fps, 1)
    }

    /// The numerator.
    pub const fn num(self) -> u32 {
        self.num
    }

    /// The denominator.
    pub const fn den(self) -> u32 {
        self.den
    }

    /// Seconds from one frame to the next.
    pub fn frame_seconds(self) -> f64 {
        f64::from(self.den) / f64::from(self.num)
    }

    /// When frame `n` begins, in seconds (computed from `n`, not summed).
    pub fn seconds_at(self, n: u64) -> f64 {
        (u128::from(n) * u128::from(self.den)) as f64 / f64::from(self.num)
    }

    /// How many whole events at `rate` a second have passed after `frames`
    /// frames: `floor(frames * rate / fps)`, exactly.
    pub fn count_through(self, frames: u64, rate: Fps) -> u64 {
        let top = u128::from(frames) * u128::from(rate.num) * u128::from(self.den);
        let bottom = u128::from(rate.den) * u128::from(self.num);
        (top / bottom) as u64
    }

    /// The events at `rate` a second that belong to frame `n` (from 0).
    pub fn count_in(self, n: u64, rate: Fps) -> u64 {
        self.count_through(n + 1, rate) - self.count_through(n, rate)
    }

    /// The sound samples (per channel) that belong to frame `n` at
    /// `sample_rate` Hz. Over any number of frames they add up to
    /// `floor(frames * sample_rate / fps)`.
    pub fn samples_in(self, n: u64, sample_rate: u32) -> u64 {
        Fps::whole(sample_rate).map_or(0, |rate| self.count_in(n, rate))
    }
}

impl std::fmt::Display for Fps {
    /// `60`, or `30000/1001`; `ffmpeg` reads both.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// One frame of a take: advance the game by this, then draw it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    /// The frame's number within the take, from 0.
    pub index: u64,
    /// `index / fps`: where the frame sits on a camera [`Path`](crate::Path).
    pub time: f64,
    /// The fixed step, `1 / fps`, for a game that simulates a variable step.
    pub dt: f64,
    /// Simulation ticks to run for this frame, at
    /// [`Settings::ticks_per_second`](crate::Settings); 0 if that is not set.
    pub ticks: u64,
    /// Sound samples per channel this frame owns; 0 without sound.
    pub samples: u64,
}
