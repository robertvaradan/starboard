//! What a take did, and everything that went wrong with it.

/// Failure messages kept; more are only counted.
const KEPT: usize = 20;

/// Something that could not be written, mixed or closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    /// The frame it happened on, if it was one frame's.
    pub frame: Option<u64>,
    /// What happened.
    pub what: String,
}

/// A frame the game advanced by the wrong number of ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickMismatch {
    /// The frame.
    pub frame: u64,
    /// The ticks its [`Frame`](crate::Frame) asked for.
    pub expected: u64,
    /// The ticks the game said it ran.
    pub got: u64,
}

/// The account of a finished take. [`Report::is_clean`] is false if anything
/// at all was off; `Display` prints a summary and each problem.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Frames the clock handed out.
    pub frames: u64,
    /// Pictures the sink accepted, not counting stand-ins.
    pub pictures: u64,
    /// Frames that have no picture of their own.
    pub missing: Vec<u64>,
    /// Missing frames the sink filled with a stand-in to keep the sound in
    /// step (a video pipe repeats the last picture; a PNG folder leaves a
    /// gap).
    pub repeated: Vec<u64>,
    /// Pictures offered for a frame that was not waiting for one.
    pub unexpected: u64,
    /// The first few different failures (the first of each message).
    pub failures: Vec<Failure>,
    /// How many failures there were in all.
    pub failure_count: u64,
    /// Frames given the wrong number of ticks.
    pub irregular: Vec<TickMismatch>,
    /// Frames whose ticks were checked at all, with
    /// [`Take::ticked`](crate::Take::ticked).
    pub ticks_checked: u64,
    /// Sound samples per channel in the take.
    pub samples: u64,
    /// `floor(frames * rate / fps)`; 0 without sound.
    pub expected_samples: u64,
    /// Frames whose sound was missing, short or long; the gap is silence.
    pub bad_sound: Vec<u64>,
}

impl Report {
    /// Nothing missing, failed, irregular or out of step, and at least one
    /// frame.
    pub fn is_clean(&self) -> bool {
        self.problems().is_empty()
    }

    /// Each kind of problem, in words.
    pub fn problems(&self) -> Vec<String> {
        let mut all = Vec::new();
        if self.frames == 0 {
            all.push("no frames were recorded".to_owned());
        }
        if !self.missing.is_empty() {
            all.push(format!(
                "{} frames without a picture: {}",
                self.missing.len(),
                list(&self.missing)
            ));
        }
        if !self.repeated.is_empty() {
            all.push(format!(
                "{} frames filled with a stand-in picture: {}",
                self.repeated.len(),
                list(&self.repeated)
            ));
        }
        if self.unexpected > 0 {
            all.push(format!("{} unexpected pictures", self.unexpected));
        }
        for failure in &self.failures {
            all.push(match failure.frame {
                Some(frame) => format!("frame {frame}: {}", failure.what),
                None => failure.what.clone(),
            });
        }
        let unlisted = self
            .failure_count
            .saturating_sub(self.failures.len() as u64);
        if unlisted > 0 {
            all.push(format!("{unlisted} more failures, repeats included"));
        }
        if let Some(first) = self.irregular.first() {
            all.push(format!(
                "{} frames ran the wrong number of ticks (frame {}: {} for {})",
                self.irregular.len(),
                first.frame,
                first.got,
                first.expected
            ));
        }
        if !self.bad_sound.is_empty() {
            all.push(format!(
                "{} frames with missing or wrong-length sound: {}",
                self.bad_sound.len(),
                list(&self.bad_sound)
            ));
        }
        if self.samples != self.expected_samples {
            all.push(format!(
                "{} sound samples where {} were due",
                self.samples, self.expected_samples
            ));
        }
        all
    }

    /// Counts a failure, and keeps it if its message is new and, for a
    /// frame's, there is room. A failure closing the output is always kept:
    /// it usually says why the frames failed.
    pub(crate) fn fail(&mut self, frame: Option<u64>, what: String) {
        self.failure_count += 1;
        let new = self.failures.iter().all(|f| f.what != what);
        if new && (frame.is_none() || self.failures.len() < KEPT) {
            self.failures.push(Failure { frame, what });
        }
    }
}

/// The first few numbers of `frames`.
fn list(frames: &[u64]) -> String {
    let shown: Vec<String> = frames.iter().take(8).map(u64::to_string).collect();
    let more = if frames.len() > 8 { ", ..." } else { "" };
    format!("{}{more}", shown.join(", "))
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} frames, {} pictures, {} sound samples",
            self.frames, self.pictures, self.samples
        )?;
        let problems = self.problems();
        if problems.is_empty() {
            return write!(f, ": clean");
        }
        for problem in problems {
            write!(f, "\n  PROBLEM: {problem}")?;
        }
        Ok(())
    }
}
