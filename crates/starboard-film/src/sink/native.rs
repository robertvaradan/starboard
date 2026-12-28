//! PNG folders and `ffmpeg` pipes.
use super::Sink;
use crate::take::{Settings, Take};
use anyhow::{Context, Result};
use starboard_audio::bank::encode_wav;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread::JoinHandle;

/// The end of `ffmpeg`'s messages kept for a report.
const STDERR_KEPT: usize = 2000;

fn write_wav(path: &Path, sound: Option<(u32, &[f32])>) -> Vec<String> {
    let Some((rate, samples)) = sound else {
        return Vec::new();
    };
    match std::fs::write(path, encode_wav(rate as f32, samples)) {
        Ok(()) => Vec::new(),
        Err(e) => vec![format!("could not write {}: {e}", path.display())],
    }
}

fn check(settings: &Settings) -> Result<()> {
    let [width, height] = settings.size;
    anyhow::ensure!(width > 0 && height > 0, "cannot film {width}x{height}");
    anyhow::ensure!(settings.sample_rate != Some(0), "a sample rate of 0 Hz");
    Ok(())
}

fn make_parent(path: &Path) -> Result<()> {
    if let Some(folder) = path.parent().filter(|f| !f.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder)
            .with_context(|| format!("cannot make {}", folder.display()))?;
    }
    Ok(())
}

/// A folder of `000000.png`, `000001.png`, ... and `audio.wav`. A missing
/// frame leaves its number out, so the sound stays in step by number.
pub struct PngSink {
    folder: PathBuf,
    size: [u32; 2],
}

impl PngSink {
    /// Makes `folder`, which must not already hold a take, for pictures of
    /// `size`.
    pub fn new(folder: impl Into<PathBuf>, size: [u32; 2]) -> Result<PngSink> {
        let folder = folder.into();
        std::fs::create_dir_all(&folder)
            .with_context(|| format!("cannot make {}", folder.display()))?;
        for entry in std::fs::read_dir(&folder)
            .with_context(|| format!("cannot read {}", folder.display()))?
        {
            let name = entry?.file_name();
            let name = name.to_string_lossy();
            let numbered = name
                .strip_suffix(".png")
                .is_some_and(|stem| stem.len() >= 6 && stem.bytes().all(|b| b.is_ascii_digit()));
            anyhow::ensure!(
                !numbered && name != "audio.wav",
                "{} already holds a take ({name}): use an empty folder",
                folder.display()
            );
        }
        Ok(PngSink { folder, size })
    }
}

impl Sink for PngSink {
    fn picture(&mut self, index: u64, rgba: &[u8]) -> Result<(), String> {
        let path = self.folder.join(format!("{index:06}.png"));
        starboard::capture::save_png(&path, rgba, self.size)
            .map_err(|e| format!("could not write {}: {e:#}", path.display()))
    }

    fn close(&mut self, sound: Option<(u32, &[f32])>) -> Vec<String> {
        write_wav(&self.folder.join("audio.wav"), sound)
    }
}

/// How to run `ffmpeg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ffmpeg {
    /// The program: `ffmpeg`, found on the path, unless set.
    pub program: PathBuf,
    /// The video file to make; overwritten if it exists.
    pub video: PathBuf,
    /// Where the sound goes: the video's name with `.wav`, unless set.
    pub wav: PathBuf,
    /// Arguments between the input and the output file: filters and codec.
    pub output_args: Vec<String>,
}

impl Ffmpeg {
    /// H.264 at nearly no loss (CRF 14, `yuv420p`, odd edges cropped), which
    /// players accept.
    pub fn new(video: impl Into<PathBuf>) -> Ffmpeg {
        let video = video.into();
        let output_args = [
            "-vf",
            "crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
        ]
        .map(str::to_owned)
        .to_vec();
        Ffmpeg {
            program: "ffmpeg".into(),
            wav: video.with_extension("wav"),
            video,
            output_args,
        }
    }
}

/// Frames piped as raw RGBA into `ffmpeg`, the sound written beside the video.
/// A missing frame repeats the last picture (black at the start), so the
/// video keeps its length.
pub struct FfmpegSink {
    child: Option<Child>,
    input: Option<ChildStdin>,
    /// Drains `ffmpeg`'s messages, so it never blocks on a full pipe.
    errors: Option<JoinHandle<String>>,
    last: Vec<u8>,
    wav: PathBuf,
}

impl FfmpegSink {
    /// Starts `ffmpeg` for pictures of `settings`' size and rate.
    pub fn new(ffmpeg: &Ffmpeg, settings: &Settings) -> Result<FfmpegSink> {
        check(settings)?;
        make_parent(&ffmpeg.video)?;
        make_parent(&ffmpeg.wav)?;
        let [width, height] = settings.size;
        let mut child = Command::new(&ffmpeg.program)
            .args(["-y", "-loglevel", "error"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgba"])
            .args(["-s", &format!("{width}x{height}")])
            .args(["-r", &settings.fps.to_string(), "-i", "-", "-an"])
            .args(&ffmpeg.output_args)
            .arg(&ffmpeg.video)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                let program = ffmpeg.program.display();
                if e.kind() == std::io::ErrorKind::NotFound {
                    anyhow::anyhow!(
                        "ffmpeg was not found (`{program}`): install it and put it on \
                         the path, or record PNG frames instead"
                    )
                } else {
                    anyhow::anyhow!("`{program}` did not start: {e}")
                }
            })?;
        let input = child.stdin.take();
        let errors = child.stderr.take().map(|mut stderr| {
            std::thread::spawn(move || {
                let mut kept = Vec::new();
                let mut chunk = [0; 4096];
                while let Ok(n @ 1..) = stderr.read(&mut chunk) {
                    kept.extend_from_slice(&chunk[..n]);
                    let excess = kept.len().saturating_sub(STDERR_KEPT);
                    kept.drain(..excess);
                }
                String::from_utf8_lossy(&kept).trim().to_owned()
            })
        });
        Ok(FfmpegSink {
            child: Some(child),
            input,
            errors,
            last: vec![0; width as usize * height as usize * 4],
            wav: ffmpeg.wav.clone(),
        })
    }
}

fn send(input: &mut Option<ChildStdin>, rgba: &[u8]) -> Result<(), String> {
    let Some(pipe) = input else {
        return Err("ffmpeg takes no more pictures".to_owned());
    };
    pipe.write_all(rgba).map_err(|e| {
        *input = None;
        format!("ffmpeg stopped taking pictures: {e}")
    })
}

impl Sink for FfmpegSink {
    fn picture(&mut self, _index: u64, rgba: &[u8]) -> Result<(), String> {
        send(&mut self.input, rgba)?;
        self.last.clear();
        self.last.extend_from_slice(rgba);
        Ok(())
    }

    fn stand_in(&mut self, _index: u64) -> Result<bool, String> {
        send(&mut self.input, &self.last)?;
        Ok(true)
    }

    fn close(&mut self, sound: Option<(u32, &[f32])>) -> Vec<String> {
        let mut failures = write_wav(&self.wav, sound);
        // The end of its input is what tells ffmpeg to finish the file.
        self.input = None;
        let status = self.child.take().map(|mut child| child.wait());
        let said = self
            .errors
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default();
        match status {
            Some(Ok(status)) if !status.success() => {
                failures.push(format!("ffmpeg ended with {status}: {said}"));
            }
            Some(Err(e)) => failures.push(format!("could not wait for ffmpeg: {e}")),
            _ => {}
        }
        failures
    }
}

/// A take abandoned without [`Take::finish`] still lets `ffmpeg` end.
impl Drop for FfmpegSink {
    fn drop(&mut self) {
        self.input = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

impl Take<PngSink> {
    /// A take into a folder of PNGs; see [`PngSink`].
    pub fn png(folder: impl Into<PathBuf>, settings: Settings) -> Result<Take<PngSink>> {
        check(&settings)?;
        Ok(Take::new(settings, PngSink::new(folder, settings.size)?))
    }
}

impl Take<FfmpegSink> {
    /// A take piped to `ffmpeg`; see [`FfmpegSink`].
    pub fn ffmpeg(ffmpeg: &Ffmpeg, settings: Settings) -> Result<Take<FfmpegSink>> {
        Ok(Take::new(settings, FfmpegSink::new(ffmpeg, &settings)?))
    }
}
