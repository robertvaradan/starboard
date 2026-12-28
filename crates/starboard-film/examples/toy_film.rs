//! A toy game filming itself: a square on a plain, a camera on a path and a
//! tone that follows the square, recorded frame by frame.
//!
//! ```sh
//! cargo run -p starboard-film --example toy_film                 # PNGs
//! cargo run -p starboard-film --example toy_film -- --video      # ffmpeg
//! ```
//!
//! The output goes to `target/toy_film`.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    toy::run(std::env::args().any(|a| a == "--video"))
}

/// The browser records nothing to disk.
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod toy {
    use starboard_audio::{Audio, Cue, Emitter, Handle, Listener};
    use starboard_film::{Ffmpeg, Fps, Key, Path, Settings, Sink, Step, Take, View};

    const SIZE: [u32; 2] = [320, 180];
    const RATE: u32 = 48_000;
    const FRAMES: u64 = 90;
    const CUES: &[Cue] = &[Cue {
        name: "hum",
        file: "hum.wav",
        looped: true,
        gain: 0.6,
    }];

    /// The whole game: a square going round, stepped at 120 Hz.
    struct Game {
        angle: f32,
        audio: Audio,
        hum: Handle,
    }

    impl Game {
        fn tick(&mut self) {
            self.angle += std::f32::consts::TAU / 360.0;
        }

        fn square(&self) -> [f32; 3] {
            [3.0 * self.angle.cos(), 0.0, 3.0 * self.angle.sin()]
        }

        /// Tells the mixer where things are now.
        fn sound(&mut self, camera: View) {
            self.audio.set_listener(Listener {
                position: camera.position,
                forward: unit(sub(camera.target, camera.position)),
                up: [0.0, 1.0, 0.0],
            });
            self.audio.set_position(self.hum, self.square());
            self.audio.update();
        }

        /// A ground of two colours and the square, seen through `camera`.
        fn draw(&self, camera: View) -> Vec<u8> {
            let [w, h] = SIZE;
            let forward = unit(sub(camera.target, camera.position));
            let right = unit(cross(forward, [0.0, 1.0, 0.0]));
            let up = cross(right, forward);
            let half = (camera.fov.to_radians() / 2.0).tan();
            let square = self.square();
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    let sx = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * half * w as f32 / h as f32;
                    let sy = (1.0 - (y as f32 + 0.5) / h as f32 * 2.0) * half;
                    let ray: [f32; 3] =
                        std::array::from_fn(|c| forward[c] + right[c] * sx + up[c] * sy);
                    let mut colour = [110, 150, 200];
                    if ray[1] < 0.0 {
                        let t = -camera.position[1] / ray[1];
                        let at = [
                            camera.position[0] + ray[0] * t,
                            camera.position[2] + ray[2] * t,
                        ];
                        let check = (at[0].floor() + at[1].floor()) as i32 & 1;
                        colour = if check == 0 { [70; 3] } else { [95; 3] };
                        if (at[0] - square[0]).abs() < 0.5 && (at[1] - square[2]).abs() < 0.5 {
                            colour = [230, 140, 40];
                        }
                    }
                    rgba.extend_from_slice(&[colour[0], colour[1], colour[2], 255]);
                }
            }
            rgba
        }
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|c| a[c] - b[c])
    }
    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn unit(a: [f32; 3]) -> [f32; 3] {
        let length = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        a.map(|x| x / length)
    }

    /// One second of a 220 Hz tone as a mono WAV, standing in for a file.
    fn hum() -> Vec<u8> {
        let rate = 32_000_u32;
        let data = rate * 2;
        let mut b = Vec::new();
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
        for i in 0..rate {
            let s = (i as f32 / rate as f32 * 220.0 * std::f32::consts::TAU).sin() * 0.5;
            b.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
        }
        b
    }

    fn path(fps: Fps) -> anyhow::Result<Path> {
        let key = |frame, position, target, fov| Key {
            time: fps.seconds_at(frame),
            view: View {
                position,
                target,
                fov,
            },
        };
        Ok(Path::new(vec![
            key(0, [0.0, 6.0, 9.0], [0.0, 0.0, 0.0], 55.0),
            key(45, [7.0, 3.0, 3.0], [0.0, 0.0, 1.0], 45.0),
            key(FRAMES - 1, [3.0, 2.0, -6.0], [0.0, 0.0, 0.0], 60.0),
        ])?)
    }

    pub fn run(video: bool) -> anyhow::Result<()> {
        let fps = Fps::NTSC_30;
        let settings = Settings::new(fps, SIZE)
            .ticks(Fps::whole(120).expect("120 is not zero"))
            .sound(RATE)
            .frames(FRAMES);
        let out = std::path::Path::new("target/toy_film");
        let take: Take<Box<dyn Sink>> = if video {
            let ffmpeg = Ffmpeg::new(out.join("take.mp4"));
            let sink = starboard_film::FfmpegSink::new(&ffmpeg, &settings)?;
            Take::new(settings, Box::new(sink))
        } else {
            let folder = out.join(format!("frames-{}", std::process::id()));
            println!("frames go to {}", folder.display());
            let sink = starboard_film::PngSink::new(folder, SIZE)?;
            Take::new(settings, Box::new(sink))
        };
        film(take, &path(fps)?)
    }

    fn film(mut take: Take<Box<dyn Sink>>, path: &Path) -> anyhow::Result<()> {
        let hum = hum();
        let mut audio = Audio::recorder(CUES, |_: &str| Some(hum.clone()), RATE as f32)?;
        let handle = audio.play("hum", Emitter::At([3.0, 0.0, 0.0]));
        let mut game = Game {
            angle: 0.0,
            audio,
            hum: handle,
        };
        loop {
            match take.step() {
                Step::Advance(frame) => {
                    for _ in 0..frame.ticks {
                        game.tick();
                    }
                    take.ticked(frame.ticks);
                    let camera = path.at(frame.time);
                    game.sound(camera);
                    take.sound(&mut game.audio);
                    // Drawn on the CPU here, so it is ready at once; a GPU
                    // readback may hand it over some frames later.
                    take.picture(frame.index, &game.draw(camera), SIZE);
                }
                Step::Wait => {}
                Step::Done => break,
            }
        }
        let report = take.finish();
        println!("{report}");
        anyhow::ensure!(report.is_clean(), "the take has problems");
        Ok(())
    }
}
