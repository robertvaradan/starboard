# Filming with starboard-film

`starboard-film` records a shot frame by frame: a fixed frame clock, a camera
path, pictures as PNGs or piped to `ffmpeg`, and the game's own mix in step
with them. It is optional; a game that doesn't film doesn't depend on it.

```toml
starboard-film = { git = "https://github.com/robertvaradan/starboard" }
```

The clock, camera, sound accounting and report build for the browser; writing
files and running `ffmpeg` is native only.

## What the game keeps

The crate has no commands, hides no interface, follows nothing and knows no
story cues. The game decides how a shot is asked for, what is on screen, and
where the camera's keys come from.

## Wiring

```rust
use starboard_film::{Ease, Fps, Path, Settings, Step, Take};

// When the shot is asked for:
let settings = Settings::new(Fps::whole(60).unwrap(), [1920, 1080])
    .ticks(Fps::whole(120).unwrap()) // only if the game has a fixed step
    .sound(48_000)                   // only if the shot has sound
    .frames(300);
let mut take = Take::png("shots/a", settings)?;
let path = Path::dolly(from, to, settings.fps.seconds_at(299), Ease::Smooth)?;

// Each engine frame, in place of the wall clock's step:
match take.step() {
    Step::Advance(frame) => {
        for _ in 0..frame.ticks { game.tick(); }
        take.ticked(frame.ticks);
        game.camera.set(path.at(frame.time)); // your own mapping
        game.audio.update();
        take.sound(&mut game.audio);
        // draw, then hand the frame's picture over (below)
    }
    Step::Wait => {}            // draw the same scene again; don't advance
    Step::Done => report = take.finish(),
}
```

`Take` isn't `Copy`, so keep it in an `Option` and `take()` it to finish.

### Pictures

`Take::picture(frame.index, rgba, size)` takes tightly packed RGBA, top row
first. From your own render target, `starboard::capture::read_rgba8` gives it
at once. From an egui window, ask for a screenshot and hand it over when the
event arrives, a frame or more later:

```rust
ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
    egui::UserData::new(FilmShot(frame.index)),
));
// At the top of a later update, before `take.step()`:
let rgba: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
take.picture(index, &rgba, [image.size[0] as u32, image.size[1] as u32]);
```

Every picture must have the settings' size. Draw the scene at that size, not
at whatever the window happens to be. Until the picture arrives `step` returns
`Wait`, so game time stands still; after `max_waits` (600) the frame is given
up and reported.

### Sound

`take.sound` mixes exactly the frame's samples: `floor((n+1) * rate / fps) -
floor(n * rate / fps)`, in integers, so there is no drift at 29.97 or 44.1 kHz.
It needs a source mixed on demand: open the game's `Audio` with
`Audio::recorder` for the run (a device output cannot be captured, and is
reported), or pass a `Mixer`, a `Recorder`, or your own `Mix`, or hand over
samples with `take.sound_samples`. The mixer's rate must be the take's.

While not filming, advance a recording `Audio` with `Audio::advance(dt)` as a
headless run does; the take picks the mix up where it is.

### Switching off mid-run

`take.stop()` lets the frame in flight finish; then `step` returns `Done`.
There is no half frame, and no sound without its picture. A new take numbers
from 0. A PNG take needs an empty folder; an `ffmpeg` take overwrites the
video and WAV of the same name.

## Output

- `Take::png(folder, settings)`: `000000.png`, ... and `audio.wav`. To join:
  `ffmpeg -framerate 60 -i %06d.png -i audio.wav -c:v libx264 -pix_fmt
  yuv420p -c:a aac shot.mp4`.
- `Take::ffmpeg(&Ffmpeg::new("shots/a.mp4"), settings)`: H.264 as the frames
  come, and `shots/a.wav` beside it. To join:
  `ffmpeg -i a.mp4 -i a.wav -c:v copy -c:a aac joined.mp4`. Set
  `Ffmpeg::output_args` for another codec, `Ffmpeg::program` for a particular
  binary.
- Anything else: implement `Sink`.

## Camera

`Path::new(keys)` passes through every `Key { time, view }` exactly, on a
Catmull-Rom style spline that allows uneven spacing; `Path::dolly` is the
two-key case, a straight line. `Ease` shapes the whole move. For a path whose
last frame is exactly the last key, give that key the time
`fps.seconds_at(frames - 1)`.

## Check the report

`finish` returns a `Report`. Print it, and fail the shot if `is_clean()` is
false: missing or stand-in frames, failed writes, `ffmpeg`'s exit and last
words, a mixer at the wrong rate or short, frames that ran the wrong number of
ticks (when you call `ticked`).

See `crates/starboard-film/examples/toy_film.rs` for a whole working loop.
