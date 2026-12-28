//! The clock, sound accounting, mid-run switching, camera and reporting:
//! nothing here touches files or a GPU.
use starboard_audio::{Audio, Cue, Emitter};
use starboard_film::{
    Ease, Fps, Key, Mix, Path, PathError, Settings, Sink, Step, Take, TickMismatch, View,
};
use std::cell::RefCell;
use std::rc::Rc;

/// What a take gave its sink.
#[derive(Default)]
struct Got {
    pictures: Vec<u64>,
    stand_ins: Vec<u64>,
    sound: Vec<f32>,
    fail_picture: Option<u64>,
    fail_close: bool,
}

#[derive(Clone, Default)]
struct Memory(Rc<RefCell<Got>>);

impl Sink for Memory {
    fn picture(&mut self, index: u64, _rgba: &[u8]) -> Result<(), String> {
        if self.0.borrow().fail_picture == Some(index) {
            return Err("disk full".to_owned());
        }
        self.0.borrow_mut().pictures.push(index);
        Ok(())
    }
    fn stand_in(&mut self, index: u64) -> Result<bool, String> {
        self.0.borrow_mut().stand_ins.push(index);
        Ok(true)
    }
    fn close(&mut self, sound: Option<(u32, &[f32])>) -> Vec<String> {
        let mut got = self.0.borrow_mut();
        got.sound = sound.map(|(_, s)| s.to_vec()).unwrap_or_default();
        if got.fail_close {
            vec!["could not close".to_owned()]
        } else {
            Vec::new()
        }
    }
}

/// A mixer that counts: sample `n` it ever makes is `n`.
struct Counter {
    rate: f32,
    next: u64,
    /// Stereo frames it fails to fill on every call.
    short: usize,
}

impl Counter {
    fn at(rate: u32) -> Counter {
        Counter {
            rate: rate as f32,
            next: 0,
            short: 0,
        }
    }
}

impl Mix for Counter {
    fn sample_rate(&self) -> Option<f32> {
        Some(self.rate)
    }
    fn mix(&mut self, out: &mut [f32]) -> usize {
        let frames = (out.len() / 2).saturating_sub(self.short);
        for frame in out.chunks_mut(2).take(frames) {
            frame.fill(self.next as f32);
            self.next += 1;
        }
        frames
    }
}

const SIZE: [u32; 2] = [2, 2];
const PIXELS: [u8; 16] = [9; 16];

fn settings(fps: Fps) -> Settings {
    Settings::new(fps, SIZE)
}

fn advance<S: Sink>(take: &mut Take<S>) -> starboard_film::Frame {
    match take.step() {
        Step::Advance(frame) => frame,
        other => panic!("expected a frame, got {other:?}"),
    }
}

#[test]
fn sound_stays_in_step_at_every_rate_without_drift() {
    let fps = [
        (24, 1),
        (25, 1),
        (30_000, 1001),
        (30, 1),
        (60_000, 1001),
        (60, 1),
        (24_000, 1001),
        (7, 3),
        (240, 1),
    ];
    for (num, den) in fps {
        let fps = Fps::new(num, den).unwrap();
        for rate in [44_100_u32, 48_000, 22_050, 96_000] {
            let mut total = 0_u64;
            // Over an hour of film at 60 fps.
            for n in 0..250_000_u64 {
                total += fps.samples_in(n, rate);
                let exact =
                    (u128::from(n + 1) * u128::from(rate) * u128::from(den)) / u128::from(num);
                assert_eq!(u128::from(total), exact, "{num}/{den} {rate} frame {n}");
                // Never a whole sample away from the true time.
                let ideal = (n + 1) as f64 * f64::from(rate) * f64::from(den) / f64::from(num);
                assert!((ideal - total as f64) < 1.0 + 1e-6 && total as f64 <= ideal + 1e-6);
            }
        }
    }
    assert_eq!(Fps::whole(60).unwrap().samples_in(12, 48_000), 800);
}

#[test]
fn a_whole_take_has_exactly_the_samples_due() {
    for (fps, rate) in [
        (Fps::NTSC_30, 48_000),
        (Fps::NTSC_60, 44_100),
        (Fps::whole(24).unwrap(), 44_100),
    ] {
        let memory = Memory::default();
        let mut take = Take::new(settings(fps).sound(rate).frames(1000), memory.clone());
        let mut mixer = Counter::at(rate);
        while let Step::Advance(frame) = take.step() {
            take.sound(&mut mixer);
            take.sound(&mut mixer); // a second call changes nothing
            take.picture(frame.index, &PIXELS, SIZE);
        }
        let report = take.finish();
        assert!(report.is_clean(), "{report}");
        let due = 1000 * u64::from(rate) * u64::from(fps.den()) / u64::from(fps.num());
        assert_eq!((report.samples, report.expected_samples), (due, due));
        let got = memory.0.borrow();
        assert_eq!(got.sound.len() as u64, due * 2);
        // No gap and no sample twice.
        assert!(
            got.sound
                .chunks(2)
                .enumerate()
                .all(|(i, s)| s == [i as f32; 2])
        );
    }
}

#[test]
fn game_time_holds_until_the_picture_arrives() {
    let fps = Fps::whole(30).unwrap();
    let ticks = Fps::whole(100).unwrap();
    let mut take = Take::new(settings(fps).ticks(ticks), Memory::default());
    let mut total_ticks = 0;
    for n in 0..30_u64 {
        let frame = advance(&mut take);
        assert_eq!(frame.index, n);
        assert_eq!(frame.time, n as f64 / 30.0);
        assert!((frame.dt - 1.0 / 30.0).abs() < 1e-12);
        total_ticks += frame.ticks;
        take.ticked(frame.ticks);
        // However long the picture takes, no frame is handed out.
        for _ in 0..5 {
            assert_eq!(take.step(), Step::Wait);
        }
        take.picture(n, &PIXELS, SIZE);
    }
    assert_eq!(total_ticks, 100);
    let report = take.finish();
    assert!(report.is_clean(), "{report}");
    assert_eq!(report.ticks_checked, 30);
}

#[test]
fn switching_off_mid_frame_ends_on_a_whole_frame_and_the_mix_carries_on() {
    let fps = Fps::NTSC_30;
    let mut mixer = Counter::at(48_000);
    let film = |count: u64, mixer: &mut Counter| {
        let memory = Memory::default();
        let mut take = Take::new(settings(fps).sound(48_000), memory.clone());
        for _ in 0..count {
            let frame = advance(&mut take);
            take.sound(mixer);
            take.picture(frame.index, &PIXELS, SIZE);
        }
        // Switched off while the last picture is still on its way.
        let frame = advance(&mut take);
        take.sound(mixer);
        take.stop();
        assert_eq!(take.step(), Step::Wait);
        take.picture(frame.index, &PIXELS, SIZE);
        assert_eq!(take.step(), Step::Done);
        let report = take.finish();
        assert!(report.is_clean(), "{report}");
        assert_eq!((report.frames, report.pictures), (count + 1, count + 1));
        let sound = memory.0.borrow().sound.clone();
        (sound, memory.0.borrow().pictures.clone())
    };
    let (first, pictures) = film(9, &mut mixer);
    assert_eq!(pictures, (0..10).collect::<Vec<_>>());
    // The game mixes on its own between takes.
    let mut between = vec![0.0; 500 * 2];
    mixer.mix(&mut between);
    let (second, pictures) = film(4, &mut mixer);
    // The second take numbers from 0 again.
    assert_eq!(pictures, (0..5).collect::<Vec<_>>());
    let all: Vec<f32> = first.into_iter().chain(between).chain(second).collect();
    assert!(all.chunks(2).enumerate().all(|(i, s)| s == [i as f32; 2]));
}

#[test]
fn everything_that_goes_wrong_is_reported() {
    let memory = Memory::default();
    memory.0.borrow_mut().fail_picture = Some(2);
    memory.0.borrow_mut().fail_close = true;
    let ticks = Fps::whole(60).unwrap();
    let mut take = Take::new(
        Settings {
            max_waits: 3,
            ..settings(Fps::whole(30).unwrap()).sound(48_000).ticks(ticks)
        },
        memory.clone(),
    );
    let mut mixer = Counter::at(48_000);

    // 0: fine. 1: one tick too many. 2: the write fails.
    for (n, ran) in [(0, 2), (1, 3), (2, 2)] {
        let frame = advance(&mut take);
        assert_eq!(frame.index, n);
        take.ticked(ran);
        take.sound(&mut mixer);
        take.picture(n, &PIXELS, SIZE);
    }
    // 3: the wrong size. A stale picture too.
    advance(&mut take);
    take.sound(&mut mixer);
    take.picture(1, &PIXELS, SIZE);
    take.picture(3, &PIXELS[..12], SIZE);
    // 4: the mixer comes up short.
    advance(&mut take);
    mixer.short = 10;
    take.sound(&mut mixer);
    mixer.short = 0;
    take.picture(4, &PIXELS, SIZE);
    // 5: no sound at all.
    advance(&mut take);
    take.picture(5, &PIXELS, SIZE);
    // 6: the picture never comes.
    advance(&mut take);
    take.sound(&mut mixer);
    for _ in 0..3 {
        assert_eq!(take.step(), Step::Wait);
    }
    // 7: skipped by the game. 8: still pending at the end.
    advance(&mut take);
    take.sound(&mut mixer);
    take.skip("the window was hidden");
    advance(&mut take);
    take.sound(&mut mixer);

    let report = take.finish();
    assert!(!report.is_clean());
    assert_eq!(report.frames, 9);
    assert_eq!(report.pictures, 4);
    assert_eq!(report.missing, [2, 3, 6, 7, 8]);
    assert_eq!(report.repeated, [2, 3, 6, 7, 8]);
    assert_eq!(memory.0.borrow().stand_ins, [2, 3, 6, 7, 8]);
    assert_eq!(report.unexpected, 1);
    assert_eq!(report.bad_sound, [4, 5]);
    assert_eq!(
        report.irregular,
        [TickMismatch {
            frame: 1,
            expected: 2,
            got: 3
        }]
    );
    // The gaps are silence, so the length is still right.
    assert_eq!(report.samples, 9 * 1600);
    assert_eq!(report.samples, report.expected_samples);
    let text = report.to_string();
    for part in [
        "disk full",
        "12 bytes",
        "after 3 waits",
        "window was hidden",
        "could not close",
        "wrong number of ticks",
        "wrong-length sound",
        "unexpected",
    ] {
        assert!(text.contains(part), "{part} not in {text}");
    }
}

#[test]
fn a_source_that_cannot_be_mixed_or_runs_at_another_rate_is_reported() {
    let mut take = Take::new(
        settings(Fps::whole(60).unwrap()).sound(48_000),
        Memory::default(),
    );
    let frame = advance(&mut take);
    take.sound(&mut Audio::silent());
    take.picture(frame.index, &PIXELS, SIZE);
    let report = take.finish();
    assert_eq!(report.bad_sound, [0]);
    assert!(report.to_string().contains("on demand"), "{report}");

    let mut take = Take::new(
        settings(Fps::whole(60).unwrap()).sound(48_000),
        Memory::default(),
    );
    let frame = advance(&mut take);
    take.sound(&mut Counter::at(44_100));
    take.picture(frame.index, &PIXELS, SIZE);
    assert!(take.finish().to_string().contains("44100 Hz"));
}

#[test]
fn an_empty_take_is_not_clean() {
    let take = Take::new(settings(Fps::whole(60).unwrap()), Memory::default());
    assert!(!take.finish().is_clean());
}

/// The mix of a real recording `Audio`, frame by frame, is what one long
/// render gives.
#[test]
fn the_games_mix_is_recorded_in_lockstep() {
    let tone: Vec<f32> = (0..96_000).map(|i| (i as f32 * 0.05).sin() * 0.4).collect();
    const CUES: &[Cue] = &[Cue {
        name: "tone",
        file: "tone",
        looped: true,
        gain: 1.0,
    }];
    let mono = mono_wav(48_000, &tone);
    let open = || {
        let mono = mono.clone();
        let mut audio = Audio::recorder(CUES, move |_: &str| Some(mono.clone()), 44_100.0).unwrap();
        assert!(
            audio.take_warnings().is_empty(),
            "{:?}",
            audio.take_warnings()
        );
        audio.play("tone", Emitter::Ambient);
        audio
    };
    let memory = Memory::default();
    let mut audio = open();
    let mut take = Take::new(
        settings(Fps::NTSC_30).sound(44_100).frames(90),
        memory.clone(),
    );
    while let Step::Advance(frame) = take.step() {
        audio.update();
        take.sound(&mut audio);
        take.picture(frame.index, &PIXELS, SIZE);
    }
    let report = take.finish();
    assert!(report.is_clean(), "{report}");
    let mut whole = vec![0.0; report.samples as usize * 2];
    open().render(&mut whole);
    assert!(whole.iter().any(|s| s.abs() > 0.1));
    assert_eq!(memory.0.borrow().sound, whole);
}

fn mono_wav(rate: u32, samples: &[f32]) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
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
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    b
}

fn view(x: f32, fov: f32) -> View {
    View {
        position: [x, 2.0 * x, -x],
        target: [x + 1.0, 0.0, 0.0],
        fov,
    }
}

fn key(time: f64, x: f32, fov: f32) -> Key {
    Key {
        time,
        view: view(x, fov),
    }
}

#[test]
fn a_path_passes_through_every_key_exactly_and_smoothly() {
    let keys = vec![
        key(0.0, 0.0, 60.0),
        key(0.3, 1.0, 40.0),
        key(2.0, 5.0, 40.0),
        key(2.5, 3.0, 90.0),
        key(4.0, 3.0, 70.0),
    ];
    let path = Path::new(keys.clone()).unwrap();
    for k in &keys {
        assert_eq!(path.at(k.time), k.view);
    }
    assert_eq!(path.at(-1.0), keys[0].view);
    assert_eq!(path.at(100.0), keys[4].view);
    assert_eq!((path.start(), path.end()), (0.0, 4.0));
    // No jump in position or speed, including across keys.
    let step = 1e-3;
    let mut last: Option<(f32, f32)> = None;
    for i in 0..4000 {
        let (a, b) = (path.at(i as f64 * step), path.at((i + 1) as f64 * step));
        let speed = (b.position[0] - a.position[0]) / step as f32;
        if let Some((x, before)) = last {
            assert!((a.position[0] - x).abs() < 0.02, "jump at {i}");
            assert!(
                (speed - before).abs() < 0.5,
                "kink at {i}: {before} {speed}"
            );
        }
        last = Some((b.position[0], speed));
        assert!((40.0..=90.0).contains(&a.fov), "{}", a.fov);
    }
}

#[test]
fn a_dolly_is_a_straight_line_that_can_ease() {
    let (from, to) = (view(0.0, 90.0), view(6.0, 60.0));
    let fps = Fps::whole(30).unwrap();
    let seconds = fps.seconds_at(60);
    let straight = Path::dolly(from, to, seconds, Ease::Linear).unwrap();
    let eased = Path::dolly(from, to, seconds, Ease::Smooth).unwrap();
    for path in [&straight, &eased] {
        assert_eq!(path.at(0.0), from);
        assert_eq!(path.at(fps.seconds_at(60)), to);
    }
    let middle = straight.at(seconds / 4.0);
    assert!((middle.position[0] - 1.5).abs() < 1e-5 && (middle.fov - 82.5).abs() < 1e-4);
    assert!((middle.position[1] - 3.0).abs() < 1e-5);
    assert!((eased.at(seconds / 2.0).position[0] - 3.0).abs() < 1e-5);
    let first = |p: &Path| p.at(fps.seconds_at(1)).position[0];
    assert!(first(&eased) * 50.0 < first(&straight));
    for ease in [Ease::Linear, Ease::In, Ease::Out, Ease::Smooth] {
        assert_eq!((ease.apply(0.0), ease.apply(1.0)), (0.0, 1.0));
    }
}

#[test]
fn a_path_needs_finite_keys_in_order() {
    assert_eq!(Path::new(Vec::new()), Err(PathError::Empty));
    let out_of_order = vec![key(1.0, 0.0, 60.0), key(1.0, 1.0, 60.0)];
    assert_eq!(Path::new(out_of_order), Err(PathError::Key(1)));
    let nan = vec![key(0.0, f32::NAN, 60.0)];
    assert_eq!(Path::new(nan), Err(PathError::Key(0)));
    let still = Path::new(vec![key(0.0, 2.0, 50.0)]).unwrap();
    assert_eq!(still.at(3.0), view(2.0, 50.0));
}
