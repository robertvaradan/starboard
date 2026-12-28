//! PNG folders and `ffmpeg` pipes. The GPU test is skipped without an
//! adapter, the `ffmpeg` ones without `ffmpeg` (both say so).
#![cfg(not(target_arch = "wasm32"))]
use starboard_film::{Ffmpeg, Fps, Report, Settings, Sink, Step, Take};
use std::path::{Path, PathBuf};
use std::process::Command;

const SIZE: [u32; 2] = [64, 48];

/// A fresh, empty folder.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("starboard-film-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn picture(n: u64) -> Vec<u8> {
    (0..SIZE[0] * SIZE[1])
        .flat_map(|i| [(n * 40) as u8, (i % 64) as u8 * 4, 128, 255])
        .collect()
}

fn settings() -> Settings {
    Settings::new(Fps::NTSC_30, SIZE).sound(48_000).frames(12)
}

/// Films 12 frames of a tone, leaving out the pictures in `skip`.
fn film<S: Sink>(mut take: Take<S>, skip: &[u64]) -> Report {
    while let Step::Advance(frame) = take.step() {
        let sound = vec![0.25; frame.samples as usize * 2];
        take.sound_samples(&sound);
        if skip.contains(&frame.index) {
            take.skip("left out");
        } else {
            take.picture(frame.index, &picture(frame.index), SIZE);
        }
    }
    take.finish()
}

/// Samples per channel of a 16-bit stereo WAV.
fn wav_samples(path: &Path) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(
        u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        48_000
    );
    (bytes.len() as u64 - 44) / 4
}

#[test]
fn a_png_folder_holds_the_frames_and_the_sound_and_shows_gaps() {
    let dir = folder("png");
    let report = film(Take::png(&dir, settings()).unwrap(), &[]);
    assert!(report.is_clean(), "{report}");
    for n in 0..12 {
        let png = image::open(dir.join(format!("{n:06}.png")))
            .unwrap()
            .into_rgba8();
        assert_eq!(png.as_raw(), &picture(n));
    }
    assert_eq!(
        wav_samples(&dir.join("audio.wav")),
        12 * 48_000 * 1001 / 30_000
    );
    // The folder is not written over.
    let Err(error) = Take::png(&dir, settings()) else {
        panic!("a second take into the same folder");
    };
    assert!(error.to_string().contains("already holds"), "{error}");

    let gaps = folder("png-gaps");
    let report = film(Take::png(&gaps, settings()).unwrap(), &[3, 4]);
    assert_eq!(report.missing, [3, 4]);
    assert!(report.repeated.is_empty());
    assert!(!gaps.join("000003.png").exists() && gaps.join("000005.png").exists());
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(gaps);
}

#[test]
fn a_frame_that_cannot_be_written_is_reported() {
    let dir = folder("png-fail");
    let take = Take::png(&dir, settings()).unwrap();
    // A folder where frame 2 should go makes its write fail.
    std::fs::create_dir(dir.join("000002.png")).unwrap();
    let report = film(take, &[]);
    assert_eq!(report.missing, [2]);
    assert!(report.to_string().contains("000002.png"), "{report}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_missing_ffmpeg_is_a_clear_error() {
    let dir = folder("no-ffmpeg");
    let ffmpeg = Ffmpeg {
        program: "starboard-no-such-ffmpeg".into(),
        ..Ffmpeg::new(dir.join("take.mp4"))
    };
    let Err(error) = Take::ffmpeg(&ffmpeg, settings()) else {
        panic!("started a program that is not there");
    };
    assert!(
        error.to_string().contains("ffmpeg was not found"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

fn has(program: &str) -> bool {
    let found = Command::new(program).arg("-version").output().is_ok();
    if !found {
        eprintln!("skipped: {program} is not installed");
    }
    found
}

/// What `ffprobe` says of `entry` in the video stream.
fn probe(video: &Path, entry: &str) -> String {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", &format!("stream={entry}")])
        .args(["-of", "default=nw=1:nk=1"])
        .arg(video)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

#[test]
fn ffmpeg_makes_a_video_of_every_frame_with_the_sound_beside_it() {
    if !has("ffmpeg") || !has("ffprobe") {
        return;
    }
    let dir = folder("ffmpeg");
    let video = dir.join("take.mp4");
    let take = Take::ffmpeg(&Ffmpeg::new(&video), settings()).unwrap();
    let report = film(take, &[]);
    assert!(report.is_clean(), "{report}");
    assert_eq!(probe(&video, "nb_read_frames"), "12");
    assert_eq!(probe(&video, "r_frame_rate"), "30000/1001");
    assert_eq!(wav_samples(&dir.join("take.wav")), report.samples);

    // Missing pictures are stood in for, so the video keeps its length.
    let video = dir.join("gaps.mp4");
    let take = Take::ffmpeg(&Ffmpeg::new(&video), settings()).unwrap();
    let report = film(take, &[0, 5]);
    assert_eq!((report.missing.len(), report.repeated.len()), (2, 2));
    assert_eq!(probe(&video, "nb_read_frames"), "12");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_ffmpeg_that_fails_is_reported() {
    if !has("ffmpeg") {
        return;
    }
    let dir = folder("ffmpeg-fail");
    let ffmpeg = Ffmpeg {
        output_args: vec!["-c:v".into(), "no-such-codec".into()],
        ..Ffmpeg::new(dir.join("take.mp4"))
    };
    // Big pictures, so the pipe fills if nobody reads it.
    let size = [640, 360];
    let mut take = Take::ffmpeg(&ffmpeg, Settings::new(Fps::whole(30).unwrap(), size)).unwrap();
    let pixels = vec![0; 640 * 360 * 4];
    for _ in 0..60 {
        let Step::Advance(frame) = take.step() else {
            panic!("no frame");
        };
        take.picture(frame.index, &pixels, size);
    }
    let report = take.finish();
    assert!(!report.is_clean());
    let text = report.to_string();
    assert!(text.contains("ffmpeg ended with"), "{text}");
    assert!(text.contains("no-such-codec"), "{text}");
    let _ = std::fs::remove_dir_all(dir);
}

/// A frame drawn on the GPU, read back with starboard's capture, filmed.
#[test]
fn a_drawn_frame_reaches_the_png_unchanged() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let Some((device, queue)) = pollster::block_on(instance.request_adapter(&Default::default()))
        .ok()
        .and_then(|a| pollster::block_on(a.request_device(&Default::default())).ok())
    else {
        eprintln!("skipped: no GPU adapter on this machine");
        return;
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("film test"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let dir = folder("gpu");
    let mut take = Take::png(&dir, Settings::new(Fps::whole(60).unwrap(), SIZE).frames(3)).unwrap();
    while let Step::Advance(frame) = take.step() {
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("film test clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: frame.index as f64 / 255.0,
                        g: 1.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        queue.submit([encoder.finish()]);
        let rgba = starboard::capture::read_rgba8(&device, &queue, &texture, SIZE).unwrap();
        take.picture(frame.index, &rgba, SIZE);
    }
    let report = take.finish();
    assert!(report.is_clean(), "{report}");
    for n in 0..3 {
        let png = image::open(dir.join(format!("{n:06}.png")))
            .unwrap()
            .into_rgba8();
        assert_eq!(png.get_pixel(5, 5).0, [n as u8, 255, 0, 255]);
    }
    let _ = std::fs::remove_dir_all(dir);
}
