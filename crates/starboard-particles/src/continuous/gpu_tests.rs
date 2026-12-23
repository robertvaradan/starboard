//! Headless GPU checks of the continuous layer through a real render core
//! view: looping and simulated emitters through the real compute pipeline
//! against the CPU mirror, shapes and cones, hard-edged depth-tested
//! billboards fogged and lit through the core's hooks, and wind and ground
//! read from a game's own resources. Each test skips (with a note) when
//! the machine has no adapter.
use super::reference::{self as r, World};
use super::*;
use crate::base::{Config, ParticleHooks, ParticleSlots, STATE_BYTES, ViewSetup};
use eframe::egui_wgpu;
use glam::{Mat4, Vec2, Vec4};
use starboard_render::wgsl::{HookSource, Hooks, SB_PARTICLE};
use starboard_render::{
    FeatureId, FrameInput, GameSlots, Output, Renderer, Stage, ViewCamera, ViewFrame, ViewId,
    ViewSettings,
};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui: egui_wgpu::Renderer,
}

/// A device with the default (WebGPU) limits, a hardware adapter if there
/// is one, else a software one.
fn gpu() -> Option<Gpu> {
    // Not GL: WGL instances made and dropped on several test threads at once
    // can hang (the GL tests, in `cpu_tests`, take turns).
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    for fallback in [false, true] {
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                force_fallback_adapter: fallback,
                compatible_surface: None,
            }))
        else {
            continue;
        };
        if let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("continuous tests"),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        {
            eprintln!("continuous GPU tests on {}", adapter.get_info().name);
            let egui = egui_wgpu::Renderer::new(
                &device,
                wgpu::TextureFormat::Rgba8Unorm,
                egui_wgpu::RendererOptions::default(),
            );
            return Some(Gpu {
                device,
                queue,
                egui,
            });
        }
    }
    eprintln!("no GPU adapter: skipping a continuous GPU test");
    None
}

const SIZE: u32 = 64;

/// One core view with [`Particles`] on it, and the emitters.
struct Rig {
    g: Gpu,
    renderer: Renderer,
    view: ViewId,
    id: FeatureId,
    emitters: Emitters,
    frames: u64,
}

struct RigOptions {
    hooks: Hooks,
    slots: ParticleSlots,
    particle_hooks: ParticleHooks,
    state_slots: u32,
}
impl Default for RigOptions {
    fn default() -> Self {
        Self {
            hooks: Hooks::default(),
            slots: ParticleSlots::default(),
            particle_hooks: ParticleHooks::default(),
            state_slots: 2048,
        }
    }
}

impl Rig {
    fn new(g: Gpu, options: RigOptions) -> Self {
        let mut g = g;
        let settings = ViewSettings {
            output_format: wgpu::TextureFormat::Rgba16Float,
            output: Output::Texture,
            ..Default::default()
        };
        let mut renderer = Renderer::new(&g.device, &g.queue);
        let view = renderer
            .create_view(settings.clone(), GameSlots::default(), &mut g.egui)
            .unwrap();
        renderer.set_shown_size(view, [SIZE, SIZE]);
        let particles = Particles::for_view(
            &ViewSetup {
                device: &g.device,
                frame_layout: renderer.frame_layout(view),
                settings: &settings,
                game_slots: renderer.game_slots(view),
                hooks: &options.hooks,
            },
            Config::new(options.state_slots),
            options.slots,
            options.particle_hooks,
        )
        .unwrap();
        let emitters = Emitters::new(&g.device, &particles, 16).unwrap();
        let id = renderer.add_feature(view, Box::new(particles), 0);
        Self {
            g,
            renderer,
            view,
            id,
            emitters,
            frames: 0,
        }
    }

    fn plain(g: Gpu) -> Self {
        Self::new(g, RigOptions::default())
    }

    fn p(&mut self) -> &mut Particles {
        self.renderer.feature_mut::<Particles>(self.id).unwrap()
    }

    /// A program of the standard recipe and its emitters' placement.
    fn program(&mut self, name: &str, slots: u32) -> ProgramId {
        let emitters = &self.emitters;
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        emitters.add_program(particles, name, slots).unwrap()
    }

    fn add(&mut self, program: ProgramId, desc: EmitterDesc, position: Vec3) -> EmitterId {
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        self.emitters
            .add(particles, program, desc, position, Quat::IDENTITY)
            .unwrap()
    }

    fn upload(&mut self) {
        let queue = self.g.queue.clone();
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        self.emitters.upload(particles, &queue).unwrap();
    }

    /// Runs one frame of the view (compute, scene, post) and waits for it.
    fn frame(&mut self) {
        self.frames += 1;
        self.renderer
            .render(
                &FrameInput {
                    time: 0.0,
                    frame: self.frames,
                },
                &[ViewFrame {
                    view: self.view,
                    camera: ViewCamera {
                        view: Mat4::IDENTITY,
                        projection: Mat4::IDENTITY,
                        eye: Vec3::ZERO,
                    },
                    clear: wgpu::Color::BLACK,
                }],
                &mut self.g.egui,
            )
            .unwrap();
        self.g
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU finished");
    }

    /// Advance the clock, upload and render one frame.
    fn step(&mut self, time: f32, dt: f32) {
        self.emitters.advance(time, dt);
        self.upload();
        self.frame();
    }

    fn states(&mut self, range: std::ops::Range<u32>) -> Vec<f32> {
        let buffer = self.p().states().clone();
        floats(&read_buffer(
            &self.g,
            &buffer,
            u64::from(range.start) * STATE_BYTES,
            u64::from(range.end - range.start) * STATE_BYTES,
        ))
    }

    fn motion(&mut self, range: std::ops::Range<u32>) -> Vec<f32> {
        let buffer = self.emitters.motion_buffer().clone();
        floats(&read_buffer(
            &self.g,
            &buffer,
            u64::from(range.start) * 32,
            u64::from(range.end - range.start) * 32,
        ))
    }

    fn emitter_bytes(&mut self, count: u32) -> Vec<u8> {
        let buffer = self.emitters.emitter_buffer().clone();
        read_buffer(&self.g, &buffer, 0, u64::from(count) * EMITTER_BYTES)
    }

    /// The view's picture, one `[r, g, b, a]` per pixel.
    fn picture(&self) -> Vec<[f32; 4]> {
        read_f16(&self.g, self.renderer.output(self.view))
    }
}

fn read_buffer(g: &Gpu, buffer: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
    let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = g.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
    g.queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    g.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("GPU finished");
    staging.slice(..).get_mapped_range().to_vec()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// Every pixel of an Rgba16Float texture, rows tightly packed.
fn read_f16(g: &Gpu, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    assert_eq!(texture.format(), wgpu::TextureFormat::Rgba16Float);
    let (w, h) = (texture.width(), texture.height());
    let row = (w * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture readback"),
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = g.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    g.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    g.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("GPU finished");
    let mapped = buffer.slice(..).get_mapped_range();
    mapped
        .chunks_exact(row as usize)
        .flat_map(|line| line[..(w * 8) as usize].as_chunks::<8>().0)
        .map(|p| {
            let c = |i: usize| half_to_f32(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]));
            [c(0), c(1), c(2), c(3)]
        })
        .collect()
}

/// Whole `f32`s, as bits, so that -0 and NaN compare as what they are.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// How many ULPs apart two finite floats are.
fn ulps(a: f32, b: f32) -> u32 {
    let key = |v: f32| {
        let bits = v.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

/// Compares GPU states with the mirror's, bit for bit (`tolerance` 0) or
/// within that many ULPs; returns the largest difference seen.
fn compare_states(got: &[f32], want: &[r::State], tolerance: u32, soft: u32, what: &str) -> u32 {
    assert_eq!(got.len(), want.len() * 24, "{what}");
    let mut worst = 0;
    for (slot, want) in want.iter().enumerate() {
        for (k, w) in want.iter().enumerate() {
            let g = got[slot * 24 + k];
            let soft_field = matches!(k, 0 | 5 | 10 | 16..=19);
            let diff = if g.to_bits() == w.to_bits() {
                0
            } else if g.is_finite() && w.is_finite() {
                // Zeros of either sign are the same number; where rounding
                // is allowed, so is a tiny absolute difference (a position
                // near zero has few ulps to spare).
                if g == *w || (tolerance > 0 && (g - w).abs() <= 1.0e-5) {
                    0
                } else {
                    ulps(g, *w)
                }
            } else {
                u32::MAX
            };
            // Size and colour go through `age * rate` chains that fusing
            // GPUs may round differently; the rest must match exactly.
            let limit = if soft_field {
                soft.max(tolerance)
            } else {
                tolerance
            };
            assert!(
                diff <= limit,
                "{what}: slot {slot} float {k}: gpu {g:e} ({:#x}) vs cpu {w:e} ({:#x}), {diff} ulps",
                g.to_bits(),
                w.to_bits()
            );
            worst = worst.max(diff);
        }
    }
    worst
}

// ----- Descriptions whose arithmetic is exact -----

/// Differences of keys and lifetimes are powers of two, velocities are
/// powers of two and placements are translations: every product in the
/// standard recipe is exact, so fusing a multiply into an add cannot show
/// and the GPU must equal the mirror bit for bit.
fn exact_desc(mode: Mode, shape: Shape) -> EmitterDesc {
    EmitterDesc {
        mode,
        shape,
        rate: Rate::Constant(16.0),
        lifetime: [0.5, 1.0],
        velocity: Vec3::new(0.5, 2.0, -1.0),
        spread: 0.0,
        drag: 0.0,
        acceleration: Vec3::ZERO,
        ground_hit: GroundHit::Keep,
        snap_to_ground: None,
        ground: None,
        size: OverLife(vec![(0.0, 0.5), (0.5, 1.0), (1.0, 0.5)]),
        color: OverLife(vec![
            (0.0, Vec4::new(1.0, 0.5, 0.0, 1.0)),
            (0.5, Vec4::new(0.5, 0.5, 0.5, 0.5)),
            (1.0, Vec4::new(0.0, 0.5, 1.0, 0.0)),
        ]),
        budget: 256,
        kind: 16,
        seed: 0xC0FF_EE11,
    }
}

fn mirror_gpu(desc: &EmitterDesc) -> GpuEmitter {
    GpuEmitter::new(desc, desc.slots_in_use())
}

fn looping_want(
    e: &GpuEmitter,
    placement: Vec3,
    index: u32,
    time: f32,
    world: &World,
    slots: u32,
) -> Vec<r::State> {
    let frame = r::Frame {
        transform: Mat4::from_translation(placement),
        time,
        dt: 0.0,
        slots,
        emitter_index: index,
        world,
    };
    (0..slots).map(|l| r::loop_state(e, &frame, l)).collect()
}

#[test]
fn looping_emitters_equal_the_cpu_mirror_bit_for_bit_and_seek_back() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g);
    let program = rig.program("wisp", 64);
    let shapes = [
        Shape::Point,
        Shape::Box {
            half_extents: Vec3::new(2.0, 1.0, 4.0),
        },
        Shape::Disc { radius: 4.0 },
        Shape::Line { length: 8.0 },
    ];
    let placements = [
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(-4.0, 0.5, 8.0),
        Vec3::ZERO,
        Vec3::new(0.25, -1.0, 2.0),
    ];
    let descs: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(n, s)| {
            let mut d = exact_desc(Mode::Looping, *s);
            d.seed += n as u32;
            d
        })
        .collect();
    let ids: Vec<_> = descs
        .iter()
        .zip(placements)
        .map(|(d, at)| rig.add(program, d.clone(), at))
        .collect();
    let calm = World::calm();
    // The emitters buffer holds what the CPU built, bit for bit.
    rig.step(0.0, 0.0);
    let uploaded = rig.emitter_bytes(4);
    for (n, d) in descs.iter().enumerate() {
        let want = mirror_gpu(d);
        assert_eq!(
            &uploaded[n * EMITTER_BYTES as usize..(n + 1) * EMITTER_BYTES as usize],
            bytemuck::bytes_of(&want),
            "emitter {n}"
        );
    }
    let mut by_time: Vec<(f32, Vec<u8>)> = Vec::new();
    let mut worst = 0;
    for time in [
        0.0f32, 0.3, 1.1, 2.75, 7.0, 1.1, 0.3, 123.456, 0.0, 4096.5, 1.1,
    ] {
        rig.step(time, 0.0);
        let mut all = Vec::new();
        for (n, id) in ids.iter().enumerate() {
            let range = rig.emitters.slots(id.to_owned()).unwrap();
            let slots = range.end - range.start;
            assert_eq!(slots, descs[n].slots_in_use());
            let got = rig.states(range);
            let want = looping_want(
                &mirror_gpu(&descs[n]),
                placements[n],
                n as u32,
                time,
                &calm,
                slots,
            );
            worst = worst.max(compare_states(
                &got,
                &want,
                0,
                8,
                &format!("t {time} shape {n}"),
            ));
            all.extend(bytemuck::cast_slice::<f32, u8>(&got).to_vec());
        }
        // A seek replays the very bytes.
        match by_time.iter().find(|(t, _)| *t == time) {
            Some((_, first)) => assert_eq!(&all, first, "t {time} replayed differently"),
            None => by_time.push((time, all)),
        }
    }
    assert_eq!(worst, 0);
}

#[test]
fn looping_emitters_with_real_arithmetic_stay_within_ulps_of_the_mirror() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g);
    let program = rig.program("dust", 128);
    let mut d = exact_desc(Mode::Looping, Shape::Disc { radius: 3.0 });
    d.rate = Rate::Constant(37.0);
    d.lifetime = [0.7, 2.9];
    d.velocity = Vec3::new(0.3, 1.7, -0.9);
    d.spread = 0.6;
    d.drag = 1.3;
    // Eight keys each: the last ones are read through the loop too.
    d.size = OverLife(vec![
        (0.0, 0.3),
        (0.1, 1.1),
        (0.25, 0.7),
        (0.4, 1.3),
        (0.55, 0.2),
        (0.7, 0.9),
        (0.85, 0.5),
        (1.0, 0.1),
    ]);
    d.color = OverLife(
        (0..8)
            .map(|k| {
                let f = k as f32;
                (
                    f / 7.0,
                    Vec4::new(
                        f / 7.0,
                        1.0 - f / 7.0,
                        (f * 0.37).fract(),
                        (f * 0.61).fract(),
                    ),
                )
            })
            .collect(),
    );
    let placement = Vec3::new(0.7, 1.3, -2.1);
    let id = rig.add(program, d.clone(), placement);
    let e = mirror_gpu(&d);
    let wind = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &|_| r::NO_GROUND,
    };
    let mut worst = 0;
    for time in [0.0f32, 3.3, 17.77, 5.05, 3.3] {
        rig.step(time, 0.0);
        let range = rig.emitters.slots(id).unwrap();
        let slots = range.end - range.start;
        let got = rig.states(range);
        let want = looping_want(&e, placement, 0, time, &wind, slots);
        worst = worst.max(compare_states(&got, &want, 8, 8, &format!("t {time}")));
    }
    eprintln!("arbitrary looping emitter: worst difference {worst} ulps");
}

#[test]
fn shapes_and_cones_stay_inside_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g);
    let program = rig.program("shape", 512);
    // Particles that live and die in a short while, spawned all over the shape:
    // no velocity, so the position is the spawn point plus the placement.
    let shapes = [
        (Shape::Point, Vec3::new(0.5, 0.25, 0.0)),
        (Shape::Disc { radius: 2.0 }, Vec3::new(1.0, 0.0, 1.0)),
        (
            Shape::Box {
                half_extents: Vec3::new(1.0, 2.0, 3.0),
            },
            Vec3::new(-1.0, 1.0, 0.0),
        ),
        (Shape::Line { length: 6.0 }, Vec3::new(0.0, 1.0, 2.0)),
    ];
    let mut ids = Vec::new();
    for (n, (shape, at)) in shapes.iter().enumerate() {
        let mut d = exact_desc(Mode::Looping, *shape);
        d.velocity = Vec3::ZERO;
        d.rate = Rate::Constant(256.0);
        d.lifetime = [0.5, 1.0];
        d.seed = n as u32 * 977;
        ids.push(rig.add(program, d, *at));
    }
    let mut seen = [(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); 4];
    for step in 0..40 {
        rig.step(10.0 + step as f32 * 0.0371, 0.0);
        for (n, id) in ids.iter().enumerate() {
            let range = rig.emitters.slots(*id).unwrap();
            let got = rig.states(range);
            for slot in got.as_chunks::<24>().0.iter() {
                if slot[20] <= 0.0 {
                    continue;
                }
                let p = Vec3::new(slot[12], slot[13], slot[14]) - shapes[n].1;
                let ok = match shapes[n].0 {
                    Shape::Point => p == Vec3::ZERO,
                    Shape::Disc { radius } => {
                        p.y == 0.0 && p.x * p.x + p.z * p.z <= radius * radius * 1.000_001
                    }
                    Shape::Box { half_extents } => {
                        p.abs().cmple(half_extents + Vec3::splat(1e-5)).all()
                    }
                    Shape::Line { length } => p.y == 0.0 && p.z == 0.0 && p.x.abs() <= length / 2.0,
                };
                assert!(ok, "shape {n}: {p}");
                seen[n].0 = seen[n].0.min(p);
                seen[n].1 = seen[n].1.max(p);
            }
        }
    }
    // Over many particles they reach close to the edges.
    assert!((seen[1].1.x - 2.0).abs() < 0.1 && (seen[1].0.z + 2.0).abs() < 0.1);
    assert!((seen[2].1 - Vec3::new(1.0, 2.0, 3.0)).abs().max_element() < 0.1);
    assert!((seen[3].0.x + 3.0).abs() < 0.1 && (seen[3].1.x - 3.0).abs() < 0.1);

    // Cones: a point emitter's particle at age a is a * velocity, so its
    // direction is the start direction, within the half-angle of the axis.
    for (axis, spread) in [
        (Vec3::new(0.0, 4.0, 0.0), 0.4f32),
        (Vec3::new(2.0, -1.0, 1.0), 1.1),
        (Vec3::new(0.0, 0.0, 1.0), 0.05),
    ] {
        let mut d = exact_desc(Mode::Looping, Shape::Point);
        d.velocity = axis;
        d.spread = spread;
        d.rate = Rate::Constant(256.0);
        d.lifetime = [0.5, 1.0];
        d.size = OverLife::constant(1.0);
        let id = rig.add(program, d, Vec3::ZERO);
        let mut widest = 0.0f32;
        let mut n = 0;
        for step in 0..30 {
            rig.step(5.0 + step as f32 * 0.0613, 0.0);
            let got = rig.states(rig.emitters.slots(id).unwrap());
            for slot in got.as_chunks::<24>().0.iter() {
                let age = slot[20];
                if age < 0.05 {
                    continue;
                }
                let v = Vec3::new(slot[12], slot[13], slot[14]) / age;
                assert!((v.length() / axis.length() - 1.0).abs() < 1e-3, "speed {v}");
                let angle = (v.normalize().dot(axis.normalize()))
                    .clamp(-1.0, 1.0)
                    .acos();
                assert!(angle <= spread + 2e-3, "{angle} outside {spread}");
                widest = widest.max(angle);
                n += 1;
            }
        }
        assert!(n > 500);
        assert!(widest > spread * 0.9, "{widest} of {spread}");
        let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
        rig.emitters.remove(particles, id);
    }
}

// ----- Simulated -----

struct SimMirror {
    desc: EmitterDesc,
    ring: Ring,
    counter: SpawnCounter,
    slots: r::SimSlots,
    reset: bool,
    pending: (u32, f32),
    placement: Vec3,
    index: u32,
}
impl SimMirror {
    fn new(desc: EmitterDesc, placement: Vec3, index: u32) -> Self {
        let n = desc.slots_in_use();
        Self {
            ring: Ring::new(n),
            counter: SpawnCounter::default(),
            slots: r::SimSlots::new(n),
            reset: true,
            pending: (0, 0.0),
            desc,
            placement,
            index,
        }
    }
    fn reset(&mut self) {
        self.ring.reset();
        self.counter.reset();
        self.reset = true;
        self.pending = (0, 0.0);
    }
    /// One game frame: `advance(time, dt)` and an upload.
    fn frame(&mut self, time: f32, dt: f32, world: &World) {
        let due = self.counter.due(
            &self.desc.rate,
            f64::from(time) - f64::from(dt),
            f64::from(time),
            (f64::NEG_INFINITY, f64::INFINITY),
        );
        self.pending.0 += due;
        self.pending.1 += dt;
        let spawn = self.ring.take(self.pending.0);
        let e = mirror_gpu(&self.desc).with_frame(spawn, self.reset);
        let frame = r::Frame {
            transform: Mat4::from_translation(self.placement),
            time,
            dt: self.pending.1,
            slots: self.desc.slots_in_use(),
            emitter_index: self.index,
            world,
        };
        self.slots.step(&e, &frame);
        self.reset = false;
        self.pending = (0, 0.0);
    }
}

fn check_sim(rig: &mut Rig, id: EmitterId, mirror: &SimMirror, tolerance: u32, what: &str) -> u32 {
    let range = rig.emitters.slots(id).unwrap();
    let got = rig.states(range.clone());
    let worst = compare_states(
        &got,
        &mirror.slots.states,
        tolerance,
        tolerance.max(8),
        what,
    );
    // The velocities of live particles (and their serials) as well.
    let motion = rig.motion(range);
    for (slot, state) in mirror.slots.states.iter().enumerate() {
        if state[21] <= 0.0 {
            continue;
        }
        let want = mirror.slots.motion[slot];
        for k in 0..8 {
            let g = motion[slot * 8 + k];
            let ok = if k == 3 {
                g.to_bits() == want[3].to_bits()
            } else {
                ulps(g, want[k]) <= tolerance || (tolerance > 0 && (g - want[k]).abs() <= 1.0e-5)
            };
            assert!(ok, "{what}: slot {slot} motion {k}: {g} vs {}", want[k]);
        }
    }
    worst
}

#[test]
fn simulated_emitters_equal_the_cpu_mirror_bit_for_bit_across_pauses_and_resets() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g);
    let program = rig.program("vent", 64);
    let mut d = exact_desc(
        Mode::Simulated,
        Shape::Box {
            half_extents: Vec3::new(1.0, 0.5, 2.0),
        },
    );
    d.budget = 48;
    // A rate that is switched on and off by a periodic key table.
    d.rate = Rate::Keys {
        keys: vec![
            (0.0, 0.0),
            (1.0, 0.0),
            (1.25, 64.0),
            (3.0, 64.0),
            (3.25, 0.0),
        ],
        period: Some(4.0),
    };
    let placement = Vec3::new(3.0, 1.0, -2.0);
    let id = rig.add(program, d.clone(), placement);
    let mut mirror = SimMirror::new(d, placement, 0);
    let calm = World::calm();
    let time = std::cell::Cell::new(0.0f32);
    let frame = |rig: &mut Rig, mirror: &mut SimMirror, dt: f32, label: &str| {
        time.set(time.get() + dt);
        rig.step(time.get(), dt);
        mirror.frame(time.get(), dt, &calm);
        check_sim(rig, id, mirror, 0, label);
    };
    for k in 0..24 {
        frame(&mut rig, &mut mirror, 0.25, &format!("frame {k}"));
    }
    let live = mirror.slots.states.iter().filter(|s| s[21] > 0.0).count();
    assert!(live > 10, "{live} particles in the air");
    // Paused: nothing moves, nothing spawns.
    let before = rig.states(rig.emitters.slots(id).unwrap());
    for _ in 0..3 {
        frame(&mut rig, &mut mirror, 0.0, "paused");
    }
    assert_eq!(
        bits(&before),
        bits(&rig.states(rig.emitters.slots(id).unwrap()))
    );
    // A big step (the ring overruns), then small ones.
    frame(&mut rig, &mut mirror, 4.0, "a long frame");
    for k in 0..6 {
        frame(&mut rig, &mut mirror, 0.125, &format!("small {k}"));
    }
    // Reset empties the emitter and the same frames give the same bits again.
    rig.emitters.reset();
    mirror.reset();
    time.set(0.0);
    rig.step(0.0, 0.0);
    mirror.frame(0.0, 0.0, &calm);
    let range = rig.emitters.slots(id).unwrap();
    assert!(
        rig.states(range)
            .as_chunks::<24>()
            .0
            .iter()
            .all(|s| s[21] == 0.0 && s[19] == 0.0),
        "reset emptied every slot"
    );
    let mut replay = Vec::new();
    for k in 0..24 {
        frame(&mut rig, &mut mirror, 0.25, &format!("replay {k}"));
        replay.push(bits(&rig.states(rig.emitters.slots(id).unwrap())));
    }
    // And a second reset and replay equals the first replay, frame by frame.
    rig.emitters.reset();
    mirror.reset();
    time.set(0.0);
    rig.step(0.0, 0.0);
    mirror.frame(0.0, 0.0, &calm);
    for (k, first) in replay.iter().enumerate() {
        frame(&mut rig, &mut mirror, 0.25, &format!("again {k}"));
        assert_eq!(
            &bits(&rig.states(rig.emitters.slots(id).unwrap())),
            first,
            "frame {k}"
        );
    }
}

#[test]
fn removed_slots_are_reused_clean_and_budgets_run_out_cleanly() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::new(
        g,
        RigOptions {
            state_slots: 200,
            ..Default::default()
        },
    );
    let program = rig.program("vent", 64);
    let mut d = exact_desc(Mode::Simulated, Shape::Point);
    d.budget = 64;
    let a = rig.add(program, d.clone(), Vec3::ZERO);
    let range = rig.emitters.slots(a).unwrap();
    for k in 1..=8 {
        rig.step(k as f32 * 0.25, 0.25);
    }
    assert!(
        rig.states(range.clone())
            .as_chunks::<24>()
            .0
            .iter()
            .any(|s| s[21] > 0.0)
    );
    // Removing gives the slots back at once; capacity errors leave nothing taken.
    let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
    let free_before = particles.allocator().free_slots();
    assert!(rig.emitters.remove(particles, a));
    assert_eq!(particles.allocator().free_slots(), free_before + 64);
    let b = rig.add(program, d.clone(), Vec3::ZERO);
    assert_eq!(rig.emitters.slots(b).unwrap(), range, "same slots again");
    let c = rig.add(program, d.clone(), Vec3::ZERO);
    let e = rig.add(program, d.clone(), Vec3::ZERO);
    let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
    let error = rig
        .emitters
        .add(particles, program, d.clone(), Vec3::ZERO, Quat::IDENTITY)
        .unwrap_err();
    assert!(format!("{error}").contains("No room"), "{error}");
    assert_eq!(particles.allocator().free_slots(), 200 - 192);
    // The newcomer in the old slots starts empty although the buffer is stale:
    // it spawns nothing (rate 0) and so the slots show nothing.
    let mut quiet = d.clone();
    quiet.rate = Rate::Constant(0.0);
    let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
    rig.emitters.remove(particles, b);
    let quiet_id = rig.add(program, quiet, Vec3::ZERO);
    assert_eq!(rig.emitters.slots(quiet_id).unwrap(), range);
    rig.step(10.0, 0.25);
    assert!(
        rig.states(range)
            .as_chunks::<24>()
            .0
            .iter()
            .all(|s| s[19] == 0.0 && s[21] == 0.0),
        "nothing of the previous owner shows"
    );
    let _ = (c, e);
}

// ----- Drawing -----

fn pixel(picture: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
    picture[(y * SIZE + x) as usize]
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 0.01
}

/// A looping emitter whose particles all sit at one spot: a quad of the
/// given size and colour that is there all the time.
/// `single`: one slot, so that additive quads are not stacked.
fn still_quad(size: f32, color: Vec4, kind: u32, seed: u32, single: bool) -> EmitterDesc {
    EmitterDesc {
        mode: Mode::Looping,
        shape: Shape::Point,
        rate: Rate::Constant(if single { 1.0 } else { 32.0 }),
        lifetime: if single { [1.0, 1.0] } else { [2.0, 2.0] },
        velocity: Vec3::ZERO,
        spread: 0.0,
        drag: 0.0,
        acceleration: Vec3::ZERO,
        ground_hit: GroundHit::Keep,
        snap_to_ground: None,
        ground: None,
        size: OverLife::constant(size),
        color: OverLife::constant(color),
        budget: if single { 1 } else { 64 },
        kind,
        seed,
    }
}

/// A time at which every one of these single-slot emitters has its particle.
fn time_all_alive(descs: &[&EmitterDesc]) -> f32 {
    (0..2000)
        .map(|k| 30.0 + k as f32 * 0.013)
        .find(|&t| {
            descs.iter().all(|d| {
                let e = mirror_gpu(d);
                r::loop_age(&e, 0, t)[0] >= 0.0
            })
        })
        .expect("a time when they all show")
}

#[test]
fn billboards_are_hard_edged_depth_tested_fogged_and_lit_through_the_hooks() {
    let Some(g) = gpu() else { return };
    // Fog: green with distance from the eye (the origin), and entirely
    // green for the game's own kind. Light: a quarter of the albedo.
    let hooks = Hooks {
        fog: Some(HookSource::Game(
            "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {
                 if kind == 16u { return vec3(0.0, 1.0, 0.0); }
                 let f = clamp(length(world) / 2.0, 0.0, 1.0);
                 return mix(color, vec3(0.0, 1.0, 0.0), f);
             }"
            .into(),
        )),
        light: Some(
            "fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return albedo * 0.25; }"
                .into(),
        ),
        ..Hooks::default()
    };
    let mut rig = Rig::new(
        g,
        RigOptions {
            hooks,
            ..Default::default()
        },
    );
    let solid = rig.program("solid", 64);
    let glow = rig.program("glow", 64);
    let lamp = rig.program("lamp", 64);
    let device = rig.g.device.clone();
    let add_draw = |rig: &mut Rig, program, name: &str, blend, stage, lit| {
        let (draw, mesh) = billboard(&device, name, blend, stage, lit, 64);
        rig.p().add_draw(program, draw, mesh).unwrap();
    };
    add_draw(
        &mut rig,
        solid,
        "solid",
        Blend::Opaque,
        Stage::Opaque,
        false,
    );
    add_draw(
        &mut rig,
        glow,
        "glow",
        Blend::Additive,
        Stage::Transparent,
        false,
    );
    add_draw(
        &mut rig,
        lamp,
        "lamp",
        Blend::Additive,
        Stage::Transparent,
        true,
    );
    let red = Vec4::new(1.0, 0.0, 0.0, 1.0);
    let blue = Vec4::new(0.0, 0.0, 1.0, 0.5);
    // Opaque red on the left (SB_PARTICLE kind), an opaque one of the game's kind on the right.
    rig.add(
        solid,
        still_quad(0.8, red, SB_PARTICLE, 1, false),
        Vec3::new(-0.5, 0.25, 0.5),
    );
    rig.add(
        solid,
        still_quad(0.4, red, 16, 2, false),
        Vec3::new(0.5, 0.25, 0.5),
    );
    // Additive blue behind the red one (hidden by depth) and a lit one in front below.
    let behind = still_quad(0.8, blue, SB_PARTICLE, 3, true);
    let in_front = still_quad(0.4, blue, SB_PARTICLE, 4, true);
    let time = time_all_alive(&[&behind, &in_front]);
    rig.add(glow, behind, Vec3::new(-0.5, 0.25, 0.8));
    rig.add(lamp, in_front, Vec3::new(0.0, -0.6, 0.3));
    rig.step(time, 0.0);
    let picture = rig.picture();

    let fogged = |rgb: Vec3, px: u32, py: u32, z: f32| {
        let world = Vec3::new(
            (px as f32 + 0.5) / 32.0 - 1.0,
            1.0 - (py as f32 + 0.5) / 32.0,
            z,
        );
        rgb.lerp(
            Vec3::new(0.0, 1.0, 0.0),
            (world.length() / 2.0).clamp(0.0, 1.0),
        )
    };
    let (mut left, mut right, mut lamp_pixels, mut empty) = (0, 0, 0, 0);
    for py in 0..SIZE {
        for px in 0..SIZE {
            let p = pixel(&picture, px, py);
            let red_left = fogged(Vec3::new(1.0, 0.0, 0.0), px, py, 0.5);
            let is_left =
                near(p[0], red_left.x) && near(p[1], red_left.y) && near(p[2], red_left.z);
            let is_right = near(p[0], 0.0) && near(p[1], 1.0) && near(p[2], 0.0);
            // The lamp: blue * 0.25 (the light), fogged, added at alpha 0.5.
            let lit = fogged(Vec3::new(0.0, 0.0, 0.25), px, py, 0.3) * 0.5;
            let is_lamp = near(p[0], lit.x) && near(p[1], lit.y) && near(p[2], lit.z);
            let is_empty = p[..3] == [0.0, 0.0, 0.0];
            assert!(
                is_left || is_right || is_lamp || is_empty,
                "pixel ({px},{py}) = {p:?} is a blend or a leak (red {red_left}, lamp {lit})"
            );
            left += usize::from(is_left && !is_empty && !is_lamp);
            right += usize::from(is_right && !is_empty);
            lamp_pixels += usize::from(is_lamp && !is_empty && !is_left);
            empty += usize::from(is_empty);
        }
    }
    // 0.8 x 0.8 of the clip square is 26 x 26 pixels; 0.4 x 0.4 is 13 x 13.
    assert!(left > 450, "left {left}");
    assert!(right > 120, "right {right}");
    assert!(lamp_pixels > 120, "lamp {lamp_pixels}");
    assert!(empty > 1500, "empty {empty}");
    // Behind the red quad the blue one never shows (depth test).
    for py in 22..42 {
        for px in 6..26 {
            assert!(
                pixel(&picture, px, py)[2] <= 0.01,
                "blue leaked at ({px},{py})"
            );
        }
    }
}

// ----- Wind and ground from the game -----

/// A rig whose wind and ground come from a game resource: `wind` xyz, 0 and
/// `ground` base, slope per metre of x, 0, 0 (dyadic numbers keep sums exact).
fn field_rig(g: Gpu, wind: [f32; 4], ground: [f32; 4]) -> Rig {
    let visibility = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX_FRAGMENT;
    let field = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("field"),
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.queue
        .write_buffer(&field, 0, bytemuck::cast_slice(&[wind, ground]));
    let options = RigOptions {
        slots: ParticleSlots {
            entries: vec![wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
            wgsl: "struct Field { wind: vec4<f32>, ground: vec4<f32> };
                   @group(2) @binding(0) var<uniform> field: Field;"
                .into(),
            modules: Vec::new(),
        },
        particle_hooks: ParticleHooks {
            wind: Some("fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return field.wind.xyz; }".into()),
            ground: Some("fn sb_ground(xz: vec2<f32>) -> f32 { return field.ground.x + xz.x * field.ground.y; }".into()),
        },
        ..Default::default()
    };
    let mut rig = Rig::new(g, options);
    rig.p()
        .set_slots(&[wgpu::BindGroupEntry {
            binding: 0,
            resource: field.as_entire_binding(),
        }])
        .unwrap();
    rig
}

#[test]
fn wind_and_ground_come_from_the_games_resources_through_the_hooks() {
    let Some(g) = gpu() else { return };
    let mut rig = field_rig(g, [4.0, 0.0, 2.0, 0.0], [0.5, 0.25, 0.0, 0.0]);
    let program = rig.program("dust", 64);
    let world = World {
        wind: &|_, _| Vec3::new(4.0, 0.0, 2.0),
        ground: &|xz: Vec2| 0.5 + xz.x * 0.25,
    };

    // Looping: drifts with the wind and rides over the ground.
    let mut looping = exact_desc(
        Mode::Looping,
        Shape::Box {
            half_extents: Vec3::new(2.0, 0.5, 2.0),
        },
    );
    looping.velocity = Vec3::new(0.0, -2.0, 0.0);
    looping.drag = 2.0;
    looping.ground = Some(0.25);
    let at = Vec3::new(1.0, 1.0, 1.0);
    let lid = rig.add(program, looping.clone(), at);
    // Simulated, the same.
    let mut sim = looping.clone();
    sim.mode = Mode::Simulated;
    sim.budget = 32;
    sim.seed += 5;
    let sid = rig.add(program, sim.clone(), at);
    let mut mirror = SimMirror::new(sim, at, 1);
    let le = mirror_gpu(&looping);
    let mut time = 0.0f32;
    let (mut blown, mut lifted) = (0, 0);
    let mut worst = 0;
    for k in 0..24 {
        let dt = 0.125;
        time += dt;
        rig.step(time, dt);
        mirror.frame(time, dt, &world);
        let range = rig.emitters.slots(lid).unwrap();
        let slots = range.end - range.start;
        let got = rig.states(range);
        let want = looping_want(&le, at, 0, time, &world, slots);
        worst = worst.max(compare_states(
            &got,
            &want,
            8,
            8,
            &format!("looping frame {k}"),
        ));
        for s in got.as_chunks::<24>().0.iter() {
            if s[20] > 0.0 {
                // Never under the ground plus the clearance.
                assert!(s[13] >= 0.5 + s[12] * 0.25 + 0.25 - 1e-4, "{s:?}");
                lifted += usize::from(s[13] < 0.5 + s[12] * 0.25 + 0.2501);
                // Wind blew it towards +x and +z, away from the spawn box.
                blown += usize::from(s[20] > 0.3 && s[12] > 1.0 + 2.0);
            }
        }
        worst = worst.max(check_sim(
            &mut rig,
            sid,
            &mirror,
            8,
            &format!("sim frame {k}"),
        ));
    }
    assert!(lifted > 20, "the ground held particles up ({lifted})");
    assert!(blown > 5, "the wind carried particles off ({blown})");
    eprintln!("wind and ground: worst difference {worst} ulps");
}

// ----- Gravity and landing -----

/// Powers of two keep every product of the standard recipe exact.
const PULL: Vec3 = Vec3::new(0.5, -8.0, 0.25);

#[test]
fn gravity_equals_the_cpu_mirror_looping_with_seeks_and_simulated() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g);
    let program = rig.program("geyser", 128);
    let mut looping = exact_desc(Mode::Looping, Shape::Disc { radius: 2.0 });
    looping.acceleration = PULL;
    looping.velocity = Vec3::new(0.5, 8.0, 1.0);
    let mut sim = exact_desc(
        Mode::Simulated,
        Shape::Box {
            half_extents: Vec3::new(1.0, 0.5, 2.0),
        },
    );
    sim.acceleration = PULL;
    sim.velocity = Vec3::new(0.5, 8.0, 1.0);
    sim.budget = 48;
    let at = Vec3::new(3.0, 1.0, -2.0);
    let lid = rig.add(program, looping.clone(), at);
    let sid = rig.add(program, sim.clone(), at);
    let calm = World::calm();
    let le = mirror_gpu(&looping);
    let mut seen: Vec<(f32, Vec<u32>)> = Vec::new();
    let mut fell = 0;
    for time in [0.0f32, 0.3, 1.1, 2.75, 7.0, 1.1, 0.3, 123.456, 0.0, 1.1] {
        rig.step(time, 0.0);
        let range = rig.emitters.slots(lid).unwrap();
        let slots = range.end - range.start;
        let got = rig.states(range);
        let want = looping_want(&le, at, 0, time, &calm, slots);
        compare_states(&got, &want, 0, 8, &format!("looping t {time}"));
        // Ballistic: by the end of its life a particle is below where it
        // would be without the pull.
        fell += got
            .as_chunks::<24>()
            .0
            .iter()
            .filter(|s| s[20] > 0.5 && s[13] < at.y + 8.0 * s[20] - 1.0)
            .count();
        let bits = bits(&got);
        match seen.iter().find(|(t, _)| *t == time) {
            Some((_, first)) => assert_eq!(&bits, first, "t {time} replayed differently"),
            None => seen.push((time, bits)),
        }
    }
    assert!(fell > 0, "the pull bent the paths");
    // Simulated: the same, frame by frame, velocities included.
    rig.emitters.reset();
    let mut mirror = SimMirror::new(sim, at, 1);
    let mut time = 0.0f32;
    for k in 0..24 {
        time += 0.25;
        rig.step(time, 0.25);
        mirror.frame(time, 0.25, &calm);
        check_sim(&mut rig, sid, &mirror, 0, &format!("sim frame {k}"));
    }
}

#[test]
fn particles_land_settle_and_end_on_the_ground_like_the_mirror() {
    let Some(g) = gpu() else { return };
    // Wind none; the ground is 0.5 + 0.25 x.
    let mut rig = field_rig(g, [0.0; 4], [0.5, 0.25, 0.0, 0.0]);
    let program = rig.program("geyser", 256);
    let world = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &|xz: Vec2| 0.5 + xz.x * 0.25,
    };
    let base = |mode: Mode, hit: GroundHit| {
        let mut d = exact_desc(mode, Shape::Disc { radius: 1.0 });
        d.rate = Rate::Constant(16.0);
        d.lifetime = [2.0, 3.0];
        d.velocity = Vec3::new(1.0, 4.0, 0.5);
        d.acceleration = Vec3::new(0.0, -8.0, 0.0);
        d.ground = Some(0.25);
        d.ground_hit = hit;
        d.budget = 64;
        d
    };
    let hits = [
        GroundHit::Keep,
        GroundHit::Settle {
            friction: 2.0,
            fade: None,
        },
        GroundHit::Settle {
            friction: 2.0,
            fade: Some(0.5),
        },
        GroundHit::Kill,
    ];
    let at = Vec3::new(1.0, 3.0, 1.0);
    let (mut looping, mut simulated) = (Vec::new(), Vec::new());
    for (n, hit) in hits.into_iter().enumerate() {
        let mut l = base(Mode::Looping, hit);
        l.seed += n as u32;
        looping.push((rig.add(program, l.clone(), at), l));
        let mut s = base(Mode::Simulated, hit);
        s.seed += 10 + n as u32;
        let id = rig.add(program, s.clone(), at);
        simulated.push((id, SimMirror::new(s, at, 2 * n as u32 + 1)));
    }
    let mut time = 0.0f32;
    let mut landed = [0usize; 4];
    let mut live = [0usize; 4];
    for k in 0..40 {
        time += 0.125;
        rig.step(time, 0.125);
        for (n, (id, l)) in looping.iter().enumerate() {
            let range = rig.emitters.slots(*id).unwrap();
            let slots = range.end - range.start;
            let got = rig.states(range);
            let want = looping_want(&mirror_gpu(l), at, 2 * n as u32, time, &world, slots);
            compare_states(&got, &want, 8, 8, &format!("looping {n} frame {k}"));
            for s in got.as_chunks::<24>().0.iter().filter(|s| s[20] > 0.0) {
                let floor = 0.5 + s[12] * 0.25 + 0.25;
                assert!(s[13] >= floor - 1e-4, "looping {n} under the ground: {s:?}");
                if matches!(l.ground_hit, GroundHit::Kill) {
                    assert!(s[13] > floor, "a killed looping particle shows {s:?}");
                }
            }
        }
        for (n, (id, mirror)) in simulated.iter_mut().enumerate() {
            mirror.frame(time, 0.125, &world);
            check_sim(&mut rig, *id, mirror, 8, &format!("sim {n} frame {k}"));
            let range = rig.emitters.slots(*id).unwrap();
            let motion = rig.motion(range.clone());
            for (slot, s) in rig.states(range).as_chunks::<24>().0.iter().enumerate() {
                if s[20] <= 0.0 {
                    continue;
                }
                live[n] += 1;
                let floor = 0.5 + s[12] * 0.25 + 0.25;
                assert!(s[13] >= floor - 1e-4, "sim {n} under the ground: {s:?}");
                let m = &motion[slot * 8..slot * 8 + 8];
                if m[7] >= 0.0 {
                    landed[n] += 1;
                    if n > 0 && n < 3 {
                        assert_eq!(m[1] + m[5], 0.0, "sim {n} settled keeps no fall: {m:?}");
                    }
                }
            }
        }
    }
    // Keep never lands; Settle does and stays; the fading one ends sooner;
    // Kill ends at the first touch.
    assert_eq!(landed[0], 0);
    assert!(landed[1] > 20, "settled particles {landed:?}");
    assert!(
        live[2] < live[1],
        "fading ones end sooner ({live:?}) than resting ones"
    );
    assert!(live[3] < live[1], "killed ones end at once ({live:?})");
}

// ----- Spawning on the ground -----

#[test]
fn spawn_points_snap_to_the_games_ground_like_the_mirror() {
    let Some(g) = gpu() else { return };
    // The ground is 0.5 + 0.25 x; a wind from the game too.
    let mut rig = field_rig(g, [2.0, 0.0, 0.0, 0.0], [0.5, 0.25, 0.0, 0.0]);
    let program = rig.program("drift", 128);
    let world = World {
        wind: &|_, _| Vec3::new(2.0, 0.0, 0.0),
        ground: &|xz: Vec2| 0.5 + xz.x * 0.25,
    };
    let at = Vec3::new(1.0, 7.0, 1.0);
    let shapes = [
        Shape::Disc { radius: 4.0 },
        Shape::Box {
            half_extents: Vec3::new(2.0, 3.0, 4.0),
        },
        Shape::Line { length: 8.0 },
    ];
    let mut looping = Vec::new();
    let mut simulated = Vec::new();
    for (n, shape) in shapes.into_iter().enumerate() {
        let mut l = exact_desc(Mode::Looping, shape);
        l.drag = 2.0;
        l.ground = Some(0.25);
        l.snap_to_ground = Some(0.5);
        l.ground_hit = GroundHit::Settle {
            friction: 2.0,
            fade: Some(0.5),
        };
        l.seed += n as u32;
        let id = rig.add(program, l.clone(), at);
        looping.push((id, mirror_gpu(&l)));
        let mut s = l.clone();
        s.mode = Mode::Simulated;
        s.budget = 32;
        s.seed += 100;
        let id = rig.add(program, s.clone(), at);
        simulated.push((id, SimMirror::new(s, at, 2 * n as u32 + 1)));
    }
    let mut time = 0.0f32;
    let (mut snapped, mut shown) = (0, 0);
    for k in 0..24 {
        time += 0.125;
        rig.step(time, 0.125);
        for (n, (id, e)) in looping.iter().enumerate() {
            let range = rig.emitters.slots(*id).unwrap();
            let slots = range.end - range.start;
            let got = rig.states(range);
            let want = looping_want(e, at, 2 * n as u32, time, &world, slots);
            compare_states(&got, &want, 8, 8, &format!("looping {n} frame {k}"));
            for s in got.as_chunks::<24>().0.iter().filter(|s| s[20] > 0.0) {
                shown += 1;
                // Born 0.5 above the ground, never under it by the clearance.
                assert!(s[13] >= 0.5 + s[12] * 0.25 + 0.25 - 1e-4, "{s:?}");
                snapped += usize::from(s[20] < 0.2 && s[13] < 7.0);
            }
        }
        for (n, (id, mirror)) in simulated.iter_mut().enumerate() {
            mirror.frame(time, 0.125, &world);
            check_sim(&mut rig, *id, mirror, 8, &format!("sim {n} frame {k}"));
        }
    }
    assert!(shown > 100, "{shown}");
    assert!(
        snapped > 20,
        "young particles sit on the ground, not at the emitter's 7 m ({snapped})"
    );
}
