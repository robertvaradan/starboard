//! The CPU path against the GPU path through real render core views: the same
//! programs, emitters and bursts give the same states and the same picture.
//! Also the path's budget, what it must not create, and the GL backend.
//! Each GPU test skips (with a note) when there is no adapter for it.
use crate::base::gpu_tests::recipe;
use crate::base::{
    Blend, Config, CpuBudget, CpuConfig, CpuHooks, CpuSlots, DrawRecipe, Layout, Mesh,
    ParticleHooks, ParticleSlots, Particles, ProgramId, SbInstance, Soft, ViewSetup, reference,
};
use crate::continuous::{
    EmitterDesc, EmitterId, Emitters, GroundHit, Mode, OverLife, Rate, Shape, billboard,
};
use crate::oneshot::{Burst, Bursts, Kind};
use eframe::egui_wgpu;
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use starboard_render::wgsl::Hooks;
use starboard_render::{
    FeatureId, FrameInput, GameSlots, Output, Renderer, Stage, ViewCamera, ViewFrame, ViewId,
    ViewSettings,
};
use std::rc::Rc;
use wgpu::util::DeviceExt as _;

const SIZE: u32 = 64;

/// Tests that use the GL backend hold this from before their first GL
/// instance until after their last is dropped.
static GL: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn gl_turn() -> std::sync::MutexGuard<'static, ()> {
    GL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Which device a rig runs on.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Device {
    /// Any backend with WebGPU's default limits.
    Full,
    /// Any backend with WebGL2's limits: no compute, no storage buffers.
    Downlevel,
    /// The GL backend with WebGL2's limits.
    Gl,
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui: egui_wgpu::Renderer,
}

fn gpu(kind: Device) -> Option<Gpu> {
    let descriptor = wgpu::InstanceDescriptor {
        backends: if kind == Device::Gl {
            wgpu::Backends::GL
        } else {
            wgpu::Backends::PRIMARY
        },
        ..Default::default()
    };
    let instance = wgpu::Instance::new(&descriptor);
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
        let limits = match kind {
            Device::Full => wgpu::Limits::default(),
            _ => wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
        };
        if let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("particle CPU path tests"),
                required_limits: limits,
                ..Default::default()
            }))
        {
            let info = adapter.get_info();
            eprintln!("CPU path test on {} ({:?})", info.name, info.backend);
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
    eprintln!("no {kind:?} adapter: skipping a CPU path test");
    None
}

struct RigOptions {
    cpu: CpuConfig,
    config: Config,
    particle_hooks: ParticleHooks,
    slots: ParticleSlots,
    store_depth: bool,
}
impl Default for RigOptions {
    fn default() -> Self {
        Self {
            cpu: CpuConfig::default(),
            config: Config::new(2048),
            particle_hooks: ParticleHooks::default(),
            slots: ParticleSlots::default(),
            store_depth: false,
        }
    }
}
fn forced() -> RigOptions {
    RigOptions {
        cpu: CpuConfig::forced(),
        ..RigOptions::default()
    }
}

struct Rig {
    g: Gpu,
    renderer: Renderer,
    view: ViewId,
    id: FeatureId,
    emitters: Emitters,
    frames: u64,
    camera: ViewCamera,
}

impl Rig {
    fn new(g: Gpu, options: RigOptions) -> Self {
        let mut g = g;
        let settings = ViewSettings {
            output_format: wgpu::TextureFormat::Rgba16Float,
            output: Output::Texture,
            store_depth: options.store_depth,
            ..Default::default()
        };
        let mut renderer = Renderer::new(&g.device, &g.queue);
        let view = renderer
            .create_view(settings.clone(), GameSlots::default(), &mut g.egui)
            .unwrap();
        renderer.set_shown_size(view, [SIZE, SIZE]);
        let particles = Particles::for_view_with_cpu(
            &ViewSetup {
                device: &g.device,
                frame_layout: renderer.frame_layout(view),
                settings: &settings,
                game_slots: renderer.game_slots(view),
                hooks: &Hooks::default(),
            },
            options.config,
            options.slots,
            options.particle_hooks,
            options.cpu,
        )
        .unwrap();
        let emitters = Emitters::new(&g.device, &particles, 64).unwrap();
        let id = renderer.add_feature(view, Box::new(particles), 0);
        Self {
            g,
            renderer,
            view,
            id,
            emitters,
            frames: 0,
            camera: ViewCamera {
                view: Mat4::IDENTITY,
                projection: Mat4::IDENTITY,
                eye: Vec3::ZERO,
            },
        }
    }

    fn p(&mut self) -> &mut Particles {
        self.renderer.feature_mut::<Particles>(self.id).unwrap()
    }

    fn program(&mut self, name: &str, slots: u32) -> ProgramId {
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        self.emitters.add_program(particles, name, slots).unwrap()
    }

    fn add(&mut self, program: ProgramId, desc: EmitterDesc, position: Vec3) -> EmitterId {
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        self.emitters
            .add(particles, program, desc, position, Quat::IDENTITY)
            .unwrap()
    }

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
                    camera: self.camera,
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

    fn step(&mut self, time: f32, dt: f32) {
        self.emitters.advance(time, dt);
        let queue = self.g.queue.clone();
        let particles = self.renderer.feature_mut::<Particles>(self.id).unwrap();
        self.emitters.upload(particles, &queue).unwrap();
        self.frame();
    }

    fn states(&mut self, count: u32) -> Vec<f32> {
        let buffer = self.p().states().clone();
        let size = u64::from(count) * 96;
        let staging = self.g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.g.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &staging, 0, size);
        self.g.queue.submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.g
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU finished");
        let bytes = staging.slice(..).get_mapped_range().to_vec();
        bytemuck::pod_collect_to_vec(&bytes)
    }

    /// The view's picture, one `[r, g, b, a]` per pixel.
    fn picture(&self) -> Vec<[f32; 4]> {
        let texture = self.renderer.output(self.view);
        let row = (SIZE * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture readback"),
            size: u64::from(row * SIZE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.g.device.create_command_encoder(&Default::default());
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
        self.g.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.g
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU finished");
        let mapped = buffer.slice(..).get_mapped_range();
        mapped
            .chunks_exact(row as usize)
            .flat_map(|line| line[..(SIZE * 8) as usize].as_chunks::<8>().0)
            .map(|p| {
                [0, 1, 2, 3].map(|i| half_to_f32(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]])))
            })
            .collect()
    }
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

fn ulps(a: f32, b: f32) -> u32 {
    let key = |v: f32| {
        let bits = v.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

/// Compares two state readbacks within `tolerance` ULPs (or 1e-5 near zero)
/// and returns the worst difference seen in ULPs outside that floor.
fn compare(gpu: &[f32], cpu: &[f32], tolerance: u32, what: &str) -> u32 {
    assert_eq!(gpu.len(), cpu.len(), "{what}");
    let mut worst = 0;
    for (k, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        if g.to_bits() == c.to_bits() || g == c || (tolerance > 0 && (g - c).abs() <= 1.0e-5) {
            continue;
        }
        let diff = ulps(*g, *c);
        assert!(
            diff <= tolerance,
            "{what}: slot {} float {}: gpu {g:e} cpu {c:e}, {diff} ulps",
            k / 24,
            k % 24
        );
        worst = worst.max(diff);
    }
    worst
}

/// The GPU path and the forced CPU path, on the same kind of device.
fn pair(options: impl Fn() -> RigOptions) -> Option<(Rig, Rig)> {
    let on_gpu = Rig::new(gpu(Device::Full)?, options());
    let mut cpu = options();
    cpu.cpu.force = true;
    let on_cpu = Rig::new(gpu(Device::Full)?, cpu);
    Some((on_gpu, on_cpu))
}

// ----- Game recipes: indexing and trajectories -----

const RAMP: &str = "
fn ramp_update(i: SbInstance, local: u32, slot: u32) {
    let age = i.time.x;
    let place = mat4x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(age * 0.5 + f32(local), f32(slot), i.motion.w, 1.0));
    sb_write(slot, i.transform * place, vec4(i.time.y, f32(local), age * 4.0, 1.0),
        vec4(i.params[0].x, i.params[1].w, f32(slot), 0.0));
}";

fn ramp_cpu(s: &mut CpuSlots<'_>, i: &SbInstance, local: u32, slot: u32) {
    let age = i.time[0];
    let place = Mat4::from_translation(Vec3::new(
        age * 0.5 + local as f32,
        slot as f32,
        i.motion[3],
    ));
    s.write(
        slot,
        Mat4::from_cols_array_2d(&i.transform) * place,
        Vec4::new(i.time[1], local as f32, age * 4.0, 1.0),
        Vec4::new(i.params[0][0], i.params[1][3], slot as f32, 0.0),
    );
}

const FLY: &str = "
fn fly_update(i: SbInstance, local: u32, slot: u32) {
    let n = f32(local);
    let p0 = vec3(n * 0.25, 4.0 + f32(local % 3u), -n * 0.5);
    let v0 = vec3(1.0 + f32(local % 4u) * 0.5, 2.0 + f32(local % 5u), f32(local % 2u) - 0.5);
    let drag = 0.25 + f32(local % 5u) * 0.25;
    let restitution = 0.25 + f32(local % 3u) * 0.125;
    let ground = select(SB_NO_GROUND, i.motion.w, i.time.z > 0.0);
    let f = sb_flight(p0, v0, drag, restitution, ground, i.time.x);
    sb_write(slot, mat4x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(f.p, 1.0)), vec4(f.landed, 0.0, 0.0, 1.0), vec4(sb_view_right(), 1.0));
}";

fn fly_cpu(s: &mut CpuSlots<'_>, i: &SbInstance, local: u32, slot: u32) {
    let n = local as f32;
    let p0 = Vec3::new(n * 0.25, 4.0 + (local % 3) as f32, -n * 0.5);
    let v0 = Vec3::new(
        1.0 + (local % 4) as f32 * 0.5,
        2.0 + (local % 5) as f32,
        (local % 2) as f32 - 0.5,
    );
    let ground = if i.time[2] > 0.0 {
        i.motion[3]
    } else {
        reference::NO_GROUND
    };
    let f = reference::flight(
        p0,
        v0,
        0.25 + (local % 5) as f32 * 0.25,
        0.25 + (local % 3) as f32 * 0.125,
        ground,
        i.time[0],
    );
    let right = s.view_right();
    s.write(
        slot,
        Mat4::from_translation(f.p),
        Vec4::new(f.landed, 0.0, 0.0, 1.0),
        right.extend(1.0),
    );
}

#[test]
fn game_recipes_give_the_gpus_states_including_after_a_seek() {
    let Some((mut on_gpu, mut on_cpu)) = pair(RigOptions::default) else {
        return;
    };
    let run = |rig: &mut Rig| {
        rig.camera.view = Mat4::look_to_rh(Vec3::ZERO, Vec3::new(1.0, 0.0, -1.0), Vec3::Y);
        rig.camera.projection = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
        let particles = rig.p();
        let mut ramp = Layout::default();
        ramp.add("ramp", 5);
        let ramp_program = particles
            .add_program(&ramp, &[recipe("ramp", RAMP)])
            .unwrap();
        particles
            .set_cpu_recipe(ramp_program, "ramp", ramp_cpu)
            .unwrap();
        let mut fly = Layout::default();
        fly.add("fly", 24);
        let fly_program = particles.add_program(&fly, &[recipe("fly", FLY)]).unwrap();
        particles
            .set_cpu_recipe(fly_program, "fly", fly_cpu)
            .unwrap();
        let mut seen = Vec::new();
        for age in [0.0f32, 0.25, 1.0, 2.5, 9.0, 1.0, 0.0] {
            let mut a = SbInstance::placed(Mat4::from_translation(Vec3::X), 0, 5);
            a.time = [age, 3.0, 0.0, 0.0];
            a.params = [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0]];
            // Uses 3 of the layout's 5 slots.
            let mut b = a;
            b.slots = [5, 3, 0, 0];
            let fly = |first: u32, flag: f32| SbInstance {
                time: [age, 0.0, flag, 0.0],
                motion: [0.0, 0.0, 0.0, 0.5],
                ..SbInstance::placed(Mat4::IDENTITY, first, 24)
            };
            let queue = rig.g.queue.clone();
            rig.p()
                .queue_instances(&queue, ramp_program, &[a, b])
                .unwrap();
            rig.p()
                .queue_instances(&queue, fly_program, &[fly(10, 1.0), fly(34, 0.0)])
                .unwrap();
            rig.frame();
            seen.push(rig.states(58));
        }
        seen
    };
    let gpu_states = run(&mut on_gpu);
    let cpu_states = run(&mut on_cpu);
    let mut worst = 0;
    for (n, (g, c)) in gpu_states.iter().zip(&cpu_states).enumerate() {
        // Ramp states are exact dyadic arithmetic.
        compare(&g[..10 * 24], &c[..10 * 24], 0, &format!("ramp, frame {n}"));
        // Flights go through exp and log: the tolerance of the trajectory test.
        for slot in 10..58 {
            let (g, c) = (&g[slot * 24..][..24], &c[slot * 24..][..24]);
            let p = |s: &[f32]| Vec3::new(s[12], s[13], s[14]);
            assert!(
                (p(g) - p(c)).length() <= 2e-3 * (1.0 + p(c).length()),
                "frame {n} slot {slot}: {} vs {}",
                p(g),
                p(c)
            );
            worst = worst.max(ulps(g[13], c[13]).min(1 << 16));
            assert!(
                (g[16] - c[16]).abs() <= 2e-3 * (1.0 + c[16].abs()),
                "frame {n} slot {slot} landed {} vs {}",
                g[16],
                c[16]
            );
            assert!(
                (Vec3::new(g[20], g[21], g[22]) - Vec3::new(c[20], c[21], c[22])).length() < 1e-5,
                "camera axes"
            );
        }
    }
    eprintln!("game recipes: flight heights differ by at most {worst} ulps");
    assert_eq!(cpu_states[0], cpu_states[6], "seeking back replays");
    let stats = on_cpu.p().cpu_stats().unwrap();
    assert_eq!((stats.asked_slots, stats.live_slots), (56, 56));
    assert!(on_cpu.p().skipped_programs().is_empty());
}

// ----- One-shot -----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shot {
    Short,
    Long,
}
impl Kind for Shot {
    fn duration(self) -> f32 {
        match self {
            Shot::Short => 1.0,
            Shot::Long => 4.0,
        }
    }
    fn id(self) -> u32 {
        self as u32 + 1
    }
    fn rank(self, burst: &Burst<Self>) -> (u8, f32, f32) {
        (self as u8, burst.scale, 1.0 - burst.age / self.duration())
    }
}

#[test]
fn bursts_give_the_gpus_states_as_the_pool_changes() {
    let Some((mut on_gpu, mut on_cpu)) = pair(RigOptions::default) else {
        return;
    };
    let run = |rig: &mut Rig| {
        let mut layout = Layout::default();
        layout.add("ramp", 3);
        let program = rig
            .p()
            .add_program(&layout, &[recipe("ramp", RAMP)])
            .unwrap();
        rig.p().set_cpu_recipe(program, "ramp", ramp_cpu).unwrap();
        let mut bursts = Bursts::new(4);
        bursts.set_programs(Shot::Short, &[program]);
        bursts.set_programs(Shot::Long, &[program]);
        for (n, kind) in [Shot::Short, Shot::Long, Shot::Short]
            .into_iter()
            .enumerate()
        {
            let mut burst = Burst::new(kind, Vec3::new(n as f32, 1.0, -2.0));
            burst.scale = 2.0;
            burst.ground = Some(-3.0);
            burst.params = [[n as f32; 4]; 2];
            bursts.spawn(burst).unwrap();
        }
        let mut seen = Vec::new();
        for dt in [0.0f32, 0.5, 0.75] {
            bursts.advance(dt).unwrap();
            let queue = rig.g.queue.clone();
            bursts.upload(rig.p(), &queue).unwrap();
            rig.frame();
            seen.push(rig.states(12));
        }
        seen
    };
    assert_eq!(run(&mut on_gpu), run(&mut on_cpu));
}

// ----- Continuous -----

/// Wind and ground, as WGSL and as the CPU's hooks. The values are small
/// dyadic numbers.
struct Field;
impl CpuHooks for Field {
    fn wind(&self, p: Vec3, t: f32) -> Vec3 {
        Vec3::new(0.5 + t * 0.25, 0.0, p.x * 0.125)
    }
    fn ground(&self, xz: Vec2) -> f32 {
        0.5 + xz.x * 0.25
    }
}
fn field_hooks() -> ParticleHooks {
    ParticleHooks {
        wind: Some(
            "fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return vec3<f32>(0.5 + t * 0.25, 0.0, p.x * 0.125); }"
                .into(),
        ),
        ground: Some("fn sb_ground(xz: vec2<f32>) -> f32 { return 0.5 + xz.x * 0.25; }".into()),
    }
}

/// Everything at once: eight keys, a cone, drag, wind, acceleration, ground.
fn rich(mode: Mode, shape: Shape, ground_hit: GroundHit, seed: u32) -> EmitterDesc {
    let key = |k: usize| k as f32 / 7.0;
    EmitterDesc {
        mode,
        shape,
        rate: match mode {
            Mode::Looping => Rate::Constant(32.0),
            Mode::Simulated => Rate::Keys {
                keys: vec![(0.0, 16.0), (1.0, 64.0), (2.0, 8.0)],
                period: Some(3.0),
            },
        },
        lifetime: [0.75, 1.75],
        velocity: Vec3::new(0.3, 2.0, -0.4),
        spread: 0.6,
        drag: 0.7,
        acceleration: Vec3::new(0.0, -9.8, 0.0),
        ground_hit,
        snap_to_ground: Some(0.3),
        ground: Some(0.1),
        size: OverLife((0..8).map(|k| (key(k), 0.2 + 0.3 * key(k))).collect()),
        color: OverLife(
            (0..8)
                .map(|k| {
                    (
                        key(k),
                        Vec4::new(key(k), 0.5, 1.0 - key(k), 0.9 - key(k) * 0.8),
                    )
                })
                .collect(),
        ),
        budget: 96,
        kind: 17,
        seed,
    }
}

#[test]
fn emitters_give_the_gpus_states_with_seeks_resets_and_reused_slots() {
    let options = || RigOptions {
        particle_hooks: field_hooks(),
        ..RigOptions::default()
    };
    let Some((mut on_gpu, mut on_cpu)) = pair(options) else {
        return;
    };
    on_cpu.p().set_cpu_hooks(Rc::new(Field));
    let run = |rig: &mut Rig| {
        let program = rig.program("dust", 96);
        let settle = GroundHit::Settle {
            friction: 2.0,
            fade: Some(0.5),
        };
        let looping = rig.add(
            program,
            rich(
                Mode::Looping,
                Shape::Disc { radius: 2.0 },
                GroundHit::Kill,
                1,
            ),
            Vec3::new(0.0, 1.5, 0.0),
        );
        rig.add(
            program,
            rich(Mode::Simulated, Shape::Line { length: 3.0 }, settle, 2),
            Vec3::new(1.0, 1.5, 0.0),
        );
        rig.add(
            program,
            rich(
                Mode::Simulated,
                Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                GroundHit::Keep,
                3,
            ),
            Vec3::new(-1.0, 2.0, 0.0),
        );
        let mut seen = Vec::new();
        let mut time = 0.0;
        for frame in 0..24 {
            let dt = if frame % 7 == 3 { 0.0 } else { 0.125 };
            time += dt;
            match frame {
                // A backward seek (looping emitters follow the clock).
                10 => time -= 0.75,
                14 => rig.emitters.reset(),
                18 => {
                    let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
                    assert!(rig.emitters.remove(particles, looping));
                    rig.add(
                        program,
                        rich(Mode::Simulated, Shape::Point, GroundHit::Kill, 4),
                        Vec3::new(0.5, 3.0, 0.0),
                    );
                }
                _ => {}
            }
            rig.step(time, dt);
            seen.push(rig.states(320));
        }
        seen
    };
    let gpu_states = run(&mut on_gpu);
    let cpu_states = run(&mut on_cpu);
    let mut worst = 0;
    let mut shown = 0;
    for (n, (g, c)) in gpu_states.iter().zip(&cpu_states).enumerate() {
        worst = worst.max(compare(g, c, 32, &format!("frame {n}")));
        shown += c.as_chunks::<24>().0.iter().filter(|s| s[19] > 0.0).count();
    }
    assert!(shown > 1000, "{shown} particles compared");
    eprintln!("continuous: {shown} shown particles, worst difference {worst} ulps");
}

// ----- Pictures -----

/// A camera a few metres back from the emitters.
fn look(rig: &mut Rig) {
    rig.camera = ViewCamera {
        view: Mat4::look_at_rh(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 1.5, 0.0), Vec3::Y),
        projection: Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1),
        eye: Vec3::new(0.0, 2.0, 6.0),
    };
}

/// An opaque floor behind the particles' feet, so soft draws have a surface.
const SOLID: &str = "
fn solid_update(i: SbInstance, local: u32, slot: u32) {
    sb_write(slot, i.transform, vec4(0.2, 0.3, 0.4, 1.0), vec4(0.0));
}";

fn solid_cpu(s: &mut CpuSlots<'_>, i: &SbInstance, _local: u32, slot: u32) {
    s.write(
        slot,
        Mat4::from_cols_array_2d(&i.transform),
        Vec4::new(0.2, 0.3, 0.4, 1.0),
        Vec4::ZERO,
    );
}

/// The game's own draw: a horizontal square, reading by index through the
/// loaders both flavours have.
fn floor_draw() -> (DrawRecipe, &'static [wgpu::VertexAttribute]) {
    const ATTRIBUTES: &[wgpu::VertexAttribute] = &wgpu::vertex_attr_array![0 => Float32x2];
    let wgsl = "
struct FloorOut { @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32> };
@vertex fn vs_floor(@location(0) c: vec2<f32>, @builtin(instance_index) i: u32) -> FloorOut {
    var o: FloorOut;
    let s = sb_load_particle(sb_draw_slot(i));
    let size = sb_load_instance(i / SB_DRAW_SLOTS).params[0].x;
    let world = s.transform[3].xyz + vec3<f32>(c.x, 0.0, c.y) * size;
    o.clip = sb_frame.view_projection * vec4<f32>(world, 1.0);
    o.color = s.color;
    return o;
}
@fragment fn fs_floor(v: FloorOut) -> @location(0) vec4<f32> { return v.color; }
";
    let layout = wgpu::VertexBufferLayout {
        array_stride: 8,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ATTRIBUTES,
    };
    let mut draw = DrawRecipe::new(
        "floor",
        vec![layout],
        wgsl,
        Blend::Opaque,
        Stage::Opaque,
        0..1,
    );
    draw.cull = None;
    (draw, ATTRIBUTES)
}

fn quad(device: &wgpu::Device) -> Mesh {
    let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let init = |usage, contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    Mesh {
        vertices: init(wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&corners)),
        indices: Some((
            init(wgpu::BufferUsages::INDEX, bytemuck::cast_slice(&indices)),
            wgpu::IndexFormat::Uint16,
        )),
        count: 6,
    }
}

/// An opaque floor and one still cloud of each blend mode over it, the
/// blended ones soft when `soft`.
fn picture_of(rig: &mut Rig, soft: bool, frames: u32) -> Vec<[f32; 4]> {
    look(rig);
    let mut layout = Layout::default();
    layout.add("solid", 1);
    let floor = rig
        .p()
        .add_program(&layout, &[recipe("solid", SOLID)])
        .unwrap();
    rig.p().set_cpu_recipe(floor, "solid", solid_cpu).unwrap();
    let mesh = quad(&rig.g.device);
    rig.p().add_draw(floor, floor_draw().0, mesh).unwrap();
    let slot = rig.p().allocate_slots(1).unwrap().start;

    for (n, blend) in [Blend::Alpha, Blend::Additive, Blend::Smoke]
        .into_iter()
        .enumerate()
    {
        let name = ["veil", "glow", "haze"][n];
        let program = rig.program(name, 32);
        let (mut draw, mesh) = billboard(&rig.g.device, name, blend, Stage::Transparent, true, 32);
        if soft {
            draw.soft = Some(Soft { fade: 1.0 });
        }
        rig.p().add_draw(program, draw, mesh).unwrap();
        let mut desc = rich(
            Mode::Looping,
            Shape::Disc { radius: 0.8 },
            GroundHit::Keep,
            11 + n as u32,
        );
        desc.drag = 0.0;
        desc.spread = 0.3;
        desc.acceleration = Vec3::ZERO;
        desc.velocity = Vec3::new(0.0, 0.5, 0.0);
        desc.size = OverLife::constant(0.7);
        desc.budget = 32;
        desc.kind = starboard_render::wgsl::SB_PARTICLE;
        rig.add(program, desc, Vec3::new(n as f32 * 1.4 - 1.4, 0.6, 0.0));
    }
    let smoke = rig.p().smoke_resolve();
    rig.renderer.set_post(rig.view, vec![Box::new(smoke)]);
    for frame in 0..frames {
        let mut floor_instance = SbInstance::placed(Mat4::from_translation(Vec3::Y * 0.6), slot, 1);
        floor_instance.params[0][0] = 3.0;
        let queue = rig.g.queue.clone();
        rig.p()
            .queue_instances(&queue, floor, &[floor_instance])
            .unwrap();
        rig.step(3.0 + frame as f32 * 0.01, 0.01);
    }
    rig.picture()
}

fn assert_same_picture(a: &[[f32; 4]], b: &[[f32; 4]], what: &str) {
    let mut lit = 0;
    let mut off = 0;
    for (x, y) in a.iter().zip(b) {
        let diff = (0..4).map(|c| (x[c] - y[c]).abs()).fold(0.0, f32::max);
        if diff > 0.01 {
            off += 1;
        }
        lit += usize::from(x[0] + x[1] + x[2] > 0.01);
    }
    assert!(lit > 400, "{what}: only {lit} pixels drawn");
    assert!(off <= 4, "{what}: {off} pixels differ");
}

#[test]
fn every_blend_mode_hard_and_soft_looks_the_same_from_both_paths() {
    for soft in [false, true] {
        let options = || RigOptions {
            store_depth: true,
            ..RigOptions::default()
        };
        let Some((mut on_gpu, mut on_cpu)) = pair(options) else {
            return;
        };
        let want = picture_of(&mut on_gpu, soft, 2);
        let got = picture_of(&mut on_cpu, soft, 2);
        assert_same_picture(&want, &got, &format!("soft {soft}"));
    }
}

/// A device with WebGL2's limits takes the CPU path by itself, and nothing on
/// it asks for storage or compute (the device would refuse).
#[test]
fn a_device_without_compute_takes_the_cpu_path_and_creates_no_storage() {
    let Some(g) = gpu(Device::Downlevel) else {
        return;
    };
    let device = g.device.clone();
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut rig = Rig::new(
        g,
        RigOptions {
            store_depth: true,
            ..RigOptions::default()
        },
    );
    assert!(rig.p().is_cpu());
    assert!(rig.emitters.cpu_standard_recipe().is_some());
    let usage = rig.p().states().usage() | rig.emitters.emitter_buffer().usage();
    assert!(!(usage | rig.emitters.motion_buffer().usage()).contains(wgpu::BufferUsages::STORAGE));
    let picture = picture_of(&mut rig, true, 3);
    assert!(picture.iter().filter(|p| p[2] > 0.01).count() > 400);
    assert!(rig.p().skipped_programs().is_empty());
    if let Some(error) = pollster::block_on(device.pop_error_scope()) {
        panic!("{error}");
    }
}

#[test]
fn the_gl_backend_draws_what_the_default_backend_does() {
    let _turn = gl_turn();
    let (Some(full), Some(gl)) = (gpu(Device::Full), gpu(Device::Gl)) else {
        return;
    };
    drop((full, gl));
    for soft in [false, true] {
        let options = || RigOptions {
            store_depth: true,
            ..forced()
        };
        let mut a = Rig::new(gpu(Device::Full).unwrap(), options());
        let mut b = Rig::new(gpu(Device::Gl).unwrap(), options());
        let device = b.g.device.clone();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let want = picture_of(&mut a, soft, 2);
        let got = picture_of(&mut b, soft, 2);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            panic!("{error}");
        }
        assert_same_picture(&want, &got, &format!("GL, soft {soft}"));
    }
}

// ----- A game's own resources in its draws -----

/// Group 2 as a game may declare it: two uniform blocks (one of 656 bytes),
/// an `R32Float` height map read with `textureLoad` and a filtered texture
/// sampled in the vertex stage; `sb_wind` reads them in the draws too.
fn game_slots() -> ParticleSlots {
    let stages = wgpu::ShaderStages::all();
    let uniform = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let texture = |binding, filterable| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    ParticleSlots {
        entries: vec![
            uniform(0),
            uniform(1),
            texture(2, false),
            texture(3, true),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: stages,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
        wgsl: "
struct Air { offsets: array<vec4<f32>, 41> };
struct Tint { color: vec4<f32> };
@group(2) @binding(0) var<uniform> air: Air;
@group(2) @binding(1) var<uniform> tint: Tint;
@group(2) @binding(2) var heights: texture_2d<f32>;
@group(2) @binding(3) var shades: texture_2d<f32>;
@group(2) @binding(4) var shade_sampler: sampler;
"
        .into(),
        modules: Vec::new(),
    }
}

fn game_hooks() -> ParticleHooks {
    ParticleHooks {
        wind: Some(
            "fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return air.offsets[40].xyz; }".into(),
        ),
        ground: None,
    }
}

const GAME_DRAW: &str = "
struct GameOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec4<f32>, @location(1) world: vec3<f32> };
@vertex fn vs_game(@location(0) c: vec2<f32>, @builtin(instance_index) i: u32) -> GameOut {
    var o: GameOut;
    let s = sb_draw_state(i);
    if !sb_draw_valid(i) { o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); return o; }
    let slot = sb_draw_slot(i);
    let height = textureLoad(heights, vec2<i32>(i32(slot % 4u), 0), 0).r;
    let shade = textureSampleLevel(shades, shade_sampler, vec2<f32>(0.5, 0.5), 0.0);
    let base = s.transform[3].xyz + sb_wind(s.transform[3].xyz, 0.0) + vec3<f32>(f32(slot % 4u) - 1.5, height, 0.0);
    let world = base + (sb_view_right() * c.x + sb_view_up() * c.y) * 0.7;
    o.clip = sb_frame.view_projection * vec4<f32>(world, 1.0);
    o.color = vec4<f32>(shade.rgb * tint.color.rgb, 1.0);
    o.world = world;
    return o;
}
@fragment fn fs_game(v: GameOut) -> @location(0) vec4<f32> {
    let lit = sb_light(v.color.rgb, sb_view_forward(), v.world, SB_PARTICLE);
    return vec4<f32>(sb_fog(lit + 0.2, v.world, SB_PARTICLE), sb_soft(v.clip));
}
";

fn game_draw(soft: bool) -> DrawRecipe {
    let mut draw = DrawRecipe::new(
        "game",
        floor_draw().0.vertex_layouts,
        &if soft {
            GAME_DRAW.to_owned()
        } else {
            GAME_DRAW.replace("sb_soft(v.clip)", "1.0")
        },
        Blend::Alpha,
        Stage::Transparent,
        0..4,
    );
    draw.soft = soft.then_some(Soft { fade: 0.5 });
    draw
}

fn game_picture(mut rig: Rig, soft: bool) -> Vec<[f32; 4]> {
    look(&mut rig);
    let device = rig.g.device.clone();
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let buffer = |floats: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(floats),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let mut offsets = [0.0f32; 41 * 4];
    offsets[160..163].copy_from_slice(&[0.25, 0.5, 0.0]);
    let air = buffer(&offsets);
    assert_eq!(air.size(), 656);
    let tint = buffer(&[1.0, 0.5, 0.25, 1.0]);
    let image = |format, bytes: &[u8], width| {
        device
            .create_texture_with_data(
                &rig.g.queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytes,
            )
            .create_view(&Default::default())
    };
    let heights = image(
        wgpu::TextureFormat::R32Float,
        bytemuck::cast_slice(&[0.0f32, 0.5, 1.0, 1.5]),
        4,
    );
    let shades = image(wgpu::TextureFormat::Rgba8Unorm, &[200, 200, 200, 255], 1);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    rig.p()
        .set_slots(&[
            entry(0, air.as_entire_binding()),
            entry(1, tint.as_entire_binding()),
            entry(2, wgpu::BindingResource::TextureView(&heights)),
            entry(3, wgpu::BindingResource::TextureView(&shades)),
            entry(4, wgpu::BindingResource::Sampler(&sampler)),
        ])
        .unwrap();
    let mut layout = Layout::default();
    layout.add("solid", 4);
    let program = rig
        .p()
        .add_program(&layout, &[recipe("solid", SOLID)])
        .unwrap();
    rig.p().set_cpu_recipe(program, "solid", solid_cpu).unwrap();
    let mesh = quad(&device);
    rig.p().add_draw(program, game_draw(soft), mesh).unwrap();
    let instance = SbInstance::placed(Mat4::from_translation(Vec3::Y * 0.5), 0, 4);
    let queue = rig.g.queue.clone();
    rig.p()
        .queue_instances(&queue, program, &[instance])
        .unwrap();
    rig.frame();
    let picture = rig.picture();
    if let Some(error) = pollster::block_on(device.pop_error_scope()) {
        panic!("{error}");
    }
    picture
}

#[test]
fn a_games_own_resources_and_hooks_work_in_its_draws_on_every_path() {
    let _turn = gl_turn();
    let options = |cpu: CpuConfig| RigOptions {
        cpu,
        slots: game_slots(),
        particle_hooks: game_hooks(),
        ..RigOptions::default()
    };
    for (kind, cpu) in [
        (Device::Full, CpuConfig::forced()),
        (Device::Downlevel, CpuConfig::default()),
        (Device::Gl, CpuConfig::default()),
    ] {
        for soft in [false, true] {
            let Some(g) = gpu(Device::Full) else { return };
            let want = game_picture(Rig::new(g, options(CpuConfig::default())), soft);
            let Some(g) = gpu(kind) else { continue };
            let got = game_picture(Rig::new(g, options(cpu)), soft);
            assert_same_picture(&want, &got, &format!("{kind:?}, soft {soft}"));
        }
    }
}

// ----- Skipping and the budget -----

#[test]
fn a_program_without_a_cpu_recipe_is_skipped_and_reported() {
    let Some(g) = gpu(Device::Full) else { return };
    let mut rig = Rig::new(g, forced());
    let mut layout = Layout::default();
    layout.add("ramp", 2);
    layout.add("solid", 1);
    let program = rig
        .p()
        .add_program(&layout, &[recipe("ramp", RAMP), recipe("solid", SOLID)])
        .unwrap();
    rig.p().set_cpu_recipe(program, "ramp", ramp_cpu).unwrap();
    assert!(rig.p().set_cpu_recipe(program, "none", ramp_cpu).is_err());
    let instance = SbInstance::placed(Mat4::IDENTITY, 0, 3);
    let queue = rig.g.queue.clone();
    for _ in 0..2 {
        rig.p()
            .queue_instances(&queue, program, &[instance])
            .unwrap();
        rig.frame();
    }
    assert_eq!(rig.p().skipped_programs(), [program]);
    assert!(rig.states(3).iter().all(|v| *v == 0.0), "nothing ran");
    // With the recipe it runs, and is no longer listed.
    rig.p().set_cpu_recipe(program, "solid", solid_cpu).unwrap();
    rig.p()
        .queue_instances(&queue, program, &[instance])
        .unwrap();
    rig.frame();
    assert!(rig.p().skipped_programs().is_empty());
    assert_eq!(rig.states(3)[2 * 24 + 19], 1.0);
}

#[test]
fn the_budget_thins_by_priority_and_never_fails_an_emitter() {
    let Some(g) = gpu(Device::Full) else { return };
    let mut options = forced();
    options.config = Config::new(4096);
    options.cpu.max_live_slots = 600;
    let mut rig = Rig::new(g, options);
    let program = rig.program("snow", 512);
    let mut desc = rich(Mode::Looping, Shape::Point, GroundHit::Keep, 5);
    desc.rate = Rate::Constant(512.0);
    desc.lifetime = [1.0, 1.0];
    desc.budget = 400;
    let sky = rig.add(program, desc.clone(), Vec3::Y);
    let drift = rig.add(program, desc.clone(), Vec3::Y * 2.0);
    let near = rig.add(program, desc, Vec3::Y * 3.0);
    assert!(rig.emitters.set_cpu_budget(sky, CpuBudget::priority(-1)));
    assert!(rig.emitters.set_cpu_budget(near, CpuBudget::priority(1)));
    let alive = |rig: &mut Rig, id: EmitterId| {
        let range = rig.emitters.slots(id).unwrap();
        let states = rig.states(range.end);
        range
            .filter(|slot| states[*slot as usize * 24 + 19] != 0.0)
            .count()
    };
    rig.step(5.0, 0.0);
    let stats = rig.p().cpu_stats().unwrap();
    assert_eq!((stats.asked_slots, stats.live_slots), (1200, 600));
    assert_eq!(alive(&mut rig, sky), 0);
    assert!((195..=200).contains(&alive(&mut rig, drift)));
    assert!(alive(&mut rig, near) > 390);
    // Upload: whole rows of 256 slots, and the instances. The dropped
    // emitter (the first 400 slots) is not written.
    assert_eq!(stats.upload_bytes, 4 * 256 * 96 + 3 * 144);
    // More room, and everyone is back; a scale thins on its own.
    rig.p().set_cpu_max_live_slots(4096);
    assert!(rig.emitters.set_cpu_budget(
        sky,
        CpuBudget {
            priority: -1,
            scale: 0.25
        }
    ));
    rig.step(5.0, 0.0);
    assert_eq!(rig.p().cpu_stats().unwrap().live_slots, 900);
    assert!((95..=100).contains(&alive(&mut rig, sky)));
    assert!(alive(&mut rig, drift) > 390);
}

#[test]
fn frames_past_the_first_few_allocate_no_more() {
    let Some(g) = gpu(Device::Full) else { return };
    let mut options = forced();
    options.config = Config::new(4096);
    // Over budget, so instances are dropped and thinned every frame.
    options.cpu.max_live_slots = 600;
    let mut rig = Rig::new(g, options);
    let program = rig.program("snow", 512);
    let mut desc = rich(Mode::Looping, Shape::Point, GroundHit::Keep, 5);
    desc.budget = 400;
    let ids: Vec<EmitterId> = (0..3)
        .map(|k| rig.add(program, desc.clone(), Vec3::Y * k as f32))
        .collect();
    assert!(rig.emitters.set_cpu_budget(ids[0], CpuBudget::priority(-1)));
    for frame in 0..4 {
        rig.step(5.0 + frame as f32 / 60.0, 1.0 / 60.0);
    }
    let room = rig.p().cpu_scratch_capacity().unwrap();
    for frame in 4..40 {
        rig.step(5.0 + frame as f32 / 60.0, 1.0 / 60.0);
    }
    assert_eq!(rig.p().cpu_scratch_capacity().unwrap(), room);
}

// ----- Timing (run by hand, release, on a quiet machine) -----

/// The CPU time of one frame's simulation and upload recording: the median of
/// 60 frames, in milliseconds, with the live slots and bytes uploaded.
fn time_frames(rig: &mut Rig, mut queue_frame: impl FnMut(&mut Rig, f32)) -> (f64, u64, u64) {
    let layout = rig
        .g
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
    let group = rig.g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    let mut times = Vec::new();
    for frame in 0..70 {
        let time = 3.0 + frame as f32 / 60.0;
        let start = std::time::Instant::now();
        queue_frame(rig, time);
        let mut encoder = rig.g.device.create_command_encoder(&Default::default());
        rig.p().encode_compute(&mut encoder, &group).unwrap();
        let took = start.elapsed().as_secs_f64() * 1e3;
        rig.g.queue.submit([encoder.finish()]);
        rig.g
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU finished");
        if frame >= 10 {
            times.push(took);
        }
    }
    times.sort_by(f64::total_cmp);
    let stats = rig.p().cpu_stats().unwrap();
    (times[times.len() / 2], stats.live_slots, stats.upload_bytes)
}

/// A thrown, bouncing particle per slot: about the dearest a burst recipe is.
fn thrown_cpu(s: &mut CpuSlots<'_>, i: &SbInstance, local: u32, slot: u32) {
    let n = local as f32;
    let transform = Mat4::from_cols_array_2d(&i.transform);
    let p0 = transform.w_axis.truncate();
    let v0 = transform.transform_vector3(Vec3::new(n.sin(), 2.0 + (local % 5) as f32, n.cos()));
    let f = reference::flight(p0, v0, 0.5, 0.4, i.motion[3], i.time[0]);
    s.write(
        slot,
        Mat4::from_translation(f.p),
        Vec4::new(1.0, 0.5, 0.2, 1.0),
        Vec4::new(f.landed, 0.0, 0.0, 0.0),
    );
}

#[test]
#[ignore = "timing: cargo test --release -p starboard-particles --all-features cpu_timing -- --ignored --nocapture"]
fn cpu_timing() {
    let options = |slots: u32| RigOptions {
        config: Config::new(slots),
        cpu: CpuConfig {
            force: true,
            max_live_slots: u32::MAX,
        },
        ..RigOptions::default()
    };
    for mode in [Mode::Looping, Mode::Simulated] {
        for count in [1_000u32, 5_000, 9_000, 14_336, 20_000] {
            let Some(g) = gpu(Device::Full) else { return };
            let mut rig = Rig::new(g, options(count));
            rig.p().set_cpu_hooks(Rc::new(Field));
            let program = rig.program("snow", 500);
            let mut left = count;
            while left > 0 {
                let budget = left.min(500);
                left -= budget;
                let mut desc = rich(mode, Shape::Disc { radius: 4.0 }, GroundHit::Keep, left);
                desc.budget = budget;
                desc.lifetime = [1.5, 1.5];
                desc.rate = Rate::Constant(budget as f32 / 1.5);
                rig.add(program, desc, Vec3::Y * 2.0);
            }
            let (ms, live, bytes) = time_frames(&mut rig, |rig, time| {
                rig.emitters.advance(time, 1.0 / 60.0);
                let queue = rig.g.queue.clone();
                let particles = rig.renderer.feature_mut::<Particles>(rig.id).unwrap();
                rig.emitters.upload(particles, &queue).unwrap();
            });
            eprintln!("emitters {mode:?} {count}: {ms:.3} ms, {live} live, {bytes} bytes/frame");
        }
    }
    // Bursts of two programs (58 and 601 slots), a pool of 128.
    for (live, budget) in [
        (3usize, u32::MAX),
        (24, u32::MAX),
        (128, u32::MAX),
        (128, 16_384),
    ] {
        let Some(g) = gpu(Device::Full) else { return };
        let mut rig = Rig::new(g, options(128 * (58 + 601)));
        rig.p().set_cpu_max_live_slots(budget);
        let mut programs = Vec::new();
        for slots in [58, 601] {
            let mut layout = Layout::default();
            layout.add("ramp", slots);
            let program = rig
                .p()
                .add_program(&layout, &[recipe("ramp", RAMP)])
                .unwrap();
            rig.p().set_cpu_recipe(program, "ramp", thrown_cpu).unwrap();
            programs.push(program);
        }
        let mut bursts = Bursts::new(128);
        bursts.set_programs(Shot::Long, &programs);
        for n in 0..live {
            let mut burst = Burst::new(Shot::Long, Vec3::new(n as f32, 1.0, 0.0));
            burst.ground = Some(0.0);
            burst.age = 1.5;
            bursts.spawn(burst).unwrap();
        }
        let (ms, ran, bytes) = time_frames(&mut rig, |rig, _| {
            let queue = rig.g.queue.clone();
            bursts.upload(rig.p(), &queue).unwrap();
        });
        eprintln!(
            "bursts {live} live of 128, budget {budget}: {ms:.3} ms, {ran} live slots, {bytes} bytes/frame"
        );
    }
}
