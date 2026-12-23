//! Headless GPU checks of the base through a real render core view:
//! compute programs, instance and state indexing, trajectories, hard-edged
//! depth-tested draws, fog through `sb_fog`, and smoke in the post chain.
//! Each test skips (with a note) when the machine has no adapter, so CI
//! without a GPU stays green.
use super::*;
use eframe::egui_wgpu;
use glam::{Mat4, Vec3};
use starboard_render::wgsl::{HookSource, Hooks};
use starboard_render::{
    DepthConvention, FeatureId, FrameInput, GameSlots, Output, Renderer, Stage, ViewCamera,
    ViewFrame, ViewId, ViewSettings,
};
use wgpu::util::DeviceExt as _;

pub(crate) struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    egui: egui_wgpu::Renderer,
}

/// A device with the default (WebGPU) limits, a hardware adapter if there
/// is one, else a software one.
pub(crate) fn gpu() -> Option<Gpu> {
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
                label: Some("particle tests"),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        {
            eprintln!("particle GPU tests on {}", adapter.get_info().name);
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
    eprintln!("no GPU adapter: skipping a particle GPU test");
    None
}

/// One core view with a [`Particles`] feature on it.
pub(crate) struct Rig {
    pub(crate) g: Gpu,
    renderer: Renderer,
    view: ViewId,
    id: FeatureId,
    frames: u64,
    pub(crate) camera: ViewCamera,
}

const SIZE: u32 = 64;

fn view_settings(store_depth: bool) -> ViewSettings {
    ViewSettings {
        output_format: wgpu::TextureFormat::Rgba16Float,
        output: Output::Texture,
        store_depth,
        ..Default::default()
    }
}

impl Rig {
    fn new(g: Gpu, settings: ViewSettings, hooks: Hooks, config: Config) -> Self {
        let mut g = g;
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
                hooks: &hooks,
            },
            config,
            ParticleSlots::default(),
            ParticleHooks::default(),
        )
        .unwrap();
        let id = renderer.add_feature(view, Box::new(particles), 0);
        Self {
            g,
            renderer,
            view,
            id,
            frames: 0,
            camera: ViewCamera {
                view: Mat4::IDENTITY,
                projection: Mat4::IDENTITY,
                eye: Vec3::ZERO,
            },
        }
    }

    pub(crate) fn plain(g: Gpu, config: Config) -> Self {
        Self::new(g, view_settings(false), Hooks::default(), config)
    }

    pub(crate) fn p(&mut self) -> &mut Particles {
        self.renderer.feature_mut::<Particles>(self.id).unwrap()
    }

    fn queue(&mut self, program: ProgramId, instances: &[SbInstance]) -> anyhow::Result<()> {
        let queue = self.g.queue.clone();
        self.p().queue_instances(&queue, program, instances)
    }

    /// Runs one frame of the view (compute, scene, post) and waits for it.
    pub(crate) fn frame(&mut self) {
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

    pub(crate) fn states(&mut self, first: u32, count: u32) -> Vec<f32> {
        floats(&self.state_bytes(first, count))
    }

    fn state_bytes(&mut self, first: u32, count: u32) -> Vec<u8> {
        let buffer = self.p().states().clone();
        read_buffer(
            &self.g,
            &buffer,
            u64::from(first) * STATE_BYTES,
            u64::from(count) * STATE_BYTES,
        )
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

pub(crate) fn recipe(name: &str, wgsl: &str) -> Recipe {
    Recipe {
        name: name.into(),
        wgsl: wgsl.into(),
    }
}

// ----- Indexing, instances, order -----

const RAMP: &str = "
fn ramp_update(i: SbInstance, local: u32, slot: u32) {
    let age = i.time.x;
    let place = mat4x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(age * 0.5 + f32(local), f32(slot), i.motion.w, 1.0));
    sb_write(slot, i.transform * place, vec4(i.time.y, f32(local), age * 4.0, 1.0),
        vec4(i.params[0].x, i.params[1].w, f32(slot), f32(SB_SLOTS_PER_INSTANCE)));
}";
const GONE: &str = "fn gone_update(i: SbInstance, local: u32, slot: u32) { sb_hide(slot); }";
const COPY: &str = "
fn copy_update(i: SbInstance, local: u32, slot: u32) {
    let source = u32(i.params[0].x);
    sb_write(slot, sb_particles[source].transform, sb_particles[source].color * 2.0, sb_particles[source].params);
}";

/// The state the RAMP and GONE recipes must write, in plain arithmetic.
/// Every value is a small dyadic rational, so the sums are exact whatever
/// order or fusing the GPU uses.
fn expected_ramp(instance: &SbInstance, local: u32) -> [f32; 24] {
    let age = instance.time[0];
    let slot = (instance.slots[0] + local) as f32;
    let mut out = [0.0f32; 24];
    if local < 3 {
        let t = Mat4::from_cols_array_2d(&instance.transform)
            * Mat4::from_translation(Vec3::new(
                age * 0.5 + local as f32,
                slot,
                instance.motion[3],
            ));
        out[..16].copy_from_slice(&t.to_cols_array());
        out[16..20].copy_from_slice(&[instance.time[1], local as f32, age * 4.0, 1.0]);
        out[20..24].copy_from_slice(&[instance.params[0][0], instance.params[1][3], slot, 5.0]);
    } else {
        out[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array());
    }
    out
}

fn ramp_instance(first: u32, used: u32, age: f32, kind: f32, shift: f32) -> SbInstance {
    SbInstance {
        transform: Mat4::from_translation(Vec3::new(shift, 0.25, -2.0)).to_cols_array_2d(),
        time: [age, kind, 0.0, 0.0],
        motion: [0.0, 0.0, 0.0, 0.5],
        slots: [first, used, 0, 0],
        params: [[3.0 + shift, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 7.0 + kind]],
    }
}

#[test]
fn slots_follow_the_instances_and_seeks_replay_exactly() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g, Config::new(512));
    let particles = rig.p();
    let mut layout = Layout::default();
    layout.add("ramp", 3);
    layout.add("gone", 2);
    let program = particles
        .add_program(&layout, &[recipe("ramp", RAMP), recipe("gone", GONE)])
        .unwrap();
    // The echo program reads what the first wrote, in the same frame.
    let mut echo_layout = Layout::default();
    echo_layout.add("copy", 1);
    let echo = particles
        .add_program(&echo_layout, &[recipe("copy", COPY)])
        .unwrap();
    let a = particles.allocate_slots(5).unwrap();
    let b = particles.allocate_slots(5).unwrap();
    let c = particles.allocate_slots(5).unwrap();
    let echo_slot = particles.allocate_slots(1).unwrap().start;
    assert_eq!((a.start, b.start, c.start), (0, 5, 10));

    let mut first_run: Option<Vec<u8>> = None;
    for age in [0.0f32, 0.25, 1.5, 0.75, 0.0] {
        let instances = [
            ramp_instance(a.start, 5, age, 1.0, 0.5),
            ramp_instance(b.start, 5, age * 2.0, 2.0, -1.0),
            // Uses 3 of the layout's 5 slots: the last two must stay untouched.
            ramp_instance(c.start, 3, age, 3.0, 2.0),
        ];
        rig.queue(program, &instances).unwrap();
        let mut echo_instance = SbInstance::placed(Mat4::IDENTITY, echo_slot, 1);
        echo_instance.params[0][0] = (a.start + 1) as f32;
        rig.queue(echo, &[echo_instance]).unwrap();
        rig.frame();
        let got = rig.states(0, 16);
        for (index, instance) in instances.iter().enumerate() {
            for local in 0..5u32 {
                let slot = instance.slots[0] + local;
                let range = slot as usize * 24..slot as usize * 24 + 24;
                if local >= instance.slots[1] {
                    // Not this instance's slot: nothing may have been written.
                    assert!(
                        got[range].iter().all(|&v| v == 0.0),
                        "instance {index} stomped slot {slot}"
                    );
                    continue;
                }
                let want = expected_ramp(instance, local);
                assert_eq!(
                    &got[range],
                    &want[..],
                    "age {age} instance {index} local {local}"
                );
            }
        }
        // The echo ran after the program and saw its writes (colour doubled).
        let echoed = rig.states(echo_slot, 1);
        let source = &got[(a.start as usize + 1) * 24..(a.start as usize + 2) * 24];
        assert_eq!(&echoed[..16], &source[..16]);
        let doubled: Vec<f32> = source[16..20].iter().map(|v| v * 2.0).collect();
        assert_eq!(&echoed[16..20], &doubled[..]);
        // Every state is a function of the age alone, however it was reached.
        let bytes = rig.state_bytes(0, 15);
        if age == 0.0 {
            match &first_run {
                None => first_run = Some(bytes),
                Some(first) => assert_eq!(
                    &bytes, first,
                    "seeking back to age 0 must replay the same bytes"
                ),
            }
        }
    }
}

#[test]
fn queue_rejects_bad_instances_and_frames_reset() {
    let Some(g) = gpu() else { return };
    let mut config = Config::new(64);
    config.max_instances = 4;
    config.max_dispatches = 2;
    let mut rig = Rig::plain(g, config);
    let mut layout = Layout::default();
    layout.add("ramp", 3);
    layout.add("gone", 2);
    let program = rig
        .p()
        .add_program(&layout, &[recipe("ramp", RAMP), recipe("gone", GONE)])
        .unwrap();
    let ok = ramp_instance(0, 5, 0.0, 1.0, 0.0);
    assert!(
        rig.queue(program, &[ramp_instance(60, 5, 0.0, 1.0, 0.0)])
            .is_err(),
        "past the buffer"
    );
    assert!(
        rig.queue(program, &[ramp_instance(0, 6, 0.0, 1.0, 0.0)])
            .is_err(),
        "more slots than the layout"
    );
    assert!(
        rig.queue(program, &[ramp_instance(0, 0, 0.0, 1.0, 0.0)])
            .is_err(),
        "no slots"
    );
    assert!(rig.queue(ProgramId(9), &[ok]).is_err(), "unknown program");
    assert!(
        rig.queue(program, &[ok; 5]).is_err(),
        "over the frame's instances"
    );
    rig.queue(program, &[ok; 2]).unwrap();
    rig.queue(program, &[ok; 2]).unwrap();
    assert!(
        rig.queue(program, &[ok]).is_err(),
        "over the frame's instances"
    );
    rig.frame();
    // A new frame starts empty.
    rig.queue(program, &[ok; 4]).unwrap();
    rig.frame();
    // Nothing queued: nothing recorded.
    rig.frame();
    // An empty queue call is a no-op.
    rig.queue(program, &[]).unwrap();
    assert!(
        rig.p()
            .add_program(
                &layout,
                &[
                    recipe("ramp", "fn ramp_update(i: SbInstance) {}"),
                    recipe("gone", GONE)
                ]
            )
            .is_err()
    );
}

// ----- Trajectories -----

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
        vec4(f.p, 1.0)), vec4(f.landed, 0.0, 0.0, 1.0), vec4(0.0));
}";

fn fly_inputs(local: u32) -> (Vec3, Vec3, f32, f32) {
    let n = local as f32;
    (
        Vec3::new(n * 0.25, 4.0 + (local % 3) as f32, -n * 0.5),
        Vec3::new(
            1.0 + (local % 4) as f32 * 0.5,
            2.0 + (local % 5) as f32,
            (local % 2) as f32 - 0.5,
        ),
        0.25 + (local % 5) as f32 * 0.25,
        0.25 + (local % 3) as f32 * 0.125,
    )
}

#[test]
fn trajectories_match_the_cpu_and_replay_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g, Config::new(256));
    let particles = rig.p();
    let mut layout = Layout::default();
    layout.add("fly", 24);
    let program = particles
        .add_program(&layout, &[recipe("fly", FLY)])
        .unwrap();
    let grounded = particles.allocate_slots(24).unwrap();
    let free = particles.allocate_slots(24).unwrap();
    let ground = 0.5f32;
    let ages = [0.0f32, 0.3, 1.0, 1.7, 2.5, 4.0, 9.0, 1.0, 0.3, 0.0];
    let mut by_age: Vec<(f32, Vec<u8>)> = Vec::new();
    let (mut compared, mut skipped, mut resting, mut bouncing) = (0, 0, 0, 0);
    for age in ages {
        let make = |first: u32, flag: f32| SbInstance {
            time: [age, 0.0, flag, 0.0],
            motion: [0.0, 0.0, 0.0, ground],
            ..SbInstance::placed(Mat4::IDENTITY, first, 24)
        };
        rig.queue(program, &[make(grounded.start, 1.0), make(free.start, 0.0)])
            .unwrap();
        rig.frame();
        let bytes = rig.state_bytes(0, 48);
        match by_age.iter().find(|(a, _)| *a == age) {
            Some((_, first)) => {
                assert_eq!(&bytes, first, "age {age} replayed differently after a seek")
            }
            None => by_age.push((age, bytes.clone())),
        }
        let got = floats(&bytes);
        for (first, is_grounded) in [(grounded.start, true), (free.start, false)] {
            for local in 0..24u32 {
                let (p0, v0, drag, restitution) = fly_inputs(local);
                let ground_arg = if is_grounded {
                    ground
                } else {
                    reference::NO_GROUND
                };
                let at = |t: f32| reference::flight(p0, v0, drag, restitution, ground_arg, t);
                // Skip ages within 10 ms of a switch between phases: the CPU's
                // `exp` and the GPU's may land on either side.
                let (before, after) = (at(age - 0.01), at(age + 0.01));
                if (before.landed >= 0.0) != (after.landed >= 0.0)
                    || (before.landed == -1.0) != (after.landed == -1.0)
                {
                    skipped += 1;
                    continue;
                }
                let want = at(age);
                let slot = (first + local) as usize;
                let p = Vec3::new(
                    got[slot * 24 + 12],
                    got[slot * 24 + 13],
                    got[slot * 24 + 14],
                );
                let landed = got[slot * 24 + 16];
                let tolerance = 2e-3 * (1.0 + want.p.length());
                assert!(
                    (p - want.p).length() <= tolerance,
                    "age {age} grounded {is_grounded} local {local}: gpu {p} cpu {}",
                    want.p
                );
                assert_eq!(
                    landed >= 0.0,
                    want.landed >= 0.0,
                    "age {age} local {local} landed {landed} vs {}",
                    want.landed
                );
                if want.landed >= 0.0 {
                    assert!(
                        (landed - want.landed).abs() <= 2e-3 * (1.0 + want.landed),
                        "age {age} local {local}"
                    );
                    assert_eq!(p.y, ground, "rest is exactly on the plane");
                    resting += 1;
                } else if is_grounded && want.p.y <= ground + 0.01 {
                    bouncing += 1;
                }
                assert!(!is_grounded || p.y >= ground, "never below the plane");
                compared += 1;
            }
        }
    }
    assert!(compared > 300, "compared {compared}, skipped {skipped}");
    assert!(resting > 20, "no particle came to rest ({resting})");
    let _ = bouncing;
}

// ----- Draws -----

const QUAD: &str = "
fn quad_update(i: SbInstance, local: u32, slot: u32) {
    var center = vec2(-0.5, 0.0); var z = 0.5; var color = vec4(1.0, 0.0, 0.0, 1.0);
    if local == 1u { z = 0.8; color = vec4(0.0, 0.0, 1.0, 0.5); }
    if local == 2u { center = vec2(0.5, 0.0); z = 0.3; color = vec4(0.0, 0.0, 1.0, 0.5); }
    sb_write(slot, mat4x4(vec4(0.4, 0.0, 0.0, 0.0), vec4(0.0, 0.4, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(center, z, 1.0)), color, vec4(0.0));
}";

const DRAW: &str = "
struct Vertex { @location(0) position: vec3<f32> };
struct Out { @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32>, @location(1) world: vec3<f32> };
@vertex fn vs_quad(v: Vertex, @builtin(instance_index) i: u32) -> Out {
    var o: Out; let s = sb_draw_state(i);
    if !sb_draw_valid(i) || s.color.a <= 0.0 { o.clip = vec4(2.0, 2.0, 2.0, 1.0); return o; }
    let world = s.transform * vec4(v.position, 1.0);
    o.clip = sb_frame.view_projection * world; o.color = s.color; o.world = world.xyz;
    return o;
}
@fragment fn fs_quad(v: Out) -> @location(0) vec4<f32> {
    return vec4(sb_fog(v.color.rgb, v.world, SB_PARTICLE), v.color.a);
}";

const SMOKE_DRAW: &str = "
struct Vertex { @location(0) position: vec3<f32> };
struct Out { @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32>, @location(1) world: vec3<f32> };
struct SmokeOut { @location(0) accumulation: vec4<f32>, @location(1) reveal: vec4<f32> };
@vertex fn vs_puff(v: Vertex, @builtin(instance_index) i: u32) -> Out {
    var o: Out; let s = sb_draw_state(i);
    let world = s.transform * vec4(v.position, 1.0);
    o.clip = sb_frame.view_projection * world; o.color = s.color; o.world = world.xyz;
    return o;
}
@fragment fn fs_puff(v: Out) -> SmokeOut {
    var o: SmokeOut;
    let color = sb_fog(v.color.rgb, v.world, SB_PARTICLE);
    o.accumulation = vec4(color * v.color.a, v.color.a);
    o.reveal = vec4(v.color.a);
    return o;
}";

const ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

fn quad_mesh(device: &wgpu::Device) -> Mesh {
    let vertices: [[f32; 3]; 4] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    Mesh {
        vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }),
        indices: Some((
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quad indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            wgpu::IndexFormat::Uint16,
        )),
        count: 6,
    }
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 12,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

fn pixel(picture: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
    picture[(y * SIZE + x) as usize]
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 0.01
}

#[test]
fn draws_are_hard_edged_depth_tested_and_fogged_through_sb_fog() {
    let Some(g) = gpu() else { return };
    // The game's own fog through the core's `sb_fog` hook: linear in
    // distance from the eye (the origin), fully green at 2 units.
    let hooks = Hooks {
        fog: Some(HookSource::Game(
            "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {
                 let f = clamp(length(world) / 2.0, 0.0, 1.0);
                 return mix(color, vec3(0.0, 1.0, 0.0), f);
             }"
            .into(),
        )),
        ..Hooks::default()
    };
    let mut rig = Rig::new(g, view_settings(false), hooks, Config::new(64));
    let mut layout = Layout::default();
    layout.add("quad", 3);
    let program = rig
        .p()
        .add_program(&layout, &[recipe("quad", QUAD)])
        .unwrap();
    // Opaque: the left quad. Additive: a blue one behind it and one in front on the right.
    let mesh = quad_mesh(&rig.g.device);
    rig.p()
        .add_draw(
            program,
            DrawRecipe::new(
                "quad",
                vec![vertex_layout()],
                DRAW,
                Blend::Opaque,
                Stage::Opaque,
                0..1,
            ),
            mesh,
        )
        .unwrap();
    let mut additive = DrawRecipe::new(
        "quad",
        vec![vertex_layout()],
        DRAW,
        Blend::Additive,
        Stage::Transparent,
        1..3,
    );
    additive.cull = None;
    let mesh = quad_mesh(&rig.g.device);
    rig.p().add_draw(program, additive, mesh).unwrap();
    rig.queue(program, &[SbInstance::placed(Mat4::IDENTITY, 0, 3)])
        .unwrap();
    rig.frame();
    let picture = rig.picture();

    // What `sb_fog` makes of each colour at each pixel.
    let fogged = |rgb: Vec3, px: u32, py: u32, z: f32| {
        let world = Vec3::new(
            (px as f32 + 0.5) / 32.0 - 1.0,
            1.0 - (py as f32 + 0.5) / 32.0,
            z,
        );
        let f = (world.length() / 2.0).clamp(0.0, 1.0);
        rgb.lerp(Vec3::new(0.0, 1.0, 0.0), f)
    };
    let (mut left, mut right, mut empty) = (0, 0, 0);
    for py in 0..SIZE {
        for px in 0..SIZE {
            let p = pixel(&picture, px, py);
            let red = fogged(Vec3::new(1.0, 0.0, 0.0), px, py, 0.5);
            let blue = fogged(Vec3::new(0.0, 0.0, 1.0), px, py, 0.3) * 0.5;
            let is_left = near(p[0], red.x) && near(p[1], red.y) && near(p[2], red.z);
            let is_right = near(p[0], blue.x) && near(p[1], blue.y) && near(p[2], blue.z);
            let is_empty = p[..3] == [0.0, 0.0, 0.0];
            // Hard edges: every pixel is the background or exactly a particle's colour.
            assert!(
                is_left || is_right || is_empty,
                "pixel ({px},{py}) = {p:?} is a blend; red {red} blue {blue}"
            );
            left += usize::from(is_left && !is_empty);
            right += usize::from(is_right && !is_empty);
            empty += usize::from(is_empty);
        }
    }
    // The opaque quad covers x in [-0.9, -0.1] and y in [-0.4, 0.4]: 23 x 26 pixels or so.
    assert!(
        left > 400 && right > 400 && empty > 2000,
        "left {left} right {right} empty {empty}"
    );
    // Inside the opaque quad the additive one behind it (z 0.8) is hidden by depth: no blue.
    for py in 22..42 {
        for px in 6..26 {
            assert!(
                pixel(&picture, px, py)[2] <= 0.01,
                "blue leaked through the depth test at ({px},{py})"
            );
        }
    }
    // The additive quad in front adds light over the background.
    let centre = pixel(&picture, 48, 32);
    assert!(centre[1] > 0.02 || centre[2] > 0.08, "{centre:?}");
}

/// A view that keeps its depth, with an opaque red quad in front of a
/// half-transparent white smoke puff, and `SmokeResolve` in its chain.
fn smoke_rig(g: Gpu) -> (Rig, ProgramId) {
    // Smoke is drawn against the scene's depth: the view keeps it.
    let mut rig = Rig::new(g, view_settings(true), Hooks::default(), Config::new(64));
    let mut layout = Layout::default();
    layout.add("quad", 1);
    layout.add("puff", 1);
    let program = rig
        .p()
        .add_program(
            &layout,
            &[
                recipe("quad", "fn quad_update(i: SbInstance, local: u32, slot: u32) {
                    sb_write(slot, mat4x4(vec4(0.4, 0.0, 0.0, 0.0), vec4(0.0, 0.4, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
                        vec4(-0.5, 0.0, 0.2, 1.0)), vec4(1.0, 0.0, 0.0, 1.0), vec4(0.0)); }"),
                recipe("puff", "fn puff_update(i: SbInstance, local: u32, slot: u32) {
                    sb_write(slot, mat4x4(vec4(0.8, 0.0, 0.0, 0.0), vec4(0.0, 0.4, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
                        vec4(0.0, 0.0, 0.5, 1.0)), vec4(1.0, 1.0, 1.0, 0.5), vec4(0.0)); }"),
            ],
        )
        .unwrap();
    let mesh = quad_mesh(&rig.g.device);
    rig.p()
        .add_draw(
            program,
            DrawRecipe::new(
                "quad",
                vec![vertex_layout()],
                DRAW,
                Blend::Opaque,
                Stage::Opaque,
                0..1,
            ),
            mesh,
        )
        .unwrap();
    let mut smoke = DrawRecipe::new(
        "puff",
        vec![vertex_layout()],
        SMOKE_DRAW,
        Blend::Smoke,
        Stage::Transparent,
        1..2,
    );
    smoke.cull = None;
    let mesh = quad_mesh(&rig.g.device);
    rig.p().add_draw(program, smoke, mesh).unwrap();
    assert!(!rig.p().has_smoke(), "nothing queued yet");
    let step = rig.p().smoke_resolve();
    rig.renderer.set_post(rig.view, vec![Box::new(step)]);
    (rig, program)
}

#[test]
fn smoke_is_order_free_depth_tested_and_resolves_over_the_scene() {
    let Some(g) = gpu() else { return };
    let (mut rig, program) = smoke_rig(g);
    rig.queue(program, &[SbInstance::placed(Mat4::IDENTITY, 0, 2)])
        .unwrap();
    rig.frame();
    assert!(rig.p().has_smoke());
    let picture = rig.picture();
    // Where the opaque quad is in front of the smoke, the scene shows unchanged.
    let behind = pixel(&picture, 12, 32);
    assert!(
        (behind[0] - 1.0).abs() < 0.01 && behind[1].abs() < 0.01,
        "{behind:?}"
    );
    // Where the smoke is alone, white at alpha 0.5 over black is 0.5 grey.
    let clear = pixel(&picture, 44, 32);
    assert!(
        clear[..3].iter().all(|v| (v - 0.5).abs() < 0.01),
        "{clear:?}"
    );
    // Outside both, the background is untouched.
    assert_eq!(pixel(&picture, 32, 4)[..3], [0.0, 0.0, 0.0]);
}

/// The picture's pixel under a point of the view, by clip coordinates
/// (the test camera is the identity).
fn at_clip(picture: &[[f32; 4]], size: [u32; 2], x: f32, y: f32) -> [f32; 4] {
    let px = (((x + 1.0) / 2.0) * size[0] as f32) as u32;
    let py = (((1.0 - y) / 2.0) * size[1] as f32) as u32;
    picture[(py.min(size[1] - 1) * size[0] + px.min(size[0] - 1)) as usize]
}

#[test]
fn smoke_follows_the_view_when_its_size_changes() {
    let Some(g) = gpu() else { return };
    let (mut rig, program) = smoke_rig(g);
    // The picture at the sizes the view is shown at, non-square both ways.
    for size in [[SIZE, SIZE], [96, 48], [40, 80], [SIZE, SIZE]] {
        rig.renderer.set_shown_size(rig.view, size);
        rig.queue(program, &[SbInstance::placed(Mat4::IDENTITY, 0, 2)])
            .unwrap();
        // A frame that renders at a stale size would fail validation here.
        rig.frame();
        assert!(rig.p().has_smoke());
        assert_eq!(rig.renderer.output_size(rig.view), size);
        let picture = rig.picture();
        assert_eq!(picture.len(), (size[0] * size[1]) as usize);
        // The opaque quad in front of the smoke shows unchanged.
        let behind = at_clip(&picture, size, -0.5, 0.0);
        assert!(
            (behind[0] - 1.0).abs() < 0.01 && behind[1].abs() < 0.01,
            "{size:?}: {behind:?}"
        );
        // The smoke alone: white at alpha 0.5 over black is 0.5 grey.
        let clear = at_clip(&picture, size, 0.5, 0.0);
        assert!(
            clear[..3].iter().all(|v| (v - 0.5).abs() < 0.01),
            "{size:?}: {clear:?}"
        );
        // Outside both, the background is untouched.
        assert_eq!(at_clip(&picture, size, 0.0, 0.9)[..3], [0.0, 0.0, 0.0]);
    }
}

#[test]
fn smoke_without_stored_depth_is_an_error_not_a_silent_skip() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::plain(g, Config::new(64));
    let mut layout = Layout::default();
    layout.add("puff", 1);
    let program = rig
        .p()
        .add_program(
            &layout,
            &[recipe(
                "puff",
                "fn puff_update(i: SbInstance, local: u32, slot: u32) { sb_hide(slot); }",
            )],
        )
        .unwrap();
    let mut smoke = DrawRecipe::new(
        "puff",
        vec![vertex_layout()],
        SMOKE_DRAW,
        Blend::Smoke,
        Stage::Transparent,
        0..1,
    );
    smoke.cull = None;
    let mesh = quad_mesh(&rig.g.device);
    rig.p().add_draw(program, smoke, mesh).unwrap();
    let step = rig.p().smoke_resolve();
    rig.renderer.set_post(rig.view, vec![Box::new(step)]);
    rig.queue(program, &[SbInstance::placed(Mat4::IDENTITY, 0, 1)])
        .unwrap();
    let result = rig.renderer.render(
        &FrameInput {
            time: 0.0,
            frame: 1,
        },
        &[ViewFrame {
            view: rig.view,
            camera: ViewCamera {
                view: Mat4::IDENTITY,
                projection: Mat4::IDENTITY,
                eye: Vec3::ZERO,
            },
            clear: wgpu::Color::BLACK,
        }],
        &mut rig.g.egui,
    );
    let error = result.unwrap_err();
    assert!(format!("{error:#}").contains("store_depth"), "{error:#}");
}

// ----- Soft particles -----

const SOFT_VERTEX: &str = "
struct Vertex { @location(0) position: vec3<f32> };
struct Out { @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32> };
struct SmokeOut { @location(0) accumulation: vec4<f32>, @location(1) reveal: vec4<f32> };
@vertex fn vs_puff(v: Vertex, @builtin(instance_index) i: u32) -> Out {
    var o: Out; let s = sb_draw_state(i);
    o.clip = sb_frame.view_projection * (s.transform * vec4(v.position, 1.0)); o.color = s.color;
    return o;
}
";

/// The soft test scene, in view space (the camera is the identity looking
/// down -z): an opaque red wall across the view at 4 m, and a white quad
/// through its centre, tilted 45 degrees about x so that its lower half is in
/// front of the wall and its upper half behind it.
const WALL: &str = "
fn wall_update(i: SbInstance, local: u32, slot: u32) {
    sb_write(slot, mat4x4(vec4(6.0, 0.0, 0.0, 0.0), vec4(0.0, 6.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(0.0, 0.0, -4.0, 1.0)), vec4(1.0, 0.0, 0.0, 1.0), vec4(0.0));
}";
const PUFF: &str = "
fn puff_update(i: SbInstance, local: u32, slot: u32) {
    sb_write(slot, mat4x4(vec4(1.5, 0.0, 0.0, 0.0), vec4(0.0, 1.0606602, -1.0606602, 0.0),
        vec4(0.0, 0.7071068, 0.7071068, 0.0), vec4(0.0, 0.0, -4.0, 1.0)), vec4(1.0), vec4(0.0));
}";

/// Which fade a particle fragment applies.
#[derive(Clone, Copy, PartialEq)]
enum Edge {
    Hard,
    Soft(f32),
}

fn soft_draw(blend: Blend, edge: Edge) -> DrawRecipe {
    let alpha = if matches!(edge, Edge::Soft(_)) {
        "v.color.a * sb_soft(v.clip)"
    } else {
        "v.color.a"
    };
    let fragment = if blend == Blend::Smoke {
        format!(
            "@fragment fn fs_puff(v: Out) -> SmokeOut {{ var o: SmokeOut; let a = {alpha};
             o.accumulation = vec4(vec3(a), a); o.reveal = vec4(a); return o; }}"
        )
    } else {
        format!(
            "@fragment fn fs_puff(v: Out) -> @location(0) vec4<f32> {{ return vec4(1.0, 1.0, 1.0, {alpha}); }}"
        )
    };
    let mut draw = DrawRecipe::new(
        "puff",
        vec![vertex_layout()],
        &format!("{SOFT_VERTEX}{fragment}"),
        blend,
        Stage::Transparent,
        1..2,
    );
    draw.cull = None;
    if let Edge::Soft(fade) = edge {
        draw.soft = Some(Soft { fade });
    }
    draw
}

/// A depth texture of the view's size and samples, cleared to the depth of
/// something `metres` from the camera everywhere (a stand-in for the wall,
/// since a feature's `draw` has no sampleable scene depth to read).
fn flat_depth(g: &Gpu, samples: u32, metres: f32, reverse_z: bool) -> wgpu::TextureView {
    let texture = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("flat scene depth"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut encoder = g.device.create_command_encoder(&Default::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("flat scene depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(if reverse_z {
                    0.05 / metres
                } else {
                    reference::depth_standard(metres, 0.05, 1000.0)
                }),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    }));
    g.queue.submit([encoder.finish()]);
    view
}

/// Where a soft additive or alpha draw gets its scene depth.
#[derive(Clone, Copy, PartialEq)]
enum DepthFrom {
    /// The view's own, handed to the draw in pass B.
    View,
    /// A texture the host bound with `set_scene_depth`.
    Host,
}

/// Renders the soft scene and returns the picture. Smoke reads the view's
/// stored depth in its post step; other blends read `from`.
fn soft_picture(
    g: Gpu,
    samples: u32,
    reverse_z: bool,
    from: DepthFrom,
    blend: Blend,
    edge: Edge,
) -> Vec<[f32; 4]> {
    let settings = ViewSettings {
        samples,
        depth: if reverse_z {
            DepthConvention::ReverseZInfinite { near: 0.05 }
        } else {
            ViewSettings::default().depth
        },
        ..view_settings(true)
    };
    let mut rig = Rig::new(g, settings.clone(), Hooks::default(), Config::new(8));
    rig.camera = ViewCamera {
        view: Mat4::IDENTITY,
        projection: settings.depth.perspective(60f32.to_radians(), 1.0),
        eye: Vec3::ZERO,
    };
    let mut layout = Layout::default();
    layout.add("wall", 1);
    layout.add("puff", 1);
    let program = rig
        .p()
        .add_program(&layout, &[recipe("wall", WALL), recipe("puff", PUFF)])
        .unwrap();
    let mesh = quad_mesh(&rig.g.device);
    rig.p()
        .add_draw(
            program,
            DrawRecipe::new(
                "wall",
                vec![vertex_layout()],
                &WALL_DRAW.replace("quad", "wall"),
                Blend::Opaque,
                Stage::Opaque,
                0..1,
            ),
            mesh,
        )
        .unwrap();
    let mesh = quad_mesh(&rig.g.device);
    rig.p()
        .add_draw(program, soft_draw(blend, edge), mesh)
        .unwrap();
    if blend == Blend::Smoke {
        let step = rig.p().smoke_resolve();
        rig.renderer.set_post(rig.view, vec![Box::new(step)]);
    } else if from == DepthFrom::Host && matches!(edge, Edge::Soft(_)) {
        let depth = flat_depth(&rig.g, samples, 4.0, reverse_z);
        rig.p().set_scene_depth(&depth);
    }
    rig.queue(program, &[SbInstance::placed(Mat4::IDENTITY, 0, 2)])
        .unwrap();
    rig.frame();
    rig.picture()
}

const WALL_DRAW: &str = "
struct Vertex { @location(0) position: vec3<f32> };
struct Out { @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32> };
@vertex fn vs_quad(v: Vertex, @builtin(instance_index) i: u32) -> Out {
    var o: Out; let s = sb_draw_state(i);
    o.clip = sb_frame.view_projection * (s.transform * vec4(v.position, 1.0)); o.color = s.color;
    return o;
}
@fragment fn fs_quad(v: Out) -> @location(0) vec4<f32> { return v.color; }";

/// The picture's green channel down the column `x`, with the view depth of
/// the white quad at each row (`None` outside the quad): the quad's plane
/// is `n . p = -4 cos 45` with `n = (0, sin 45, cos 45)`, hit by the pixel's
/// ray `(nx tan 30, ny tan 30, -1)`.
fn soft_column(picture: &[[f32; 4]], x: u32) -> Vec<(f32, Option<f32>)> {
    let (s, c) = (45f32.to_radians().sin(), 45f32.to_radians().cos());
    let t = 30f32.to_radians().tan();
    (0..SIZE)
        .map(|y| {
            let nx = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let ny = 1.0 - (y as f32 + 0.5) / SIZE as f32 * 2.0;
            let ray = Vec3::new(nx * t, ny * t, -1.0);
            let lambda = -4.0 * c / (s * ray.y + c * ray.z);
            let hit = ray * lambda;
            // Local coordinates on the quad (half extent 1.5 on both axes).
            let along = hit.y * c - (hit.z + 4.0) * s;
            let inside = hit.x.abs() < 1.45 && along.abs() < 1.45;
            (
                picture[(y * SIZE + x) as usize][1],
                inside.then_some(lambda),
            )
        })
        .collect()
}

fn check_soft_ramp(picture: &[[f32; 4]], fade: f32, label: &str) {
    if std::env::var("SOFT_DEBUG").is_ok() {
        for (y, (g, d)) in soft_column(picture, 32).into_iter().enumerate() {
            eprintln!("{label} row {y}: green {g:.3} depth {d:?}");
        }
    }
    let mut checked = 0;
    let mut ramp = 0;
    for x in [20, 32, 44] {
        for (y, (green, depth)) in soft_column(picture, x).into_iter().enumerate() {
            let Some(depth) = depth else { continue };
            // In front of the wall the fade shows; behind it the wall hides the quad.
            let want = reference::soft_fade(depth, 4.0, fade);
            assert!(
                (green - want).abs() < 0.05,
                "{label}: column {x} row {y}: green {green}, fade {want} at {depth} m"
            );
            checked += 1;
            ramp += usize::from(want > 0.1 && want < 0.9);
        }
    }
    assert!(checked > 60, "{label}: only {checked} pixels on the quad");
    assert!(ramp >= 12, "{label}: only {ramp} pixels in the ramp");
}

fn check_hard_edge(picture: &[[f32; 4]], label: &str) {
    let column = soft_column(picture, 32);
    let in_front: Vec<f32> = column
        .iter()
        .filter(|(_, d)| d.is_some_and(|d| d < 3.9))
        .map(|(g, _)| *g)
        .collect();
    assert!(in_front.len() > 10, "{label}");
    assert!(
        in_front.iter().all(|g| *g > 0.97),
        "{label}: a hard quad is fully there up to the wall: {in_front:?}"
    );
    let between = column
        .iter()
        .filter(|(g, d)| d.is_some() && *g > 0.05 && *g < 0.95)
        .count();
    assert!(between <= 2, "{label}: {between} pixels between");
}

#[test]
fn soft_additive_and_alpha_fade_against_the_views_scene_depth() {
    // No host work: the view hands pass B the depth pass A wrote; or a
    // depth the host bound by hand overrides it.
    for from in [DepthFrom::View, DepthFrom::Host] {
        for (blend, label) in [(Blend::Additive, "additive"), (Blend::Alpha, "alpha")] {
            for samples in [1, 4] {
                let Some(g) = gpu() else { return };
                let label = format!(
                    "{label} x{samples} {}",
                    if from == DepthFrom::View {
                        "view"
                    } else {
                        "host"
                    }
                );
                check_soft_ramp(
                    &soft_picture(g, samples, false, from, blend, Edge::Soft(1.0)),
                    1.0,
                    &label,
                );
                let Some(g) = gpu() else { return };
                check_hard_edge(
                    &soft_picture(g, samples, false, from, blend, Edge::Hard),
                    &format!("{label} hard"),
                );
            }
        }
    }
}

#[test]
fn soft_smoke_fades_against_the_views_stored_depth() {
    for samples in [1, 4] {
        let Some(g) = gpu() else { return };
        let label = format!("smoke x{samples}");
        check_soft_ramp(
            &soft_picture(
                g,
                samples,
                false,
                DepthFrom::View,
                Blend::Smoke,
                Edge::Soft(1.0),
            ),
            1.0,
            &label,
        );
        let Some(g) = gpu() else { return };
        check_hard_edge(
            &soft_picture(g, samples, false, DepthFrom::View, Blend::Smoke, Edge::Hard),
            &format!("{label} hard"),
        );
    }
}

#[test]
fn a_soft_draw_outside_pass_b_is_refused_when_it_is_added() {
    let Some(g) = gpu() else { return };
    let mut rig = Rig::new(g, view_settings(true), Hooks::default(), Config::new(8));
    let mut layout = Layout::default();
    layout.add("puff", 1);
    let program = rig
        .p()
        .add_program(
            &layout,
            &[recipe(
                "puff",
                "fn puff_update(i: SbInstance, local: u32, slot: u32) { sb_hide(slot); }",
            )],
        )
        .unwrap();
    for stage in [Stage::Background, Stage::Opaque, Stage::Sky] {
        let mut draw = soft_draw(Blend::Additive, Edge::Soft(1.0));
        draw.range = 0..1;
        draw.stage = stage;
        let mesh = quad_mesh(&rig.g.device);
        let error = rig.p().add_draw(program, draw, mesh).unwrap_err();
        assert!(error.to_string().contains("Transparent"), "{error:#}");
    }
    // Refract and Transparent are fine, and smoke is drawn in the post chain
    // whatever its stage says.
    for (blend, stage) in [
        (Blend::Additive, Stage::Refract),
        (Blend::Alpha, Stage::Transparent),
        (Blend::Smoke, Stage::Opaque),
    ] {
        let mut draw = soft_draw(blend, Edge::Soft(1.0));
        draw.range = 0..1;
        draw.stage = stage;
        let mesh = quad_mesh(&rig.g.device);
        rig.p().add_draw(program, draw, mesh).unwrap();
    }
}

#[test]
fn soft_particles_work_with_a_reverse_z_view() {
    for (blend, samples, from) in [
        (Blend::Smoke, 1, DepthFrom::View),
        (Blend::Smoke, 4, DepthFrom::View),
        (Blend::Additive, 1, DepthFrom::View),
        (Blend::Alpha, 4, DepthFrom::View),
        (Blend::Additive, 1, DepthFrom::Host),
    ] {
        let Some(g) = gpu() else { return };
        check_soft_ramp(
            &soft_picture(g, samples, true, from, blend, Edge::Soft(1.0)),
            1.0,
            &format!("{blend:?} x{samples} reverse-z"),
        );
    }
}
