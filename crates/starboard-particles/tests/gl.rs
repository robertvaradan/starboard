//! On wgpu's GL backend with WebGL2's limits (no compute, no storage
//! buffers), particles must run on the CPU and take their setup and frames,
//! soft draws and smoke included, without an error. Skips where the machine
//! has no GL adapter.
#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "continuous",
    feature = "oneshot"
))]

use eframe::egui_wgpu;
use starboard_particles::base::{
    Blend, Config, ParticleHooks, ParticleSlots, Particles, SbInstance, Soft, ViewSetup,
};
use starboard_particles::continuous::{EmitterDesc, Emitters, billboard};
use starboard_render::wgsl::Hooks;
use starboard_render::{
    FrameInput, GameSlots, Output, Renderer, Stage, ViewCamera, ViewFrame, ViewSettings,
};

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..Default::default()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: starboard::shell::gl_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()
}

#[test]
fn particles_and_smoke_run_on_the_cpu_without_compute() {
    let Some((device, queue)) = gpu() else {
        eprintln!("skipped: no GL adapter on this machine");
        return;
    };
    let mut egui = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = Renderer::new(&device, &queue);
    let settings = ViewSettings {
        output_format: wgpu::TextureFormat::Rgba16Float,
        output: Output::Texture,
        store_depth: true,
        samples: 4,
        ..Default::default()
    };
    let view = renderer
        .create_view(settings.clone(), GameSlots::default(), &mut egui)
        .unwrap();
    let hooks = Hooks::default();
    let mut particles = Particles::for_view(
        &ViewSetup {
            device: &device,
            frame_layout: renderer.frame_layout(view),
            settings: &settings,
            game_slots: renderer.game_slots(view),
            hooks: &hooks,
        },
        Config::new(4096),
        ParticleSlots::default(),
        ParticleHooks::default(),
    )
    .unwrap();
    assert!(particles.supported() && particles.is_cpu());
    let mut emitters = Emitters::new(&device, &particles, 16).unwrap();
    let program = emitters.add_program(&mut particles, "spark", 32).unwrap();
    for (name, blend) in [("glow", Blend::Additive), ("smoke", Blend::Smoke)] {
        let (mut draw, mesh) = billboard(&device, name, blend, Stage::Transparent, false, 32);
        draw.soft = Some(Soft { fade: 0.5 });
        particles.add_draw(program, draw, mesh).unwrap();
    }
    emitters
        .add(
            &mut particles,
            program,
            EmitterDesc::default(),
            glam::Vec3::ZERO,
            glam::Quat::IDENTITY,
        )
        .unwrap();
    let smoke = particles.smoke_resolve();
    renderer.set_post(view, vec![Box::new(smoke)]);
    let id = renderer.add_feature(view, Box::new(particles), 0);
    for frame in 1..3 {
        emitters.advance(frame as f32 * 0.1, 0.1);
        let particles = renderer.feature_mut::<Particles>(id).unwrap();
        emitters.upload(particles, &queue).unwrap();
        particles
            .queue_instances(
                &queue,
                program,
                &[SbInstance::placed(glam::Mat4::IDENTITY, 0, 8)],
            )
            .unwrap();
        renderer.set_shown_size(view, [8, 8]);
        renderer
            .render(
                &FrameInput { time: 0.0, frame },
                &[ViewFrame {
                    view,
                    camera: ViewCamera {
                        view: glam::Mat4::IDENTITY,
                        projection: glam::Mat4::IDENTITY,
                        eye: glam::Vec3::ZERO,
                    },
                    clear: wgpu::Color::BLACK,
                }],
                &mut egui,
            )
            .unwrap();
        let particles = renderer.feature_mut::<Particles>(id).unwrap();
        assert!(particles.has_smoke());
        assert!(particles.skipped_programs().is_empty());
    }
    assert!(pollster::block_on(device.pop_error_scope()).is_none());
}
