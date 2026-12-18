//! Runs an eframe app without a window, drawing into a texture.
use crate::time::Instant;
use anyhow::{Context, Result};
use eframe::egui_wgpu::{RenderState, RendererOptions, ScreenDescriptor, WgpuConfiguration};
use egui::{Event, OutputCommand, RawInput, UserData, ViewportCommand, ViewportId};
use std::{sync::Arc, time::Duration};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const GPU_TIMEOUT: Duration = Duration::from_secs(10);

pub struct Settings {
    pub size: [u32; 2],
    /// Wall-clock frame length; `None` runs as fast as possible.
    pub frame: Option<Duration>,
}

type Create = Box<dyn FnOnce(&eframe::CreationContext<'_>) -> Result<Box<dyn eframe::App>>>;

pub fn run(settings: Settings, wgpu: WgpuConfiguration, create: Create) -> Result<()> {
    let instance = pollster::block_on(wgpu.wgpu_setup.new_instance());
    let gpu = pollster::block_on(RenderState::create(
        &wgpu,
        &instance,
        None,
        RendererOptions::default(),
    ))?;
    // Screenshots read this format back directly.
    anyhow::ensure!(
        gpu.target_format == FORMAT,
        "Unexpected headless format {:?}",
        gpu.target_format
    );
    let ctx = egui::Context::default();
    ctx.set_embed_viewports(true);
    let mut creation = eframe::CreationContext::_new_kittest(ctx.clone());
    creation.wgpu_render_state = Some(gpu.clone());
    let mut app = create(&creation)?;
    drop(creation);
    let mut frame = eframe::Frame::_new_kittest();
    let target = Target::new(gpu, settings.size);
    let screen = egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(settings.size[0] as f32, settings.size[1] as f32),
    );
    let start = Instant::now();
    let mut events = Vec::new();
    // Stands in for the system clipboard, which belongs to the player.
    let mut clipboard = String::new();
    let mut closing = false;
    while !closing {
        let began = Instant::now();
        let mut raw = RawInput {
            screen_rect: Some(screen),
            max_texture_side: Some(target.gpu.device.limits().max_texture_dimension_2d as usize),
            time: Some(start.elapsed().as_secs_f64()),
            focused: true,
            events: std::mem::take(&mut events),
            ..Default::default()
        };
        let viewport = raw.viewports.entry(ViewportId::ROOT).or_default();
        viewport.native_pixels_per_point = Some(1.0);
        viewport.inner_rect = Some(screen);
        viewport.outer_rect = Some(screen);
        viewport.focused = Some(true);
        app.raw_input_hook(&ctx, &mut raw);
        let output = ctx.run(raw, |ctx| app.update(ctx, &mut frame));
        let mut screenshots = Vec::new();
        for command in output.platform_output.commands {
            if let OutputCommand::CopyText(text) = command {
                clipboard = text;
            }
        }
        for command in output
            .viewport_output
            .into_values()
            .flat_map(|viewport| viewport.commands)
        {
            match command {
                ViewportCommand::Screenshot(data) => screenshots.push(data),
                ViewportCommand::Close => closing = true,
                ViewportCommand::RequestPaste if !clipboard.is_empty() => {
                    events.push(Event::Paste(clipboard.replace("\r\n", "\n")));
                }
                _ => {}
            }
        }
        let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
        let clear = app.clear_color(&ctx.style().visuals);
        target.paint(
            &primitives,
            &output.textures_delta,
            output.pixels_per_point,
            clear,
        )?;
        if !screenshots.is_empty() {
            let image = Arc::new(target.read()?);
            events.extend(
                screenshots
                    .into_iter()
                    .map(|user_data: UserData| Event::Screenshot {
                        viewport_id: ViewportId::ROOT,
                        user_data,
                        image: image.clone(),
                    }),
            );
        }
        if let Some(length) = settings.frame {
            std::thread::sleep(length.saturating_sub(began.elapsed()));
        }
    }
    app.on_exit();
    Ok(())
}

struct Target {
    gpu: RenderState,
    size: [u32; 2],
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}
impl Target {
    fn new(gpu: RenderState, size: [u32; 2]) -> Self {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless frame"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self {
            gpu,
            size,
            texture,
            view,
        }
    }

    fn paint(
        &self,
        primitives: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
        clear: [f32; 4],
    ) -> Result<()> {
        let RenderState { device, queue, .. } = &self.gpu;
        let screen = ScreenDescriptor {
            size_in_pixels: self.size,
            pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut renderer = self.gpu.renderer.write();
        for (id, delta) in &textures.set {
            renderer.update_texture(device, queue, *id, delta);
        }
        let mut commands =
            renderer.update_buffers(device, queue, &mut encoder, primitives, &screen);
        let [r, g, b, a] = clear.map(f64::from);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("headless egui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        // The pass ends before its encoder is used again.
        renderer.render(&mut pass.forget_lifetime(), primitives, &screen);
        commands.push(encoder.finish());
        let submission = queue.submit(commands);
        for id in &textures.free {
            renderer.free_texture(id);
        }
        drop(renderer);
        // No swapchain holds frames back, so unfinished ones would pile up.
        self.wait(submission)
    }

    fn wait(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        self.gpu
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(GPU_TIMEOUT),
            })
            .context("Waiting for a headless frame")?;
        Ok(())
    }

    fn read(&self) -> Result<egui::ColorImage> {
        let RenderState { device, queue, .. } = &self.gpu;
        let [width, height] = self.size;
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless screenshot"),
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            self.texture.size(),
        );
        let submission = queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.wait(submission)?;
        receiver
            .recv_timeout(GPU_TIMEOUT)
            .context("Headless screenshot did not arrive")??;
        let mapped = buffer.slice(..).get_mapped_range();
        let pixels = mapped
            .chunks_exact(row as usize)
            .flat_map(|row| row[..width as usize * 4].as_chunks::<4>().0)
            .map(|&[r, g, b, a]| egui::Color32::from_rgba_premultiplied(r, g, b, a))
            .collect();
        Ok(egui::ColorImage::new(
            [width as usize, height as usize],
            pixels,
        ))
    }
}
