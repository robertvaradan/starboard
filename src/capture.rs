//! Reads a texture back to the CPU and saves it as a PNG. Natively only: it
//! blocks until the GPU has finished, which the browser's one thread cannot.
//!
//! The functions take the texture to read, so this holds no GPU state. The
//! texture must have `wgpu::TextureUsages::COPY_SRC` and a four byte format
//! whose bytes are already in R, G, B, A order (`Rgba8Unorm`, `Rgba8UnormSrgb`).
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

/// How long to wait for the GPU, and then for the map callback.
const GPU_TIMEOUT: Duration = Duration::from_secs(10);

/// The pixels of `texture`'s first mip level and layer, `size` wide and
/// high, as rows of RGBA bytes with no padding: `size[0] * size[1] * 4`
/// bytes, top row first. Blocks until the GPU has copied them.
pub fn read_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    size: [u32; 2],
) -> Result<Vec<u8>> {
    let [width, height] = size;
    anyhow::ensure!(
        width > 0 && height > 0,
        "Cannot capture {width}x{height} pixels"
    );
    let padded = padded_row(width);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture readback"),
        size: padded as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("capture"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let submission = queue.submit(Some(encoder.finish()));
    let (tx, rx) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(GPU_TIMEOUT),
        })
        .context("Waiting for screenshot readback")?;
    rx.recv_timeout(GPU_TIMEOUT)
        .context("Screenshot map callback did not arrive")?
        .context("Mapping screenshot pixels")?;
    let mapped = buffer.slice(..).get_mapped_range();
    let pixels = unpad_rows(&mapped, size);
    drop(mapped);
    buffer.unmap();
    Ok(pixels)
}

/// Writes tightly packed RGBA bytes (as [`read_rgba8`] returns them) to `path`
/// as a PNG.
pub fn save_png(path: impl AsRef<Path>, pixels: &[u8], size: [u32; 2]) -> Result<()> {
    image::save_buffer(path, pixels, size[0], size[1], image::ColorType::Rgba8)
        .context("Saving scene PNG")?;
    Ok(())
}

/// [`read_rgba8`] then [`save_png`]: saves `texture` to `path`.
pub fn capture_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    size: [u32; 2],
    path: impl AsRef<Path>,
) -> Result<()> {
    let pixels = read_rgba8(device, queue, texture, size)?;
    save_png(path, &pixels, size)
}

/// The bytes one row of `width` RGBA pixels takes in a buffer a texture is
/// copied to.
fn padded_row(width: u32) -> u32 {
    (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

/// `mapped`'s rows (each `padded_row` bytes) cut down to their pixels.
fn unpad_rows(mapped: &[u8], size: [u32; 2]) -> Vec<u8> {
    let [width, height] = size;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for row in mapped
        .chunks_exact(padded_row(width) as usize)
        .take(height as usize)
    {
        pixels.extend_from_slice(&row[..width as usize * 4]);
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with no window, or `None` where this machine has no adapter.
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    }

    #[test]
    fn rows_are_padded_to_the_copy_alignment() {
        assert_eq!(padded_row(1), 256);
        assert_eq!(padded_row(64), 256);
        assert_eq!(padded_row(65), 512);
        assert_eq!(padded_row(100), 512);
        assert_eq!(padded_row(1920), 7680);
    }

    #[test]
    fn unpadding_keeps_each_rows_pixels_in_order() {
        for width in [1u32, 3, 63, 64, 65, 100] {
            let height = 5u32;
            let padded = padded_row(width) as usize;
            let mut mapped = vec![0xEE; padded * height as usize];
            let mut want = Vec::new();
            for y in 0..height as usize {
                for x in 0..width as usize * 4 {
                    let v = (y * 31 + x) as u8;
                    mapped[y * padded + x] = v;
                    want.push(v);
                }
            }
            assert_eq!(unpad_rows(&mapped, [width, height]), want, "width {width}");
        }
    }

    #[test]
    fn reads_back_what_was_drawn() {
        let Some((device, queue)) = device() else {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        };
        let size = [70u32, 9];
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture test"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let want: Vec<u8> = (0..size[0] * size[1] * 4)
            .map(|i| (i * 7 + i / 5) as u8)
            .collect();
        queue.write_texture(
            texture.as_image_copy(),
            &want,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 4),
                rows_per_image: Some(size[1]),
            },
            texture.size(),
        );
        let got = read_rgba8(&device, &queue, &texture, size).unwrap();
        assert_eq!(got, want);

        let path =
            std::env::temp_dir().join(format!("starboard-capture-{}.png", std::process::id()));
        capture_png(&device, &queue, &texture, size, &path).unwrap();
        let png = image::open(&path).unwrap().into_rgba8();
        std::fs::remove_file(&path).ok();
        assert_eq!(png.dimensions(), (size[0], size[1]));
        assert_eq!(png.as_raw(), &want);
    }
}
