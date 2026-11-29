//! `set_onscreen_clear` and `finish_onscreen_render`: clearing inside the first
//! onscreen pass (and when no batches draw) while handing the encoder back to
//! the caller to submit.

use std::ffi::c_void;

use noesis_runtime::render_device::types::{
    Batch, BlendMode, RenderState, SamplerState, Shader, StencilMode, UniformData,
};
use noesis_wgpu::{BatchTextures, WgpuRenderDevice};

const SIZE: u32 = 64;
const BYTES_PER_ROW: u32 = SIZE * 4;

#[test]
fn onscreen_clear_and_deferred_finish() {
    pollster::block_on(run_test());
}

#[allow(clippy::too_many_lines)]
async fn run_test() {
    let instance = crate::instance();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            apply_limit_buckets: false,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .expect("no wgpu adapter available");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("noesis_wgpu onscreen clear test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: wgpu::MemoryHints::default(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            trace: wgpu::Trace::Off,
        })
        .await
        .expect("no wgpu device available");
    let mut rd = WgpuRenderDevice::new(device.clone(), queue.clone());

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("onscreen target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    rd.set_onscreen_target(view, SIZE, SIZE);

    // A quad covering only the left half of NDC (x in [-1, 0]).
    let mut vb = Vec::with_capacity(48);
    for v in [
        [-1.0f32, -1.0],
        [0.0, -1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        [0.0, -1.0],
        [0.0, 1.0],
    ] {
        vb.extend_from_slice(&v[0].to_le_bytes());
        vb.extend_from_slice(&v[1].to_le_bytes());
    }
    let mut ib = Vec::with_capacity(12);
    for i in 0u16..6 {
        ib.extend_from_slice(&i.to_le_bytes());
    }
    let identity_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

    // 1. Seed the target with opaque green via empty-phase clear + deferred finish.
    rd.set_onscreen_clear(Some(wgpu::Color::GREEN));
    rd.begin_onscreen_render();
    let encoder = rd
        .finish_onscreen_render()
        .expect("onscreen phase produces an encoder");
    queue.submit([encoder.finish()]);
    let pixels = readback(&device, &queue, &target);
    assert_eq!(pixel(&pixels, 16, 32), [0, 255, 0, 255]);
    assert_eq!(pixel(&pixels, 48, 32), [0, 255, 0, 255]);

    // 2. Clear to transparent while drawing red onto the left half, submitted by caller.
    rd.set_onscreen_clear(Some(wgpu::Color::TRANSPARENT));
    rd.begin_onscreen_render();
    rd.map_vertices(vb.len() as u32).copy_from_slice(&vb);
    rd.unmap_vertices();
    rd.map_indices(ib.len() as u32).copy_from_slice(&ib);
    rd.unmap_indices();
    let batch = make_rgba_batch(&identity_mat, &red);
    rd.draw_batch_with(&batch, BatchTextures::default());
    let encoder = rd
        .finish_onscreen_render()
        .expect("onscreen phase produces an encoder");
    queue.submit([encoder.finish()]);
    let pixels = readback(&device, &queue, &target);
    assert_eq!(pixel(&pixels, 16, 32), [255, 0, 0, 255]);
    assert_eq!(pixel(&pixels, 48, 32), [0, 0, 0, 0]);

    // 3. Disabling clear (`None`) preserves existing pixels across an empty phase.
    rd.set_onscreen_clear(None);
    rd.begin_onscreen_render();
    let encoder = rd
        .finish_onscreen_render()
        .expect("onscreen phase produces an encoder");
    queue.submit([encoder.finish()]);
    let pixels = readback(&device, &queue, &target);
    assert_eq!(pixel(&pixels, 16, 32), [255, 0, 0, 255]);
    assert_eq!(pixel(&pixels, 48, 32), [0, 0, 0, 0]);
}

fn readback(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(BYTES_PER_ROW) * u64::from(SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback copy"),
    });
    enc.copy_texture_to_buffer(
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
                bytes_per_row: Some(BYTES_PER_ROW),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).expect("readback send");
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver
        .recv()
        .expect("readback recv")
        .expect("readback map");
    let data = slice.get_mapped_range().expect("mapped range").to_vec();
    buffer.unmap();
    data
}

fn pixel(data: &[u8], x: u32, y: u32) -> [u8; 4] {
    let offset = (y * BYTES_PER_ROW + x * 4) as usize;
    [
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ]
}

fn make_rgba_batch(vs_uniforms: &[f32; 16], ps_uniforms: &[f32; 4]) -> Batch {
    Batch {
        shader: Shader::RGBA,
        render_state: RenderState::new(true, BlendMode::Src, StencilMode::Disabled, false),
        stencil_ref: 0,
        single_pass_stereo: false,
        vertex_offset: 0,
        num_vertices: 6,
        start_index: 0,
        num_indices: 6,
        pattern: std::ptr::null_mut(),
        ramps: std::ptr::null_mut(),
        image: std::ptr::null_mut(),
        glyphs: std::ptr::null_mut(),
        shadow: std::ptr::null_mut(),
        pattern_sampler: SamplerState::default(),
        ramps_sampler: SamplerState::default(),
        image_sampler: SamplerState::default(),
        glyphs_sampler: SamplerState::default(),
        shadow_sampler: SamplerState::default(),
        vertex_uniforms: [
            UniformData {
                values: vs_uniforms.as_ptr().cast::<c_void>(),
                num_dwords: 16,
                hash: 1,
            },
            UniformData::default(),
        ],
        pixel_uniforms: [
            UniformData {
                values: ps_uniforms.as_ptr().cast::<c_void>(),
                num_dwords: 4,
                hash: 2,
            },
            UniformData::default(),
        ],
        pixel_shader: std::ptr::null_mut(),
    }
}
