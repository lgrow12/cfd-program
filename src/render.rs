//! Draws the 3D workspace inside the egui window.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};

use crate::pace::Marker;
use crate::sim::{INTEGRATED, sampler_layout, sdf_layout, Sim, COMMON_WGSL};

#[derive(Clone, Copy)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    /// Distance from the target in domain lengths.
    pub dist: f32,
    /// Target in domain lengths, relative to the domain centre.
    pub target: [f32; 3],
}

impl Camera {
    pub const PERSPECTIVE: Camera = Camera { yaw: -0.45, pitch: 0.32, dist: 1.2, target: [0.0; 3] };
    pub const SIDE: Camera = Camera { yaw: 0.0, pitch: 0.0, dist: 1.15, target: [0.0; 3] };
    pub const TOP: Camera = Camera { yaw: 0.0, pitch: 1.55, dist: 1.15, target: [0.0; 3] };
    pub const FRONT: Camera = Camera { yaw: 1.5708, pitch: 0.0, dist: 1.25, target: [0.0; 3] };

    /// Right, up and forward vectors. Yaw 0 looks along -z with +x to the right.
    pub fn axes(&self) -> [[f32; 3]; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [[cy, 0.0, -sy], [-sy * sp, cp, -cy * sp], [-sy * cp, -sp, -cy * cp]]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ViewUniform {
    pub eye: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub mode: [u32; 4],
    pub slices: [f32; 4],
    pub temp: [f32; 4],
    pub press: [f32; 4],
}

impl ViewUniform {
    pub fn set_camera(&mut self, cam: &Camera, size: [f32; 3], aspect: f32) {
        let [r, u, f] = cam.axes();
        let l = size[0];
        let tan = 0.36;
        // Narrow windows zoom out so that the domain still fits.
        let d = cam.dist * l * (1.55 / aspect).max(1.0);
        let eye = std::array::from_fn::<f32, 3, _>(|i| 0.5 * size[i] + cam.target[i] * l - f[i] * d);
        self.eye = [eye[0], eye[1], eye[2], 0.0];
        self.right = [r[0], r[1], r[2], tan * aspect];
        self.up = [u[0], u[1], u[2], tan];
        self.fwd = [f[0], f[1], f[2], 0.0];
    }
}

/// When the graphics card needs longer than this for a picture with all its pixels, pictures
/// are coarser while things move. It goes back below the second value. Milliseconds.
const SLOW: f32 = 14.0;
const FAST: f32 = 9.0;
/// Size of the coarser picture along each side.
const COARSE: f32 = 0.6;

/// Measures how long the graphics card takes to draw a picture. (The time between frames
/// would not do: it also depends on the screen and on whether the window is in front.)
struct Clock {
    marks: wgpu::QuerySet,
    raw: wgpu::Buffer,
    read: wgpu::Buffer,
    /// A reading is on its way, and whether it has arrived.
    waiting: bool,
    arrived: Arc<AtomicBool>,
}

impl Clock {
    fn new(device: &wgpu::Device) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some("clock"), size: 16, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
        };
        Some(Self {
            marks: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("clock"), ty: wgpu::QueryType::Timestamp, count: 2 }),
            raw: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ),
            waiting: false,
            arrived: Arc::default(),
        })
    }
    /// Milliseconds, when a reading has arrived since the last call.
    fn take(&mut self, queue: &wgpu::Queue) -> Option<f32> {
        if !self.waiting || !self.arrived.swap(false, Ordering::Acquire) {
            return None;
        }
        self.waiting = false;
        let [from, to]: [u64; 2] = bytemuck::pod_read_unaligned(&self.read.slice(..).get_mapped_range());
        self.read.unmap();
        Some(to.saturating_sub(from) as f32 * queue.get_timestamp_period() * 1e-6)
    }
    fn send(&mut self, enc: &mut wgpu::CommandEncoder) {
        enc.resolve_query_set(&self.marks, 0..2, &self.raw, 0);
        enc.copy_buffer_to_buffer(&self.raw, 0, &self.read, 0, 16);
        self.waiting = true;
        let arrived = self.arrived.clone();
        enc.map_buffer_on_submit(&self.read, wgpu::MapMode::Read, .., move |r| arrived.store(r.is_ok(), Ordering::Release));
    }
}

/// The view as last drawn. Drawing it is a lot of work, so it is used again until something
/// in it changes.
struct Picture {
    group: wgpu::BindGroup,
    view: wgpu::TextureView,
    size: [u32; 2],
    /// Whether it has the full number of pixels.
    sharp: bool,
    of: ViewUniform,
    revision: u64,
}

pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    copy_layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    picture: Option<Picture>,
    /// Pixels the view takes up in the window, known once it has been painted.
    pixels: [AtomicU32; 2],
    revision: Arc<AtomicU64>,
    clock: Option<Clock>,
    /// Pixels in the picture being timed, as a share of all of them.
    timed: f32,
    coarse: bool,
    layout: wgpu::BindGroupLayout,
    view: wgpu::Buffer,
    sampler: wgpu::Sampler,
    group: wgpu::BindGroup,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, sim: &Sim) -> Self {
        // The view block is spliced in after the shared declarations.
        let src = format!("{COMMON_WGSL}\n{}", include_str!("shaders/render.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, buffer(wgpu::BufferBindingType::Uniform)),
                entry(2, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(3, texture),
                entry(4, texture),
                entry(5, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                sdf_layout(7, wgpu::ShaderStages::FRAGMENT),
                sdf_layout(8, wgpu::ShaderStages::FRAGMENT),
                sampler_layout(9, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let copy_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("copy"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/copy.wgsl").into()),
        });
        let flat = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let copy_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("copy"),
            entries: &[entry(0, flat), sampler_layout(1, wgpu::ShaderStages::FRAGMENT)],
        });
        let copy_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("copy"),
            bind_group_layouts: &[&copy_layout],
            push_constant_ranges: &[],
        });
        let copy = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("copy"),
            layout: Some(&copy_pl),
            vertex: wgpu::VertexState { module: &copy_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &copy_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = Self::bind(device, &layout, &view, &sampler, sim);
        Self {
            pipeline,
            copy,
            copy_layout,
            format,
            picture: None,
            pixels: Default::default(),
            revision: sim.revision.clone(),
            clock: Clock::new(device),
            timed: 1.0,
            coarse: INTEGRATED.load(Ordering::Relaxed),
            layout,
            view,
            sampler,
            group,
        }
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        sim: &Sim,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: view.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sim.view_ctrl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&sim.tex[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&sim.tex[1]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&sim.sdf[0]) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&sim.sdf[1]) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&sim.sdf_sampler) },
            ],
        })
    }

    /// Call after the simulation recreated its textures.
    pub fn rebind(&mut self, device: &wgpu::Device, sim: &Sim) {
        self.group = Self::bind(device, &self.layout, &self.view, &self.sampler, sim);
        self.revision = sim.revision.clone();
        self.picture = None;
    }

    /// Bring the picture up to date.
    fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, of: ViewUniform) {
        let pixels = self.pixels.each_ref().map(|p| p.load(Ordering::Relaxed));
        if pixels.contains(&0) {
            return; // not painted yet: `paint` draws straight to the window
        }
        // Some drivers always say zero; then the first guess, by the kind of card, stands.
        if let Some(ms) = self.clock.as_mut().and_then(|c| c.take(queue)).filter(|ms| *ms > 0.0) {
            self.coarse = ms / self.timed > if self.coarse { FAST } else { SLOW };
        }
        let revision = self.revision.load(Ordering::Relaxed);
        let moving = self.picture.as_ref().is_none_or(|p| p.revision != revision || bytemuck::bytes_of(&p.of) != bytemuck::bytes_of(&of));
        // Once things stand still there is time for all the pixels.
        let sharp = !(moving && self.coarse);
        let size = if sharp { pixels } else { pixels.map(|p| ((p as f32 * COARSE) as u32).max(1)) };
        if !moving && self.picture.as_ref().is_some_and(|p| p.sharp && p.size == size) {
            return;
        }
        let old = self.picture.take().filter(|p| p.size == size);
        let (view, group) = old.map(|p| (p.view, p.group)).unwrap_or_else(|| {
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("picture"),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("copy"),
                layout: &self.copy_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            (view, group)
        });
        let mut clock = self.clock.as_mut().filter(|c| !c.waiting);
        let marks = clock.as_ref().map(|c| wgpu::RenderPassTimestampWrites {
            query_set: &c.marks,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("picture"),
            timestamp_writes: marks,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: Default::default() })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        if let Some(c) = &mut clock {
            c.send(enc);
            self.timed = if sharp { 1.0 } else { COARSE * COARSE };
        }
        self.picture = Some(Picture { group, view, size, sharp, of, revision });
    }
}

/// egui paint callback; the `Renderer` lives in egui's callback resources.
pub struct Draw(pub ViewUniform, pub Option<Marker>);

impl egui_wgpu::CallbackTrait for Draw {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(r) = resources.get_mut::<Renderer>() {
            queue.write_buffer(&r.view, 0, bytemuck::bytes_of(&self.0));
            r.draw(device, queue, encoder, self.0);
        }
        if let Some(mark) = self.1.as_ref().and_then(Marker::mark) {
            encoder.on_submitted_work_done(move || drop(mark));
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(r) = resources.get::<Renderer>() {
            let size = info.viewport_in_pixels();
            r.pixels[0].store(size.width_px.max(0) as u32, Ordering::Relaxed);
            r.pixels[1].store(size.height_px.max(0) as u32, Ordering::Relaxed);
            match &r.picture {
                Some(p) => {
                    pass.set_pipeline(&r.copy);
                    pass.set_bind_group(0, &p.group, &[]);
                }
                None => {
                    pass.set_pipeline(&r.pipeline);
                    pass.set_bind_group(0, &r.group, &[]);
                }
            }
            pass.draw(0..3, 0..1);
        }
    }
}
