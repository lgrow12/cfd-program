//! Draws the 3D workspace inside the egui window.

use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};

use crate::sim::{sampler_layout, sdf_layout, Sim, COMMON_WGSL};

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

pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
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
        Self { pipeline, layout, view, sampler, group }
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
    }
}

/// egui paint callback; the `Renderer` lives in egui's callback resources.
pub struct Draw(pub ViewUniform);

impl egui_wgpu::CallbackTrait for Draw {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(r) = resources.get::<Renderer>() {
            queue.write_buffer(&r.view, 0, bytemuck::bytes_of(&self.0));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(r) = resources.get::<Renderer>() {
            pass.set_pipeline(&r.pipeline);
            pass.set_bind_group(0, &r.group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
