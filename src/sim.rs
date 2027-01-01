//! Owns the GPU buffers and compute pipelines and advances the flow.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;

use crate::config::{Config, Params, Pickup, Quality, COLUMN, MICS};
use crate::import::{Import, Solid};
use crate::pace::Mark;
use crate::record::Recorder;
use crate::sound::{Air, Pulse};

pub const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const SOLVER_WGSL: &str = include_str!("shaders/solver.wgsl");
const CELL_BYTES: u64 = 32;
/// Steps kept on the graphics card between read-outs, and the most kept here.
const TRACE_STEPS: u32 = 256;
const TRACE_BYTES: u64 = TRACE_STEPS as u64 * 32;
const MOST_TRACE: usize = 500_000;

/// Least distance from the muzzle at which to pick up sound, in calibres.
pub const SOUND_CALIBRES: f32 = 12.0;

/// The strongest pulse at a microphone.
#[derive(Clone, Copy, Debug)]
pub struct Heard {
    pub pulse: Pulse,
    /// As recorded in the workspace.
    pub here: Pulse,
    pub pickup: Pickup,
    pub too_close: bool,
    pub in_gas: bool,
}

/// Pressures at one time step, Pa. Negative: nothing to measure there.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Trace {
    pub time: f32,
    pub breech: f32,
    /// Beside the jet at the muzzle.
    pub muzzle: f32,
    pub mics: [f32; MICS],
    /// Burnt gas has reached the microphone's pick-up point.
    pub hot: [bool; MICS],
}

/// Mirror of `Ctrl` in solver.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Ctrl {
    max_wave: u32,
    force: [i32; 3],
    max_t: u32,
    min_t: u32,
    max_p: u32,
    pub repairs: u32,
    pub time: f32,
    pub dt: f32,
    pub px: f32,
    pub vx: f32,
    pending: u32,
    pub shift: u32,
    pub steps: u32,
    pad0: u32,
    pub drag: f32,
    pub lift: f32,
    pub side: f32,
    pad1: f32,
    pub probe_t: f32,
    pub probe_p: f32,
    pub probe_v: f32,
    pub probe_y: f32,
    obj_force: [i32; 3],
    contact: i32,
    pub obj_x: f32,
    pub obj_v: f32,
    pub hits: u32,
    /// Closing speed at the first hit.
    pub hit_speed: f32,
    contact_n: i32,
    /// Gas force on the imported object.
    pub push: [f32; 3],
}

impl Ctrl {
    pub fn max_t(&self) -> f32 {
        f32::from_bits(self.max_t)
    }
    pub fn min_t(&self) -> f32 {
        f32::from_bits(self.min_t)
    }
    pub fn max_p(&self) -> f32 {
        f32::from_bits(self.max_p)
    }
}

/// What the solver has to allow for: an imported projectile and an imported object.
type Contents = [bool; 2];

#[derive(Clone)]
struct Pipelines {
    contents: Contents,
    init: wgpu::ComputePipeline,
    ghost1: wgpu::ComputePipeline,
    control: wgpu::ComputePipeline,
    stage1: wgpu::ComputePipeline,
    ghost2: wgpu::ComputePipeline,
    stage2: wgpu::ComputePipeline,
    export: wgpu::ComputePipeline,
}

const IDLE: u8 = 0;
const WAITING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

pub struct Sim {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipe_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pipes: Pipelines,
    /// Those built earlier for other contents.
    other_pipes: Vec<Pipelines>,
    pub cfg: Config,
    dims: [u32; 3],
    pub params: wgpu::Buffer,
    ctrl: wgpu::Buffer,
    /// Positions and read-outs belonging to the fields on display, live or recorded.
    pub view_ctrl: wgpu::Buffer,
    /// Goes up whenever what is on display may have changed.
    pub revision: Arc<AtomicU64>,
    pub record: Recorder,
    /// Barrel and microphone pressures of every step read back so far.
    pub trace: Vec<Trace>,
    traced: u32,
    steps: u32,
    cells: [wgpu::Buffer; 3],
    pub tex: [wgpu::TextureView; 2],
    /// Distance fields of the imported projectile and object.
    pub sdf: [wgpu::TextureView; 2],
    pub sdf_sampler: wgpu::Sampler,
    /// [parity][ghost1, stage1, ghost2, stage2]
    groups: [[wgpu::BindGroup; 4]; 2],
    parity: usize,
    staging: wgpu::Buffer,
    staging_state: Arc<AtomicU8>,
    generation: u64,
    staging_generation: u64,
}

pub fn sdf_layout(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

pub fn sampler_layout(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Upload a distance field; a single "far away" voxel stands in for "no shape".
fn make_sdf(device: &wgpu::Device, queue: &wgpu::Queue, solid: Option<&Solid>) -> wgpu::TextureView {
    let (d, data) = match solid {
        Some(s) => (s.dims, s.sdf.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect()),
        None => ([1; 3], vec![half::f16::from_f32(1000.0).to_bits()]),
    };
    let size = wgpu::Extent3d { width: d[0], height: d[1], depth_or_array_layers: d[2] };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("distance field"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        tex.as_image_copy(),
        bytemuck::cast_slice(&data),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * d[0]), rows_per_image: Some(d[1]) },
        size,
    );
    tex.create_view(&Default::default())
}

fn make_fields(device: &wgpu::Device, dims: [u32; 3]) -> ([wgpu::Buffer; 3], [wgpu::TextureView; 2]) {
    let bytes = dims.iter().map(|&n| n as u64).product::<u64>() * CELL_BYTES;
    let cells = ["cells A", "cells B", "cells C"].map(|l| storage(device, l, bytes));
    let tex = ["fields 0", "fields 1"].map(|label| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default())
    });
    (cells, tex)
}

#[allow(clippy::too_many_arguments)]
fn make_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    ctrl: &wgpu::Buffer,
    cells: &[wgpu::Buffer; 3],
    tex: &[wgpu::TextureView; 2],
    sdf: &[wgpu::TextureView; 2],
    sampler: &wgpu::Sampler,
) -> [[wgpu::BindGroup; 4]; 2] {
    fn buf(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
    }
    let group = |src: usize, base: usize, dst: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("solver"),
            layout,
            entries: &[
                buf(0, params),
                buf(1, &cells[src]),
                buf(2, &cells[base]),
                buf(3, &cells[dst]),
                buf(4, ctrl),
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&tex[0]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&tex[1]) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&sdf[0]) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&sdf[1]) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    };
    // The current state lives in A (parity 0) or C (parity 1).
    [(0, 2), (2, 0)].map(|(a, c)| [group(a, a, 1), group(1, 1, c), group(c, c, a), group(a, 1, c)])
}

/// Whether the card last asked for shares the processor's memory. A `wgpu::Device` does not
/// tell, and the view wants to know.
pub(crate) static INTEGRATED: AtomicBool = AtomicBool::new(false);

impl Sim {
    /// Limits the solver needs; big grids exceed the WebGPU default buffer sizes.
    pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
        INTEGRATED.store(adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu, Ordering::Relaxed);
        wgpu::DeviceDescriptor {
            label: Some("projectile-cfd"),
            // To see how long drawing takes; the program works without.
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: adapter.limits(),
            ..Default::default()
        }
    }

    /// GPU without a window, for the tests.
    pub fn headless(cfg: &Config) -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("no GPU found");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Self::device_descriptor(&adapter))).expect("no GPU device");
        Self::new(&device, &queue, cfg)
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, cfg: &Config) -> Self {
        let (layout, pipe_layout, module) = Self::prepare(device);
        let pipes = Self::compile(device, &pipe_layout, &module, Self::contents(cfg));
        let fields = make_fields(device, cfg.dims());
        Self::assemble(device, queue, (layout, pipe_layout, module), pipes, fields, cfg)
    }

    /// A second simulation on the same graphics card, or nothing if it has no room.
    pub fn twin(&self, cfg: &Config) -> Option<Self> {
        let fields = self.try_fields(cfg.dims())?;
        let shared = (self.layout.clone(), self.pipe_layout.clone(), self.module.clone());
        let contents = Self::contents(cfg);
        let known = std::iter::once(&self.pipes).chain(&self.other_pipes).find(|p| p.contents == contents);
        let pipes = known.cloned().unwrap_or_else(|| Self::compile(&self.device, &self.pipe_layout, &self.module, contents));
        Some(Self::assemble(&self.device, &self.queue, shared, pipes, fields, cfg))
    }

    fn contents(cfg: &Config) -> Contents {
        Self::solids(cfg).map(|s| s.is_some())
    }

    fn prepare(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout, wgpu::ShaderModule) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solver"),
            source: wgpu::ShaderSource::Wgsl(format!("{COMMON_WGSL}\n{SOLVER_WGSL}").into()),
        });
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let image = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solver"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                buffer(1, ro),
                buffer(2, ro),
                buffer(3, rw),
                buffer(4, rw),
                image(5),
                image(6),
                sdf_layout(7, wgpu::ShaderStages::COMPUTE),
                sdf_layout(8, wgpu::ShaderStages::COMPUTE),
                sampler_layout(9, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("solver"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        (layout, pl, module)
    }

    fn compile(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, contents: Contents) -> Pipelines {
        let [body, object] = contents.map(|c| c as u32 as f64);
        let constants = [("HAS_MESH_BODY", body), ("HAS_OBJECT", object)];
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                cache: None,
            })
        };
        Pipelines {
            contents,
            init: pipe("init"),
            ghost1: pipe("ghost1"),
            control: pipe("control"),
            stage1: pipe("stage1"),
            ghost2: pipe("ghost2"),
            stage2: pipe("stage2"),
            export: pipe("export_fields"),
        }
    }

    fn assemble(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (layout, pipe_layout, module): (wgpu::BindGroupLayout, wgpu::PipelineLayout, wgpu::ShaderModule),
        pipes: Pipelines,
        (cells, tex): ([wgpu::Buffer; 3], [wgpu::TextureView; 2]),
        cfg: &Config,
    ) -> Self {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ctrl_size = std::mem::size_of::<Ctrl>() as u64;
        let ctrl = storage(device, "ctrl", ctrl_size + TRACE_BYTES + 16 * COLUMN as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ctrl readback"),
            size: ctrl_size + TRACE_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dims = cfg.dims();
        let sdf_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("distance field"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sdf = Self::solids(cfg).map(|s| make_sdf(device, queue, s));
        let groups = make_groups(device, &layout, &params, &ctrl, &cells, &tex, &sdf, &sdf_sampler);
        let mut sim = Self {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            pipe_layout,
            module,
            pipes,
            other_pipes: Vec::new(),
            cfg: cfg.clone(),
            dims,
            params,
            ctrl,
            view_ctrl: storage(device, "view ctrl", ctrl_size),
            revision: Arc::default(),
            record: Recorder::new(device, queue),
            trace: Vec::new(),
            traced: 0,
            steps: 0,
            cells,
            tex,
            sdf,
            sdf_sampler,
            groups,
            parity: 0,
            staging,
            staging_state: Arc::new(AtomicU8::new(IDLE)),
            generation: 0,
            staging_generation: 0,
        };
        sim.reset(cfg, [0.5; 3]);
        sim
    }

    pub fn memory_mb(&self) -> f32 {
        let n: u64 = self.dims.iter().map(|&n| n as u64).product();
        (n * (3 * CELL_BYTES + 16)) as f32 / 1e6
    }

    pub fn cell_count(&self) -> u64 {
        self.dims.iter().map(|&n| n as u64).product()
    }

    fn solids(cfg: &Config) -> [Option<&Solid>; 2] {
        [cfg.active_body(), cfg.object.as_ref()].map(|i| i.map(|i: &Import| i.solid.as_ref()))
    }

    /// New buffers for `dims`, or nothing if the graphics card has no room for them.
    fn try_fields(&self, dims: [u32; 3]) -> Option<([wgpu::Buffer; 3], [wgpu::TextureView; 2])> {
        let bytes = dims.iter().map(|&n| n as u64).product::<u64>() * CELL_BYTES;
        let limits = self.device.limits();
        if bytes > limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64) {
            return None;
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let fields = make_fields(&self.device, dims);
        let failed = [self.device.pop_error_scope(), self.device.pop_error_scope()].map(pollster::block_on);
        failed.iter().all(Option::is_none).then_some(fields)
    }

    /// Restart from t = 0. Returns true when textures were recreated. If the grid does not fit
    /// in graphics memory a lower one is used, which `self.cfg.quality` then tells.
    pub fn reset(&mut self, cfg: &Config, probe: [f32; 3]) -> bool {
        let resized = cfg.dims() != self.dims;
        let id = |s: Option<&Solid>| s.map(std::ptr::from_ref);
        let reshaped = Self::solids(cfg).map(id) != Self::solids(&self.cfg).map(id);
        if reshaped {
            self.sdf = Self::solids(cfg).map(|s| make_sdf(&self.device, &self.queue, s));
        }
        let contents = Self::contents(cfg);
        if contents != self.pipes.contents {
            let known = self.other_pipes.iter().position(|p| p.contents == contents);
            let next = known.map(|i| self.other_pipes.swap_remove(i))
                .unwrap_or_else(|| Self::compile(&self.device, &self.pipe_layout, &self.module, contents));
            self.other_pipes.push(std::mem::replace(&mut self.pipes, next));
        }
        self.cfg = cfg.clone();
        if resized {
            // Release the old grid first so both never have to fit in memory.
            self.cells.iter().for_each(|b| b.destroy());
            self.record.release();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            (self.cells, self.tex) = loop {
                if let Some(f) = self.try_fields(self.cfg.dims()) {
                    break f;
                }
                let lower = Quality::ALL.iter().rev().find(|q| (**q as u32) < self.cfg.quality as u32);
                self.cfg.quality = *lower.expect("no room for even the smallest grid");
            };
            self.dims = self.cfg.dims();
        }
        if resized || reshaped {
            self.groups = make_groups(
                &self.device, &self.layout, &self.params, &self.ctrl, &self.cells, &self.tex, &self.sdf, &self.sdf_sampler,
            );
        }
        self.parity = 0;
        self.generation += 1;
        self.set_probe(probe);
        let mut c = Ctrl::zeroed();
        c.px = cfg.start_x();
        c.vx = cfg.speed;
        c.obj_x = cfg.object_centre()[0];
        c.min_t = f32::MAX.to_bits();
        self.queue.write_buffer(&self.ctrl, 0, bytemuck::bytes_of(&c));
        let rest = cfg.column_start();
        if !rest.is_empty() {
            self.queue.write_buffer(&self.ctrl, std::mem::size_of::<Ctrl>() as u64 + TRACE_BYTES, bytemuck::cast_slice(&rest));
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        // Parity 1, stage1 writes buffer A, which is the current state for parity 0.
        self.pass(&mut enc, &[(&self.pipes.init, &self.groups[1][1])]);
        self.encode_export(&mut enc);
        self.queue.submit([enc.finish()]);
        self.steps = 0;
        self.trace.clear();
        self.traced = 0;
        self.record.restart(self.dims);
        self.record_if_due();
        resized || reshaped
    }

    fn changed(&self) {
        self.revision.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_probe(&self, probe: [f32; 3]) {
        self.changed();
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.cfg.to_params(probe)));
    }

    fn pass(&self, enc: &mut wgpu::CommandEncoder, work: &[(&wgpu::ComputePipeline, &wgpu::BindGroup)]) {
        let mut p = enc.begin_compute_pass(&Default::default());
        for (pipe, group) in work {
            p.set_pipeline(pipe);
            p.set_bind_group(0, *group, &[]);
            if std::ptr::eq(*pipe, &self.pipes.control) {
                p.dispatch_workgroups(1, 1, 1);
            } else {
                let [x, y, z] = self.dims;
                p.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), z.div_ceil(4));
            }
        }
    }

    /// Refresh the display fields from the current state.
    fn encode_export(&self, enc: &mut wgpu::CommandEncoder) {
        self.changed();
        // Runs before anything in `enc`; the minimum starts high and is lowered.
        self.queue.write_buffer(&self.ctrl, 20, bytemuck::bytes_of(&f32::MAX.to_bits()));
        // Clear max/min statistics (bytes 16..28), then rebuild them.
        enc.clear_buffer(&self.ctrl, 16, Some(4));
        enc.clear_buffer(&self.ctrl, 24, Some(4));
        self.pass(enc, &[(&self.pipes.export, &self.groups[self.parity][0])]);
        enc.copy_buffer_to_buffer(&self.ctrl, 0, &self.view_ctrl, 0, self.view_ctrl.size());
    }

    fn record_if_due(&mut self) {
        if self.record.due(self.steps) {
            self.record.take(self.steps, &self.tex, &self.ctrl);
        }
    }

    /// Display recorded moment `i`. The simulation itself is not touched.
    pub fn show_recorded(&self, i: usize) {
        self.changed();
        self.record.show(i, &self.tex, &self.view_ctrl);
    }

    /// Display the present state of the simulation again.
    pub fn show_live(&self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_export(&mut enc);
        self.queue.submit([enc.finish()]);
    }

    /// Advance `n` time steps and refresh the display fields.
    pub fn step(&mut self, n: u32) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        // Windows resets a graphics card that is busy with one job for two seconds.
        // Integrated graphics manage about 25 million cells a second.
        let batch = (15_000_000 / self.cell_count()).max(1) as u32;
        for i in 0..n {
            if i > 0 && i % batch == 0 {
                let next = self.device.create_command_encoder(&Default::default());
                self.queue.submit([std::mem::replace(&mut enc, next).finish()]);
            }
            let g = &self.groups[self.parity];
            let p = &self.pipes;
            self.pass(
                &mut enc,
                &[(&p.ghost1, &g[0]), (&p.control, &g[0]), (&p.stage1, &g[1]), (&p.ghost2, &g[2]), (&p.stage2, &g[3])],
            );
            self.parity ^= 1;
        }
        self.encode_export(&mut enc);
        self.queue.submit([enc.finish()]);
        self.steps += n;
        self.record_if_due();
    }

    /// Let go of `mark` once the card has done everything handed to it so far.
    pub fn when_done(&self, mark: Option<Mark>) {
        self.queue.on_submitted_work_done(move || drop(mark));
    }

    /// Non-blocking: returns the newest finished readback and starts another.
    pub fn poll_ctrl(&mut self) -> Option<Ctrl> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.record.poll();
        let mut result = None;
        match self.staging_state.load(Ordering::Acquire) {
            WAITING => return None,
            READY => {
                let data = self.staging.slice(..).get_mapped_range().to_vec();
                self.staging.unmap();
                // Drop values that belong to a run that has since been restarted.
                if self.staging_generation == self.generation {
                    result = Some(self.take_in(&data));
                }
            }
            FAILED | IDLE => {}
            _ => unreachable!(),
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.ctrl, 0, &self.staging, 0, self.staging.size());
        self.queue.submit([enc.finish()]);
        self.staging_state.store(WAITING, Ordering::Release);
        self.staging_generation = self.generation;
        let state = self.staging_state.clone();
        self.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
        });
        result
    }

    fn read_blocking(&self, src: &wgpu::Buffer) -> Vec<u8> {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: src.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &buf, 0, src.size());
        self.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("GPU readback failed"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU lost");
        let data = buf.slice(..).get_mapped_range().to_vec();
        data
    }

    pub fn read_ctrl(&self) -> Ctrl {
        *bytemuck::from_bytes(&self.read_blocking(&self.ctrl)[..std::mem::size_of::<Ctrl>()])
    }

    /// Wait for the newest read-outs and add the steps since the last ones to the trace.
    pub fn read_trace(&mut self) -> Ctrl {
        let data = self.read_blocking(&self.ctrl);
        self.take_in(&data)
    }

    fn take_in(&mut self, data: &[u8]) -> Ctrl {
        let (head, tail) = data.split_at(std::mem::size_of::<Ctrl>());
        let tail = &tail[..TRACE_BYTES as usize];
        let c: Ctrl = *bytemuck::from_bytes(head);
        let rows: Vec<[f32; 8]> = bytemuck::pod_collect_to_vec(tail);
        for step in self.traced.max(c.steps.saturating_sub(TRACE_STEPS))..c.steps {
            let r = rows[(step % TRACE_STEPS) as usize];
            if self.trace.len() < MOST_TRACE {
                let hot = std::array::from_fn(|m| r[6] as u32 >> m & 1 == 1);
                self.trace.push(Trace { time: r[0], breech: r[1], muzzle: r[7], mics: [r[2], r[3], r[4], r[5]], hot });
            }
        }
        self.traced = self.traced.max(c.steps);
        c
    }

    /// [time, pressure] wherever there was something to measure.
    pub fn pressures(&self, value: impl Fn(&Trace) -> f32) -> Vec<[f32; 2]> {
        self.trace.iter().filter(|t| value(t) >= 0.0).map(|t| [t.time, value(t)]).collect()
    }

    /// What a microphone hears, or nothing if no pulse has reached its pick-up point.
    pub fn hear(&self, mic: usize) -> Option<Heard> {
        let k = self.cfg.pickup(mic)?;
        let record = self.pressures(|t| t.mics[mic]);
        let here = Pulse::strongest(&record, self.cfg.amb_kpa * 1e3)?;
        let air = Air { pressure: self.cfg.amb_kpa * 1e3, sound_speed: self.cfg.sound_speed(), gamma: self.cfg.gamma };
        Some(Heard {
            pulse: here.carried(k.near, k.far, air),
            here,
            pickup: k,
            // Closer in, the blast is still being fed by the jet and reads too low.
            too_close: k.near < k.far && k.near < SOUND_CALIBRES * self.cfg.calibre(),
            in_gas: self.trace.iter().any(|t| t.hot[mic]),
        })
    }

    /// Raw state: [rho, rho u, rho v, rho w, E, rho Y, signed distance, sensor] per cell.
    pub fn read_cells(&self) -> Vec<[f32; 8]> {
        let bytes = self.read_blocking(&self.cells[self.parity * 2]);
        bytemuck::cast_slice(&bytes).to_vec()
    }

    /// Display field 0 (temperature, pressure ratio, density edge, hot-gas share) or 1.
    pub fn read_display(&self, which: usize) -> Vec<[f32; 4]> {
        let [x, y, z] = self.dims;
        assert_eq!(x * 8 % 256, 0, "row size must suit a texture copy");
        let buf = storage(&self.device, "display copy", (x * y * z) as u64 * 8);
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.tex[which].texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(x * 8), rows_per_image: Some(y) },
            },
            wgpu::Extent3d { width: x, height: y, depth_or_array_layers: z },
        );
        self.queue.submit([enc.finish()]);
        let bytes = self.read_blocking(&buf);
        bytemuck::cast_slice::<u8, [u16; 4]>(&bytes).iter().map(|c| c.map(|v| half::f16::from_bits(v).to_f32())).collect()
    }

    pub fn read_view_ctrl(&self) -> Ctrl {
        *bytemuck::from_bytes(&self.read_blocking(&self.view_ctrl))
    }

    pub fn index(&self, x: u32, y: u32, z: u32) -> usize {
        (x + self.dims[0] * (y + self.dims[1] * z)) as usize
    }
}
