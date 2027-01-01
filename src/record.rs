//! Keeps moments of a run in graphics memory so that it can be reviewed.
//!
//! Recording covers the whole run: when the memory is full, every other moment is
//! dropped and later ones are taken half as often.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use eframe::wgpu;

use crate::sim::{sdf_layout, Ctrl};

const CTRL_BYTES: u64 = std::mem::size_of::<Ctrl>() as u64;
const MOST: u64 = 400;

pub struct Moment {
    data: wgpu::Buffer,
    stamp: wgpu::Buffer,
    ready: Arc<AtomicU8>,
    /// Read-outs at this moment; arrives a frame or two after recording.
    pub ctrl: Option<Ctrl>,
}

pub struct Recorder {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layouts: [wgpu::BindGroupLayout; 2],
    pipes: [wgpu::ComputePipeline; 2],
    pub moments: Vec<Moment>,
    spare: Vec<wgpu::Buffer>,
    dims: [u32; 3],
    budget: u64,
    interval: u32,
    next: u32,
}

impl Recorder {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("record"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/record.wgsl").into()),
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let buffer = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let image = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };
        let layouts = [[sdf_layout(0, compute), sdf_layout(1, compute), buffer], [buffer, image(3), image(4)]]
            .map(|e| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("record"), entries: &e }));
        let pipe = |i: usize, entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("record"),
                bind_group_layouts: &[&layouts[i]],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = [pipe(0, "pack"), pipe(1, "unpack")];
        Self {
            device: device.clone(),
            queue: queue.clone(),
            layouts,
            pipes,
            moments: Vec::new(),
            spare: Vec::new(),
            dims: [0; 3],
            budget: 0,
            interval: 1,
            next: 0,
        }
    }

    fn field_bytes(&self) -> u64 {
        8 * self.dims.iter().map(|&n| n as u64).product::<u64>()
    }
    /// How many moments fit in the memory allowed.
    pub fn capacity(&self) -> usize {
        (self.budget / (self.field_bytes() + CTRL_BYTES)).min(MOST) as usize
    }
    pub fn memory(&self) -> u64 {
        (self.moments.len() + self.spare.len()) as u64 * (self.field_bytes() + CTRL_BYTES)
    }
    /// Memory to use, in bytes; zero turns recording off.
    pub fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
        while self.moments.len() > self.capacity().max(1) {
            self.thin();
        }
        self.spare.clear();
    }
    /// Give all recording memory back.
    pub fn release(&mut self) {
        self.moments.clear();
        self.spare.clear();
    }
    /// Forget everything and start again at step 0.
    pub fn restart(&mut self, dims: [u32; 3]) {
        if dims != self.dims {
            self.moments.clear();
            self.spare.clear();
            self.dims = dims;
        }
        self.spare.extend(self.moments.drain(..).map(|m| m.data));
        self.interval = 4;
        self.next = 0;
    }
    pub fn due(&self, step: u32) -> bool {
        step >= self.next && self.capacity() >= 4
    }

    fn thin(&mut self) {
        let mut i = 0;
        let (keep, drop): (Vec<_>, Vec<_>) = self.moments.drain(..).partition(|_| {
            i += 1;
            i % 2 == 1
        });
        self.moments = keep;
        self.spare.extend(drop.into_iter().map(|m| m.data));
        self.interval *= 2;
    }

    fn run(&self, which: usize, tex: &[wgpu::TextureView; 2], data: &wgpu::Buffer, enc: &mut wgpu::CommandEncoder) {
        let view = |binding, t| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(t) };
        let first = [0, 3][which];
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("record"),
            layout: &self.layouts[which],
            entries: &[
                view(first, &tex[0]),
                view(first + 1, &tex[1]),
                wgpu::BindGroupEntry { binding: 2, resource: data.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipes[which]);
        pass.set_bind_group(0, &group, &[]);
        let [x, y, z] = self.dims;
        pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), z.div_ceil(4));
    }

    /// Room for one more moment. If the graphics card has no more, make do with what there is.
    fn more_memory(&mut self) -> Option<wgpu::Buffer> {
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let data = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("recorded moment"),
            size: self.field_bytes() + CTRL_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if pollster::block_on(self.device.pop_error_scope()).is_none() {
            return Some(data);
        }
        self.budget = self.memory();
        if self.capacity() < 4 {
            self.release();
            return None;
        }
        self.thin();
        self.spare.pop()
    }

    /// Keep the fields now on display, which belong to `step`.
    pub fn take(&mut self, step: u32, tex: &[wgpu::TextureView; 2], ctrl: &wgpu::Buffer) {
        if self.moments.len() >= self.capacity() {
            self.thin();
        }
        self.next = step + self.interval;
        let Some(data) = self.spare.pop().or_else(|| self.more_memory()) else { return };
        let stamp = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("recorded read-outs"),
            size: CTRL_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.run(0, tex, &data, &mut enc);
        enc.copy_buffer_to_buffer(ctrl, 0, &data, self.field_bytes(), CTRL_BYTES);
        enc.copy_buffer_to_buffer(ctrl, 0, &stamp, 0, CTRL_BYTES);
        self.queue.submit([enc.finish()]);
        let ready = Arc::new(AtomicU8::new(0));
        let flag = ready.clone();
        stamp.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
        self.moments.push(Moment { data, stamp, ready, ctrl: None });
    }

    /// Collect read-outs that have arrived.
    pub fn poll(&mut self) {
        for m in self.moments.iter_mut().rev().filter(|m| m.ctrl.is_none()) {
            if m.ready.load(Ordering::Acquire) == 1 {
                m.ctrl = Some(*bytemuck::from_bytes(&m.stamp.slice(..).get_mapped_range()));
                m.stamp.unmap();
            }
        }
    }

    /// Put a recorded moment back on display.
    pub fn show(&self, i: usize, tex: &[wgpu::TextureView; 2], view_ctrl: &wgpu::Buffer) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.run(1, tex, &self.moments[i].data, &mut enc);
        enc.copy_buffer_to_buffer(&self.moments[i].data, self.field_bytes(), view_ctrl, 0, CTRL_BYTES);
        self.queue.submit([enc.finish()]);
    }
}