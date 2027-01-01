//! Times the solver and the 3D view on any graphics card in the machine, and prints a
//! fingerprint of the gas so that two versions of the solver can be compared.
//!
//!     cargo run --release --example bench -- [card] [--backend vulkan|dx12] [--quality 0-5]
//!         [--steps N] [--object file] [--no-view] [--trace]
//!
//! `card` is part of the card's name, such as "intel". Without it every card is tried.

use std::sync::Arc;
use std::time::Instant;

use bytemuck::Zeroable;
use eframe::egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use eframe::{egui, wgpu};
use projectile_cfd::config::*;
use projectile_cfd::import::{Import, Solid};
use projectile_cfd::render::{Camera, Draw, Renderer, ViewUniform};
use projectile_cfd::sim::Sim;

fn fingerprint(sim: &Sim) -> u64 {
    let cells = sim.read_cells();
    // FNV-1a over the raw numbers of the gas; solids hold helper values only.
    cells.iter().filter(|c| c[6] > 0.0).flat_map(|c| &c[..6]).fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut card, mut quality, mut steps, mut object) = (String::new(), Quality::Medium, 60u32, None);
    let (mut backend, mut views, mut trace) = (String::new(), true, false);
    while let Some(a) = args.next() {
        let mut next = || args.next().expect("a value");
        match a.as_str() {
            "--quality" => quality = Quality::ALL[next().parse::<usize>().unwrap()],
            "--steps" => steps = next().parse().unwrap(),
            "--backend" => backend = next().to_lowercase(),
            "--no-view" => views = false,
            "--trace" => trace = true,
            "--object" => object = Some(next()),
            _ => card = a.to_lowercase(),
        }
    }
    let part = object.map(|f| {
        let t = Instant::now();
        let s = Solid::load(std::path::Path::new(&f)).unwrap();
        println!("{f}: {:?} voxels in {:.2} s", s.dims, t.elapsed().as_secs_f32());
        Import::new(Arc::new(s))
    });
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    for adapter in pollster::block_on(async { instance.enumerate_adapters(wgpu::Backends::PRIMARY) }) {
        let info = adapter.get_info();
        let has = |text: String, part: &str| text.to_lowercase().contains(part);
        if info.device_type == wgpu::DeviceType::Cpu || !has(info.name.clone(), &card) || !has(format!("{:?}", info.backend), &backend) {
            continue;
        }
        println!("== {} ({:?})", info.name, info.backend);
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&Sim::device_descriptor(&adapter))) else {
            println!("   cannot be used");
            continue;
        };
        for scenario in [Scenario::Muzzle, Scenario::Flight] {
            let mut cfg = Config { quality, ..Config::preset(scenario) };
            if let Some(p) = &part {
                cfg.object = Some(p.clone());
                cfg.orient_object();
                if !cfg.has_barrel() {
                    cfg.fit_workspace(true);
                }
            }
            if trace {
                let mut sim = Sim::new(&device, &queue, &cfg);
                for _ in 0..70 {
                    sim.step(1);
                    let c = sim.read_ctrl();
                    println!("{:3} t {:.4} us dt {:.4e} vx {:.3} drag {:.3} maxT {:.1} minT {:.1} maxP {:.4e} repairs {}", c.steps, c.time * 1e6, c.dt, c.vx, c.drag, c.max_t(), c.min_t(), c.max_p(), c.repairs);
                }
                continue;
            }
            let t = Instant::now();
            let mut sim = Sim::new(&device, &queue, &cfg);
            sim.read_ctrl();
            let ready = t.elapsed().as_secs_f32();
            let mut time = |n: u32| {
                // The fastest stretch, as other programs may be using the card too.
                let (mut left, mut best) = (n, f32::MAX);
                while left > 0 {
                    let k = left.min(10);
                    let t = Instant::now();
                    sim.step(k);
                    sim.read_ctrl();
                    best = best.min(t.elapsed().as_secs_f32() * 1e3 / k as f32);
                    left -= k;
                }
                best
            };
            time(10); // warm up
            let early = time(steps);
            time(3 * steps);
            let late = time(steps);
            println!(
                "{:18} {:?}: ready in {ready:.2} s, {early:.2} ms per step early on, {late:.2} later; {:.2} us, gas {:016x}",
                scenario.name(), cfg.dims(), sim.read_ctrl().time * 1e6, fingerprint(&sim)
            );
            if views {
                draw(&device, &queue, &sim);
            }
        }
    }
}

/// Time to draw the 3D view at the size it has in a new window.
fn draw(device: &wgpu::Device, queue: &wgpu::Queue, sim: &Sim) {
    let format = wgpu::TextureFormat::Bgra8Unorm;
    let [w, h] = [804u32, 776];
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut resources = CallbackResources::default();
    resources.insert(Renderer::new(device, format, sim));
    let screen = ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: 1.0 };
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32));
    let amb = sim.cfg.amb_k();
    for (name, flags, solids) in [("cutaway", 1, 0), ("whole", 0, 0), ("x-ray", 0, 1)] {
        let mut v = ViewUniform::zeroed();
        v.set_camera(&Camera::PERSPECTIVE, sim.cfg.size(), w as f32 / h as f32);
        v.mode = [0, flags, 220, solids];
        v.slices = [-1.0, -1.0, -1.0, 1.0];
        v.temp = [150.0, amb, 1500.0, 0.01];
        v.press = [0.1, 100.0, 1000.0, 8.0];
        let frames = 10;
        let mut best = f32::MAX;
        for _ in 0..=frames {
            let t = Instant::now();
            // Turn a little each time, as when dragging, so that nothing can be reused.
            v.eye[0] += 1e-6;
            let callback = Draw(v, None);
            let mut enc = device.create_command_encoder(&Default::default());
            let extra = callback.prepare(device, queue, &screen, &mut enc, &mut resources);
            {
                let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations::default(),
                    })],
                    ..Default::default()
                });
                let info = egui::PaintCallbackInfo { viewport: rect, clip_rect: rect, pixels_per_point: 1.0, screen_size_px: [w, h] };
                callback.paint(info, &mut pass.forget_lifetime(), &resources);
            }
            queue.submit(extra.into_iter().chain([enc.finish()]));
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            best = best.min(t.elapsed().as_secs_f32() * 1e3);
        }
        println!("    view, {name}: {:.1} ms", best);
    }
}
