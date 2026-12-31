#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;

use std::sync::Arc;

use eframe::{egui, egui_wgpu, wgpu};
use projectile_cfd::config::{Quality, Scenario};
use projectile_cfd::settings::Layout;
use projectile_cfd::sim::Sim;
use projectile_cfd::units::Units;

/// `--shot out.png [--scenario N] [--time microseconds] [--field N]
/// [--quality 0-5] [--side] [--slice] [--library N] [--barrel N]
/// [--units metric|imperial] [--review 0-1] [--layout 0-2] [--tab 0-6]
/// [--size width height]
/// [--view 0-5] [--hide-projectile] [--compare] [--sound-room] [--on-muzzle]
/// [--drag x0 y0 x1 y1]... [--object file] [--projectile file]`
/// runs a case, saves a picture of the window and quits.
fn parse_args() -> app::Options {
    let mut o = app::Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut num = || args.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        match a.as_str() {
            "--scenario" => o.scenario = Scenario::ALL[(num() as usize).min(Scenario::ALL.len() - 1)],
            "--time" => o.shot_time = num() * 1e-6,
            "--field" => o.field = num() as usize,
            "--quality" => o.quality = Some(Quality::ALL[(num() as usize).min(Quality::ALL.len() - 1)]),
            "--drag" => {
                let d = [num(), num(), num(), num()];
                o.drags.push(d);
            }
            "--review" => o.review = Some(num()),
            "--library" => o.library = Some(num() as usize),
            "--barrel" => o.barrel = Some(num() as usize),
            "--units" => o.units = args.next().and_then(|v| Units::ALL.into_iter().find(|u| u.name().eq_ignore_ascii_case(&v))),
            "--layout" => o.layout = Some(Layout::ALL[(num() as usize).min(Layout::ALL.len() - 1)]),
            "--tab" => o.tab = Some(num() as usize),
            "--size" => {
                let s = [num(), num()];
                o.size = Some(s);
            }
            "--view" => o.model = num() as usize,
            "--compare" => o.compare = true,
            "--on-muzzle" => o.on_muzzle = true,
            "--sound-room" => o.sound_room = true,
            "--hide-projectile" => o.hide_projectile = true,
            "--object" => o.object = args.next().map(Into::into),
            "--projectile" => o.projectile = args.next().map(Into::into),
            "--slice" => o.slice = true,
            "--side" => o.side = true,
            "--shot" => o.shot = args.next().map(Into::into),
            _ => {}
        }
    }
    o
}

fn main() -> eframe::Result {
    let options = parse_args();
    let mut setup = egui_wgpu::WgpuSetupCreateNew::default();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter| Sim::device_descriptor(adapter));
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Projectile CFD")
            .with_inner_size(options.size.unwrap_or([1440.0, 860.0]))
            .with_min_inner_size([960.0, 600.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native("Projectile CFD", native, Box::new(|cc| Ok(Box::new(app::App::new(cc, options)?))))
}
