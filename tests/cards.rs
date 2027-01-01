//! The result must not depend on the graphics card, nor on how hard the gas pushes.

use eframe::wgpu;
use projectile_cfd::config::*;
use projectile_cfd::sim::Sim;

/// Every card and driver in this computer must give the same run. An older Intel driver
/// once lost updates to the wave speed and forces, which doubled the time step.
#[test]
fn every_card_gives_the_same_run() {
    let cfg = Config { quality: Quality::Low, ..Config::preset(Scenario::Muzzle) };
    let instance = wgpu::Instance::new(&Default::default());
    let mut first = None;
    for adapter in pollster::block_on(async { instance.enumerate_adapters(wgpu::Backends::VULKAN) }) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&Sim::device_descriptor(&adapter))) else { continue };
        let mut sim = Sim::new(&device, &queue, &cfg);
        for _ in 0..10 {
            sim.step(12);
        }
        let c = sim.read_ctrl();
        println!("{} ({:?}): {:.3} us, {:.3} m/s, {:.1} N, {:.0} K", info.name, info.backend, c.time * 1e6, c.vx, c.drag, c.max_t());
        let got = [c.time, c.vx, c.drag, c.max_t(), c.max_p()];
        let want = *first.get_or_insert(got);
        assert!(got.iter().zip(want).all(|(a, b)| (a / b - 1.0).abs() < 1e-3), "{got:?} against {want:?}");
    }
}

/// Forces are added up in whole numbers, which must not overflow in thin air.
#[test]
fn strong_gas_in_thin_air_pushes_the_right_way() {
    let cfg = Config { speed: 0.0, forces: false, amb_kpa: 5.0, gas_mpa: 150.0, quality: Quality::High, domain_cal: 10.0, ..Config::preset(Scenario::Muzzle) };
    let mut sim = Sim::headless(&cfg);
    sim.step(5);
    let push = -sim.read_ctrl().drag;
    let want = cfg.gas_mpa * 1e6 * std::f32::consts::PI * cfg.calibre().powi(2) / 4.0;
    println!("push {push:.0} N, expected {want:.0}");
    assert!((push / want - 1.0).abs() < 0.08);
}
