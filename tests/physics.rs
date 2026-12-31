//! Checks the solver against known gas dynamics. Needs a GPU.
//! Run with: cargo test --release -- --nocapture

use projectile_cfd::config::*;
use projectile_cfd::sim::{Ctrl, Sim};

fn run_until(sim: &mut Sim, t: f32) -> Ctrl {
    loop {
        sim.step(10);
        let c = sim.read_ctrl();
        assert!(c.time.is_finite() && c.dt > 0.0, "solver blew up: {c:?}");
        if c.time >= t {
            return c;
        }
    }
}

fn pressure(c: &[f32; 8], gamma: f32) -> f32 {
    (gamma - 1.0) * (c[4] - 0.5 * (c[1] * c[1] + c[2] * c[2] + c[3] * c[3]) / c[0])
}

fn close(name: &str, got: f32, want: f32, tol: f32) {
    println!("{name}: got {got:.4}, expected {want:.4} ({:+.2}%)", 100.0 * (got / want - 1.0));
    assert!((got / want - 1.0).abs() < tol, "{name}: got {got}, expected {want}");
}

/// Sod's shock tube has an exact solution.
#[test]
fn sod_shock_tube() {
    let cfg = Config {
        dims_override: Some([400, 8, 8]),
        calibre_mm: 100.0,
        domain_cal: 10.0,
        no_body: true,
        charge: Charge::HalfSpace,
        amb_molar: 28.97,
        gas_molar: 28.97,
        gas_gamma: 1.4,
        gas_covolume: 0.0,
        gas_mpa: 1.01325,
        gas_k: 288.15 * 1.25,
        turbulence: 0.0,
        radiation: 0.0,
        ..Config::default()
    };
    let mut sim = Sim::headless(&cfg);
    let (pl, rl) = (1.01325e6f32, 8.0 * cfg.amb_rho());
    let c0 = (pl / rl).sqrt();
    let c = run_until(&mut sim, 0.2 / c0);
    let cells = sim.read_cells();
    let tau = c.time * c0;
    let at = |xi: f32| cells[sim.index(((0.5 + xi * tau) * 400.0) as u32, 4, 4)];
    let left = at(0.5); // between the expansion and the contact
    let right = at(1.35); // between the contact and the shock
    close("star pressure", pressure(&left, 1.4) / pl, 0.30313, 0.01);
    close("star velocity", left[1] / left[0] / c0, 0.92745, 0.01);
    close("density left of contact", left[0] / rl, 0.42632, 0.02);
    close("density right of contact", right[0] / rl, 0.26557, 0.02);
    let mid = 0.5 * (0.26557 + 0.125) * rl;
    let front = (0..400).rev().find(|&i| cells[sim.index(i, 4, 4)][0] > mid).unwrap();
    close("shock speed", ((front as f32 + 1.0) / 400.0 - 0.5) / tau, 1.75216, 0.015);
    close("mass fraction ahead of shock + 1", 1.0 + at(2.2)[5], 1.0, 1e-4);
}

/// Sphere at Mach 2: drag coefficient.
#[test]
fn sphere_mach_2() {
    let mut cfg = Config::preset(Scenario::Sphere);
    cfg.speed = 2.0 * cfg.sound_speed();
    let mut sim = Sim::headless(&cfg);
    let t_unit = cfg.calibre() / cfg.speed;
    run_until(&mut sim, 12.0 * t_unit);
    let (mut sum, mut n) = (0.0, 0.0);
    let mut c = sim.read_ctrl();
    while c.time < 18.0 * t_unit {
        sim.step(7);
        c = sim.read_ctrl();
        sum += c.drag;
        n += 1.0;
    }
    close("sphere drag coefficient", cfg.drag_coefficient(sum / n, cfg.speed), 1.0, 0.08);
    println!("repairs: {}", c.repairs);
}

/// A closed-off expansion must conserve mass and energy, and must cool the gas.
#[test]
fn fireball_conserves_mass_and_energy() {
    let cfg = Config { no_body: true, radiation: 0.0, ..Config::preset(Scenario::Fireball) };
    let cfg = Config { quality: Quality::Low, fireball_at: 0.5, ..cfg };
    let mut sim = Sim::headless(&cfg);
    let total = |sim: &Sim| {
        sim.read_cells().iter().fold((0f64, 0f64, 0f64), |t, c| (t.0 + c[0] as f64, t.1 + c[4] as f64, t.2 + c[5] as f64))
    };
    let a = total(&sim);
    let t0 = sim.read_ctrl().max_t();
    let c = run_until(&mut sim, 1.2e-5);
    let b = total(&sim);
    close("mass", (b.0 / a.0) as f32, 1.0, 1e-3);
    close("energy", (b.1 / a.1) as f32, 1.0, 1e-3);
    close("hot gas mass", (b.2 / a.2) as f32, 1.0, 1e-3);
    println!("peak temperature {t0} K -> {} K", c.max_t());
    let core = sim.read_cells()[sim.index(64, 32, 32)];
    let t = pressure(&core, cfg.gas_gamma) * (1.0 / core[0] - 1e-3 * cfg.gas_covolume) / cfg.gas_r();
    println!("fireball core cooled to {t} K");
    assert!(t < 0.95 * cfg.gas_k);
}

/// Gas pressure in the barrel must push the projectile with (p - p_ambient) * area.
#[test]
fn barrel_force() {
    let cfg = Config { speed: 0.0, forces: false, ..Config::preset(Scenario::Muzzle) };
    let mut sim = Sim::headless(&cfg);
    sim.step(5);
    let c = sim.read_ctrl();
    let area = std::f32::consts::PI * cfg.calibre().powi(2) / 4.0;
    close("force on base", -c.drag, (cfg.gas_mpa * 1e6 - 101325.0) * area, 0.08);
}

/// Heavy piston moving slowly: the sealed gas follows p (V - b)^gamma = const, whether the
/// barrel is as short as drawn or goes on behind the workspace.
#[test]
fn barrel_adiabatic_expansion() {
    for gas_length_mm in [0.0, 120.0] {
        let cfg = Config { speed: 100.0, forces: false, radiation: 0.0, gas_length_mm, ..Config::preset(Scenario::Muzzle) };
        let mut sim = Sim::headless(&cfg);
        let drawn = cfg.start_x() - 0.5 * cfg.length() - cfg.to_params([0.5; 3]).barrel[0];
        let c = run_until(&mut sim, 0.35 * drawn / cfg.speed);
        let whole = drawn.max(gas_length_mm * 1e-3);
        let grown = (whole + c.px - cfg.start_x()) / whole;
        let area = std::f32::consts::PI * cfg.calibre().powi(2) / 4.0;
        let got = -c.drag / area + 101325.0;
        println!("{:.0} mm of gas, {:?} cells behind: expansion ratio {grown:.3}, repairs {}", whole * 1e3, cfg.column(), c.repairs);
        let b = cfg.gas_rho(cfg.gas_mpa * 1e6) * cfg.gas_covolume * 1e-3; // share taken by molecules
        let ratio = (1.0 - b) / (grown - b);
        close("pressure after expansion", got, cfg.gas_mpa * 1e6 * ratio.powf(cfg.gas_gamma), 0.05);
    }
}
/// Hot gas next to cold air at the same pressure must not make waves of its own, although
/// their heat capacities differ.
#[test]
fn gases_in_balance_stay_at_rest() {
    let cfg = Config {
        dims_override: Some([200, 8, 8]), calibre_mm: 100.0, domain_cal: 10.0, no_body: true,
        charge: Charge::HalfSpace, gas_mpa: 0.101325, gas_k: 1500.0, radiation: 0.0,
        ..Config::default()
    };
    let mut sim = Sim::headless(&cfg);
    sim.step(400);
    let c = sim.read_ctrl();
    println!("highest pressure {:.2}% above ambient", 100.0 * (c.max_p() / 101325.0 - 1.0));
    let t = sim.read_cells()[sim.index(20, 4, 4)];
    close("hot side temperature", pressure(&t, 1.24) * (1.0 / t[0] - 1e-3) / cfg.gas_r(), 1500.0, 0.01);
    assert!(c.max_p() < 1.02 * 101325.0);
}

/// Nose pressure must converge to the Rayleigh pitot value as the grid is refined.
#[test]
fn pitot_pressure_converges() {
    let error = |quality| {
        let mut cfg = Config { quality, ..Config::preset(Scenario::Sphere) };
        cfg.speed = 2.0 * cfg.sound_speed();
        let mut sim = Sim::headless(&cfg);
        let c = run_until(&mut sim, 6.0 * cfg.calibre() / cfg.speed);
        let ratio = c.max_p() / 101325.0;
        println!("{quality:?}: pitot ratio {ratio:.3} (exact 5.640)");
        (ratio / 5.640 - 1.0).abs()
    };
    let (low, medium, high) = (error(Quality::Low), error(Quality::Medium), error(Quality::High));
    assert!(high < medium && medium < low, "no convergence: {low} {medium} {high}");
    assert!(high < 0.05, "fine-grid error {high}");
}

/// Nose up must give lift, nose down the opposite, and level flight almost none.
#[test]
fn lift_follows_nose_angle() {
    let lift = |aoa_deg| {
        let cfg = Config { aoa_deg, quality: Quality::Low, ..Config::preset(Scenario::Flight) };
        let mut sim = Sim::headless(&cfg);
        let c = run_until(&mut sim, 4e-5);
        println!("nose angle {aoa_deg}: lift {:.3} N, drag {:.3} N", c.lift, c.drag);
        c.lift
    };
    let (up, level, down) = (lift(8.0), lift(0.0), lift(-8.0));
    assert!(up > 0.0 && down < 0.0 && level.abs() < 0.05 * up);
    close("symmetry", -down / up, 1.0, 0.05);
}

/// A blast wave reflecting off solid ground gives a higher pressure there than open air.
#[test]
fn ground_reflects_blast() {
    let peak = |ground| {
        let cfg = Config { no_body: true, quality: Quality::Low, ground, fireball_at: 0.5, ..Config::preset(Scenario::Fireball) };
        let mut sim = Sim::headless(&cfg);
        let mut peak = 0f32;
        while sim.read_ctrl().time < 6e-5 {
            sim.step(10);
            peak = peak.max(pressure(&sim.read_cells()[sim.index(64, 0, 32)], 1.4));
        }
        peak
    };
    let (open, solid) = (peak(false), peak(true));
    println!("ground overpressure: open {:.0} Pa, solid {:.0} Pa", open - 101325.0, solid - 101325.0);
    assert!(solid - 101325.0 > 1.6 * (open - 101325.0));
}

/// Changing the grid size mid-session must give the same run as starting with it.
#[test]
fn resizing_the_grid_restarts_cleanly() {
    let low = Config { quality: Quality::Low, ..Config::preset(Scenario::Muzzle) };
    let mut a = Sim::headless(&low);
    a.step(21);
    let first = a.read_ctrl();
    a.reset(&Config::preset(Scenario::Flight), [0.5; 3]);
    a.step(5);
    a.reset(&low, [0.5; 3]);
    a.step(21);
    let second = a.read_ctrl();
    assert_eq!((first.time, first.vx, first.drag), (second.time, second.vx, second.drag));
}