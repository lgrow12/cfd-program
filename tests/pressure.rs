//! Barrel pressure and sound, against theory and published measurements. Needs a GPU.

use projectile_cfd::config::*;
use projectile_cfd::sim::Sim;
use projectile_cfd::sound::*;

fn air(c: &Config) -> Air {
    Air { pressure: c.amb_kpa * 1e3, sound_speed: c.sound_speed(), gamma: c.gamma }
}

fn run(cfg: &Config, t: f32) -> Sim {
    let mut sim = Sim::headless(cfg);
    while sim.read_trace().time < t {
        sim.step(100);
    }
    sim
}

#[test]
fn gunshots() {
    let pick = std::env::var("SHOT").unwrap_or("M855".into());
    let p = LIBRARY.iter().find(|p| p.name.contains(&pick)).unwrap();
    for (cal, time) in [(18.0, 3e-4), (36.0, 5e-4), (60.0, 7e-4)] {
        let mut c = Config::preset(Scenario::Muzzle);
        p.apply(&mut c);
        if pick == "M855" { p.apply_barrel(&mut c, [14.5, 878.0]); }
        let k = 18.0 / cal;
        (c.domain_cal, c.start, c.barrel_end) = (cal, c.start * k + 0.12, c.barrel_end * k + 0.12);
        c.mics = [Some([-760.0, 60.0, 0.0]), Some([0.0, 0.0, -1000.0]), Some([1000.0, 0.0, -1000.0]), Some([0.0, 0.0, -5000.0])];
        let start = std::time::Instant::now();
        let sim = run(&c, time);
        print!("{pick} {cal} cal, {:.1} cells/cal, breech now {:.1} of {:.1} MPa, {:.0} s:", c.cells_across(), sim.trace.last().unwrap().breech * 1e-6, c.gas_mpa, start.elapsed().as_secs_f32());
        for m in 0..4 {
            let k = c.pickup(m).unwrap();
            match Pulse::strongest(&sim.pressures(Some(m)), 101325.0) {
                None => print!("  none"),
                Some(w) => { let f = w.carried(k.near, k.far, air(&c)); print!("  [{:.0} mm: {:.0} kPa {:.0} us {} hot {}] {:.1} dB {:.0} us", k.near*1e3, w.peak/1e3, w.duration*1e6, w.complete, sim.trace.iter().any(|t| t.hot[m]), decibels(f.peak), f.duration*1e6) }
            }
        }
        println!();
    }
}