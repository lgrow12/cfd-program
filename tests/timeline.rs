//! The timeline must replay what happened and must not disturb the simulation. Needs a GPU.

use projectile_cfd::config::*;
use projectile_cfd::sim::{Ctrl, Sim};

fn recorded(sim: &mut Sim) -> Vec<Ctrl> {
    sim.read_ctrl(); // waits for the GPU, so every read-out has arrived
    sim.poll_ctrl();
    sim.record.moments.iter().map(|m| m.ctrl.expect("read-outs arrived")).collect()
}

fn case() -> Config {
    Config { quality: Quality::Low, ..Config::preset(Scenario::Muzzle) }
}

#[test]
fn replay_matches_what_was_shown() {
    let cfg = case();
    let mut sim = Sim::headless(&cfg);
    sim.record.set_budget(400_000_000);
    sim.reset(&cfg, [0.75, 0.5, 0.5]);
    // Remember what was on display each time a moment was recorded.
    let mut seen = vec![(sim.read_display(0), sim.read_display(1), sim.read_view_ctrl())];
    while seen.len() < 12 {
        let n = sim.record.moments.len();
        sim.step(40);
        if sim.record.moments.len() > n {
            seen.push((sim.read_display(0), sim.read_display(1), sim.read_view_ctrl()));
        }
    }
    let times: Vec<f32> = recorded(&mut sim).iter().map(|c| c.time).collect();
    assert_eq!(times[0], 0.0);
    for i in [11, 3, 0, 7] {
        sim.show_recorded(i);
        let (a, b, c) = (&seen[i], (sim.read_display(0), sim.read_display(1)), sim.read_view_ctrl());
        assert_eq!((c.time, c.px, c.vx, c.time), (a.2.time, a.2.px, a.2.vx, times[i]), "positions and time");
        for (old, new) in a.0.iter().zip(&b.0) {
            assert_eq!((old[0], old[1]), (new[0], new[1]), "temperature and pressure are exact");
            let shade = |e: f32| 1.0 - (-8.0 * e).exp(); // as drawn
            assert!((shade(old[2]) - shade(new[2])).abs() < 0.02, "edges {} {}", old[2], new[2]);
            assert!((old[3] - new[3]).abs() < 0.003, "hot-gas share");
        }
        for (old, new) in a.1.iter().zip(&b.1) {
            let v = (old[0] * old[0] + old[1] * old[1] + old[2] * old[2]).sqrt();
            assert!((v - new[0].abs()).abs() <= 0.002 * v + 0.01, "speed {v} {}", new[0]);
            assert_eq!(old[0] < -0.3 * v, new[0] < 0.0, "gas flowing back");
        }
    }
    println!("replayed moments at {:?} us", times.iter().map(|t| t * 1e6).collect::<Vec<_>>());
}

#[test]
fn reviewing_does_not_change_the_run() {
    let cfg = case();
    let run = |review: bool| {
        let mut sim = Sim::headless(&cfg);
        if review {
            sim.record.set_budget(200_000_000);
            sim.reset(&cfg, [0.5; 3]);
        }
        for i in 0..20 {
            sim.step(10);
            if review && i % 5 == 4 {
                recorded(&mut sim);
                sim.show_recorded(i / 5);
                sim.show_live();
                assert_eq!(sim.read_view_ctrl().time, sim.read_ctrl().time);
            }
        }
        (sim.read_ctrl(), sim.read_cells(), sim.read_display(0))
    };
    let (a, b) = (run(false), run(true));
    assert_eq!((a.0.time, a.0.px, a.0.vx, a.0.drag, a.0.max_t()), (b.0.time, b.0.px, b.0.vx, b.0.drag, b.0.max_t()));
    assert!(a.1 == b.1 && a.2 == b.2, "same gas everywhere");
}

/// Long runs must stay within the memory given and still cover everything evenly.
#[test]
fn long_runs_are_thinned_evenly() {
    let cfg = case();
    let mut sim = Sim::headless(&cfg);
    let budget = 70_000_000; // 16 moments
    sim.record.set_budget(budget);
    sim.reset(&cfg, [0.5; 3]);
    for _ in 0..300 {
        sim.step(4);
        assert!(sim.record.memory() <= budget);
    }
    let c = recorded(&mut sim);
    let steps: Vec<u32> = c.iter().map(|c| c.steps).collect();
    println!("{} moments kept at steps {steps:?}", steps.len());
    assert!(steps.len() >= sim.record.capacity() / 2 && steps[0] == 0);
    let gaps: Vec<u32> = steps.windows(2).map(|w| w[1] - w[0]).collect();
    let (least, most) = (*gaps.iter().min().unwrap(), *gaps.iter().max().unwrap());
    assert!(most <= 2 * least && 1200 - steps.last().unwrap() <= most, "gaps {gaps:?}");
    // Less memory, then a restart, must both be handled.
    sim.record.set_budget(budget / 2);
    assert!(sim.record.memory() <= budget / 2 && !sim.record.moments.is_empty());
    sim.reset(&Config { quality: Quality::Medium, ..cfg }, [0.5; 3]);
    sim.step(4);
    assert!(sim.read_ctrl().time > 0.0);
}