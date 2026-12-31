//! Pressure waves at a distance.
//!
//! The workspace is only centimetres wide, so a microphone a metre away lies outside it.
//! Its reading is estimated from the pressure recorded inside the workspace on the way to
//! it: the strongest pulse is carried outwards as a spherical shock wave that spreads,
//! weakens and gets longer (weak-shock theory for a triangular pulse).
//! Free field only: no ground, walls, body or weather, and no noise from the projectile's
//! flight once it has left.

/// Reference pressure for decibels, Pa.
const HEARING: f64 = 20e-6;

pub fn decibels(pa: f32) -> f32 {
    (20.0 * (pa.max(1e-9) as f64 / HEARING).log10()) as f32
}

/// Undisturbed gas around the microphone.
#[derive(Clone, Copy, Debug)]
pub struct Air {
    pub pressure: f32,
    pub sound_speed: f32,
    pub gamma: f32,
}

/// A pressure pulse: peak above the surrounding pressure (Pa), time of arrival and length
/// of its positive part (s).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pulse {
    pub peak: f32,
    pub arrival: f32,
    pub duration: f32,
    /// The pressure has fallen back to nearly that of the surroundings, so all of it was seen.
    pub complete: bool,
}

impl Pulse {
    /// The strongest pulse in a record of [time, pressure]. Its length is that of a triangle
    /// with the same peak and the same impulse, which is what counts far away.
    pub fn strongest(record: &[[f32; 2]], ambient: f32) -> Option<Pulse> {
        let top = (0..record.len()).max_by(|&a, &b| record[a][1].total_cmp(&record[b][1]))?;
        let peak = record[top][1] - ambient;
        if peak < 1e-3 * ambient {
            return None;
        }
        let over = |i: usize| (record[i][1] - ambient) as f64;
        let first = (0..top).rev().find(|&i| over(i) < 0.02 * peak as f64).unwrap_or(0);
        let last = (top..record.len()).find(|&i| over(i) <= 0.05 * peak as f64);
        let end = last.unwrap_or(record.len() - 1);
        let impulse: f64 =
            (first..end).map(|i| 0.5 * (over(i).max(0.0) + over(i + 1).max(0.0)) * (record[i + 1][0] - record[i][0]) as f64).sum();
        Some(Pulse {
            peak,
            arrival: record[first][0],
            duration: (2.0 * impulse / peak as f64) as f32,
            complete: last.is_some(),
        })
    }

    /// The same pulse after spreading from `near` to `far` metres from its source.
    pub fn carried(&self, near: f32, far: f32, air: Air) -> Pulse {
        if far <= near {
            return *self;
        }
        let (c, g) = (air.sound_speed as f64, air.gamma as f64);
        // Strength relative to the surroundings, and length in metres. The shock at the front
        // runs faster than the tail, which moves at the speed of sound; distance times
        // strength times length stays the same.
        let start = self.peak as f64 / air.pressure as f64;
        let mut length = (self.duration as f64 * c).max(1e-6);
        let kept = near as f64 * start * length;
        let mut time = self.arrival as f64;
        let steps = 400;
        let ratio = (far as f64 / near as f64).powf(1.0 / steps as f64);
        let mut r = near as f64;
        for _ in 0..steps {
            let dr = r * (ratio - 1.0);
            let mach = |r: f64, l: f64| (1.0 + (g + 1.0) / (2.0 * g) * kept / (r * l)).sqrt();
            // Midpoint rule.
            let half = length + 0.5 * dr * (1.0 - 1.0 / mach(r, length));
            let m = mach(r + 0.5 * dr, half);
            length += dr * (1.0 - 1.0 / m);
            time += dr / (c * m);
            r += dr;
        }
        let strength = kept / (r * length);
        Pulse {
            peak: (strength * air.pressure as f64) as f32,
            arrival: time as f32,
            duration: (length / c) as f32,
            complete: self.complete,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AIR: Air = Air { pressure: 101_325.0, sound_speed: 340.0, gamma: 1.4 };

    #[test]
    fn decibels_of_known_pressures() {
        assert!((decibels(1.0) - 94.0).abs() < 0.03);
        assert!((decibels(200.0) - 140.0).abs() < 0.01);
    }

    /// A weak pulse is plain sound: half as strong at twice the distance, same length.
    #[test]
    fn weak_pulses_fade_with_distance() {
        let p = Pulse { peak: 1.0, arrival: 1e-3, duration: 1e-3, complete: true };
        let q = p.carried(1.0, 10.0, AIR);
        assert!((q.peak - 0.1).abs() < 1e-4 && (q.duration / p.duration - 1.0).abs() < 1e-3, "{q:?}");
        assert!((q.arrival - 1e-3 - 9.0 / 340.0).abs() < 1e-6);
    }

    /// Against the closed form for a shock of moderate strength.
    #[test]
    fn shocks_fade_faster_than_sound() {
        let p = Pulse { peak: 2000.0, arrival: 0.0, duration: 3e-4, complete: true };
        let q = p.carried(1.0, 20.0, AIR);
        let k = 2.4 / 2.8 * (2000.0 / 101_325.0) / (3e-4 * 340.0) * 20f32.ln();
        let want = 2000.0 / 20.0 / (1.0 + k).sqrt();
        assert!((q.peak / want - 1.0).abs() < 0.02 && q.peak < 100.0, "{} {want}", q.peak);
    }

    #[test]
    fn finds_the_pulse_in_a_record() {
        // A small early bump, then a triangle of 5 kPa lasting 1 ms, then suction.
        let at = |t: f32| 100e3 + if t < 1e-3 { if t > 2e-4 && t < 4e-4 { 500.0 } else { 0.0 } } else { 5000.0 * (1.0 - (t - 1e-3) / 1e-3).max(-0.2) };
        let record: Vec<_> = (0..4000).map(|i| i as f32 * 1e-6).map(|t| [t, at(t)]).collect();
        let p = Pulse::strongest(&record, 100e3).unwrap();
        assert!((p.peak - 5000.0).abs() < 10.0 && (p.duration - 1e-3).abs() < 1.5e-5 && (p.arrival - 1e-3).abs() < 5e-6 && p.complete, "{p:?}");
        assert!(!Pulse::strongest(&record[..1500], 100e3).unwrap().complete);
        assert_eq!(Pulse::strongest(&[[0.0, 100e3], [1.0, 100e3]], 100e3), None);
    }
}
