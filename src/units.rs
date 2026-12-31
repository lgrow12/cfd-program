//! Metric or imperial display. Everything is stored and simulated in metric; only what is
//! shown and typed is converted.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Units {
    Metric,
    Imperial,
}

/// Kinds of value, each with the metric unit it is stored in.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quantity {
    /// mm
    Length,
    /// m
    Distance,
    /// g, shown in grains
    Mass,
    /// g, shown in pounds
    HeavyMass,
    /// m/s
    Speed,
    /// K
    Kelvin,
    /// °C
    Celsius,
    /// MPa
    GasPressure,
    /// kPa
    AirPressure,
    /// N
    Force,
    /// cm³/g
    Covolume,
    /// 1/m
    PerLength,
}

/// Shown value = stored value × `scale` + `offset`.
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub scale: f64,
    pub offset: f64,
    pub name: &'static str,
    pub decimals: usize,
}

impl Units {
    pub const ALL: [Units; 2] = [Units::Metric, Units::Imperial];

    pub fn name(self) -> &'static str {
        match self {
            Units::Metric => "Metric",
            Units::Imperial => "Imperial",
        }
    }

    pub fn unit(self, q: Quantity) -> Unit {
        use Quantity::*;
        let u = |scale, offset, name, decimals| Unit { scale, offset, name, decimals };
        match self {
            Units::Metric => match q {
                Length => u(1.0, 0.0, "mm", 1),
                Distance => u(1.0, 0.0, "m", 2),
                Mass | HeavyMass => u(1.0, 0.0, "g", 1),
                Speed => u(1.0, 0.0, "m/s", 1),
                Kelvin => u(1.0, 0.0, "K", 0),
                Celsius => u(1.0, 0.0, "°C", 0),
                GasPressure => u(1.0, 0.0, "MPa", 1),
                AirPressure => u(1.0, 0.0, "kPa", 0),
                Force => u(1.0, 0.0, "N", 2),
                Covolume => u(1.0, 0.0, "cm³/g", 2),
                PerLength => u(1.0, 0.0, "/m", 1),
            },
            Units::Imperial => match q {
                Length => u(1.0 / 25.4, 0.0, "in", 3),
                Distance => u(1.0 / 0.3048, 0.0, "ft", 2),
                Mass => u(15.432_358, 0.0, "gr", 1),
                HeavyMass => u(1.0 / 453.592_37, 0.0, "lb", 3),
                Speed => u(1.0 / 0.3048, 0.0, "ft/s", 0),
                Kelvin => u(1.8, -459.67, "°F", 0),
                Celsius => u(1.8, 32.0, "°F", 0),
                GasPressure => u(145.037_74, 0.0, "psi", 0),
                AirPressure => u(0.145_037_74, 0.0, "psi", 1),
                Force => u(1.0 / 4.448_222, 0.0, "lbf", 2),
                Covolume => u(27.679_905, 0.0, "in³/lb", 1),
                PerLength => u(0.3048, 0.0, "/ft", 2),
            },
        }
    }

    /// The number to show for a stored value.
    pub fn shown(self, q: Quantity, stored: f32) -> f32 {
        self.unit(q).show(stored as f64) as f32
    }

    /// Number and unit.
    pub fn text(self, q: Quantity, stored: f32) -> String {
        self.text_to(q, stored, self.unit(q).decimals)
    }

    pub fn text_to(self, q: Quantity, stored: f32, decimals: usize) -> String {
        format!("{:.decimals$} {}", self.shown(q, stored), self.unit(q).name)
    }

    /// Grains or pounds, whichever suits the size.
    pub fn mass_kind(self, grams: f32) -> Quantity {
        if self == Units::Imperial && grams >= 453.592_37 { Quantity::HeavyMass } else { Quantity::Mass }
    }
}

impl Unit {
    pub fn show(&self, stored: f64) -> f64 {
        stored * self.scale + self.offset
    }

    /// Text for an edit box, without the unit.
    pub fn edit_text(&self, stored: f64) -> String {
        format!("{:.*}", self.decimals, self.show(stored))
    }

    /// Read a typed number. Text left as it was gives back exactly the value stored, so
    /// clicking into a box and out again does not round it.
    pub fn parse(&self, text: &str, stored: f64) -> Option<f64> {
        let clean: String = text.trim().trim_end_matches(self.name).chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
        if clean == self.edit_text(stored) {
            return Some(stored);
        }
        // Typed minus signs may be the typographic one.
        Some((clean.replace('−', "-").parse::<f64>().ok()? - self.offset) / self.scale)
    }
}

#[cfg(test)]
mod tests {
    use super::{Quantity::*, *};

    #[test]
    fn known_conversions() {
        let i = Units::Imperial;
        for (q, stored, text) in [
            (Length, 25.4, "1.000 in"),
            (Distance, 1.0, "3.28 ft"),
            (Mass, 4.02, "62.0 gr"),
            (HeavyMass, 907.185, "2.000 lb"),
            (Speed, 940.0, "3084 ft/s"),
            (Kelvin, 288.15, "59 °F"),
            (Celsius, 100.0, "212 °F"),
            (GasPressure, 10.0, "1450 psi"),
            (AirPressure, 101.325, "14.7 psi"),
            (Force, 100.0, "22.48 lbf"),
            (Covolume, 1.0, "27.7 in³/lb"),
            (PerLength, 10.0, "3.05 /ft"),
        ] {
            assert_eq!(i.text(q, stored), text);
            // Typing what is shown gives the value back, to the digits shown.
            let u = i.unit(q);
            let typed = u.parse(text, 0.0).unwrap();
            assert!((u.show(typed) - u.show(stored as f64)).abs() <= 0.51 * 0.1f64.powi(u.decimals as i32), "{text}");
            assert_eq!(u.parse(&u.edit_text(stored as f64), stored as f64), Some(stored as f64));
        }
        assert_eq!(Units::Metric.text(Speed, 940.0), "940.0 m/s");
        assert_eq!(i.unit(Speed).parse("abc", 1.0), None);
    }
}
