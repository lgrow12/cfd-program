//! Choices about the window that are kept between runs, in a small text file.

use crate::units::Units;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Layout {
    Original,
    OnePanel,
    TopBar,
}

impl Layout {
    pub const ALL: [Layout; 3] = [Layout::Original, Layout::OnePanel, Layout::TopBar];
    pub fn name(self) -> &'static str {
        match self {
            Layout::Original => "Original",
            Layout::OnePanel => "One panel",
            Layout::TopBar => "Top bar",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            Layout::Original => "Every control in view: set-up on the left, view and results on the right.",
            Layout::OnePanel => "One panel with tabs, and a larger 3D view.",
            Layout::TopBar => "The simplest. Buttons along the top open one panel at a time; close it to give the 3D view the whole window.",
        }
    }
}

pub const PLAY_SPEEDS: [f32; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0];

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Settings {
    pub layout: Layout,
    pub units: Units,
    pub play_speed: f32,
    /// Steps per frame, or `None` to let the program choose.
    pub steps: Option<f32>,
    /// Graphics memory for the timeline, GB.
    pub record_gb: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { layout: Layout::Original, units: Units::Metric, play_speed: 1.0, steps: None, record_gb: 1.0 }
    }
}

impl Settings {
    pub fn to_text(&self) -> String {
        let steps = self.steps.map_or("auto".into(), |s| s.to_string());
        format!(
            "layout = {}\nunits = {}\nreview speed = {}\nsteps per frame = {steps}\ntimeline memory = {}\n",
            self.layout.name(), self.units.name(), self.play_speed, self.record_gb
        )
    }

    /// Anything missing or not understood keeps its usual value.
    pub fn from_text(text: &str) -> Self {
        let mut s = Self::default();
        for (key, value) in text.lines().filter_map(|l| l.split_once('=')) {
            let value = value.trim();
            let number = value.parse::<f32>().ok().filter(|v| v.is_finite());
            match key.trim() {
                "layout" => s.layout = Layout::ALL.into_iter().find(|l| l.name() == value).unwrap_or(s.layout),
                "units" => s.units = Units::ALL.into_iter().find(|u| u.name() == value).unwrap_or(s.units),
                "review speed" => s.play_speed = number.filter(|v| PLAY_SPEEDS.contains(v)).unwrap_or(s.play_speed),
                "steps per frame" => s.steps = number.map(|v| v.round().clamp(1.0, 60.0)),
                "timeline memory" => s.record_gb = number.map_or(s.record_gb, |v| v.clamp(0.0, 4.0)),
                _ => {}
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_saving() {
        for layout in Layout::ALL {
            for steps in [None, Some(12.0)] {
                let s = Settings { layout, units: Units::Imperial, play_speed: 0.25, steps, record_gb: 2.35 };
                assert_eq!(Settings::from_text(&s.to_text()), s);
            }
        }
    }

    #[test]
    fn damaged_settings_are_ignored() {
        let usual = Settings::default();
        assert_eq!(Settings::from_text(""), usual);
        assert_eq!(Settings::from_text("layout = Fancy\nunits\nreview speed = 0\nsteps per frame = NaN\ntimeline memory = lots\n\u{0}="), usual);
        let s = Settings::from_text("timeline memory = 900\r\nsteps per frame = -5\r\nlayout = Top bar\r\n");
        assert_eq!((s.record_gb, s.steps, s.layout), (4.0, Some(1.0), Layout::TopBar));
    }
}
