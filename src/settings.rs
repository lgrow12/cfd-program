//! Choices about the window that are kept between runs. Windows keeps them for the
//! user, in the registry, so the program needs no files besides itself.

use crate::units::Units;
use windows_sys::Win32::System::Registry::{RegGetValueW, RegSetKeyValueW, HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_SZ};

const KEY: &str = "Software\\Projectile CFD";
const VALUE: &str = "Settings";

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn read(key: &str) -> Option<String> {
    let (key, value) = (wide(key), wide(VALUE));
    let mut text = [0u16; 1024];
    let mut bytes = size_of_val(&text) as u32;
    // SAFETY: both names end in a zero, and `bytes` is the size of `text`.
    let error = unsafe {
        RegGetValueW(HKEY_CURRENT_USER, key.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), text.as_mut_ptr().cast(), &mut bytes)
    };
    // The size includes the closing zero.
    (error == 0).then(|| String::from_utf16_lossy(&text[..(bytes as usize / 2).saturating_sub(1)]))
}

fn write(key: &str, text: &str) -> Result<(), String> {
    let (key, value, text) = (wide(key), wide(VALUE), wide(text));
    // SAFETY: both names end in a zero, and the size given is that of `text`.
    let error = unsafe {
        RegSetKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), value.as_ptr(), REG_SZ, text.as_ptr().cast(), size_of_val(&text[..]) as u32)
    };
    if error == 0 { Ok(()) } else { Err(std::io::Error::from_raw_os_error(error as i32).to_string()) }
}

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
    /// As left by an earlier run, if there was one.
    pub fn stored() -> Option<Self> {
        read(KEY).map(|t| Self::from_text(&t))
    }
    pub fn store(&self) -> Result<(), String> {
        write(KEY, &self.to_text())
    }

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
    use windows_sys::Win32::System::Registry::RegDeleteKeyW;

    #[test]
    fn registry_keeps_the_text() {
        let key = format!("Software\\Projectile CFD test {}", std::process::id());
        assert_eq!(read(&key), None);
        let text = Settings { units: Units::Imperial, steps: Some(7.0), ..Default::default() }.to_text();
        for t in ["", &text] {
            write(&key, t).unwrap();
            assert_eq!(read(&key).as_deref(), Some(t));
        }
        // SAFETY: the name ends in a zero.
        assert_eq!(unsafe { RegDeleteKeyW(HKEY_CURRENT_USER, wide(&key).as_ptr()) }, 0);
    }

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
