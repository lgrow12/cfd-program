//! How many time steps to do per frame. This goes by how long the graphics card works on a
//! frame. The time between frames would not do: Windows draws a window that is hidden only a
//! few times a second, however fast the card is, and nothing at all holds back a minimised one.

use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex, Weak,
    mpsc::{Sender, channel},
};
use std::time::{Duration, Instant};

/// Milliseconds of work per frame that keep the window responsive (~25 fps).
const FRONT: f32 = 40.0;
/// Most work per frame in the background, so that the window comes back quickly.
const BACK: f32 = 250.0;
/// Frames the card may be behind by. More would only pile up.
const QUEUE: usize = 2;

/// One frame's work on the card.
struct Work {
    steps: f32,
    started: Instant,
    /// When its last finished part was done.
    done: Mutex<Instant>,
}

/// Part of a frame's work. Drop it when the card has done that part, or will not do it.
pub struct Mark(Arc<Work>);

impl Drop for Mark {
    fn drop(&mut self) {
        *self.0.done.lock().unwrap() = Instant::now();
    }
}

/// Hands out marks for the current frame.
#[derive(Clone)]
pub struct Marker {
    work: Weak<Work>,
    watch: Sender<Weak<Work>>,
}

impl Marker {
    pub fn mark(&self) -> Option<Mark> {
        let mark = Mark(self.work.upgrade()?);
        let _ = self.watch.send(self.work.clone());
        Some(mark)
    }
}

pub struct Pace {
    watch: Sender<Weak<Work>>,
    /// The last few frames with work in them, newest first.
    frames: VecDeque<Arc<Work>>,
}

impl Pace {
    pub fn new(device: &wgpu::Device) -> Self {
        let (watch, marked) = channel::<Weak<Work>>();
        let device = device.clone();
        // Finished work is only noticed when someone asks, and frames can be far apart.
        std::thread::spawn(move || {
            while let Ok(work) = marked.recv() {
                while work.strong_count() > 1 {
                    let _ = device.poll(wgpu::PollType::Poll);
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        });
        Self { watch, frames: VecDeque::new() }
    }

    /// Whether the card has room for another frame's work.
    pub fn ready(&self) -> bool {
        self.frames.iter().filter(|w| !finished(w)).count() < QUEUE
    }

    /// Start a frame with `steps` time steps in it.
    pub fn start(&mut self, steps: f32) -> Marker {
        let now = Instant::now();
        let work = Arc::new(Work { steps, started: now, done: Mutex::new(now) });
        let marker = Marker { work: Arc::downgrade(&work), watch: self.watch.clone() };
        self.frames.push_front(work);
        self.frames.truncate(QUEUE + 2);
        marker
    }

    /// Forget the frames so far.
    pub fn restart(&mut self) {
        self.frames.clear();
    }

    /// Steps for the next frame, or `None` if there is nothing to go by yet.
    pub fn steps(&self, focused: bool) -> Option<f32> {
        let gap = self.frames.front()?.started.elapsed().as_secs_f32() * 1e3;
        let i = self.frames.iter().position(finished)?;
        let w = &self.frames[i];
        // The card starts on a frame when it has finished the one before.
        let from = self.frames.get(i + 1).map_or(w.started, |b| w.started.max(*b.done.lock().unwrap()));
        let load = w.done.lock().unwrap().saturating_duration_since(from).as_secs_f32() * 1e3;
        Some(next(w.steps, load, gap, focused))
    }
}

/// Only `Pace` itself has hold of the work, so no marks are left.
fn finished(work: &Arc<Work>) -> bool {
    Arc::strong_count(work) <= 1
}

/// Steps after a frame of `steps` that took the card `load` ms, with `gap` ms between frames.
fn next(steps: f32, load: f32, gap: f32, focused: bool) -> f32 {
    let load = load.max(0.1);
    // Nobody is waiting for a hidden window, so most of the long gaps can be filled.
    let hidden = !focused && gap > 100.0;
    let aim = if hidden { (0.7 * gap).clamp(FRONT, BACK) } else { FRONT };
    let k = if load > 1.125 * aim {
        if load > 2.5 * aim { (aim / load).max(0.5) } else { 0.85 }
    } else if load < 0.9 * aim {
        if hidden { (aim / load).min(1.5) } else { 1.04 }
    } else {
        1.0
    };
    (steps * k).clamp(1.0, 60.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps per frame and the last frame's time, on a card that needs `step` ms per step and
    /// a window drawn at most every `gap` ms.
    fn settle(mut steps: f32, step: f32, gap: f32, focused: bool, frames: usize) -> (f32, f32) {
        let mut ms = gap;
        for _ in 0..frames {
            let work = steps.round() * step;
            ms = work.max(gap);
            steps = next(steps, work, ms, focused);
        }
        (steps, ms)
    }

    #[test]
    fn hidden_window_keeps_the_card_busy() {
        let (steps, ms) = settle(4.0, 5.0, 300.0, false, 20);
        assert!(steps * 5.0 > 0.55 * ms, "{steps} steps in {ms} ms");
        // A window that is in front but slow for another reason must not lose its speed either.
        assert!(settle(4.0, 5.0, 300.0, true, 100).0 > 6.0);
    }

    #[test]
    fn window_in_front_stays_responsive() {
        for step in [0.5, 5.0, 17.0] {
            let (steps, ms) = settle(4.0, step, 16.7, true, 200);
            assert!(ms < 52.0 && steps * step > 25.0, "{step}: {steps} steps in {ms} ms");
        }
        // Coming back from the background takes a few frames, focused or only uncovered.
        assert!(settle(50.0, 5.0, 16.7, true, 5).1 < 60.0);
        assert!(settle(50.0, 5.0, 16.7, false, 20).1 < 60.0);
    }
}
