//! How large to draw a scene for a window of a given size.
//!
//! Games draw into their own target and scale it to the window, so the target
//! may be smaller than the window (to save fill rate) or larger (to
//! supersample), and is capped by the GPU and, optionally, by a number of
//! lines.

/// The rules for the size of a scene's target. [`ViewSize::target`] applies
/// them to a window's size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewSize {
    /// How much of the window's size to draw: 1.0 is the window's, 0.5 draws
    /// half as many pixels each way, 2.0 twice as many. Not capped at 1.
    pub scale: f32,
    /// The most lines (rows of pixels) the target may have, however tall the
    /// window. `None` for no cap.
    pub max_lines: Option<u32>,
    /// The most the target may measure, width and height.
    pub max: [u32; 2],
}

impl ViewSize {
    /// The window's size, capped at `max_lines` tall (if any) and never
    /// scaled up. The width follows the height, so the shape is kept.
    pub fn lines(max_lines: Option<u32>) -> Self {
        Self {
            scale: 1.0,
            max_lines,
            max: [u32::MAX; 2],
        }
    }

    /// `scale` times the window's size, no larger than `max` either way.
    pub fn scaled(scale: f32, max: [u32; 2]) -> Self {
        Self {
            scale,
            max_lines: None,
            max,
        }
    }

    /// The target's size in pixels for a window that shows `shown` pixels,
    /// each side at least 1. The window's shape is kept up to rounding.
    pub fn target(&self, shown: [u32; 2]) -> [u32; 2] {
        let k = self.scale;
        let k = k
            .min(self.max[0] as f32 / shown[0].max(1) as f32)
            .min(self.max[1] as f32 / shown[1].max(1) as f32);
        let k = match self.max_lines {
            Some(lines) => k.min(lines as f32 / shown[1].max(1) as f32),
            None => k,
        };
        shown.map(|n| ((n as f32 * k).round() as u32).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene drawn at a percentage of the window, capped at 8K.
    fn by_percent(percent: u32, size: [u32; 2]) -> [u32; 2] {
        const MAX_SIZE: [u32; 2] = [7680, 4320];
        let k = percent as f32 / 100.0;
        let k = k
            .min(MAX_SIZE[0] as f32 / size[0].max(1) as f32)
            .min(MAX_SIZE[1] as f32 / size[1].max(1) as f32);
        size.map(|n| ((n as f32 * k).round() as u32).max(1))
    }

    /// A scene drawn at most `lines` tall.
    fn capped(lines: u32, output: [u32; 2]) -> [u32; 2] {
        let scale = (lines as f32 / output[1] as f32).min(1.0);
        output.map(|s| ((s as f32 * scale).round() as u32).max(1))
    }

    fn percent(percent: u32) -> ViewSize {
        ViewSize::scaled(percent as f32 / 100.0, [7680, 4320])
    }

    #[test]
    fn scales_odd_sizes() {
        assert_eq!(percent(75).target([1001, 999]), [751, 749]);
        assert_eq!(percent(100).target([1001, 999]), [1001, 999]);
        assert_eq!(percent(200).target([1001, 999]), [2002, 1998]);
        assert_eq!(percent(50).target([1, 1]), [1, 1]);
        assert_eq!(percent(50).target([3, 3]), [2, 2]);
    }

    #[test]
    fn supersampling_is_capped_by_max() {
        assert_eq!(percent(200).target([7680, 4320]), [7680, 4320]);
        assert_eq!(percent(200).target([5000, 1000]), [7680, 1536]);
        assert_eq!(percent(200).target([2000, 4320]), [2000, 4320]);
        assert_eq!(percent(75).target([7680, 4320]), [5760, 3240]);
        assert_eq!(percent(100).target([8000, 4500]), [7680, 4320]);
    }

    #[test]
    fn zero_sized_windows_give_one_pixel() {
        assert_eq!(percent(100).target([0, 0]), [1, 1]);
        assert_eq!(percent(200).target([0, 5]), [1, 10]);
        assert_eq!(ViewSize::lines(Some(720)).target([0, 0]), [1, 1]);
    }

    #[test]
    fn lines_cap_the_height() {
        let cap = ViewSize::lines(Some(720));
        assert_eq!(cap.target([1280, 720]), [1280, 720]);
        assert_eq!(cap.target([1920, 1080]), [1280, 720]);
        assert_eq!(cap.target([3840, 2160]), [1280, 720]);
        assert_eq!(cap.target([800, 600]), [800, 600]);
        assert_eq!(cap.target([1, 1]), [1, 1]);
        // A window with no height is guarded, not divided by.
        assert_eq!(cap.target([1920, 0]), [1920, 1]);
        let cap = ViewSize::lines(Some(1080));
        assert_eq!(cap.target([3840, 2160]), [1920, 1080]);
        assert_eq!(cap.target([2560, 1440]), [1920, 1080]);
        assert_eq!(cap.target([1920, 1080]), [1920, 1080]);
        assert_eq!(cap.target([1366, 768]), [1366, 768]);
        assert_eq!(ViewSize::lines(None).target([3840, 2160]), [3840, 2160]);
    }

    #[test]
    fn matches_the_formulas_it_replaces_over_a_sweep() {
        let mut sizes = Vec::new();
        for w in (0..=70).chain([99, 640, 800, 1001, 1280, 1366, 1920, 2560, 3440, 3840]) {
            for h in (0..=70).chain([
                99, 360, 600, 719, 720, 721, 768, 1079, 1080, 1081, 1440, 2160,
            ]) {
                sizes.push([w, h]);
            }
        }
        sizes.extend([[7680, 4320], [7000, 4000], [4320, 7680], [8000, 4400]]);
        for size in sizes {
            for p in [25, 50, 75, 100, 125, 150, 200] {
                assert_eq!(
                    percent(p).target(size),
                    by_percent(p, size),
                    "{p}% of {size:?}"
                );
            }
            // The cap's own formula divides by the height, so it has no 0.
            if size[1] > 0 {
                for lines in [720, 1080] {
                    assert_eq!(
                        ViewSize::lines(Some(lines)).target(size),
                        capped(lines, size),
                        "{lines} lines of {size:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn huge_windows_keep_the_unbounded_max_out_of_the_way() {
        let cap = ViewSize::lines(Some(720));
        assert_eq!(
            cap.target([u32::MAX, u32::MAX]),
            capped(720, [u32::MAX, u32::MAX])
        );
        assert_eq!(cap.target([u32::MAX, 1]), capped(720, [u32::MAX, 1]));
    }
}
