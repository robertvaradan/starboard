//! Which multisample counts a device can draw with.
//!
//! A game lists the texture formats it renders into with more than one
//! sample, asks [`supported_samples`] which counts all of them allow, and
//! maps the player's choice onto the nearest with [`nearest_samples`]. The
//! counts are plain numbers (1, 2, 4 or 8), so each game keeps its own enum
//! of choices.

/// Every sample count WebGPU can name, fewest first.
const COUNTS: [u32; 4] = [1, 2, 4, 8];

/// The sample counts `device` can draw every one of `formats` with, fewest
/// first. Always contains 1.
///
/// Without `wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` a
/// device draws with one sample or four whatever the adapter has, so the
/// answer is `[1, 4]`; with it, a count is kept only when the adapter lists
/// it for each of the formats.
pub fn supported_samples(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    formats: &[wgpu::TextureFormat],
) -> Vec<u32> {
    let any = device
        .features()
        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
    let flags: Vec<_> = formats
        .iter()
        .map(|&format| adapter.get_texture_format_features(format).flags)
        .collect();
    supported_from_flags(any, &flags)
}

/// The counts `supported_samples` keeps, from what the adapter reported.
/// `adapter_specific` is whether the device may use more than one and four
/// samples; `formats` holds one set of flags per format.
fn supported_from_flags(
    adapter_specific: bool,
    formats: &[wgpu::TextureFormatFeatureFlags],
) -> Vec<u32> {
    COUNTS
        .into_iter()
        .filter(|&samples| {
            let flag = match samples {
                1 | 4 if !adapter_specific => return true,
                2 | 8 if !adapter_specific => return false,
                1 => return true,
                2 => wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2,
                4 => wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4,
                _ => wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X8,
            };
            formats.iter().all(|f| f.contains(flag))
        })
        .collect()
}

/// The count `wanted` itself if `supported` holds it, else the most it holds
/// below it, else 1.
pub fn nearest_samples(supported: &[u32], wanted: u32) -> u32 {
    supported
        .iter()
        .copied()
        .filter(|&n| n <= wanted)
        .max()
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormatFeatureFlags as F;

    #[test]
    fn without_adapter_features_only_one_and_four() {
        assert_eq!(supported_from_flags(false, &[]), [1, 4]);
        // The adapter's flags are not consulted.
        assert_eq!(supported_from_flags(false, &[F::empty()]), [1, 4]);
    }

    #[test]
    fn with_adapter_features_every_format_must_allow_a_count() {
        let all = F::MULTISAMPLE_X2 | F::MULTISAMPLE_X4 | F::MULTISAMPLE_X8;
        assert_eq!(supported_from_flags(true, &[all, all]), [1, 2, 4, 8]);
        let some = F::MULTISAMPLE_X2 | F::MULTISAMPLE_X4;
        assert_eq!(supported_from_flags(true, &[all, some]), [1, 2, 4]);
        let four = F::MULTISAMPLE_X4;
        assert_eq!(supported_from_flags(true, &[all, some, four]), [1, 4]);
        assert_eq!(supported_from_flags(true, &[all, F::empty()]), [1]);
        assert_eq!(supported_from_flags(true, &[]), [1, 2, 4, 8]);
    }

    #[test]
    fn nearest_takes_the_most_at_or_below_the_wish() {
        let supported = [1, 2, 4];
        assert_eq!(nearest_samples(&supported, 1), 1);
        assert_eq!(nearest_samples(&supported, 2), 2);
        assert_eq!(nearest_samples(&supported, 4), 4);
        assert_eq!(nearest_samples(&supported, 8), 4);
        assert_eq!(nearest_samples(&[1, 4], 2), 1);
        assert_eq!(nearest_samples(&[1, 4], 8), 4);
        assert_eq!(nearest_samples(&[], 4), 1);
        assert_eq!(nearest_samples(&[2, 4], 1), 1);
        assert_eq!(nearest_samples(&[4, 1, 2], 3), 2); // order does not matter
    }
}
