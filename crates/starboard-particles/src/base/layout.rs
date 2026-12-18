//! Named slot ranges within one instance: the only place counts are written.
use anyhow::{Result, bail, ensure};
use std::fmt::Write as _;
use std::ops::Range;

/// Named slot ranges within one instance, the only place counts are written.
///
/// The ranges are consecutive, in the order they were added, starting at
/// slot 0. [`Layout::wgsl`] turns them into WGSL constants and the
/// generated entry point dispatches each local slot to the recipe of the
/// range it falls in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    ranges: Vec<(String, Range<u32>)>,
}

impl Layout {
    /// Appends `slots` slots named `name` (a WGSL identifier) and returns
    /// their local range.
    ///
    /// # Panics
    ///
    /// On an invalid, duplicate or empty range, or when the instance would
    /// pass `u32::MAX` slots; [`Layout::try_add`] reports them as errors.
    pub fn add(&mut self, name: &str, slots: u32) -> Range<u32> {
        match self.try_add(name, slots) {
            Ok(range) => range,
            Err(error) => panic!("Layout::add: {error}"),
        }
    }

    /// [`Layout::add`] that reports a bad name or count as an error.
    pub fn try_add(&mut self, name: &str, slots: u32) -> Result<Range<u32>> {
        check_name(name)?;
        ensure!(slots > 0, "Range `{name}` has no slots");
        // The generated constants are upper case, so names that differ only
        // by case would collide.
        ensure!(
            !self
                .ranges
                .iter()
                .any(|(n, _)| n.eq_ignore_ascii_case(name)),
            "Range `{name}` is already in the layout (names are compared ignoring case)"
        );
        let start = self.slots();
        let Some(end) = start.checked_add(slots) else {
            bail!("Range `{name}` takes the layout past u32::MAX slots");
        };
        self.ranges.push((name.to_owned(), start..end));
        Ok(start..end)
    }

    /// The local range named `name`.
    pub fn get(&self, name: &str) -> Option<Range<u32>> {
        self.ranges
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, r)| r.clone())
    }

    /// Total slots per instance.
    pub fn slots(&self) -> u32 {
        self.ranges.last().map_or(0, |(_, r)| r.end)
    }

    /// The ranges in order, with their names.
    pub fn ranges(&self) -> impl Iterator<Item = (&str, Range<u32>)> {
        self.ranges.iter().map(|(n, r)| (n.as_str(), r.clone()))
    }

    /// `const <NAME>_BASE`, `const <NAME>_SLOTS` for each range in order,
    /// then `const SB_SLOTS_PER_INSTANCE`. The text depends only on the
    /// names and counts.
    pub fn wgsl(&self) -> String {
        let mut text = String::new();
        for (name, range) in &self.ranges {
            let upper = name.to_ascii_uppercase();
            let _ = writeln!(text, "const {upper}_BASE: u32 = {}u;", range.start);
            let _ = writeln!(
                text,
                "const {upper}_SLOTS: u32 = {}u;",
                range.end - range.start
            );
        }
        let _ = writeln!(
            text,
            "const SB_SLOTS_PER_INSTANCE: u32 = {}u;",
            self.slots()
        );
        text
    }
}

/// A name the generated WGSL can use inside `const <NAME>_BASE` and
/// `fn <name>_update`.
fn check_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        bail!("A range name is empty");
    };
    ensure!(
        (first.is_ascii_alphabetic() || first == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_'),
        "`{name}` is not a WGSL identifier (ASCII letters, digits and `_`, not starting with a digit)"
    );
    ensure!(
        !name.starts_with("__"),
        "`{name}` starts with `__`, which WGSL reserves"
    );
    ensure!(
        !name.eq_ignore_ascii_case("sb") && !name.to_ascii_lowercase().starts_with("sb_"),
        "`{name}` is in starboard's `sb_` namespace"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_consecutive_and_counted() {
        let mut layout = Layout::default();
        assert_eq!(layout.slots(), 0);
        assert_eq!(layout.add("smoke", 384), 0..384);
        assert_eq!(layout.add("debris", 24), 384..408);
        assert_eq!(layout.add("trail", 192), 408..600);
        assert_eq!(layout.add("wave", 1), 600..601);
        assert_eq!(layout.slots(), 601);
        assert_eq!(layout.get("debris"), Some(384..408));
        assert_eq!(layout.get("nothing"), None);
        let names: Vec<_> = layout.ranges().map(|(n, _)| n).collect();
        assert_eq!(names, ["smoke", "debris", "trail", "wave"]);
    }

    #[test]
    fn generated_constants_are_stable_text() {
        let mut layout = Layout::default();
        layout.add("smoke", 384);
        layout.add("debris", 24);
        assert_eq!(
            layout.wgsl(),
            "const SMOKE_BASE: u32 = 0u;\n\
             const SMOKE_SLOTS: u32 = 384u;\n\
             const DEBRIS_BASE: u32 = 384u;\n\
             const DEBRIS_SLOTS: u32 = 24u;\n\
             const SB_SLOTS_PER_INSTANCE: u32 = 408u;\n"
        );
        assert_eq!(
            Layout::default().wgsl(),
            "const SB_SLOTS_PER_INSTANCE: u32 = 0u;\n"
        );
    }

    #[test]
    fn bad_ranges_are_errors() {
        let mut layout = Layout::default();
        layout.add("fire", 4);
        assert!(layout.try_add("fire", 1).is_err());
        assert!(layout.try_add("FIRE", 1).is_err());
        assert!(layout.try_add("", 1).is_err());
        assert!(layout.try_add("2fast", 1).is_err());
        assert!(layout.try_add("has space", 1).is_err());
        assert!(layout.try_add("naïve", 1).is_err());
        assert!(layout.try_add("__x", 1).is_err());
        assert!(layout.try_add("sb_thing", 1).is_err());
        assert!(layout.try_add("empty", 0).is_err());
        assert!(layout.try_add("big", u32::MAX).is_err());
        // Failures leave the layout as it was.
        assert_eq!(layout.slots(), 4);
        assert_eq!(layout.try_add("_ok1", 2).unwrap(), 4..6);
    }

    #[test]
    #[should_panic(expected = "already in the layout")]
    fn add_panics_on_duplicates() {
        let mut layout = Layout::default();
        layout.add("a", 1);
        layout.add("a", 1);
    }
}
