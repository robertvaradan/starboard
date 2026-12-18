//! Files. Natively these are `std::fs`; in the browser they are kept in
//! memory and saved to IndexedDB, which [`mount`] loads before the game starts.
//!
//! Use these functions in place of `std::fs` and of `Path::exists`,
//! `Path::try_exists`, `Path::is_dir`, `Path::is_file`, `Path::metadata`,
//! `Path::read_dir` and `Path::canonicalize`, which only see the native disk.
//!
//! The browser finds out later whether a change could be stored, so a game
//! should also watch [`save_error`].
use std::{io, path::Path};

#[cfg(not(target_arch = "wasm32"))]
pub use std::fs::{
    DirEntry, File, Metadata, OpenOptions, ReadDir, canonicalize, copy, create_dir, create_dir_all,
    metadata, read, read_dir, read_to_string, remove_dir, remove_dir_all, remove_file, rename,
    write,
};

#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(target_arch = "wasm32")]
pub use web::{
    DirEntry, File, FileType, Metadata, OpenOptions, ReadDir, canonicalize, copy, create_dir,
    create_dir_all, metadata, mount, read, read_dir, read_to_string, remove_dir, remove_dir_all,
    remove_file, rename, save_error, write,
};

/// Natively there is nothing to load.
#[cfg(not(target_arch = "wasm32"))]
pub async fn mount(_name: &str) -> anyhow::Result<()> {
    Ok(())
}

/// Natively every failure is returned by the call that caused it.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_error() -> Option<String> {
    None
}

pub fn try_exists(path: impl AsRef<Path>) -> io::Result<bool> {
    match metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}
pub fn exists(path: impl AsRef<Path>) -> bool {
    metadata(path).is_ok()
}
pub fn is_dir(path: impl AsRef<Path>) -> bool {
    metadata(path).is_ok_and(|m| m.is_dir())
}
pub fn is_file(path: impl AsRef<Path>) -> bool {
    metadata(path).is_ok_and(|m| m.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn helpers_see_files_and_folders() {
        let root = std::env::temp_dir().join(format!("starboard-fs-{}", std::process::id()));
        create_dir_all(root.join("a")).unwrap();
        write(root.join("a/b.txt"), "b").unwrap();
        assert!(is_dir(root.join("a")));
        assert!(is_file(root.join("a/b.txt")));
        assert!(!exists(root.join("missing")));
        assert!(!try_exists(root.join("missing")).unwrap());
        remove_dir_all(root).unwrap();
    }
}
