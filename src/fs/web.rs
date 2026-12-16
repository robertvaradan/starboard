//! The browser's files. They all live in memory, so reads and writes are as
//! immediate as on a native disk, and every change is written through to an
//! IndexedDB store that [`mount`] reads back on the next visit.
//!
//! Paths are Unix-style. Relative paths start at the root, which stands in
//! for the native game's working directory.
use anyhow::{Context, anyhow};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    io,
    path::{Component, Path, PathBuf},
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{IdbDatabase, IdbOpenDbRequest, IdbRequest, IdbTransactionMode};
use web_time::{Duration, SystemTime, UNIX_EPOCH};

const STORE: &str = "files";

struct Disk {
    files: BTreeMap<String, (Vec<u8>, SystemTime)>,
    dirs: BTreeSet<String>,
    db: Option<IdbDatabase>,
}
thread_local! {
    static DISK: RefCell<Disk> = RefCell::new(Disk {
        files: BTreeMap::new(),
        dirs: BTreeSet::from(["/".to_owned()]),
        db: None,
    });
}

fn error(kind: io::ErrorKind, what: &str, key: &str) -> io::Error {
    io::Error::new(kind, format!("{what}: {key}"))
}
fn not_found(key: &str) -> io::Error {
    error(io::ErrorKind::NotFound, "No such file or folder", key)
}

/// The absolute, normalised name a path is stored under.
fn key(path: &Path) -> io::Result<String> {
    let mut parts: Vec<&str> = vec![];
    for c in path.components() {
        match c {
            Component::RootDir | Component::Prefix(_) => parts.clear(),
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop();
            }
            Component::Normal(name) => parts.push(name.to_str().ok_or_else(|| {
                error(
                    io::ErrorKind::InvalidInput,
                    "Name is not UTF-8",
                    &path.to_string_lossy(),
                )
            })?),
        }
    }
    Ok(format!("/{}", parts.join("/")))
}
fn parent(key: &str) -> Option<&str> {
    match key.rsplit_once('/') {
        _ if key == "/" => None,
        Some(("", _)) => Some("/"),
        Some((head, _)) => Some(head),
        None => None,
    }
}
/// What every name inside the folder `key` starts with.
fn inside(key: &str) -> String {
    if key == "/" {
        "/".into()
    } else {
        format!("{key}/")
    }
}

/// Writes one change through to IndexedDB; `None` deletes.
fn persist(disk: &Disk, key: &str, value: Option<JsValue>) {
    let Some(db) = &disk.db else { return };
    let outcome = (|| -> Result<(), JsValue> {
        let store = db
            .transaction_with_str_and_mode(STORE, IdbTransactionMode::Readwrite)?
            .object_store(STORE)?;
        let name = JsValue::from_str(key);
        match value {
            Some(value) => store.put_with_key(&value, &name)?,
            None => store.delete(&name)?,
        };
        Ok(())
    })();
    if let Err(e) = outcome {
        web_sys::console::error_2(&JsValue::from_str(&format!("Cannot save {key}")), &e);
    }
}
fn file_value(bytes: &[u8], modified: SystemTime) -> JsValue {
    let ms = modified
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as f64;
    js_sys::Array::of2(&js_sys::Uint8Array::from(bytes), &JsValue::from_f64(ms)).into()
}
fn put_file(disk: &mut Disk, key: String, bytes: Vec<u8>) {
    let now = SystemTime::now();
    persist(disk, &key, Some(file_value(&bytes, now)));
    disk.files.insert(key, (bytes, now));
}
fn put_dir(disk: &mut Disk, key: String) {
    persist(disk, &key, Some(JsValue::NULL));
    disk.dirs.insert(key);
}

fn with<T>(f: impl FnOnce(&mut Disk) -> io::Result<T>) -> io::Result<T> {
    DISK.with(|disk| f(&mut disk.borrow_mut()))
}
fn parent_exists(disk: &Disk, key: &str) -> io::Result<()> {
    match parent(key) {
        Some(p) if !disk.dirs.contains(p) => Err(not_found(p)),
        _ => Ok(()),
    }
}

pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let key = key(path.as_ref())?;
    with(|disk| {
        disk.files
            .get(&key)
            .map(|(bytes, _)| bytes.clone())
            .ok_or_else(|| not_found(&key))
    })
}
pub fn read_to_string(path: impl AsRef<Path>) -> io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
pub fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        parent_exists(disk, &key)?;
        if disk.dirs.contains(&key) {
            return Err(error(io::ErrorKind::IsADirectory, "Is a folder", &key));
        }
        put_file(disk, key, contents.as_ref().to_vec());
        Ok(())
    })
}
pub fn create_dir(path: impl AsRef<Path>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        if disk.dirs.contains(&key) || disk.files.contains_key(&key) {
            return Err(error(io::ErrorKind::AlreadyExists, "Already exists", &key));
        }
        parent_exists(disk, &key)?;
        put_dir(disk, key);
        Ok(())
    })
}
pub fn create_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        let mut missing = vec![];
        let mut at = Some(key.as_str());
        while let Some(k) = at {
            if disk.files.contains_key(k) {
                return Err(error(io::ErrorKind::NotADirectory, "Is a file", k));
            }
            if disk.dirs.contains(k) {
                break;
            }
            missing.push(k.to_owned());
            at = parent(k);
        }
        for k in missing.into_iter().rev() {
            put_dir(disk, k);
        }
        Ok(())
    })
}
pub fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        disk.files.remove(&key).ok_or_else(|| not_found(&key))?;
        persist(disk, &key, None);
        Ok(())
    })
}
fn children(disk: &Disk, key: &str) -> Vec<String> {
    let prefix = inside(key);
    let files = disk.files.range(prefix.clone()..).map(|(k, _)| k);
    let dirs = disk.dirs.range(prefix.clone()..);
    files
        .take_while(|k| k.starts_with(&prefix))
        .chain(dirs.take_while(|k| k.starts_with(&prefix)))
        .filter(|k| k.len() > prefix.len())
        .cloned()
        .collect()
}
pub fn remove_dir(path: impl AsRef<Path>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        if !disk.dirs.contains(&key) {
            return Err(not_found(&key));
        }
        if !children(disk, &key).is_empty() {
            return Err(error(
                io::ErrorKind::DirectoryNotEmpty,
                "Folder is not empty",
                &key,
            ));
        }
        disk.dirs.remove(&key);
        persist(disk, &key, None);
        Ok(())
    })
}
pub fn remove_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    let key = key(path.as_ref())?;
    with(|disk| {
        if !disk.dirs.contains(&key) {
            return Err(not_found(&key));
        }
        for k in children(disk, &key) {
            disk.files.remove(&k);
            disk.dirs.remove(&k);
            persist(disk, &k, None);
        }
        if key != "/" {
            disk.dirs.remove(&key);
            persist(disk, &key, None);
        }
        Ok(())
    })
}
pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    let (from, to) = (key(from.as_ref())?, key(to.as_ref())?);
    with(|disk| {
        parent_exists(disk, &to)?;
        if let Some((bytes, modified)) = disk.files.remove(&from) {
            persist(disk, &from, None);
            persist(disk, &to, Some(file_value(&bytes, modified)));
            disk.files.insert(to, (bytes, modified));
            return Ok(());
        }
        if !disk.dirs.contains(&from) {
            return Err(not_found(&from));
        }
        if to.starts_with(&inside(&from)) {
            return Err(error(
                io::ErrorKind::InvalidInput,
                "Cannot move a folder into itself",
                &to,
            ));
        }
        for old in std::iter::once(from.clone()).chain(children(disk, &from)) {
            let new = format!("{to}{}", &old[from.len()..]);
            persist(disk, &old, None);
            if let Some((bytes, modified)) = disk.files.remove(&old) {
                persist(disk, &new, Some(file_value(&bytes, modified)));
                disk.files.insert(new, (bytes, modified));
            } else {
                disk.dirs.remove(&old);
                put_dir(disk, new);
            }
        }
        Ok(())
    })
}
pub fn copy(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<u64> {
    let bytes = read(from)?;
    let len = bytes.len() as u64;
    write(to, bytes)?;
    Ok(len)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileType {
    dir: bool,
}
impl FileType {
    pub fn is_dir(&self) -> bool {
        self.dir
    }
    pub fn is_file(&self) -> bool {
        !self.dir
    }
    pub fn is_symlink(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
pub struct Metadata {
    kind: FileType,
    len: u64,
    modified: SystemTime,
}
impl Metadata {
    pub fn is_dir(&self) -> bool {
        self.kind.dir
    }
    pub fn is_file(&self) -> bool {
        !self.kind.dir
    }
    pub fn file_type(&self) -> FileType {
        self.kind
    }
    // Like std::fs::Metadata, which has no is_empty either.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn modified(&self) -> io::Result<SystemTime> {
        Ok(self.modified)
    }
    /// Not recorded; like platforms without birth times, this is an error.
    pub fn created(&self) -> io::Result<SystemTime> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Creation time is not recorded",
        ))
    }
}
pub fn metadata(path: impl AsRef<Path>) -> io::Result<Metadata> {
    let key = key(path.as_ref())?;
    with(|disk| {
        if let Some((bytes, modified)) = disk.files.get(&key) {
            Ok(Metadata {
                kind: FileType { dir: false },
                len: bytes.len() as u64,
                modified: *modified,
            })
        } else if disk.dirs.contains(&key) {
            Ok(Metadata {
                kind: FileType { dir: true },
                len: 0,
                modified: UNIX_EPOCH,
            })
        } else {
            Err(not_found(&key))
        }
    })
}

pub struct DirEntry {
    path: PathBuf,
    name: String,
}
impl DirEntry {
    pub fn path(&self) -> PathBuf {
        self.path.clone()
    }
    pub fn file_name(&self) -> OsString {
        self.name.clone().into()
    }
    pub fn metadata(&self) -> io::Result<Metadata> {
        metadata(&self.path)
    }
    pub fn file_type(&self) -> io::Result<FileType> {
        Ok(self.metadata()?.file_type())
    }
}
pub struct ReadDir(std::vec::IntoIter<DirEntry>);
impl Iterator for ReadDir {
    type Item = io::Result<DirEntry>;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(Ok)
    }
}
pub fn read_dir(path: impl AsRef<Path>) -> io::Result<ReadDir> {
    let path = path.as_ref();
    let key = key(path)?;
    with(|disk| {
        if !disk.dirs.contains(&key) {
            return Err(not_found(&key));
        }
        let prefix = inside(&key);
        let names: BTreeSet<String> = children(disk, &key)
            .iter()
            .filter_map(|k| k[prefix.len()..].split('/').next().map(str::to_owned))
            .collect();
        Ok(ReadDir(
            names
                .into_iter()
                .map(|name| DirEntry {
                    path: path.join(&name),
                    name,
                })
                .collect::<Vec<_>>()
                .into_iter(),
        ))
    })
}

/// A file being written. Each write is saved at once.
pub struct File {
    key: String,
    data: Vec<u8>,
    read_at: usize,
}
impl File {
    pub fn create(path: impl AsRef<Path>) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
    }
    pub fn open(path: impl AsRef<Path>) -> io::Result<File> {
        OpenOptions::new().read(true).open(path)
    }
    pub fn sync_all(&self) -> io::Result<()> {
        Ok(())
    }
    pub fn sync_data(&self) -> io::Result<()> {
        Ok(())
    }
}
impl io::Write for File {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.data.extend_from_slice(buf);
        let (key, data) = (self.key.clone(), self.data.clone());
        with(|disk| {
            put_file(disk, key, data);
            Ok(())
        })?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl io::Read for File {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let rest = &self.data[self.read_at.min(self.data.len())..];
        let n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        self.read_at += n;
        Ok(n)
    }
}

#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    write: bool,
    append: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
}
impl OpenOptions {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn read(&mut self, _: bool) -> &mut Self {
        self
    }
    pub fn write(&mut self, on: bool) -> &mut Self {
        self.write = on;
        self
    }
    pub fn append(&mut self, on: bool) -> &mut Self {
        self.append = on;
        self
    }
    pub fn truncate(&mut self, on: bool) -> &mut Self {
        self.truncate = on;
        self
    }
    pub fn create(&mut self, on: bool) -> &mut Self {
        self.create = on;
        self
    }
    pub fn create_new(&mut self, on: bool) -> &mut Self {
        self.create_new = on;
        self
    }
    pub fn open(&self, path: impl AsRef<Path>) -> io::Result<File> {
        let key = key(path.as_ref())?;
        let existing = with(|disk| Ok(disk.files.get(&key).map(|(b, _)| b.clone())))?;
        let data = match existing {
            Some(_) if self.create_new => {
                return Err(error(io::ErrorKind::AlreadyExists, "Already exists", &key));
            }
            Some(_) if self.truncate => vec![],
            Some(bytes) => bytes,
            None if self.create || self.create_new => {
                with(|disk| {
                    parent_exists(disk, &key)?;
                    put_file(disk, key.clone(), vec![]);
                    Ok(())
                })?;
                vec![]
            }
            None => return Err(not_found(&key)),
        };
        // Without append, writes would overwrite from the start; the game
        // only ever writes whole new files, so start empty unless appending.
        let data = if self.write && !self.append {
            vec![]
        } else {
            data
        };
        Ok(File {
            key,
            data,
            read_at: 0,
        })
    }
}

/// Resolves when an IndexedDB request succeeds.
async fn request(r: &IdbRequest) -> Result<JsValue, JsValue> {
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        let done = r.clone();
        let ok = Closure::once_into_js(move |_: web_sys::Event| {
            let _ = resolve.call1(&JsValue::NULL, &done.result().unwrap_or(JsValue::NULL));
        });
        let failed = Closure::once_into_js(move |_: web_sys::Event| {
            let _ = reject.call1(
                &JsValue::NULL,
                &JsValue::from_str("IndexedDB request failed"),
            );
        });
        r.set_onsuccess(Some(ok.unchecked_ref()));
        r.set_onerror(Some(failed.unchecked_ref()));
    });
    wasm_bindgen_futures::JsFuture::from(promise).await
}
fn js(e: JsValue) -> anyhow::Error {
    anyhow!("{e:?}")
}

/// Opens the IndexedDB database `name` and loads every saved file into
/// memory. Call once, before anything reads a file.
pub async fn mount(name: &str) -> anyhow::Result<()> {
    let factory = web_sys::window()
        .context("No browser window")?
        .indexed_db()
        .map_err(js)?
        .context("This browser keeps no IndexedDB, so nothing can be saved")?;
    let open: IdbOpenDbRequest = factory.open_with_u32(name, 1).map_err(js)?;
    let upgrade = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
        let db = event
            .target()
            .and_then(|t| t.dyn_into::<IdbRequest>().ok())
            .and_then(|r| r.result().ok())
            .and_then(|r| r.dyn_into::<IdbDatabase>().ok());
        if let Some(db) = db {
            let _ = db.create_object_store(STORE);
        }
    });
    open.set_onupgradeneeded(Some(upgrade.as_ref().unchecked_ref()));
    let db: IdbDatabase = request(&open).await.map_err(js)?.dyn_into().map_err(js)?;
    open.set_onupgradeneeded(None);
    drop(upgrade);
    // Both requests go out before awaiting: the transaction closes once idle.
    let store = db
        .transaction_with_str(STORE)
        .map_err(js)?
        .object_store(STORE)
        .map_err(js)?;
    let keys = store.get_all_keys().map_err(js)?;
    let values = store.get_all().map_err(js)?;
    let keys: js_sys::Array = request(&keys).await.map_err(js)?.into();
    let values: js_sys::Array = request(&values).await.map_err(js)?.into();
    DISK.with(|disk| {
        let mut disk = disk.borrow_mut();
        for (key, value) in keys.iter().zip(values.iter()) {
            let Some(key) = key.as_string() else { continue };
            if value.is_null() {
                disk.dirs.insert(key);
            } else {
                let pair: js_sys::Array = value.into();
                let bytes = js_sys::Uint8Array::new(&pair.get(0)).to_vec();
                let ms = pair.get(1).as_f64().unwrap_or(0.0);
                let modified = UNIX_EPOCH + Duration::from_millis(ms as u64);
                disk.files.insert(key, (bytes, modified));
            }
        }
        // A folder holding saved files exists even if its own entry was lost.
        let held: Vec<String> = disk.files.keys().cloned().collect();
        for key in held {
            let mut at = parent(&key);
            while let Some(p) = at {
                disk.dirs.insert(p.to_owned());
                at = parent(p);
            }
        }
        disk.db = Some(db);
    });
    Ok(())
}
