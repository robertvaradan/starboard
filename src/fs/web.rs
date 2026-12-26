//! The browser's files. They all live in memory, so reads and writes are as
//! immediate as on a native disk, and every change is written through to an
//! IndexedDB store that [`mount`] reads back on the next visit.
//!
//! IndexedDB answers later, so a change is never refused where it is made.
//! Everything changed before the code returns to the browser is stored in one
//! transaction, all or nothing. Only one transaction is under way at a time:
//! what changes meanwhile goes in the next one, so the store never holds a
//! later change without an earlier one. What could not be stored stays queued
//! and is tried again with later changes, at once when there is a new one and
//! otherwise after a growing pause. Until it succeeds, [`save_error`] says why.
//! The browser asks before leaving the page while anything is unsaved.
//!
//! Paths are Unix-style. Relative paths start at the root, which stands in
//! for the native game's working directory.
//!
//! The messages a player may be shown can be worded by the page, through
//! `window.starboardText` (see the README).
use crate::text;
use anyhow::{Context, anyhow};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    io,
    path::{Component, Path, PathBuf},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{
    DomException, IdbDatabase, IdbOpenDbRequest, IdbRequest, IdbTransaction, IdbTransactionMode,
};
use web_time::{Duration, SystemTime, UNIX_EPOCH};

const STORE: &str = "files";
/// The pause before trying a failed write again, doubled after each failure.
const FIRST_RETRY_MS: i32 = 1_000;
const LONGEST_RETRY_MS: i32 = 30_000;

struct Disk {
    files: BTreeMap<String, (Vec<u8>, SystemTime)>,
    dirs: BTreeSet<String>,
    /// The database's name and connection, once mounted.
    db: Option<(String, IdbDatabase)>,
    /// What IndexedDB has yet to be given.
    changed: BTreeSet<String>,
    /// [`store_changes`] is running, or about to.
    writing: bool,
    /// Ends the pause before the next attempt.
    wake: Option<js_sys::Function>,
    /// Why changes are not stored.
    failure: Option<String>,
}
thread_local! {
    static DISK: RefCell<Disk> = RefCell::new(Disk {
        files: BTreeMap::new(),
        dirs: BTreeSet::from(["/".to_owned()]),
        db: None,
        changed: BTreeSet::new(),
        writing: false,
        wake: None,
        failure: None,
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

/// Why changes are not stored, until they are. They stay readable and are
/// tried again, but are gone if the page closes first.
pub fn save_error() -> Option<String> {
    DISK.with(|disk| disk.borrow().failure.clone())
}

/// Has the file or folder `key`, or its absence, stored.
fn persist(disk: &mut Disk, key: &str) {
    if disk.db.is_none() {
        return;
    }
    disk.changed.insert(key.to_owned());
    if !std::mem::replace(&mut disk.writing, true) {
        wasm_bindgen_futures::spawn_local(store_changes());
    } else if let Some(wake) = disk.wake.take() {
        // Resolves a promise, so nothing runs until this code has returned.
        let _ = wake.call0(&JsValue::NULL);
    }
}
/// The only writer: stores what has changed, as it is now, one transaction
/// after another until nothing is left.
async fn store_changes() {
    let mut retry_ms = FIRST_RETRY_MS;
    loop {
        let Some((name, db, mut names)) = DISK.with(|disk| {
            let disk = &mut *disk.borrow_mut();
            let next = disk.db.clone().filter(|_| !disk.changed.is_empty());
            disk.writing = next.is_some();
            next.map(|(name, db)| (name, db, std::mem::take(&mut disk.changed)))
        }) else {
            return;
        };
        match store(name, db, &mut names).await {
            Ok(()) => {
                // Whatever failed before was in this transaction.
                DISK.with(|disk| disk.borrow_mut().failure = None);
                retry_ms = FIRST_RETRY_MS;
            }
            Err(e) => {
                DISK.with(|disk| {
                    let disk = &mut *disk.borrow_mut();
                    disk.changed.append(&mut names);
                    if disk.failure.as_ref() != Some(&e) {
                        web_sys::console::error_1(&format!("Cannot store files: {e}").into());
                        disk.failure = Some(e);
                    }
                });
                pause(retry_ms).await;
                retry_ms = (retry_ms * 2).min(LONGEST_RETRY_MS);
            }
        }
    }
}
/// Stores `names` in one transaction, reopening the database if need be.
async fn store(name: String, db: IdbDatabase, names: &mut BTreeSet<String>) -> Result<(), String> {
    // Nothing may be awaited before the transaction is sent, or leaving the
    // page right after a change would lose it.
    let sent = match send(&db, names) {
        Ok(sent) => sent,
        // Browsers may drop a connection, such as when the player clears the
        // site's data. Everything is still in memory, so start again.
        Err(_) => {
            let (db, created) = open(&name).await.map_err(|e| describe(&e))?;
            DISK.with(|disk| {
                let disk = &mut *disk.borrow_mut();
                if created {
                    names.extend(disk.files.keys().chain(&disk.dirs).cloned());
                }
                disk.db = Some((name, db.clone()));
            });
            send(&db, names).map_err(|e| describe(&e))?
        }
    };
    finished(&sent).await
}
/// Waits `ms`, or until something else changes.
async fn pause(ms: i32) {
    let window = web_sys::window().expect("files are mounted from a window");
    let mut timer = None;
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        timer = window
            .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms)
            .ok();
        DISK.with(|disk| disk.borrow_mut().wake = Some(resolve));
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    DISK.with(|disk| disk.borrow_mut().wake = None);
    if let Some(timer) = timer {
        window.clear_timeout_with_handle(timer);
    }
}
/// Starts one transaction that makes `names` in IndexedDB match memory.
fn send(db: &IdbDatabase, names: &BTreeSet<String>) -> Result<IdbTransaction, JsValue> {
    let transaction = db.transaction_with_str_and_mode(STORE, IdbTransactionMode::Readwrite)?;
    let filled = DISK.with(|disk| {
        let disk = disk.borrow();
        let store = transaction.object_store(STORE)?;
        for key in names {
            let name = JsValue::from_str(key);
            if let Some((bytes, modified)) = disk.files.get(key) {
                store.put_with_key(&file_value(bytes, *modified), &name)?;
            } else if disk.dirs.contains(key) {
                store.put_with_key(&JsValue::NULL, &name)?;
            } else {
                store.delete(&name)?;
            }
        }
        // Left to commit by itself, it would be dropped with a closing page.
        // web-sys calls this deprecated; the IndexedDB standard does not.
        #[allow(deprecated)]
        transaction.commit()
    });
    if let Err(e) = filled {
        let _ = transaction.abort();
        return Err(e);
    }
    Ok(transaction)
}
async fn finished(transaction: &IdbTransaction) -> Result<(), String> {
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        transaction.set_oncomplete(Some(&resolve));
        transaction.set_onabort(Some(&reject));
    });
    match wasm_bindgen_futures::JsFuture::from(promise).await {
        Ok(_) => Ok(()),
        Err(_) => Err(transaction
            .error()
            .map_or_else(|| text::WRITE_STOPPED.get(), |e| describe(&e))),
    }
}
fn describe(e: &JsValue) -> String {
    match e.dyn_ref::<DomException>() {
        // Browsers leave this one's message empty or unhelpful.
        Some(e) if e.name() == "QuotaExceededError" => text::STORAGE_FULL.get(),
        Some(e) if !e.message().is_empty() => e.message(),
        Some(e) => e.name(),
        None => e.as_string().unwrap_or_else(|| format!("{e:?}")),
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
    persist(disk, &key);
    disk.files.insert(key, (bytes, SystemTime::now()));
}
fn put_dir(disk: &mut Disk, key: String) {
    persist(disk, &key);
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
        persist(disk, &key);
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
        persist(disk, &key);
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
            persist(disk, &k);
        }
        if key != "/" {
            disk.dirs.remove(&key);
            persist(disk, &key);
        }
        Ok(())
    })
}
/// The absolute path of an existing file or folder.
pub fn canonicalize(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    let key = key(path.as_ref())?;
    metadata(&key)?;
    Ok(key.into())
}
pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    let (from, to) = (key(from.as_ref())?, key(to.as_ref())?);
    with(|disk| {
        parent_exists(disk, &to)?;
        if let Some((bytes, modified)) = disk.files.remove(&from) {
            persist(disk, &from);
            persist(disk, &to);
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
            persist(disk, &old);
            if let Some((bytes, modified)) = disk.files.remove(&old) {
                persist(disk, &new);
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

/// An open file. Each write is saved at once.
pub struct File {
    key: String,
    at: usize,
    append: bool,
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
    /// Does not wait for storage; see [`save_error`].
    pub fn sync_all(&self) -> io::Result<()> {
        Ok(())
    }
    /// Does not wait for storage; see [`save_error`].
    pub fn sync_data(&self) -> io::Result<()> {
        Ok(())
    }
}
impl io::Write for File {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        with(|disk| {
            let (data, modified) = disk
                .files
                .get_mut(&self.key)
                .ok_or_else(|| not_found(&self.key))?;
            if self.append {
                self.at = data.len();
            }
            let end = self.at + buf.len();
            if data.len() < end {
                data.resize(end, 0);
            }
            data[self.at..end].copy_from_slice(buf);
            *modified = SystemTime::now();
            self.at = end;
            persist(disk, &self.key);
            Ok(buf.len())
        })
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl io::Read for File {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        with(|disk| {
            let (data, _) = disk
                .files
                .get(&self.key)
                .ok_or_else(|| not_found(&self.key))?;
            let rest = &data[self.at.min(data.len())..];
            let n = rest.len().min(buf.len());
            buf[..n].copy_from_slice(&rest[..n]);
            self.at += n;
            Ok(n)
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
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
    pub fn write(&mut self, _: bool) -> &mut Self {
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
        with(|disk| {
            if disk.dirs.contains(&key) {
                return Err(error(io::ErrorKind::IsADirectory, "Is a folder", &key));
            }
            let exists = disk.files.contains_key(&key);
            if exists && self.create_new {
                return Err(error(io::ErrorKind::AlreadyExists, "Already exists", &key));
            }
            if !exists && !self.create && !self.create_new {
                return Err(not_found(&key));
            }
            if !exists || self.truncate {
                parent_exists(disk, &key)?;
                put_file(disk, key.clone(), vec![]);
            }
            Ok(())
        })?;
        Ok(File {
            key,
            at: 0,
            append: self.append,
        })
    }
}

/// Resolves when an IndexedDB request succeeds.
async fn request(r: &IdbRequest) -> Result<JsValue, JsValue> {
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        r.set_onsuccess(Some(&resolve));
        r.set_onerror(Some(&reject));
    });
    match wasm_bindgen_futures::JsFuture::from(promise).await {
        Ok(_) => r.result(),
        Err(_) => Err(r.error()?.map_or(JsValue::NULL, Into::into)),
    }
}
/// Opens the database `name`, and says whether it had to be created.
async fn open(name: &str) -> Result<(IdbDatabase, bool), JsValue> {
    let factory = web_sys::window()
        .ok_or("No browser window")?
        .indexed_db()?
        .ok_or_else(|| text::NO_STORAGE.get())?;
    let open: IdbOpenDbRequest = factory.open_with_u32(name, 1)?;
    let created = Rc::new(Cell::new(false));
    let upgrade = Closure::<dyn FnMut()>::new({
        let (open, created) = (open.clone(), created.clone());
        move || {
            created.set(true);
            if let Ok(db) = open.result().and_then(JsCast::dyn_into::<IdbDatabase>) {
                let _ = db.create_object_store(STORE);
            }
        }
    });
    open.set_onupgradeneeded(Some(upgrade.as_ref().unchecked_ref()));
    let db = request(&open).await?.dyn_into()?;
    open.set_onupgradeneeded(None);
    Ok((db, created.get()))
}
/// Has the browser ask before the page closes while changes are not stored.
fn guard_leaving() {
    let ask = Closure::<dyn FnMut(web_sys::Event)>::new(|event: web_sys::Event| {
        // Changes waiting behind a transaction are not sent yet either.
        let unsaved = DISK.with(|disk| {
            let disk = disk.borrow();
            disk.failure.is_some() || !disk.changed.is_empty()
        });
        if unsaved {
            event.prevent_default();
        }
    });
    if let Some(window) = web_sys::window() {
        let _ =
            window.add_event_listener_with_callback("beforeunload", ask.as_ref().unchecked_ref());
    }
    ask.forget();
}
fn js(e: JsValue) -> anyhow::Error {
    anyhow!(describe(&e))
}

/// Opens the IndexedDB database `name` and loads every saved file into
/// memory. Call once, before anything reads a file.
pub async fn mount(name: &str) -> anyhow::Result<()> {
    let (db, _) = open(name)
        .await
        .map_err(js)
        .with_context(|| text::STORAGE_OPEN_FAILED.get())?;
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
        disk.db = Some((name.to_owned(), db));
    });
    guard_leaving();
    Ok(())
}
