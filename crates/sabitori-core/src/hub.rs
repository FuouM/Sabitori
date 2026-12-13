//! Model downloads from the Hugging Face repo `FuouM/Sabitori_UVR`: its `index.json` (format 1)
//! lists every model with its exports, and each export folder is fetched file by file into the
//! models dir.
//!
//! A download takes the files a selection names (all of them, or those one backend reads:
//! [`HubFile::backends`]) plus `manifest.json`. An export that is not installed downloads into
//! `<models dir>/<dir>.partial/` (a partial file resumes with an HTTP `Range` request when the
//! server answers 206), every file is checked against the index's size and sha256, then the folder
//! is renamed to `<dir>`, replacing an older one. An installed export (its manifest is the
//! index's) gets its missing files in place, each written as `<file>.partial` and renamed once
//! checked, so a file present in an installed export is always complete. A cancel leaves the
//! partial files for a later resume.
//!
//! A job fetches what its model's plan runs when it is missing ([`Fetcher`]): picking a model
//! needs only its manifest, and each backend downloads only the graphs it runs.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path},
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use ureq::Agent;
use yojin::runtime::Backend;

use crate::{apollo, catalog::Family, mdxc::MANIFEST, vr};

/// Environment variable replacing [`DEFAULT_HUB_URL`] (tests point it at a local server).
pub const HUB_URL_ENV: &str = "SABITORI_HUB_URL";
/// Where `index.json` and `models/<export dir>/<file>` are fetched from.
pub const DEFAULT_HUB_URL: &str = "https://huggingface.co/FuouM/Sabitori_UVR/resolve/main";
/// The `index.json` format this build reads.
pub const INDEX_FORMAT: u32 = 1;

/// Body bytes read (and hashed) per step; cancel and progress are checked between steps.
const CHUNK: usize = 256 * 1024;

/// `index.json`: every model the hub carries, sorted by family, then case-insensitive name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Index {
    pub format: u32,
    pub models: Vec<HubModel>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubModel {
    /// The source file stem, as UVR shows it.
    pub name: String,
    pub family: Family,
    pub model_type: Option<String>,
    /// The stem names a separation writes.
    pub stems: Vec<String>,
    pub source: HubSource,
    pub author: String,
    pub source_url: Option<String>,
    pub license: String,
    pub license_url: Option<String>,
    /// Sorted by variant.
    pub exports: Vec<HubExport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubSource {
    /// The UVR model file name.
    pub file: String,
    /// UVR's tail MD5 of it.
    pub hash: String,
}

/// One export folder: `models/<dir>/` on the hub, `<models dir>/<dir>/` locally.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubExport {
    pub dir: String,
    /// The MDX-C dimT, the VR window, the Apollo chunk seconds, or 0 for MDX-Net.
    pub variant: usize,
    /// Bytes of all files.
    pub size: u64,
    pub files: Vec<HubFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubFile {
    /// Relative to the export folder, `/`-separated.
    pub path: String,
    pub size: u64,
    /// Lowercase hex.
    pub sha256: String,
    /// The backends that may run this graph ([`crate::catalog::export_files`]); absent: every
    /// backend reads it (the manifest, an MDX-Net model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backends: Option<Vec<Backend>>,
}

impl HubFile {
    pub fn used_by(&self, backend: Backend) -> bool {
        self.backends.as_ref().is_none_or(|b| b.contains(&backend))
    }
}

/// Bytes per backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendBytes {
    pub directml: u64,
    pub webgpu: u64,
    pub cpu: u64,
}

impl BackendBytes {
    pub fn get(&self, backend: Backend) -> u64 {
        match backend {
            Backend::Directml => self.directml,
            Backend::Webgpu => self.webgpu,
            Backend::Cpu => self.cpu,
        }
    }

    fn add(&mut self, backend: Backend, bytes: u64) {
        match backend {
            Backend::Directml => self.directml += bytes,
            Backend::Webgpu => self.webgpu += bytes,
            Backend::Cpu => self.cpu += bytes,
        }
    }
}

impl HubModel {
    /// The export the catalog runs: MDX-Net its only one (variant 0), MDX-C the smallest segment,
    /// VR the 512 window (else the first that is not the deverb/denoise chain's 256 window), Apollo
    /// the 5 s chunk (else the first).
    pub fn default_export(&self) -> Option<&HubExport> {
        let by = |v: usize| self.exports.iter().find(|e| e.variant == v);
        match self.family {
            Family::MdxNet => by(0),
            Family::MdxC => self.exports.first(),
            Family::Vr => by(512).or_else(|| self.exports.iter().find(|e| e.variant != vr::DENOISER_WINDOW)),
            Family::Apollo => by(apollo::DEFAULT_CHUNK_SECONDS).or(self.exports.first()),
        }
    }

    pub fn export(&self, variant: usize) -> Option<&HubExport> {
        self.exports.iter().find(|e| e.variant == variant)
    }
}

/// A hub model as the CLI's `download --list` and the app show it: the index entry with each
/// export's local state.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListedModel {
    pub name: String,
    pub family: Family,
    pub model_type: Option<String>,
    pub stems: Vec<String>,
    pub source: HubSource,
    pub author: String,
    pub source_url: Option<String>,
    pub license: String,
    pub license_url: Option<String>,
    pub exports: Vec<ListedExport>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListedExport {
    pub dir: String,
    pub variant: usize,
    pub size: u64,
    /// The export the catalog runs ([`HubModel::default_export`]).
    pub default: bool,
    /// See [`installed`].
    pub installed: bool,
    /// Bytes of the files each backend may run (the manifest included).
    pub sizes: BackendBytes,
    /// Of `sizes`, the bytes not in the models dir (all of them unless installed). A job downloads
    /// the part its plan runs when it starts.
    pub missing: BackendBytes,
    /// Of `size`, the bytes not in the models dir.
    pub missing_total: u64,
}

/// `models` with each export's installed state in `models_dir` (hashes every local manifest).
pub fn listing(models: Vec<HubModel>, models_dir: &Path) -> Vec<ListedModel> {
    models
        .into_iter()
        .map(|m| {
            let default = m.default_export().map(|e| e.variant);
            let exports = m
                .exports
                .iter()
                .map(|e| {
                    let installed = installed(e, models_dir);
                    let (mut sizes, mut missing, mut missing_total) = (BackendBytes::default(), BackendBytes::default(), 0);
                    for f in &e.files {
                        let absent = !installed || !models_dir.join(&e.dir).join(&f.path).is_file();
                        if absent {
                            missing_total += f.size;
                        }
                        for b in Backend::ALL.into_iter().filter(|&b| f.used_by(b)) {
                            sizes.add(b, f.size);
                            if absent {
                                missing.add(b, f.size);
                            }
                        }
                    }
                    ListedExport {
                        dir: e.dir.clone(),
                        variant: e.variant,
                        size: e.size,
                        default: default == Some(e.variant),
                        installed,
                        sizes,
                        missing,
                        missing_total,
                    }
                })
                .collect();
            ListedModel {
                name: m.name,
                family: m.family,
                model_type: m.model_type,
                stems: m.stems,
                source: m.source,
                author: m.author,
                source_url: m.source_url,
                license: m.license,
                license_url: m.license_url,
                exports,
            }
        })
        .collect()
}

/// Bytes of one export: `done` counts files already complete or resumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// The error a download returns when `cancel` said so; its partial files stay for a resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("download cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// An HTTP client for one hub base URL.
pub struct Hub {
    base: String,
    agent: Agent,
}

impl Hub {
    /// `SABITORI_HUB_URL`, else [`DEFAULT_HUB_URL`].
    pub fn from_env() -> Self {
        Self::new(std::env::var(HUB_URL_ENV).unwrap_or_else(|_| DEFAULT_HUB_URL.to_owned()))
    }

    pub fn new(base: impl Into<String>) -> Self {
        let config = Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .user_agent(concat!("sabitori/", env!("CARGO_PKG_VERSION")))
            .build();
        let mut base = base.into();
        while base.ends_with('/') {
            base.pop();
        }
        Self { base, agent: Agent::new_with_config(config) }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// `<hub>/index.json`.
    pub fn fetch_index(&self) -> Result<Index> {
        let url = format!("{}/index.json", self.base);
        let resp = self.agent.get(&url).call().with_context(|| format!("fetching {url}"))?;
        let index: Index =
            serde_json::from_reader(io::BufReader::new(resp.into_body().into_reader())).with_context(|| format!("reading {url}"))?;
        ensure!(index.format == INDEX_FORMAT, "{url} has index format {}; this Sabitori reads format {INDEX_FORMAT}", index.format);
        for m in &index.models {
            for e in &m.exports {
                check_export(e).with_context(|| format!("{url}: model {}", m.name))?;
            }
        }
        Ok(index)
    }

    fn file_url(&self, export: &HubExport, file: &HubFile) -> String {
        let mut url = format!("{}/models/{}", self.base, encode_segment(&export.dir));
        for seg in file.path.split('/') {
            url.push('/');
            url.push_str(&encode_segment(seg));
        }
        url
    }

    /// Downloads the files of `export` that `select` takes, and its manifest, into
    /// `<models_dir>/<dir>`: see the module docs. Returns [`Cancelled`] (inside the error) when
    /// `cancel` says so.
    pub fn download(
        &self,
        export: &HubExport,
        models_dir: &Path,
        select: &dyn Fn(&HubFile) -> bool,
        mut progress: impl FnMut(Progress),
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        check_export(export)?;
        let target = models_dir.join(&export.dir);
        let in_place = installed(export, models_dir);
        let files: Vec<&HubFile> = export
            .files
            .iter()
            .filter(|f| f.path == MANIFEST || select(f))
            .filter(|f| !in_place || !target.join(&f.path).is_file())
            .collect();
        let partial = models_dir.join(format!("{}.partial", export.dir));
        let root = if in_place { &target } else { &partial };
        fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
        let total = files.iter().map(|f| f.size).sum();
        let mut done = 0;
        progress(Progress { done, total });
        for file in files {
            let path = root.join(&file.path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            }
            // In place, a file appears under its name only once complete and checked.
            let fetch_to = if in_place { partial_file(&path) } else { path.clone() };
            self.fetch_file(
                export,
                file,
                &fetch_to,
                &mut |n| {
                    done += n;
                    progress(Progress { done, total });
                },
                cancel,
            )
            .with_context(|| format!("{}/{}", export.dir, file.path))?;
            if in_place {
                fs::rename(&fetch_to, &path).with_context(|| format!("renaming {} to {}", fetch_to.display(), path.display()))?;
            }
        }
        if in_place {
            return Ok(());
        }
        if target.exists() {
            fs::remove_dir_all(&target).with_context(|| format!("removing the old {}", target.display()))?;
        }
        fs::rename(&partial, &target).with_context(|| format!("renaming {} to {}", partial.display(), target.display()))
    }

    /// Brings `path` to `file`'s size and sha256, resuming what is there. `advance` gets every byte
    /// counted towards the file (kept ones included).
    fn fetch_file(
        &self,
        export: &HubExport,
        file: &HubFile,
        path: &Path,
        advance: &mut dyn FnMut(u64),
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        let mut have = fs::metadata(path).map_or(0, |m| m.len());
        let mut hasher = Sha256::new();
        if have > file.size {
            have = 0;
        } else if have > 0 {
            hash_file(path, &mut hasher)?;
            if have == file.size {
                if hex(&hasher.finalize_reset()) == file.sha256 {
                    advance(have);
                    return Ok(());
                }
                // A complete file from an earlier revision of the export: fetch it again.
                have = 0;
            }
        }
        if cancel() {
            return Err(Cancelled.into());
        }
        let url = self.file_url(export, file);
        let mut req = self.agent.get(&url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        let resp = req.call().with_context(|| format!("fetching {url}"))?;
        let (mut out, mut written) = match resp.status().as_u16() {
            206 => {
                let range = resp.headers().get("content-range").and_then(|v| v.to_str().ok()).unwrap_or_default();
                ensure!(range.starts_with(&format!("bytes {have}-")), "{url} answered range {have}- with Content-Range {range:?}");
                (OpenOptions::new().append(true).open(path).with_context(|| format!("opening {}", path.display()))?, have)
            }
            200 => {
                hasher.reset();
                (File::create(path).with_context(|| format!("creating {}", path.display()))?, 0)
            }
            status => bail!("{url} answered HTTP {status}"),
        };
        advance(written);
        let mut body = resp.into_body().into_reader();
        let mut buf = vec![0; CHUNK];
        loop {
            if cancel() {
                out.flush()?;
                return Err(Cancelled.into());
            }
            let n = read_some(&mut body, &mut buf).with_context(|| format!("reading {url}"))?;
            if n == 0 {
                break;
            }
            written += n as u64;
            if written > file.size {
                drop(out);
                let _ = fs::remove_file(path);
                bail!("{url} sent more than the index's {} bytes", file.size);
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n]).with_context(|| format!("writing {}", path.display()))?;
            advance(n as u64);
        }
        out.sync_all().with_context(|| format!("writing {}", path.display()))?;
        drop(out);
        ensure!(written == file.size, "{url} ended after {written} of {} bytes", file.size);
        let sha = hex(&hasher.finalize());
        if sha != file.sha256 {
            // The bytes are wrong; a resume must not build on them.
            let _ = fs::remove_file(path);
            bail!("sha256 mismatch: got {sha}, the index says {}", file.sha256);
        }
        Ok(())
    }
}

/// `<path>.partial`: where an in-place download writes a file until it is checked.
fn partial_file(path: &Path) -> std::path::PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(crate::catalog::PARTIAL_SUFFIX);
    path.with_file_name(name)
}

/// Fetches the missing graphs of installed exports when a job's model needs them: the hub's
/// index is read once, on the first fetch; an export with every needed file present never
/// contacts the hub.
pub struct Fetcher {
    hub: Hub,
    index: Mutex<Option<Arc<Index>>>,
}

impl Fetcher {
    pub fn new(hub: Hub) -> Self {
        Self { hub, index: Mutex::new(None) }
    }

    /// `SABITORI_HUB_URL`, else [`DEFAULT_HUB_URL`].
    pub fn from_env() -> Self {
        Self::new(Hub::from_env())
    }

    /// The files of `files` (relative to the export folder `dir`) that are not there.
    pub fn missing(dir: &Path, files: &[String]) -> Vec<String> {
        files.iter().filter(|f| !dir.join(f).is_file()).cloned().collect()
    }

    /// Downloads `files` of the export in `dir` from the hub (see [`Self::missing`]). The export
    /// must be the hub's: its manifest is the index's for the folder's name.
    pub fn fetch(&self, dir: &Path, files: &[String], progress: impl FnMut(Progress), cancel: &dyn Fn() -> bool) -> Result<()> {
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let models_dir = dir.parent().with_context(|| format!("{} has no parent folder", dir.display()))?;
        let index = {
            let mut cached = self.index.lock().map_err(|_| anyhow::anyhow!("hub index lock poisoned"))?;
            match &*cached {
                Some(i) => i.clone(),
                None => cached.insert(Arc::new(self.hub.fetch_index()?)).clone(),
            }
        };
        let export = index.models.iter().find_map(|m| m.exports.iter().find(|e| e.dir == name)).with_context(|| {
            format!("{name}: {} missing, and the hub has no export of that name: convert or download it again", files.join(", "))
        })?;
        ensure!(
            installed(export, models_dir),
            "{name}: {} missing, and its manifest is not the hub's: download it again (Models › Manage models, or sabitori-cli download)",
            files.join(", ")
        );
        self.hub.download(export, models_dir, &|f| files.contains(&f.path), progress, cancel)
    }
}

/// Fills `buf` as far as the body allows (fewer, larger writes); 0 at the end.
fn read_some(body: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match body.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// `dir` must be one plain folder name and every file path relative and inside it: the index
/// comes from the network and names local paths.
fn check_export(e: &HubExport) -> Result<()> {
    let plain = |p: &str, multi: bool| {
        let path = Path::new(p);
        !p.is_empty()
            && !p.contains('\\')
            && path.components().all(|c| matches!(c, Component::Normal(_)))
            && (multi || path.components().count() == 1)
    };
    ensure!(plain(&e.dir, false) && !e.dir.ends_with(".partial"), "export folder {:?} is not a plain folder name", e.dir);
    ensure!(e.files.iter().any(|f| f.path == MANIFEST), "export {} has no {MANIFEST}", e.dir);
    for f in &e.files {
        ensure!(plain(&f.path, true), "export {}: file path {:?} leaves the export folder", e.dir, f.path);
        ensure!(
            f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "export {}: {} has a malformed sha256",
            e.dir,
            f.path
        );
    }
    Ok(())
}

/// Whether `<models_dir>/<dir>/manifest.json` exists and its sha256 is the index's.
pub fn installed(export: &HubExport, models_dir: &Path) -> bool {
    let Some(manifest) = export.files.iter().find(|f| f.path == MANIFEST) else { return false };
    let mut hasher = Sha256::new();
    hash_file(&models_dir.join(&export.dir).join(MANIFEST), &mut hasher).is_ok() && hex(&hasher.finalize()) == manifest.sha256
}

/// Feeds the whole file to `hasher`, streamed.
fn hash_file(path: &Path, hasher: &mut Sha256) -> Result<()> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut buf = vec![0; CHUNK];
    loop {
        let n = f.read(&mut buf).with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            return Ok(());
        }
        hasher.update(&buf[..n]);
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Percent-encodes one URL path segment (RFC 3986 unreserved characters stay).
fn encode_segment(seg: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(seg.len());
    for b in seg.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader},
        net::{TcpListener, TcpStream},
        path::PathBuf,
        sync::{Arc, Mutex},
    };

    use super::*;

    /// A temp folder removed on drop.
    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("sabitori-hub-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Serves `root` over HTTP/1.1 on 127.0.0.1: `GET /redirect/<p>` answers 302 to `/<p>` (as HF
    /// resolve URLs redirect to a CDN), `GET /<p>` the file, honouring `Range: bytes=N-` with 206.
    /// Records every request's path and Range header.
    struct Server {
        base: String,
        requests: Arc<Log>,
    }

    /// Request path and Range header per request.
    type Log = Mutex<Vec<(String, Option<String>)>>;

    impl Server {
        fn start(root: PathBuf) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}/redirect", listener.local_addr().unwrap());
            let requests = Arc::new(Mutex::new(Vec::new()));
            let log = requests.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (root, log) = (root.clone(), log.clone());
                    std::thread::spawn(move || {
                        let _ = serve(stream, &root, &log);
                    });
                }
            });
            Self { base, requests }
        }

        fn ranges(&self) -> Vec<(String, Option<String>)> {
            self.requests.lock().unwrap().iter().filter(|(p, _)| !p.starts_with("/redirect")).cloned().collect()
        }
    }

    fn serve(stream: TcpStream, root: &Path, log: &Log) -> io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut out = stream;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Ok(());
            }
            let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
            let mut range = None;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h)?;
                let h = h.trim_end();
                if h.is_empty() {
                    break;
                }
                if let Some((k, v)) = h.split_once(':')
                    && k.eq_ignore_ascii_case("range")
                {
                    range = Some(v.trim().to_owned());
                }
            }
            log.lock().unwrap().push((path.clone(), range.clone()));
            if let Some(rest) = path.strip_prefix("/redirect") {
                write!(out, "HTTP/1.1 302 Found\r\nLocation: {rest}\r\nContent-Length: 0\r\n\r\n")?;
                continue;
            }
            let file = root.join(decode(path.trim_start_matches('/')));
            let Ok(data) = fs::read(&file) else {
                write!(out, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")?;
                continue;
            };
            let start = range.as_deref().and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
            match start {
                Some(s) if s < data.len() => {
                    write!(
                        out,
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {s}-{}/{}\r\n\r\n",
                        data.len() - s,
                        data.len() - 1,
                        data.len()
                    )?;
                    out.write_all(&data[s..])?;
                }
                _ => {
                    write!(out, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", data.len())?;
                    out.write_all(&data)?;
                }
            }
            out.flush()?;
        }
    }

    fn decode(path: &str) -> String {
        let (b, mut out, mut i) = (path.as_bytes(), Vec::new(), 0);
        while i < b.len() {
            if b[i] == b'%' {
                out.push(u8::from_str_radix(&path[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    }

    fn sha(data: &[u8]) -> String {
        hex(&Sha256::digest(data))
    }

    /// A hub folder with one export (`manifest.json` + a 1 MB graph in a subfolder) and its index entry.
    fn hub_export(root: &Path) -> (HubExport, Vec<u8>) {
        let dir = "0123abcd-t256";
        let manifest = br#"{"format": 3}"#.to_vec();
        let graph: Vec<u8> = (0..1_000_003u32).map(|i| (i * 31 % 251) as u8).collect();
        let base = root.join("models").join(dir);
        fs::create_dir_all(base.join("sub")).unwrap();
        fs::write(base.join(MANIFEST), &manifest).unwrap();
        fs::write(base.join("sub/stage a.onnx"), &graph).unwrap();
        let files = vec![
            HubFile { path: MANIFEST.into(), size: manifest.len() as u64, sha256: sha(&manifest), backends: None },
            HubFile {
                path: "sub/stage a.onnx".into(),
                size: graph.len() as u64,
                sha256: sha(&graph),
                backends: Some(vec![Backend::Webgpu]),
            },
        ];
        let export = HubExport { dir: dir.into(), variant: 256, size: files.iter().map(|f| f.size).sum(), files };
        (export, graph)
    }

    /// An index holding `export` alone, written to `<root>/index.json`.
    fn serve_index(root: &Path, export: &HubExport) -> Index {
        let index = Index {
            format: INDEX_FORMAT,
            models: vec![HubModel {
                name: "m".into(),
                family: Family::MdxC,
                model_type: None,
                stems: vec![],
                source: HubSource { file: "m.ckpt".into(), hash: "h".into() },
                author: "a".into(),
                source_url: None,
                license: "none stated".into(),
                license_url: None,
                exports: vec![export.clone()],
            }],
        };
        fs::write(root.join("index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
        index
    }

    #[test]
    fn hub_full_download_and_installed() {
        let (hub_dir, models) = (Temp::new("full-hub"), Temp::new("full-models"));
        let (export, graph) = hub_export(&hub_dir.0);
        let server = Server::start(hub_dir.0.clone());
        let hub = Hub::new(format!("{}/", server.base));
        assert!(!installed(&export, &models.0));
        let mut last = None;
        hub.download(&export, &models.0, &|_| true, |p| last = Some(p), &|| false).unwrap();
        assert_eq!(last, Some(Progress { done: export.size, total: export.size }));
        let out = models.0.join(&export.dir);
        assert_eq!(fs::read(out.join("sub/stage a.onnx")).unwrap(), graph);
        assert!(!models.0.join(format!("{}.partial", export.dir)).exists());
        assert!(installed(&export, &models.0));
        // A manifest that differs from the index's is not installed.
        fs::write(out.join(MANIFEST), b"{}").unwrap();
        assert!(!installed(&export, &models.0));
    }

    #[test]
    fn hub_resumes_a_truncated_partial_file() {
        let (hub_dir, models) = (Temp::new("resume-hub"), Temp::new("resume-models"));
        let (export, graph) = hub_export(&hub_dir.0);
        let partial = models.0.join(format!("{}.partial", export.dir));
        fs::create_dir_all(partial.join("sub")).unwrap();
        fs::write(partial.join("sub/stage a.onnx"), &graph[..400_000]).unwrap();
        // An older export in place is replaced.
        fs::create_dir_all(models.0.join(&export.dir)).unwrap();
        fs::write(models.0.join(&export.dir).join("stale.onnx"), b"old").unwrap();
        let server = Server::start(hub_dir.0.clone());
        let hub = Hub::new(server.base.clone());
        let mut first = None;
        hub.download(&export, &models.0, &|_| true, |p| _ = first.get_or_insert(p), &|| false).unwrap();
        assert_eq!(first, Some(Progress { done: 0, total: export.size }));
        let out = models.0.join(&export.dir);
        assert_eq!(fs::read(out.join("sub/stage a.onnx")).unwrap(), graph);
        assert!(!out.join("stale.onnx").exists());
        let graph_requests: Vec<_> = server.ranges().into_iter().filter(|(p, _)| p.ends_with("stage%20a.onnx")).collect();
        assert_eq!(graph_requests, [("/models/0123abcd-t256/sub/stage%20a.onnx".to_owned(), Some("bytes=400000-".to_owned()))]);
        assert!(installed(&export, &models.0));
    }

    #[test]
    fn hub_sha256_mismatch_fails_without_a_final_folder() {
        let (hub_dir, models) = (Temp::new("bad-hub"), Temp::new("bad-models"));
        let (mut export, _) = hub_export(&hub_dir.0);
        export.files[1].sha256 = "0".repeat(64);
        let server = Server::start(hub_dir.0.clone());
        let e = Hub::new(server.base.clone()).download(&export, &models.0, &|_| true, |_| {}, &|| false).unwrap_err();
        assert!(format!("{e:#}").contains("sha256 mismatch"), "{e:#}");
        assert!(!models.0.join(&export.dir).exists());
        // The bad bytes are gone, so a later resume starts the file over.
        assert!(!models.0.join(format!("{}.partial", export.dir)).join("sub/stage a.onnx").exists());
        assert!(!installed(&export, &models.0));
    }

    #[test]
    fn hub_cancel_keeps_the_partial_folder() {
        let (hub_dir, models) = (Temp::new("cancel-hub"), Temp::new("cancel-models"));
        let (export, _) = hub_export(&hub_dir.0);
        let server = Server::start(hub_dir.0.clone());
        let e = Hub::new(server.base.clone()).download(&export, &models.0, &|_| true, |_| {}, &|| true).unwrap_err();
        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
        assert!(models.0.join(format!("{}.partial", export.dir)).is_dir());
        assert!(!models.0.join(&export.dir).exists());
    }

    /// A manifest-only install, then the graph a backend runs fetched in place by a [`Fetcher`]:
    /// listing sizes follow, and nothing is fetched once every file is there.
    #[test]
    fn hub_manifest_only_install_then_fetch_in_place() {
        let (hub_dir, models) = (Temp::new("lazy-hub"), Temp::new("lazy-models"));
        let (export, graph) = hub_export(&hub_dir.0);
        let index = serve_index(&hub_dir.0, &export);
        let server = Server::start(hub_dir.0.clone());
        let hub = Hub::new(server.base.clone());
        // The manifest alone: installed, with every backend's graph still missing.
        hub.download(&export, &models.0, &|_| false, |_| {}, &|| false).unwrap();
        let out = models.0.join(&export.dir);
        assert!(installed(&export, &models.0));
        assert!(!out.join("sub/stage a.onnx").exists());
        let listed = &listing(index.models.clone(), &models.0)[0].exports[0];
        let manifest_size = export.files[0].size;
        assert_eq!(listed.sizes, BackendBytes { directml: manifest_size, webgpu: export.size, cpu: manifest_size });
        assert_eq!(listed.missing, BackendBytes { directml: 0, webgpu: export.size - manifest_size, cpu: 0 });

        let fetcher = Fetcher::new(Hub::new(server.base.clone()));
        let need = vec!["sub/stage a.onnx".to_owned()];
        assert_eq!(Fetcher::missing(&out, &need), need);
        let mut last = None;
        fetcher.fetch(&out, &need, |p| last = Some(p), &|| false).unwrap();
        let graph_size = graph.len() as u64;
        assert_eq!(last, Some(Progress { done: graph_size, total: graph_size }));
        assert_eq!(fs::read(out.join("sub/stage a.onnx")).unwrap(), graph);
        assert!(!out.join("sub/stage a.onnx.partial").exists());
        assert!(Fetcher::missing(&out, &need).is_empty());
        assert_eq!(listing(index.models.clone(), &models.0)[0].exports[0].missing, BackendBytes::default());
        // The index was read once; the graph once, the manifest once.
        let fetched: Vec<String> = server.ranges().into_iter().map(|(p, _)| p).collect();
        assert_eq!(fetched.iter().filter(|p| p.ends_with("index.json")).count(), 1);
        assert_eq!(fetched.iter().filter(|p| p.ends_with("stage%20a.onnx")).count(), 1);
    }

    /// An export whose local manifest is not the hub's is never patched with the hub's graphs.
    #[test]
    fn hub_fetcher_refuses_a_foreign_export() {
        let (hub_dir, models) = (Temp::new("foreign-hub"), Temp::new("foreign-models"));
        let (export, _) = hub_export(&hub_dir.0);
        serve_index(&hub_dir.0, &export);
        let out = models.0.join(&export.dir);
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join(MANIFEST), b"{\"format\": 3, \"local\": true}").unwrap();
        let server = Server::start(hub_dir.0.clone());
        let e = Fetcher::new(Hub::new(server.base.clone())).fetch(&out, &["sub/stage a.onnx".to_owned()], |_| {}, &|| false).unwrap_err();
        assert!(format!("{e:#}").contains("not the hub's"), "{e:#}");
        assert!(!out.join("sub/stage a.onnx").exists());
    }

    #[test]
    fn hub_rejects_paths_outside_the_export() {
        let (mut export, _) = hub_export(&Temp::new("paths").0);
        export.files[1].path = "../evil.onnx".into();
        assert!(check_export(&export).is_err());
        export.files[1].path = "sub/ok.onnx".into();
        export.dir = "../x".into();
        assert!(check_export(&export).is_err());
    }
}
