//! App updates from the GitHub releases: a release carries the portable zip, the two executables
//! as their own assets and `update.json`, the list of the folder's files (path, size, sha256, the
//! asset of an executable) plus the zip's name, size and sha256, signed with the release key
//! (`update.json.sig`, Ed25519 over the file's bytes; [`PUBLIC_KEY`] is built in). The portable
//! folder holds the `update.json` it shipped with (without the zip, which contains it).
//!
//! An update compares the latest release's list with the folder and downloads only the files
//! whose hash differs into `update.partial/`, resuming and checking each as model downloads do:
//! when only executables changed, each from its own asset; when any other file changed (runtime
//! libraries when their pinned versions change, license texts), every changed file from the zip,
//! downloaded once. Every file is then checked against the signed list. Applying renames each
//! replaced file to `<file>.sabitori-old` (Windows allows renaming a running executable or a
//! loaded library), moves the new one in, removes files the release no
//! longer has the same way and writes the new list; a failure moves everything back. The next
//! start deletes the `.sabitori-old` files ([`cleanup`]). `settings.json`, the models folder and
//! the app's WebView2 profile (`webview/`) are never part of a release.

use std::{
    fs,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, ensure};
use aws_lc_rs::{
    rand::{SecureRandom, SystemRandom},
    signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::hub::{self, Hub, Progress};

/// Environment variable replacing [`DEFAULT_UPDATE_URL`] (tests point it at a local server).
pub const UPDATE_URL_ENV: &str = "SABITORI_UPDATE_URL";
/// Releases: `<url>/latest/download/update.json`, `<url>/download/v<version>/<asset>`.
pub const DEFAULT_UPDATE_URL: &str = "https://github.com/FuouM/Sabitori/releases";
/// Environment variable holding the release signing key (hex Ed25519 seed): release builds only.
pub const KEY_ENV: &str = "SABITORI_UPDATE_KEY";
/// The release key's public half (hex), which every `update.json` must be signed with.
pub const PUBLIC_KEY: &str = "dc4596ad1f55ed23bc94b8e6083d4fa03aba46f06b76ce9ab5ee52a9c04790ff";
pub const MANIFEST: &str = "update.json";
pub const SIGNATURE: &str = "update.json.sig";
/// The `update.json` format this build reads.
pub const FORMAT: u32 = 1;
/// Where an update downloads to, in the app folder.
const STAGING: &str = "update.partial";
/// Suffix of a file an applied update replaced; deleted on the next start.
const OLD_SUFFIX: &str = ".sabitori-old";
/// Top-level names of the app folder that are never part of a release: the release list, the
/// user's settings and models, and the app's WebView2 profile.
const NOT_RELEASED: [&str; 6] = [MANIFEST, SIGNATURE, STAGING, "settings.json", "models", "webview"];

/// `update.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub format: u32,
    pub version: String,
    /// The release's portable zip; absent in the copy inside the zip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive: Option<Archive>,
    /// Sorted by path.
    pub files: Vec<ReleaseFile>,
}

/// The release's portable zip: one top folder holding the app folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Archive {
    pub asset: String,
    pub size: u64,
    /// Lowercase hex.
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReleaseFile {
    /// Relative to the app folder, `/`-separated.
    pub path: String,
    /// The release asset holding it alone (the executables); other files come from the zip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    pub size: u64,
    /// Lowercase hex.
    pub sha256: String,
}

/// What updating to the latest release takes.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    /// This build's version.
    pub current: String,
    pub latest: String,
    /// `latest` is newer than `current`.
    pub newer: bool,
    /// Files to download: the release's files that differ from the app folder's.
    pub files: Vec<ReleaseFile>,
    /// Files of this version the release no longer has.
    pub removed: Vec<String>,
    /// The zip, when a file in `files` has no asset of its own: then every file comes from it.
    pub archive: Option<Archive>,
    /// Bytes to download: the zip, else the files.
    pub bytes: u64,
    #[serde(skip)]
    manifest: Vec<u8>,
    #[serde(skip)]
    signature: String,
}

/// The folder of the running executable: the portable app folder.
pub fn app_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating the executable")?;
    Ok(exe.parent().context("executable has no parent folder")?.to_owned())
}

/// The `update.json` the app folder shipped with (or was updated to).
pub fn installed(app_dir: &Path) -> Result<Manifest> {
    let path = app_dir.join(MANIFEST);
    let bytes = fs::read(&path).with_context(|| {
        format!("{} has no {MANIFEST}: updates apply to the portable release, not to a build from source", app_dir.display())
    })?;
    serde_json::from_slice(&bytes).with_context(|| format!("reading {}", path.display()))
}

/// Lists every release file of the app folder `dir` (everything but [`NOT_RELEASED`] and
/// leftovers of downloads and updates).
pub fn build_manifest(dir: &Path, version: &str) -> Result<Manifest> {
    let mut files = Vec::new();
    collect(dir, "", &mut files)?;
    files.sort_by(|a: &ReleaseFile, b| a.path.cmp(&b.path));
    Ok(Manifest { format: FORMAT, version: version.to_owned(), archive: None, files })
}

fn collect(dir: &Path, prefix: &str, files: &mut Vec<ReleaseFile>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if (prefix.is_empty() && NOT_RELEASED.contains(&name.as_str()))
            || name.ends_with(OLD_SUFFIX)
            || name.ends_with(crate::catalog::PARTIAL_SUFFIX)
        {
            continue;
        }
        let path = format!("{prefix}{name}");
        if entry.file_type()?.is_dir() {
            collect(&entry.path(), &format!("{path}/"), files)?;
            continue;
        }
        files.push(ReleaseFile {
            // The executables change with every release: their own assets spare the zip.
            asset: (prefix.is_empty() && name.ends_with(".exe")).then(|| name.clone()),
            size: entry.metadata()?.len(),
            sha256: sha256_file(&entry.path())?,
            path,
        });
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    hub::hash_file(path, &mut hasher)?;
    Ok(hub::hex(&hasher.finalize()))
}

/// Writes `update.json` for the app folder `dir` (see [`build_manifest`]), with the release zip
/// `archive` when given, and, given the signing key, `update.json.sig`, both into `out`.
pub fn write_release(dir: &Path, version: &str, archive: Option<&Path>, out: &Path, key: Option<&str>) -> Result<Manifest> {
    let mut manifest = build_manifest(dir, version)?;
    if let Some(zip) = archive {
        manifest.archive = Some(Archive {
            asset: zip.file_name().context("the archive has no file name")?.to_string_lossy().into_owned(),
            size: fs::metadata(zip).with_context(|| format!("reading {}", zip.display()))?.len(),
            sha256: sha256_file(zip)?,
        });
    }
    let bytes = serde_json::to_vec_pretty(&manifest)?;
    fs::write(out.join(MANIFEST), &bytes).with_context(|| format!("writing {}", out.join(MANIFEST).display()))?;
    let sig = out.join(SIGNATURE);
    match key {
        Some(key) => fs::write(&sig, sign(&bytes, key)?).with_context(|| format!("writing {}", sig.display()))?,
        None if sig.exists() => fs::remove_file(&sig).with_context(|| format!("removing the stale {}", sig.display()))?,
        None => {}
    }
    Ok(manifest)
}

/// A new release key: (hex seed for [`KEY_ENV`], hex public key for [`PUBLIC_KEY`]).
pub fn keygen() -> Result<(String, String)> {
    let mut seed = [0u8; 32];
    SystemRandom::new().fill(&mut seed).map_err(|_| anyhow!("no system randomness"))?;
    let key = hub::hex(&seed);
    let public = public_key(&key)?;
    Ok((key, public))
}

fn key_pair(key: &str) -> Result<Ed25519KeyPair> {
    Ed25519KeyPair::from_seed_unchecked(&unhex(key.trim()).context("the signing key is not hex")?)
        .map_err(|e| anyhow!("not an Ed25519 seed: {e}"))
}

/// The hex public key of the hex seed `key`.
pub fn public_key(key: &str) -> Result<String> {
    Ok(hub::hex(key_pair(key)?.public_key().as_ref()))
}

/// The hex Ed25519 signature of `message` with the hex seed `key`.
pub fn sign(message: &[u8], key: &str) -> Result<String> {
    Ok(hub::hex(key_pair(key)?.sign(message).as_ref()))
}

/// Checks the hex `signature` of `message` against the hex `public_key`.
pub fn verify(message: &[u8], signature: &str, public_key: &str) -> Result<()> {
    let (sig, key) = (unhex(signature.trim()).context("signature")?, unhex(public_key).context("public key")?);
    UnparsedPublicKey::new(&ED25519, key).verify(message, &sig).map_err(|_| anyhow!("the signature does not match the release key"))
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    ensure!(s.len().is_multiple_of(2) && s.bytes().all(|b| b.is_ascii_hexdigit()), "not hex");
    Ok((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("checked")).collect())
}

/// `a > b` for `X.Y.Z` versions.
fn newer(a: &str, b: &str) -> bool {
    let parse = |v: &str| v.split('.').map(|p| p.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>();
    parse(a) > parse(b)
}

/// A relative path that stays inside the app folder and is not one of [`NOT_RELEASED`].
fn check_path(path: &str) -> Result<()> {
    let p = Path::new(path);
    let plain = !path.is_empty() && !path.contains('\\') && p.components().all(|c| matches!(c, Component::Normal(_)));
    ensure!(plain, "release file {path:?} leaves the app folder");
    let first = path.split('/').next().unwrap_or_default();
    ensure!(!NOT_RELEASED.contains(&first), "release file {path:?} would overwrite {first}");
    Ok(())
}

/// Whether the file at `path` has `size` bytes and `sha256`.
fn same(path: &Path, size: u64, sha256: &str) -> bool {
    if fs::metadata(path).map(|m| m.len()).ok() != Some(size) {
        return false;
    }
    let mut hasher = Sha256::new();
    hub::hash_file(path, &mut hasher).is_ok() && hub::hex(&hasher.finalize()) == sha256
}

/// Checks for, downloads and applies updates from one release URL.
pub struct Updater {
    hub: Hub,
    public_key: String,
}

impl Updater {
    /// `SABITORI_UPDATE_URL`, else [`DEFAULT_UPDATE_URL`]; the built-in [`PUBLIC_KEY`].
    pub fn from_env() -> Self {
        Self::new(std::env::var(UPDATE_URL_ENV).unwrap_or_else(|_| DEFAULT_UPDATE_URL.to_owned()), PUBLIC_KEY)
    }

    pub fn new(base: impl Into<String>, public_key: &str) -> Self {
        Self { hub: Hub::new(base), public_key: public_key.to_owned() }
    }

    /// The latest release's `update.json`, signature checked, against the app folder `app_dir`.
    pub fn check(&self, app_dir: &Path) -> Result<Plan> {
        let local = installed(app_dir)?;
        let base = self.hub.base();
        let manifest = self.hub.get_bytes(&format!("{base}/latest/download/{MANIFEST}"))?;
        let signature = String::from_utf8(self.hub.get_bytes(&format!("{base}/latest/download/{SIGNATURE}"))?)
            .context("the release signature is not text")?;
        verify(&manifest, &signature, &self.public_key).context("the latest release's update.json is not signed by the release key")?;
        let latest: Manifest = serde_json::from_slice(&manifest).context("reading the latest release's update.json")?;
        ensure!(
            latest.format == FORMAT,
            "the latest release's update.json has format {}; this Sabitori reads format {FORMAT}",
            latest.format
        );
        let plain = |asset: &str| -> Result<()> {
            ensure!(!asset.contains(['/', '\\']), "release asset {asset:?} is not a plain name");
            Ok(())
        };
        for f in &latest.files {
            check_path(&f.path)?;
            f.asset.as_deref().map_or(Ok(()), plain)?;
        }
        let files: Vec<ReleaseFile> = latest.files.iter().filter(|f| !same(&app_dir.join(&f.path), f.size, &f.sha256)).cloned().collect();
        let archive = if files.iter().any(|f| f.asset.is_none()) {
            let archive = latest.archive.context("the latest release lists no zip to take its files from")?;
            plain(&archive.asset)?;
            Some(archive)
        } else {
            None
        };
        let removed = local.files.iter().filter(|o| !latest.files.iter().any(|f| f.path == o.path)).map(|o| o.path.clone()).collect();
        let current = env!("CARGO_PKG_VERSION").to_owned();
        Ok(Plan {
            newer: newer(&latest.version, &current),
            current,
            bytes: archive.as_ref().map_or_else(|| files.iter().map(|f| f.size).sum(), |a| a.size),
            latest: latest.version,
            files,
            removed,
            archive,
            manifest,
            signature,
        })
    }

    /// Downloads the plan's files into `<app_dir>/update.partial/`, resuming earlier downloads:
    /// from the release zip when the plan needs it, else each from its own asset.
    pub fn download(&self, plan: &Plan, app_dir: &Path, mut progress: impl FnMut(Progress), cancel: &dyn Fn() -> bool) -> Result<()> {
        let staging = app_dir.join(STAGING);
        let total = plan.bytes;
        let mut done = 0;
        progress(Progress { done, total });
        let mut fetch = |asset: &str, size, sha256: &str, path: &Path| {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            }
            let url = format!("{}/download/v{}/{asset}", self.hub.base(), plan.latest);
            let mut advance = |n| {
                done += n;
                progress(Progress { done, total });
            };
            self.hub.fetch_url(&url, size, sha256, path, &mut advance, cancel).with_context(|| asset.to_owned())
        };
        if let Some(archive) = &plan.archive {
            let zip = staging.join(&archive.asset);
            fetch(&archive.asset, archive.size, &archive.sha256, &zip)?;
            let paths: Vec<&str> = plan.files.iter().map(|f| f.path.as_str()).collect();
            extract(&zip, &paths, &staging)?;
            return fs::remove_file(&zip).with_context(|| format!("deleting {}", zip.display()));
        }
        for f in &plan.files {
            let asset = f.asset.as_deref().context("the plan has no zip for a file without its own asset")?;
            fetch(asset, f.size, &f.sha256, &staging.join(&f.path))?;
        }
        Ok(())
    }
}

/// Extracts the app-folder files `paths` from the release zip `zip` (one top folder holding the
/// app folder) into `staging`. [`apply`] checks each against the signed list.
fn extract(zip: &Path, paths: &[&str], staging: &Path) -> Result<()> {
    let file = fs::File::open(zip).with_context(|| format!("opening {}", zip.display()))?;
    let mut archive = zip::ZipArchive::new(file).with_context(|| format!("reading {}", zip.display()))?;
    let mut left: Vec<&str> = paths.to_vec();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).with_context(|| format!("reading {}", zip.display()))?;
        let name = entry.name().with_context(|| format!("reading {}", zip.display()))?.replace('\\', "/");
        let Some(pos) = name.split_once('/').and_then(|(_, path)| left.iter().position(|p| *p == path)) else {
            continue;
        };
        let out = staging.join(left.swap_remove(pos));
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut w = fs::File::create(&out).with_context(|| format!("creating {}", out.display()))?;
        std::io::copy(&mut entry, &mut w).with_context(|| format!("extracting {name}"))?;
    }
    ensure!(left.is_empty(), "the release zip lacks {}", left.join(", "));
    Ok(())
}

/// `<path>.sabitori-old`.
fn old_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(OLD_SUFFIX);
    path.with_file_name(name)
}

/// Renames `from` to `to` and records it for [`apply`]'s rollback.
fn rename(from: &Path, to: &Path, done: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    fs::rename(from, to).with_context(|| format!("renaming {} to {}", from.display(), to.display()))?;
    done.push((from.to_owned(), to.to_owned()));
    Ok(())
}

/// Moves `path` aside as `<path>.sabitori-old` (an older leftover is deleted first).
fn set_aside(path: &Path, done: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    let old = old_path(path);
    if old.exists() {
        fs::remove_file(&old).with_context(|| format!("deleting {} (restart Sabitori, then update again)", old.display()))?;
    }
    rename(path, &old, done)
}

fn moves(plan: &Plan, app_dir: &Path, done: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    let staging = app_dir.join(STAGING);
    for f in &plan.files {
        let target = app_dir.join(&f.path);
        if target.exists() {
            set_aside(&target, done)?;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        rename(&staging.join(&f.path), &target, done)?;
    }
    for path in &plan.removed {
        let path = app_dir.join(path);
        if path.exists() {
            set_aside(&path, done)?;
        }
    }
    // The list last: until it is in place, a failure leaves the old one.
    let (manifest, signature) = (app_dir.join(MANIFEST), app_dir.join(SIGNATURE));
    let (manifest_new, signature_new) = (staging.join(MANIFEST), staging.join(SIGNATURE));
    fs::write(&manifest_new, &plan.manifest).with_context(|| format!("writing {}", manifest_new.display()))?;
    fs::write(&signature_new, &plan.signature).with_context(|| format!("writing {}", signature_new.display()))?;
    if manifest.exists() {
        set_aside(&manifest, done)?;
    }
    if signature.exists() {
        set_aside(&signature, done)?;
    }
    rename(&manifest_new, &manifest, done)?;
    rename(&signature_new, &signature, done)
}

/// Puts the downloaded files of `plan` in place (see the module docs); on any failure every
/// file goes back where it was.
pub fn apply(plan: &Plan, app_dir: &Path) -> Result<()> {
    let staging = app_dir.join(STAGING);
    for f in &plan.files {
        let staged = staging.join(&f.path);
        ensure!(same(&staged, f.size, &f.sha256), "{} is not downloaded completely; download the update again", f.path);
    }
    let mut done = Vec::new();
    if let Err(e) = moves(plan, app_dir, &mut done) {
        for (from, to) in done.into_iter().rev() {
            let _ = fs::rename(&to, &from);
        }
        return Err(e);
    }
    let _ = fs::remove_dir_all(&staging);
    Ok(())
}

/// Deletes the files an applied update set aside (`*.sabitori-old`, outside the models folder);
/// those still in use stay for the next start. Does nothing outside a release folder (no
/// `update.json`: a build from source).
pub fn cleanup(app_dir: &Path) {
    if !app_dir.join(MANIFEST).is_file() {
        return;
    }
    fn walk(dir: &Path, top: bool) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if top && NOT_RELEASED.contains(&name.as_str()) {
                continue;
            }
            match entry.file_type() {
                Ok(t) if t.is_dir() => walk(&entry.path(), false),
                Ok(_) if name.ends_with(OLD_SUFFIX) => {
                    let _ = fs::remove_file(entry.path());
                }
                _ => {}
            }
        }
    }
    walk(app_dir, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http::{Server, Temp};

    fn write(dir: &Path, path: &str, data: &[u8]) {
        let p = dir.join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap();
    }

    #[test]
    fn signatures_check_the_bytes_and_the_key() {
        let (key, public) = keygen().unwrap();
        let sig = sign(b"update", &key).unwrap();
        verify(b"update", &sig, &public).unwrap();
        assert!(verify(b"updatf", &sig, &public).is_err());
        let (_, other) = keygen().unwrap();
        assert!(verify(b"update", &sig, &other).is_err());
    }

    /// An app folder at an old version updates to a release: only the changed and new files are
    /// fetched, a file the release dropped is set aside, user data stays, and the leftovers go on
    /// cleanup.
    #[test]
    fn update_fetches_only_changed_files_and_applies() {
        let (key, public) = keygen().unwrap();
        let (app, rel, web) = (Temp::new("upd-app"), Temp::new("upd-rel"), Temp::new("upd-web"));
        write(&app.0, "sabitori.exe", b"old app");
        write(&app.0, "onnxruntime.dll", b"runtime");
        write(&app.0, "licenses/gone/LICENSE", b"gone");
        write(&app.0, "settings.json", b"{\"user\": true}");
        write(&app.0, "models/x-mdx/manifest.json", b"{}");
        write_release(&app.0, "0.0.1", None, &app.0, None).unwrap();
        assert!(build_manifest(&app.0, "0.0.1").unwrap().files.iter().all(|f| !f.path.starts_with("models") && f.path != "settings.json"));

        write(&rel.0, "sabitori.exe", b"new app");
        write(&rel.0, "onnxruntime.dll", b"runtime");
        write(&rel.0, "licenses/new/LICENSE", b"new");
        let (latest, assets) = (web.0.join("latest/download"), web.0.join("download/v99.0.0"));
        fs::create_dir_all(&latest).unwrap();
        fs::create_dir_all(&assets).unwrap();
        // The portable zip, as package.ps1 makes it: one top folder, deflated.
        let zip_path = assets.join("Sabitori-99.0.0.zip");
        let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
        for (path, data) in [("sabitori.exe", &b"new app"[..]), ("onnxruntime.dll", b"runtime"), ("licenses/new/LICENSE", b"new")] {
            zip.start_file(format!("Sabitori/{path}"), zip::write::SimpleFileOptions::default()).unwrap();
            std::io::Write::write_all(&mut zip, data).unwrap();
        }
        zip.finish().unwrap();
        let release = write_release(&rel.0, "99.0.0", Some(&zip_path), &latest, Some(&key)).unwrap();
        for f in &release.files {
            if let Some(asset) = &f.asset {
                fs::copy(rel.0.join(&f.path), assets.join(asset)).unwrap();
            }
        }
        assert_eq!(release.files.iter().filter_map(|f| f.asset.as_deref()).collect::<Vec<_>>(), ["sabitori.exe"]);

        let server = Server::start(web.0.clone());
        let updater = Updater::new(server.base.clone(), &public);
        let plan = updater.check(&app.0).unwrap();
        assert!(plan.newer);
        assert_eq!(plan.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["licenses/new/LICENSE", "sabitori.exe"]);
        assert_eq!(plan.removed, ["licenses/gone/LICENSE"]);
        assert_eq!(plan.archive.as_ref().map(|a| a.asset.as_str()), Some("Sabitori-99.0.0.zip"));
        updater.download(&plan, &app.0, |_| {}, &|| false).unwrap();
        // A file without its own asset changed: everything comes from the zip, nothing else is fetched.
        let fetched: Vec<String> = server.ranges().into_iter().map(|(p, _)| p).filter(|p| p.contains("/download/v")).collect();
        assert_eq!(fetched, ["/download/v99.0.0/Sabitori-99.0.0.zip"]);
        apply(&plan, &app.0).unwrap();

        assert_eq!(fs::read(app.0.join("sabitori.exe")).unwrap(), b"new app");
        assert_eq!(fs::read(app.0.join("licenses/new/LICENSE")).unwrap(), b"new");
        assert!(!app.0.join("licenses/gone/LICENSE").exists());
        assert_eq!(fs::read(app.0.join("settings.json")).unwrap(), b"{\"user\": true}");
        assert!(app.0.join("models/x-mdx/manifest.json").exists());
        assert_eq!(installed(&app.0).unwrap().version, "99.0.0");
        assert!(!app.0.join(STAGING).exists());
        assert!(app.0.join("sabitori.exe.sabitori-old").exists());
        cleanup(&app.0);
        assert!(!app.0.join("sabitori.exe.sabitori-old").exists());
        assert!(!app.0.join("licenses/gone/LICENSE.sabitori-old").exists());
        // Up to date now: nothing to fetch.
        assert!(updater.check(&app.0).unwrap().files.is_empty());
    }

    #[test]
    fn update_refuses_a_list_signed_by_another_key() {
        let (key, _) = keygen().unwrap();
        let (_, public) = keygen().unwrap();
        let (app, web) = (Temp::new("upd-key-app"), Temp::new("upd-key-web"));
        write(&app.0, "sabitori.exe", b"app");
        write_release(&app.0, "0.0.1", None, &app.0, None).unwrap();
        let latest = web.0.join("latest/download");
        fs::create_dir_all(&latest).unwrap();
        write(&app.0, "x", b"x");
        let bytes = serde_json::to_vec(&build_manifest(&app.0, "99.0.0").unwrap()).unwrap();
        fs::write(latest.join(MANIFEST), &bytes).unwrap();
        fs::write(latest.join(SIGNATURE), sign(&bytes, &key).unwrap()).unwrap();
        let server = Server::start(web.0.clone());
        let e = Updater::new(server.base.clone(), &public).check(&app.0).unwrap_err();
        assert!(format!("{e:#}").contains("not signed by the release key"), "{e:#}");
    }

    #[test]
    fn release_paths_stay_in_the_app_folder() {
        assert!(check_path("licenses/a/LICENSE").is_ok());
        assert!(check_path("../x.exe").is_err());
        assert!(check_path("settings.json").is_err());
        assert!(check_path("models/x/manifest.json").is_err());
        assert!(newer("0.10.0", "0.9.9") && !newer("0.1.0", "0.1.0"));
    }
}
