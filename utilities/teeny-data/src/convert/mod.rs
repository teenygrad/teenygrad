/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Converting a checkpoint once and caching the result: [`Converter`], which model crates
//! implement, and [`prepare`], which runs a chain of them and returns a folder ready to
//! load.
//!
//! Output goes to `$TEENY_CACHE/models/<repo>/<commit>/<converter>-v<version>/` (by
//! default `~/.cache/teeny`), never into the Hugging Face cache, whose snapshot files are
//! links into read-only blobs. A folder that is not a hub snapshot is cached under
//! `models/local/<hash of its path>/`, and re-converted when its files change.
//!
//! Each step converts into a temporary folder, writes a manifest, and is renamed into
//! place only once complete, under a lock file, so an interrupted or concurrent run never
//! leaves a half-written cache behind. A cache hit reads the manifest and nothing else.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use sha2::Digest;

use crate::hub::{self, Repo};

pub mod tensor;

pub use tensor::{
    CheckpointSource, LocalDir, SideInputs, SourceInfo, Tensor, TensorConverter, TensorInfo,
    TensorJob, TensorRef, convert_source,
};

/// Told what a long conversion or download is doing, a line at a time.
pub type Progress = dyn Fn(&str) + Send + Sync;

/// One step that turns a checkpoint into another: a model's load-time form, a
/// quantisation, and so on. Model crates implement it; teeny-data runs it and caches the
/// output ([`prepare`]).
pub trait Converter: Send + Sync {
    /// Names the output in the cache: a different id never reuses another's files.
    fn id(&self) -> &str;

    /// Bumped whenever the output changes, so caches made by an older version are
    /// converted again rather than read.
    fn version(&self) -> u32;

    /// The per-tensor form of this converter, if it has one: then it can run on a
    /// checkpoint as it streams from the hub, without the original reaching the disk.
    fn tensors(&self) -> Option<&dyn TensorConverter> {
        None
    }

    /// Converts the checkpoint in `src` into the empty folder `dst`. By default, streams
    /// [`Self::tensors`] over it.
    fn convert(&self, src: &Path, dst: &Path, progress: &dyn Fn(&str)) -> anyhow::Result<()> {
        match self.tensors() {
            Some(t) => convert_source(&LocalDir(src), dst, t, progress),
            None => bail!(
                "converter {} has neither a per-tensor form nor a convert of its own",
                self.id()
            ),
        }
    }

    /// Whether `src` is already in this converter's output form, so it is used as it is.
    fn is_converted(&self, src: &Path) -> bool {
        let _ = src;
        false
    }
}

/// How [`prepare`] caches and reports.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct PrepareOptions {
    /// The cache root; [`teeny_cache`] unless set.
    pub cache_dir: Option<PathBuf>,
    /// Told what preparing is doing.
    pub progress: Option<Arc<Progress>>,
}

impl PrepareOptions {
    /// Caches under `dir`.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Reports to `progress`.
    pub fn with_progress(mut self, progress: Arc<Progress>) -> Self {
        self.progress = Some(progress);
        self
    }

    fn report(&self, what: &str) {
        if let Some(p) = &self.progress {
            p(what);
        }
    }

    fn root(&self) -> anyhow::Result<PathBuf> {
        self.cache_dir.clone().or_else(teeny_cache).context(
            "no cache folder for converted models (set TEENY_CACHE, XDG_CACHE_HOME or HOME)",
        )
    }
}

/// teeny's cache folder: `$TEENY_CACHE`, else `$XDG_CACHE_HOME/teeny`, else
/// `~/.cache/teeny`.
pub fn teeny_cache() -> Option<PathBuf> {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    var("TEENY_CACHE")
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("teeny")))
        .or_else(|| var("HOME").map(|h| h.join(".cache").join("teeny")))
}

/// What [`prepare`] converts.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// A checkpoint folder on disk: a hub snapshot or any other.
    Dir(&'a Path),
    /// A repository on the hub, streamed: the original is never written to disk. The
    /// first converter must have a per-tensor form ([`Converter::tensors`]).
    #[cfg(feature = "download")]
    Remote(&'a hub::RemoteRepo),
}

/// The record a finished step leaves beside its output; a cache hit is a match on it.
#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Manifest {
    converter: String,
    version: u32,
    /// The source, for people reading the cache.
    source: String,
    /// The source's files as `(name, size, modified nanoseconds)`, for sources that can change
    /// in place; empty for hub commits, which cannot.
    fingerprint: Vec<(String, u64, u64)>,
    /// The output's files and sizes.
    files: Vec<(String, u64)>,
}

/// The manifest's file name in each prepared folder.
const MANIFEST: &str = "teeny-prepared.json";

/// Converts `input` through each of `converters` in turn and returns the last one's
/// output folder, from the cache when it is there. With no converters, a folder is
/// returned as it is.
///
/// Every step's output is cached: a later run with the same source, converters and
/// versions reads the manifest and returns at once.
pub fn prepare(
    input: Input<'_>,
    converters: &[Box<dyn Converter>],
    options: &PrepareOptions,
) -> anyhow::Result<PathBuf> {
    // `current` is the folder the next step reads; `None` while it is still the hub.
    let (base, fingerprint, mut current) = match input {
        Input::Dir(dir) => {
            let (base, fingerprint) = match hub::snapshot_of(dir) {
                Some(repo) => (
                    commit_dir(&options.root()?, &repo, &repo.revision),
                    Vec::new(),
                ),
                None => {
                    let canonical = dir.canonicalize().with_context(|| {
                        format!("reading the checkpoint folder {}", dir.display())
                    })?;
                    let hash = tensor::hex(&sha2::Sha256::digest(
                        canonical.to_string_lossy().as_bytes(),
                    ));
                    (
                        options
                            .root()?
                            .join("models")
                            .join("local")
                            .join(&hash[..16]),
                        fingerprint_of(dir)?,
                    )
                }
            };
            (base, fingerprint, Some(dir.to_path_buf()))
        }
        #[cfg(feature = "download")]
        Input::Remote(remote) => (
            commit_dir(&options.root()?, remote.repo(), remote.commit()),
            Vec::new(),
            None,
        ),
    };
    let noop = |_: &str| {};
    let progress: &dyn Fn(&str) = match options.progress.as_deref() {
        Some(p) => p,
        None => &noop,
    };
    let mut chain = String::new();
    for (step, converter) in converters.iter().enumerate() {
        if let Some(dir) = &current
            && converter.is_converted(dir)
        {
            continue;
        }
        if !chain.is_empty() {
            chain.push('+');
        }
        chain.push_str(&format!("{}-v{}", converter.id(), converter.version()));
        let out = base.join(&chain);
        let source = match &current {
            Some(dir) => dir.display().to_string(),
            None => describe_remote(input),
        };
        let step_fingerprint = if step == 0 {
            fingerprint.clone()
        } else {
            Vec::new()
        };
        let wanted = |m: &Manifest| {
            m.converter == converter.id()
                && m.version == converter.version()
                && m.fingerprint == step_fingerprint
                && outputs_present(&out, m)
        };
        if read_manifest(&out).is_some_and(|m| wanted(&m)) {
            current = Some(out);
            continue;
        }
        std::fs::create_dir_all(&base).with_context(|| format!("creating {}", base.display()))?;
        let lock_path = base.join(format!("{chain}.lock"));
        let lock = std::fs::File::create(&lock_path)
            .with_context(|| format!("creating {}", lock_path.display()))?;
        lock.lock()
            .with_context(|| format!("locking {}", lock_path.display()))?;
        // Another process may have finished it while this one waited.
        if read_manifest(&out).is_some_and(|m| wanted(&m)) {
            current = Some(out);
            continue;
        }
        let tmp = base.join(format!("{chain}.tmp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        options.report(&format!(
            "converting {source} with {} v{} into {}",
            converter.id(),
            converter.version(),
            out.display()
        ));
        let result = match &current {
            Some(dir) => converter.convert(dir, &tmp, progress),
            None => convert_remote(input, converter.as_ref(), &tmp, progress),
        };
        if let Err(e) = result {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e.context(format!(
                "converting {source} with {} v{}",
                converter.id(),
                converter.version()
            )));
        }
        let manifest = Manifest {
            converter: converter.id().to_owned(),
            version: converter.version(),
            source,
            fingerprint: step_fingerprint,
            files: list_files(&tmp)?,
        };
        std::fs::write(tmp.join(MANIFEST), serde_json::to_string_pretty(&manifest)?)
            .with_context(|| format!("writing the manifest in {}", tmp.display()))?;
        if out.exists() {
            std::fs::remove_dir_all(&out)
                .with_context(|| format!("removing the stale {}", out.display()))?;
        }
        std::fs::rename(&tmp, &out)
            .with_context(|| format!("moving {} into place", tmp.display()))?;
        drop(lock);
        current = Some(out);
    }
    let dir = current.with_context(|| {
        format!(
            "nothing to convert {} with; download it instead",
            describe_remote(input)
        )
    })?;
    #[cfg(feature = "download")]
    if let Input::Remote(remote) = input {
        write_ref(&options.root()?, remote.repo(), remote.commit())?;
    }
    Ok(dir)
}

/// Names the hub input in messages.
fn describe_remote(input: Input<'_>) -> String {
    match input {
        Input::Dir(dir) => dir.display().to_string(),
        #[cfg(feature = "download")]
        Input::Remote(remote) => remote.describe(),
    }
}

/// Runs the first step straight from the hub, which only a per-tensor converter can.
fn convert_remote(
    input: Input<'_>,
    converter: &dyn Converter,
    dst: &Path,
    progress: &dyn Fn(&str),
) -> anyhow::Result<()> {
    match input {
        Input::Dir(dir) => converter.convert(dir, dst, progress),
        #[cfg(feature = "download")]
        Input::Remote(remote) => match converter.tensors() {
            Some(t) => convert_source(remote, dst, t, progress),
            None => bail!(
                "converter {} cannot stream; download {} first",
                converter.id(),
                remote.repo()
            ),
        },
    }
}

/// Whether every file `m` lists is in `dir` at the size it lists.
fn outputs_present(dir: &Path, m: &Manifest) -> bool {
    m.files
        .iter()
        .all(|(f, size)| std::fs::metadata(dir.join(f)).is_ok_and(|md| md.len() == *size))
}

/// The output of `converters` for `repo`, if an earlier [`prepare`] of it from the hub
/// cached one: found through the commit its revision resolved to then, without the
/// network.
pub fn lookup(
    repo: &Repo,
    converters: &[Box<dyn Converter>],
    options: &PrepareOptions,
) -> Option<PathBuf> {
    let root = options.root().ok()?;
    let folder = root.join("models").join(repo.cache_folder());
    let commit = std::fs::read_to_string(folder.join("refs").join(&repo.revision)).ok()?;
    let chain: Vec<String> = converters
        .iter()
        .map(|c| format!("{}-v{}", c.id(), c.version()))
        .collect();
    let last = converters.last()?;
    let out = folder.join(commit.trim()).join(chain.join("+"));
    let m = read_manifest(&out)?;
    (m.converter == last.id() && m.version == last.version() && outputs_present(&out, &m))
        .then_some(out)
}

fn commit_dir(root: &Path, repo: &Repo, commit: &str) -> PathBuf {
    root.join("models").join(repo.cache_folder()).join(commit)
}

/// Records that `repo`'s revision resolved to `commit`, for [`lookup`].
#[cfg(feature = "download")]
fn write_ref(root: &Path, repo: &Repo, commit: &str) -> anyhow::Result<()> {
    crate::hub::relative_path(&repo.revision).context("the revision cannot name a ref file")?;
    let refs = root.join("models").join(repo.cache_folder()).join("refs");
    std::fs::create_dir_all(&refs).with_context(|| format!("creating {}", refs.display()))?;
    std::fs::write(refs.join(&repo.revision), commit)
        .with_context(|| format!("writing {}", refs.display()))
}

fn read_manifest(dir: &Path) -> Option<Manifest> {
    serde_json::from_slice(&std::fs::read(dir.join(MANIFEST)).ok()?).ok()
}

/// The files directly in `dir`, with their sizes, sorted.
fn list_files(dir: &Path) -> anyhow::Result<Vec<(String, u64)>> {
    let mut files: Vec<(String, u64)> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let md = std::fs::metadata(e.path()).ok().filter(|m| m.is_file())?;
            Some((e.file_name().to_str()?.to_owned(), md.len()))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// The files directly in `dir`, with sizes and modification times, so a change is seen.
fn fingerprint_of(dir: &Path) -> anyhow::Result<Vec<(String, u64, u64)>> {
    let mut out: Vec<(String, u64, u64)> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let md = std::fs::metadata(e.path()).ok().filter(|m| m.is_file())?;
            let modified = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos() as u64);
            Some((e.file_name().to_str()?.to_owned(), md.len(), modified))
        })
        .collect();
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod testing;
