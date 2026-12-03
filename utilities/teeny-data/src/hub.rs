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

//! Model repositories on the Hugging Face hub: finding a snapshot in the local cache
//! ([`locate`]) and, with the `download` feature, fetching one ([`fetch`]) or reading its
//! files remotely ([`RemoteRepo`]).
//!
//! The cache is the one `huggingface_hub` uses (`$HF_HUB_CACHE`, else `$HF_HOME/hub`,
//! else `~/.cache/huggingface/hub`), in its layout: `models--<org>--<name>/` holding
//! `blobs/<hash>`, `snapshots/<commit>/<file>` linking to them, and `refs/<revision>`
//! naming a commit. So `hf download` and teeny share one cache.

use std::path::{Path, PathBuf};

/// `name` as a path inside some folder: relative, without `..`, and with nothing that
/// would make it absolute. Every name from outside the process (a hub listing, an
/// index file) goes through this before it is joined onto a folder, so it cannot
/// reach a file outside that folder.
pub fn relative_path(name: &str) -> anyhow::Result<&Path> {
    let path = Path::new(name);
    anyhow::ensure!(
        !name.is_empty()
            && path
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
        "{name:?} is not a relative path inside its folder"
    );
    Ok(path)
}

/// Whether `s` is a lowercase-or-uppercase hex string of one of `lens` lengths: the
/// form of a commit (40), a git blob id (40) and a SHA-256 (64).
#[cfg(feature = "download")]
fn is_hex(s: &str, lens: &[usize]) -> bool {
    lens.contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A model repository on the hub, at a revision.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Repo {
    /// `org/name`, as on the hub.
    pub id: String,
    /// A branch, tag or commit; `main` unless set.
    pub revision: String,
}

impl Repo {
    /// The repository `id` (`org/name`) at `main`.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            revision: "main".to_owned(),
        }
    }

    /// The same repository at `revision`.
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    /// The repository's folder name in a hub cache: `models--org--name`.
    pub fn cache_folder(&self) -> String {
        format!("models--{}", self.id.replace('/', "--"))
    }
}

impl std::fmt::Display for Repo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.revision == "main" {
            f.write_str(&self.id)
        } else {
            write!(f, "{}@{}", self.id, self.revision)
        }
    }
}

/// Why [`locate`] found no snapshot.
#[derive(Debug, thiserror::Error)]
pub enum LocateError {
    /// No cache folder could be worked out: none of `HF_HUB_CACHE`, `HF_HOME` or `HOME`
    /// is set.
    #[error("no Hugging Face cache to look in (set HF_HUB_CACHE, HF_HOME or HOME)")]
    NoCache,
    /// The repository has no snapshot in the cache at `hub`.
    #[error("{repo} is not in the Hugging Face cache at {}", hub.display())]
    NotCached {
        /// The repository looked for.
        repo: Repo,
        /// The cache looked in.
        hub: PathBuf,
    },
    /// Several snapshots are cached and no ref says which one the revision means.
    #[error(
        "{repo} has {count} cached snapshots under {} and no refs/{} to choose between them",
        snapshots.display(), repo.revision
    )]
    Ambiguous {
        /// The repository looked for.
        repo: Repo,
        /// How many snapshots there are.
        count: usize,
        /// The folder holding them.
        snapshots: PathBuf,
    },
}

/// Reads a non-empty environment variable as a path.
fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The Hugging Face hub cache folder, as the `huggingface_hub` library finds it.
pub fn hf_hub_cache() -> Option<PathBuf> {
    env_path("HF_HUB_CACHE").or_else(|| hf_home().map(|h| h.join("hub")))
}

/// `$HF_HOME`, else `~/.cache/huggingface`.
fn hf_home() -> Option<PathBuf> {
    env_path("HF_HOME").or_else(|| env_path("HOME").map(|h| h.join(".cache").join("huggingface")))
}

/// The access token for gated and private repositories: `$HF_TOKEN`, else the one
/// `hf auth login` saved in `$HF_HOME/token`.
pub fn hf_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN")
        && !t.trim().is_empty()
    {
        return Some(t.trim().to_owned());
    }
    let saved = std::fs::read_to_string(hf_home()?.join("token")).ok()?;
    let saved = saved.trim();
    (!saved.is_empty()).then(|| saved.to_owned())
}

/// The cached snapshot of `repo`: the commit `refs/<revision>` names, the snapshot named
/// by the revision itself when it is a commit, or the only snapshot there is. Nothing is
/// downloaded, and the snapshot's contents are not checked.
pub fn locate(repo: &Repo) -> Result<PathBuf, LocateError> {
    let hub = hf_hub_cache().ok_or(LocateError::NoCache)?;
    locate_in(&hub, repo)
}

/// [`locate`] in the hub cache `hub`.
pub fn locate_in(hub: &Path, repo: &Repo) -> Result<PathBuf, LocateError> {
    let folder = hub.join(repo.cache_folder());
    let snapshots = folder.join("snapshots");
    if let Ok(commit) = std::fs::read_to_string(folder.join("refs").join(&repo.revision)) {
        let pinned = snapshots.join(commit.trim());
        if pinned.is_dir() {
            return Ok(pinned);
        }
    }
    let named = snapshots.join(&repo.revision);
    if named.is_dir() {
        return Ok(named);
    }
    let not_cached = || LocateError::NotCached {
        repo: repo.clone(),
        hub: hub.to_path_buf(),
    };
    let mut found: Vec<PathBuf> = std::fs::read_dir(&snapshots)
        .map_err(|_| not_cached())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    match found.len() {
        0 => Err(not_cached()),
        1 => Ok(found.remove(0)),
        count => Err(LocateError::Ambiguous {
            repo: repo.clone(),
            count,
            snapshots,
        }),
    }
}

/// The repository and commit a hub-cache snapshot folder belongs to, from its path
/// (`.../models--org--name/snapshots/<commit>`): `None` for any other folder.
pub fn snapshot_of(dir: &Path) -> Option<Repo> {
    let commit = dir.file_name()?.to_str()?;
    let snapshots = dir.parent()?;
    if snapshots.file_name()? != "snapshots" {
        return None;
    }
    let folder = snapshots.parent()?.file_name()?.to_str()?;
    let id = folder.strip_prefix("models--")?.replacen("--", "/", 1);
    Some(Repo::new(id).with_revision(commit))
}

#[cfg(feature = "download")]
pub use remote::{FetchOptions, RemoteFile, RemoteRepo, fetch};

#[cfg(feature = "download")]
mod remote {
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use anyhow::{Context, bail, ensure};
    use sha2::Digest;

    use super::{Repo, hf_hub_cache, hf_token, is_hex, relative_path};
    use crate::convert::tensor::{fraction, hex};

    /// How [`RemoteRepo::open`] and [`fetch`] reach the hub.
    #[derive(Clone)]
    #[non_exhaustive]
    pub struct FetchOptions {
        /// The hub's address: `$HF_ENDPOINT`, else `https://huggingface.co`.
        pub endpoint: String,
        /// The access token for gated repositories: [`hf_token`] unless set.
        pub token: Option<String>,
        /// The hub cache to download into: [`hf_hub_cache`] unless set.
        pub cache_dir: Option<PathBuf>,
    }

    impl Default for FetchOptions {
        fn default() -> Self {
            Self {
                endpoint: std::env::var("HF_ENDPOINT")
                    .ok()
                    .filter(|e| !e.is_empty())
                    .unwrap_or_else(|| "https://huggingface.co".to_owned()),
                token: hf_token(),
                cache_dir: hf_hub_cache(),
            }
        }
    }

    impl FetchOptions {
        /// Talks to the hub at `endpoint` instead.
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }

        /// Downloads into the hub cache `dir`.
        pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
            self.cache_dir = Some(dir.into());
            self
        }

        /// Authenticates with `token`, or with none.
        pub fn with_token(mut self, token: Option<String>) -> Self {
            self.token = token;
            self
        }
    }

    /// One file of a repository at a commit, as the hub lists it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct RemoteFile {
        /// Its path in the repository.
        pub name: String,
        /// Its size in bytes, when listed.
        pub size: Option<u64>,
        /// The SHA-256 of its contents, for files kept in LFS (the weights).
        pub sha256: Option<String>,
        /// The git blob id, for the rest.
        pub blob_id: Option<String>,
    }

    impl RemoteFile {
        /// Its blob's name in a hub cache: the LFS hash, else the git blob id, as
        /// `huggingface_hub` names them.
        fn blob_key(&self) -> Option<&str> {
            self.sha256.as_deref().or(self.blob_id.as_deref())
        }
    }

    /// A repository on the hub, resolved to a commit, whose files can be read without
    /// downloading them whole: [`RemoteRepo::read_range`] fetches a byte range and
    /// [`RemoteRepo::open`] streams a file.
    pub struct RemoteRepo {
        repo: Repo,
        commit: String,
        files: Vec<RemoteFile>,
        options: FetchOptions,
        client: reqwest::blocking::Client,
    }

    #[derive(serde::Deserialize)]
    struct Listing {
        sha: String,
        #[serde(default)]
        siblings: Vec<Sibling>,
    }

    #[derive(serde::Deserialize)]
    struct Sibling {
        rfilename: String,
        size: Option<u64>,
        #[serde(rename = "blobId")]
        blob_id: Option<String>,
        lfs: Option<Lfs>,
    }

    #[derive(serde::Deserialize)]
    struct Lfs {
        sha256: String,
        size: Option<u64>,
    }

    impl RemoteRepo {
        /// Resolves `repo`'s revision to a commit and lists its files.
        pub fn open(repo: &Repo, options: &FetchOptions) -> anyhow::Result<Self> {
            let client = reqwest::blocking::Client::builder()
                .connect_timeout(Duration::from_secs(30))
                // Weights take minutes; only a stalled read should time out.
                .timeout(None)
                .user_agent(concat!("teeny-data/", env!("CARGO_PKG_VERSION")))
                .build()
                .context("building the HTTP client")?;
            let url = format!(
                "{}/api/models/{}/revision/{}?blobs=true",
                options.endpoint.trim_end_matches('/'),
                repo.id,
                repo.revision
            );
            let mut req = client.get(&url);
            if let Some(t) = &options.token {
                req = req.bearer_auth(t);
            }
            let resp = req
                .send()
                .with_context(|| format!("listing {repo} ({url})"))?;
            let status = resp.status();
            if !status.is_success() {
                let hint = match status.as_u16() {
                    401 | 403 => {
                        "; the repository may be gated: accept its licence on the hub and set \
                         HF_TOKEN (or run `hf auth login`)"
                    }
                    404 => "; check the repository id and revision",
                    _ => "",
                };
                bail!("listing {repo} failed: HTTP {status} from {url}{hint}");
            }
            let listing: Listing = resp
                .json()
                .with_context(|| format!("reading the listing of {repo} from {url}"))?;
            // The commit, names and hashes become paths in the cache, so a listing that
            // could reach outside it is refused whole.
            ensure!(
                is_hex(&listing.sha, &[40]),
                "{url} lists commit {:?}, which is not a 40-character hex commit id",
                listing.sha
            );
            for s in &listing.siblings {
                relative_path(&s.rfilename)
                    .with_context(|| format!("{url} lists a bad file name"))?;
                let hashes = s
                    .lfs
                    .iter()
                    .map(|l| l.sha256.as_str())
                    .chain(s.blob_id.as_deref());
                for hash in hashes {
                    ensure!(
                        is_hex(hash, &[40, 64]),
                        "{url} lists {:?} for {}, which is not a hex hash",
                        hash,
                        s.rfilename
                    );
                }
            }
            let files = listing
                .siblings
                .into_iter()
                .map(|s| RemoteFile {
                    name: s.rfilename,
                    size: s.lfs.as_ref().and_then(|l| l.size).or(s.size),
                    sha256: s.lfs.map(|l| l.sha256),
                    blob_id: s.blob_id,
                })
                .collect();
            Ok(Self {
                repo: repo.clone(),
                commit: listing.sha,
                files,
                options: options.clone(),
                client,
            })
        }

        /// The repository, at the revision asked for.
        pub fn repo(&self) -> &Repo {
            &self.repo
        }

        /// The commit the revision resolved to.
        pub fn commit(&self) -> &str {
            &self.commit
        }

        /// Every file in the repository at [`Self::commit`].
        pub fn files(&self) -> &[RemoteFile] {
            &self.files
        }

        /// The listed file `name`.
        pub fn file(&self, name: &str) -> anyhow::Result<&RemoteFile> {
            self.files
                .iter()
                .find(|f| f.name == name)
                .with_context(|| format!("{} has no file {name} at {}", self.repo.id, self.commit))
        }

        fn url(&self, name: &str) -> String {
            format!(
                "{}/{}/resolve/{}/{}",
                self.options.endpoint.trim_end_matches('/'),
                self.repo.id,
                self.commit,
                name
            )
        }

        fn get(
            &self,
            name: &str,
            range: Option<(u64, Option<u64>)>,
        ) -> anyhow::Result<reqwest::blocking::Response> {
            let url = self.url(name);
            let mut req = self.client.get(&url);
            if let Some(t) = &self.options.token {
                req = req.bearer_auth(t);
            }
            if let Some((start, end)) = range {
                let spec = match end {
                    Some(end) => format!("bytes={start}-{end}"),
                    None => format!("bytes={start}-"),
                };
                req = req.header(reqwest::header::RANGE, spec);
            }
            let resp = req.send().with_context(|| format!("fetching {url}"))?;
            let status = resp.status();
            ensure!(
                status.is_success(),
                "fetching {url} failed: HTTP {status}{}",
                if matches!(status.as_u16(), 401 | 403) {
                    "; set HF_TOKEN for gated repositories"
                } else {
                    ""
                }
            );
            Ok(resp)
        }

        /// `len` bytes of `name` from `start`, with a range request. A server that
        /// ignores the range still works: the bytes before `start` are read and dropped.
        pub fn read_range(&self, name: &str, start: u64, len: u64) -> anyhow::Result<Vec<u8>> {
            if len == 0 {
                return Ok(Vec::new());
            }
            let mut resp = self.get(name, Some((start, Some(start + len - 1))))?;
            if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                std::io::copy(&mut (&mut resp).take(start), &mut std::io::sink())
                    .with_context(|| format!("skipping to byte {start} of {name}"))?;
            }
            // Grown as bytes arrive rather than reserved up front: `len` can come from a
            // file's own header, which a hostile file sets to whatever it likes.
            let mut buf = Vec::with_capacity(len.min(PREALLOCATE) as usize);
            (&mut resp)
                .take(len)
                .read_to_end(&mut buf)
                .with_context(|| format!("reading bytes {start}.. of {name}"))?;
            ensure!(
                buf.len() as u64 == len,
                "{name}: wanted {len} bytes from {start}, got {}",
                buf.len()
            );
            Ok(buf)
        }

        /// Streams the whole of `name`.
        pub fn open_file(&self, name: &str) -> anyhow::Result<Box<dyn Read + Send>> {
            Ok(Box::new(self.get(name, None)?))
        }

        /// Downloads `file` into the hub cache `hub` as a blob, resuming a partial
        /// download, and checks its size and hash. Returns the blob's path.
        fn download_blob(
            &self,
            hub_repo: &Path,
            file: &RemoteFile,
            progress: &dyn Fn(&str),
        ) -> anyhow::Result<PathBuf> {
            let key = file
                .blob_key()
                .with_context(|| format!("the hub lists no hash for {}", file.name))?;
            let blobs = hub_repo.join("blobs");
            std::fs::create_dir_all(&blobs)
                .with_context(|| format!("creating {}", blobs.display()))?;
            let blob = blobs.join(key);
            if blob.is_file() {
                return Ok(blob);
            }
            let part = blobs.join(format!("{key}.incomplete"));
            let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            let mut resp = self.get(&file.name, (have > 0).then_some((have, None)))?;
            let resumed = have > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            let mut hasher = sha2::Sha256::new();
            let mut out = if resumed {
                // The hash covers the whole file, so the part already on disk counts too.
                let mut old = std::fs::File::open(&part)
                    .with_context(|| format!("reopening {}", part.display()))?;
                hash_reader(&mut old, &mut hasher)?;
                std::fs::OpenOptions::new().append(true).open(&part)
            } else {
                std::fs::File::create(&part)
            }
            .with_context(|| format!("opening {}", part.display()))?;
            let mut written = if resumed { have } else { 0 };
            let mut next_report = written + REPORT_EVERY;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = resp
                    .read(&mut buf)
                    .with_context(|| format!("downloading {}", file.name))?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])
                    .with_context(|| format!("writing {}", part.display()))?;
                hasher.update(&buf[..n]);
                written += n as u64;
                if written >= next_report {
                    progress(&format!(
                        "downloading {}: {}",
                        file.name,
                        fraction(written, file.size)
                    ));
                    next_report += REPORT_EVERY;
                }
            }
            out.sync_all().ok();
            if let Some(size) = file.size {
                ensure!(
                    written == size,
                    "{} downloaded {written} bytes, but the hub lists {size}; run again to resume",
                    file.name
                );
            }
            if let Some(want) = &file.sha256 {
                let got = hex(&hasher.finalize());
                if &got != want {
                    std::fs::remove_file(&part).ok();
                    bail!(
                        "{} is corrupt: SHA-256 {got}, but the hub lists {want}; removed it, run again",
                        file.name
                    );
                }
            }
            std::fs::rename(&part, &blob)
                .with_context(|| format!("moving {} into place", part.display()))?;
            Ok(blob)
        }
    }

    /// The most a read reserves before its bytes arrive.
    const PREALLOCATE: u64 = 64 << 20;

    /// Progress is reported this often while downloading, in bytes.
    const REPORT_EVERY: u64 = 1 << 30;

    fn hash_reader(r: &mut impl Read, hasher: &mut sha2::Sha256) -> anyhow::Result<()> {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = r.read(&mut buf)?;
            if n == 0 {
                return Ok(());
            }
            hasher.update(&buf[..n]);
        }
    }

    /// Downloads the files of `remote` that `wanted` picks into the hub cache, skipping
    /// any already there, and returns the snapshot folder. Downloads resume where an
    /// interrupted one stopped, and each file is checked against the hub's size and
    /// hash before it is linked into the snapshot.
    pub fn fetch(
        remote: &RemoteRepo,
        wanted: &dyn Fn(&str) -> bool,
        progress: &dyn Fn(&str),
    ) -> anyhow::Result<PathBuf> {
        let hub = remote.options.cache_dir.clone().context(
            "no Hugging Face cache to download into (set HF_HUB_CACHE, HF_HOME or HOME)",
        )?;
        let repo_dir = hub.join(remote.repo.cache_folder());
        let snapshot = repo_dir.join("snapshots").join(&remote.commit);
        for file in remote.files.iter().filter(|f| wanted(&f.name)) {
            let link = snapshot.join(&file.name);
            if link.is_file() {
                continue;
            }
            progress(&format!("downloading {} from {}", file.name, remote.repo));
            let blob = remote.download_blob(&repo_dir, file, progress)?;
            if let Some(parent) = link.parent() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            link_blob(&blob, &link, &file.name)?;
        }
        if remote.repo.revision != remote.commit {
            relative_path(&remote.repo.revision).context("the revision cannot name a ref file")?;
            let refs = repo_dir.join("refs");
            std::fs::create_dir_all(&refs)
                .with_context(|| format!("creating {}", refs.display()))?;
            std::fs::write(refs.join(&remote.repo.revision), &remote.commit)
                .with_context(|| format!("writing refs/{}", remote.repo.revision))?;
        }
        std::fs::create_dir_all(&snapshot)
            .with_context(|| format!("creating {}", snapshot.display()))?;
        Ok(snapshot)
    }

    /// Puts `blob` at `link`: a relative symlink, as `huggingface_hub` makes, or a copy
    /// where symlinks are unavailable.
    fn link_blob(blob: &Path, link: &Path, name: &str) -> anyhow::Result<()> {
        #[cfg(unix)]
        {
            // snapshots/<commit>/<name> -> ../../blobs/<key>, one more `..` per folder in name.
            let depth = name.matches('/').count() + 2;
            let mut target = PathBuf::new();
            for _ in 0..depth {
                target.push("..");
            }
            target.push("blobs");
            target.push(blob.file_name().context("blob has no name")?);
            let _ = std::fs::remove_file(link);
            std::os::unix::fs::symlink(&target, link)
                .with_context(|| format!("linking {} to {}", link.display(), target.display()))
        }
        #[cfg(not(unix))]
        {
            let _ = name;
            std::fs::copy(blob, link)
                .map(|_| ())
                .with_context(|| format!("copying {} to {}", blob.display(), link.display()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("teeny-data-hub-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn test_locate_follows_the_ref_then_the_only_snapshot() {
        let hub = temp("locate");
        let repo = Repo::new("org/model");
        let folder = hub.join("models--org--model");
        assert!(matches!(
            locate_in(&hub, &repo),
            Err(LocateError::NotCached { .. })
        ));

        std::fs::create_dir_all(folder.join("snapshots/abc")).unwrap();
        assert_eq!(
            locate_in(&hub, &repo).unwrap(),
            folder.join("snapshots/abc")
        );

        std::fs::create_dir_all(folder.join("snapshots/def")).unwrap();
        let err = locate_in(&hub, &repo).unwrap_err();
        assert!(
            matches!(err, LocateError::Ambiguous { count: 2, .. }),
            "{err}"
        );

        std::fs::create_dir_all(folder.join("refs")).unwrap();
        std::fs::write(folder.join("refs/main"), "def\n").unwrap();
        assert_eq!(
            locate_in(&hub, &repo).unwrap(),
            folder.join("snapshots/def")
        );
        // A commit as the revision names its snapshot directly.
        let pinned = repo.clone().with_revision("abc");
        assert_eq!(
            locate_in(&hub, &pinned).unwrap(),
            folder.join("snapshots/abc")
        );
        std::fs::remove_dir_all(&hub).unwrap();
    }

    #[test]
    fn test_relative_path_keeps_names_inside_their_folder() {
        for ok in ["model.safetensors", "onnx/model.onnx", "a/b/c.json"] {
            assert!(relative_path(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "..",
            "../x",
            "a/../../x",
            "/etc/passwd",
            "./x",
            "a/./b/..",
        ] {
            assert!(relative_path(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn test_snapshot_of_reads_repo_and_commit_from_the_path() {
        let dir = Path::new("/cache/hub/models--org--my--model/snapshots/0123abc");
        assert_eq!(
            snapshot_of(dir),
            Some(Repo::new("org/my--model").with_revision("0123abc"))
        );
        assert_eq!(snapshot_of(Path::new("/home/me/weights")), None);
    }
}
