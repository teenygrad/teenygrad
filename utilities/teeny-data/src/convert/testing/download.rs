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

//! The hub side, against a small HTTP server that speaks enough of the hub's API: the
//! revision listing and `resolve` downloads with range requests.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use sha2::Digest;

use super::*;
use crate::hub::{FetchOptions, RemoteRepo, fetch, locate_in};

/// A request the server saw: the path and its `Range` header.
type Seen = Arc<Mutex<Vec<(String, Option<String>)>>>;

/// Serves the files in `dir` as `org/model` at commit `c0ffee`, listing `sha_override`
/// in place of a file's real hash when given. Returns the endpoint and the request log.
fn serve(dir: &Path, sha_override: Option<(&str, &str)>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let mut files: HashMap<String, Vec<u8>> = HashMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        files.insert(
            e.file_name().to_string_lossy().into_owned(),
            std::fs::read(e.path()).unwrap(),
        );
    }
    let siblings: Vec<serde_json::Value> = files
        .iter()
        .map(|(name, bytes)| {
            let mut sha = tensor::hex(&sha2::Sha256::digest(bytes));
            if let Some((n, s)) = sha_override
                && n == name
            {
                sha = s.to_owned();
            }
            if name.ends_with(".safetensors") {
                serde_json::json!({"rfilename": name, "size": bytes.len(), "lfs": {"sha256": sha, "size": bytes.len()}})
            } else {
                serde_json::json!({"rfilename": name, "size": bytes.len(), "blobId": format!("git{}", &sha[..12])})
            }
        })
        .collect();
    let listing = serde_json::json!({"sha": "c0ffee", "siblings": siblings}).to_string();
    let seen: Seen = Arc::default();
    let log = Arc::clone(&seen);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() {
                continue;
            }
            let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
            let mut range = None;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).is_err() || h.trim().is_empty() {
                    break;
                }
                if let Some((k, v)) = h.split_once(':')
                    && k.eq_ignore_ascii_case("range")
                {
                    range = Some(v.trim().to_owned());
                }
            }
            log.lock().unwrap().push((path.clone(), range.clone()));
            let (status, body): (&str, Vec<u8>) = if path
                .starts_with("/api/models/org/model/revision/main")
            {
                ("200 OK", listing.clone().into_bytes())
            } else if let Some(name) = path.strip_prefix("/org/model/resolve/c0ffee/") {
                match files.get(name) {
                    Some(bytes) => match range.as_deref().and_then(|r| r.strip_prefix("bytes=")) {
                        Some(spec) => {
                            let (a, b) = spec.split_once('-').unwrap();
                            let a: usize = a.parse().unwrap();
                            let b: usize = if b.is_empty() {
                                bytes.len() - 1
                            } else {
                                b.parse().unwrap()
                            };
                            (
                                "206 Partial Content",
                                bytes[a..=b.min(bytes.len() - 1)].to_vec(),
                            )
                        }
                        None => ("200 OK", bytes.clone()),
                    },
                    None => ("404 Not Found", Vec::new()),
                }
            } else {
                ("404 Not Found", Vec::new())
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(&body);
        }
    });
    (endpoint, seen)
}

fn options(endpoint: &str, hub: &Path) -> FetchOptions {
    FetchOptions::default()
        .with_endpoint(endpoint)
        .with_cache_dir(hub)
        .with_token(None)
}

#[test]
fn test_fetch_downloads_into_the_hub_layout_once() {
    let src = temp("fetch-src");
    let hub = temp("fetch-hub");
    checkpoint(&src);
    let (endpoint, seen) = serve(&src, None);
    let repo = Repo::new("org/model");
    let remote = RemoteRepo::open(&repo, &options(&endpoint, &hub)).unwrap();
    assert_eq!(remote.commit(), "c0ffee");

    let snap = fetch(&remote, &|n| n != "README.md", &|_| {}).unwrap();
    assert_eq!(snap, hub.join("models--org--model/snapshots/c0ffee"));
    assert_eq!(
        locate_in(&hub, &repo).unwrap(),
        snap,
        "refs/main points at the commit"
    );
    for f in ["config.json", "model-00001-of-00002.safetensors"] {
        assert_eq!(
            std::fs::read(snap.join(f)).unwrap(),
            std::fs::read(src.join(f)).unwrap(),
            "{f}"
        );
        assert!(
            snap.join(f)
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink(),
            "{f} links to its blob"
        );
    }
    assert!(!snap.join("README.md").exists());

    let before = seen.lock().unwrap().len();
    fetch(&remote, &|n| n != "README.md", &|_| {}).unwrap();
    assert_eq!(
        seen.lock().unwrap().len(),
        before,
        "files already fetched are not downloaded again"
    );
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&hub);
}

#[test]
fn test_fetch_resumes_a_partial_download() {
    let src = temp("resume-src");
    let hub = temp("resume-hub");
    checkpoint(&src);
    let (endpoint, seen) = serve(&src, None);
    let name = "model-00001-of-00002.safetensors";
    let bytes = std::fs::read(src.join(name)).unwrap();
    let sha = tensor::hex(&sha2::Sha256::digest(&bytes));
    let blobs = hub.join("models--org--model/blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join(format!("{sha}.incomplete")), &bytes[..20]).unwrap();

    let remote = RemoteRepo::open(&Repo::new("org/model"), &options(&endpoint, &hub)).unwrap();
    let snap = fetch(&remote, &|n| n == name, &|_| {}).unwrap();
    assert_eq!(std::fs::read(snap.join(name)).unwrap(), bytes);
    let ranges: Vec<Option<String>> = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|(p, _)| p.ends_with(name))
        .map(|(_, r)| r.clone())
        .collect();
    assert_eq!(ranges, [Some("bytes=20-".to_owned())]);
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&hub);
}

#[test]
fn test_prepare_streams_from_the_hub_without_keeping_the_original() {
    let src = temp("remote-src");
    let hub = temp("remote-hub");
    let cache = temp("remote-cache");
    checkpoint(&src);
    let (endpoint, seen) = serve(&src, None);
    let repo = Repo::new("org/model");
    let remote = RemoteRepo::open(&repo, &options(&endpoint, &hub)).unwrap();
    let begun = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let converters: Vec<Box<dyn Converter>> = vec![Box::new(Scale {
        begun: Arc::clone(&begun),
        version: 1,
    })];
    let opts = PrepareOptions::default().with_cache_dir(&cache);

    let out = prepare(Input::Remote(&remote), &converters, &opts).unwrap();
    assert_eq!(out, cache.join("models/models--org--model/c0ffee/scale-v1"));
    assert_eq!(read(&out, "a"), [20.0, 40.0, 60.0, 80.0]);
    assert_eq!(read(&out, "scale"), [200.0]);
    assert!(
        !hub.join("models--org--model").exists(),
        "the original never reaches the disk"
    );
    // Each shard is streamed once, whole; only headers and side inputs use ranges.
    let whole: Vec<String> = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|(p, r)| p.ends_with(".safetensors") && r.is_none())
        .map(|(p, _)| p.clone())
        .collect();
    assert_eq!(whole.len(), 2, "{whole:?}");

    assert_eq!(
        lookup(&repo, &converters, &opts),
        Some(out.clone()),
        "found again without the network"
    );
    assert_eq!(prepare(Input::Dir(&out), &[], &opts).unwrap(), out);
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&hub);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn test_a_corrupt_stream_is_refused_and_leaves_no_cache() {
    let src = temp("corrupt-src");
    let cache = temp("corrupt-cache");
    checkpoint(&src);
    let bad = "0".repeat(64);
    let (endpoint, _) = serve(&src, Some(("model-00002-of-00002.safetensors", &bad)));
    let repo = Repo::new("org/model");
    let remote = RemoteRepo::open(&repo, &options(&endpoint, &cache.join("hub"))).unwrap();
    let converters: Vec<Box<dyn Converter>> = vec![Box::new(Scale {
        begun: Arc::default(),
        version: 1,
    })];
    let opts = PrepareOptions::default().with_cache_dir(&cache);
    let err = prepare(Input::Remote(&remote), &converters, &opts).unwrap_err();
    assert!(format!("{err:#}").contains("corrupt"), "{err:#}");
    assert!(
        !cache
            .join("models/models--org--model/c0ffee/scale-v1")
            .exists()
    );
    assert_eq!(lookup(&repo, &converters, &opts), None);
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&cache);
}

/// Copies every tensor through, reading the smallest one up front as a side input.
struct PassThrough;

struct PassJob {
    side: String,
}

impl TensorConverter for PassThrough {
    fn begin(&self, source: &SourceInfo<'_>) -> anyhow::Result<Box<dyn TensorJob>> {
        let (side, _) = source
            .tensors
            .iter()
            .min_by_key(|(_, t)| t.end - t.start)
            .context("no tensors")?;
        Ok(Box::new(PassJob { side: side.clone() }))
    }
}

impl TensorJob for PassJob {
    fn side_inputs(&self) -> Vec<String> {
        vec![self.side.clone()]
    }

    fn convert(&mut self, t: TensorRef<'_>, side: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        if t.name == self.side {
            anyhow::ensure!(
                side.require(t.name)?.data == t.data,
                "the ranged read must match the stream"
            );
        }
        Ok(vec![Tensor {
            name: t.name.to_owned(),
            dtype: t.dtype,
            shape: t.shape.to_vec(),
            data: t.data.to_vec(),
        }])
    }
}

impl Converter for PassThrough {
    fn id(&self) -> &str {
        "pass"
    }

    fn version(&self) -> u32 {
        1
    }

    fn tensors(&self) -> Option<&dyn TensorConverter> {
        Some(self)
    }
}

/// Streams a real repository through the hub's range requests and redirects (Xet storage
/// included), checking the stream's hash. Set `TEENY_HUB_REPO` to another repository to
/// try it; gated ones need `HF_TOKEN`.
#[test]
#[ignore = "downloads from the Hugging Face hub"]
fn test_streaming_a_real_repository() {
    let id =
        std::env::var("TEENY_HUB_REPO").unwrap_or_else(|_| "google/functiongemma-270m-it".into());
    let cache = temp("real-hub");
    let remote = RemoteRepo::open(
        &Repo::new(id),
        &FetchOptions::default().with_cache_dir(cache.join("hub")),
    )
    .unwrap();
    let converters: Vec<Box<dyn Converter>> = vec![Box::new(PassThrough)];
    let opts = PrepareOptions::default()
        .with_cache_dir(&cache)
        .with_progress(Arc::new(|s: &str| eprintln!("  [{s}]")));
    let out = prepare(Input::Remote(&remote), &converters, &opts).unwrap();
    let files = std::fs::read_dir(&out).unwrap().count();
    eprintln!("{} files in {}", files, out.display());
    assert!(out.join(tensor::INDEX).is_file());
    let _ = std::fs::remove_dir_all(&cache);
}
