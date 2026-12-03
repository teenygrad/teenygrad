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

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::*;

pub(crate) fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("teeny-data-convert-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Writes a two-shard checkpoint: `a` and `b` in one shard, `scale` and `skip` in the other.
pub(crate) fn checkpoint(dir: &Path) {
    let a = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let b = f32_bytes(&[5.0, 6.0]);
    let scale = f32_bytes(&[10.0]);
    let skip = vec![7u8; 3];
    let one = HashMap::from([
        (
            "a".to_owned(),
            TensorView::new(Dtype::F32, vec![2, 2], &a).unwrap(),
        ),
        (
            "b".to_owned(),
            TensorView::new(Dtype::F32, vec![2], &b).unwrap(),
        ),
    ]);
    let two = HashMap::from([
        (
            "scale".to_owned(),
            TensorView::new(Dtype::F32, vec![1], &scale).unwrap(),
        ),
        (
            "skip".to_owned(),
            TensorView::new(Dtype::U8, vec![3], &skip).unwrap(),
        ),
    ]);
    std::fs::write(
        dir.join("model-00001-of-00002.safetensors"),
        safetensors::serialize(&one, None).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("model-00002-of-00002.safetensors"),
        safetensors::serialize(&two, None).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("config.json"), r#"{"factor": 2}"#).unwrap();
    std::fs::write(dir.join(tensor::INDEX), "{}").unwrap();
    std::fs::write(dir.join("README.md"), "not copied").unwrap();
}

/// Multiplies every f32 tensor by the config's `factor` and the side input `scale`, drops
/// `skip`, and adds a marker at the end.
pub(crate) struct Scale {
    pub(crate) begun: Arc<AtomicUsize>,
    pub(crate) version: u32,
}

struct ScaleJob {
    factor: f32,
}

impl TensorConverter for Scale {
    fn begin(&self, source: &SourceInfo<'_>) -> anyhow::Result<Box<dyn TensorJob>> {
        self.begun.fetch_add(1, Ordering::SeqCst);
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.dir.join("config.json"))?)?;
        anyhow::ensure!(
            source.tensors.contains_key("scale"),
            "the tensor list must cover every shard"
        );
        Ok(Box::new(ScaleJob {
            factor: cfg["factor"].as_f64().unwrap() as f32,
        }))
    }

    fn max_shard_bytes(&self) -> u64 {
        // One tensor to a shard, so the index has to point across shards.
        1
    }
}

impl TensorJob for ScaleJob {
    fn side_inputs(&self) -> Vec<String> {
        vec!["scale".into(), "missing".into()]
    }

    fn convert(&mut self, t: TensorRef<'_>, side: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        if t.dtype != Dtype::F32 {
            return Ok(Vec::new());
        }
        let s = f32s(side.require("scale")?.data)[0];
        let out: Vec<f32> = f32s(t.data).iter().map(|v| v * self.factor * s).collect();
        Ok(vec![Tensor::f32(t.name, t.shape.to_vec(), &out)])
    }

    fn finish(&mut self, _: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        Ok(vec![Tensor::f32("__marker__", vec![1], &[1.0])])
    }
}

impl Converter for Scale {
    fn id(&self) -> &str {
        "scale"
    }

    fn version(&self) -> u32 {
        self.version
    }

    fn tensors(&self) -> Option<&dyn TensorConverter> {
        Some(self)
    }

    fn is_converted(&self, src: &Path) -> bool {
        src.join("already-scaled").exists()
    }
}

/// Reads tensor `name` of the converted checkpoint in `dir`, through its index.
pub(crate) fn read(dir: &Path, name: &str) -> Vec<f32> {
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(tensor::INDEX)).unwrap()).unwrap();
    let shard = index["weight_map"][name]
        .as_str()
        .unwrap_or_else(|| panic!("{name} not indexed"));
    let bytes = std::fs::read(dir.join(shard)).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    f32s(st.tensor(name).unwrap().data())
}

fn scale(begun: &Arc<AtomicUsize>, version: u32) -> Vec<Box<dyn Converter>> {
    vec![Box::new(Scale {
        begun: Arc::clone(begun),
        version,
    })]
}

#[test]
fn test_convert_source_streams_every_shard_with_side_inputs() {
    let src = temp("stream-src");
    let dst = temp("stream-dst");
    checkpoint(&src);
    let conv = Scale {
        begun: Arc::default(),
        version: 1,
    };
    convert_source(&LocalDir(&src), &dst, &conv, &|_| {}).unwrap();
    assert_eq!(read(&dst, "a"), [20.0, 40.0, 60.0, 80.0]);
    assert_eq!(read(&dst, "b"), [100.0, 120.0]);
    assert_eq!(read(&dst, "scale"), [200.0]);
    assert_eq!(read(&dst, "__marker__"), [1.0]);
    assert!(dst.join("config.json").is_file());
    assert!(
        !dst.join("README.md").exists(),
        "only the files the converter wants are copied"
    );
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dst.join(tensor::INDEX)).unwrap()).unwrap();
    assert!(
        index["weight_map"].get("skip").is_none(),
        "a dropped tensor is not indexed"
    );
    assert_eq!(index["metadata"]["total_size"], 16 + 8 + 4 + 4);
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&dst);
}

#[test]
fn test_prepare_converts_once_then_hits_the_cache() {
    let src = temp("prepare-src");
    let cache = temp("prepare-cache");
    checkpoint(&src);
    let begun = Arc::new(AtomicUsize::new(0));
    let opts = PrepareOptions::default().with_cache_dir(&cache);

    let out = prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap();
    assert!(
        out.starts_with(cache.join("models/local")),
        "{}",
        out.display()
    );
    assert!(out.ends_with("scale-v1"), "{}", out.display());
    assert_eq!(read(&out, "a"), [20.0, 40.0, 60.0, 80.0]);
    assert_eq!(begun.load(Ordering::SeqCst), 1);

    assert_eq!(
        prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap(),
        out
    );
    assert_eq!(
        begun.load(Ordering::SeqCst),
        1,
        "a second prepare reads the cache"
    );

    // A new converter version converts again, into its own folder.
    let v2 = prepare(Input::Dir(&src), &scale(&begun, 2), &opts).unwrap();
    assert!(v2.ends_with("scale-v2"));
    assert_eq!(begun.load(Ordering::SeqCst), 2);

    // A changed source converts again, in place of the stale output.
    std::fs::write(src.join("config.json"), r#"{"factor": 3}"#).unwrap();
    let again = prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap();
    assert_eq!(again, out);
    assert_eq!(begun.load(Ordering::SeqCst), 3);
    assert_eq!(read(&out, "b"), [150.0, 180.0]);

    // A damaged cache is redone rather than read.
    let shard = std::fs::read_dir(&out)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
        .unwrap();
    std::fs::write(shard.path(), b"truncated").unwrap();
    prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap();
    assert_eq!(begun.load(Ordering::SeqCst), 4);

    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn test_prepare_keys_hub_snapshots_by_commit_and_skips_converted_input() {
    let hub = temp("prepare-hub");
    let cache = temp("prepare-hub-cache");
    let snap = hub.join("models--org--model/snapshots/c0ffee");
    std::fs::create_dir_all(&snap).unwrap();
    checkpoint(&snap);
    let begun = Arc::new(AtomicUsize::new(0));
    let opts = PrepareOptions::default().with_cache_dir(&cache);
    let out = prepare(Input::Dir(&snap), &scale(&begun, 1), &opts).unwrap();
    assert_eq!(out, cache.join("models/models--org--model/c0ffee/scale-v1"));

    std::fs::write(snap.join("already-scaled"), "").unwrap();
    assert_eq!(
        prepare(Input::Dir(&snap), &scale(&begun, 1), &opts).unwrap(),
        snap
    );
    assert_eq!(prepare(Input::Dir(&snap), &[], &opts).unwrap(), snap);
    let _ = std::fs::remove_dir_all(&hub);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn test_concurrent_prepares_convert_once() {
    let src = temp("prepare-race-src");
    let cache = temp("prepare-race-cache");
    checkpoint(&src);
    let begun = Arc::new(AtomicUsize::new(0));
    let opts = PrepareOptions::default().with_cache_dir(&cache);
    let outs: Vec<PathBuf> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| s.spawn(|| prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(outs.windows(2).all(|w| w[0] == w[1]));
    assert_eq!(
        begun.load(Ordering::SeqCst),
        1,
        "the lock lets one thread convert"
    );
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn test_a_failed_conversion_leaves_no_cache() {
    let src = temp("prepare-fail-src");
    let cache = temp("prepare-fail-cache");
    checkpoint(&src);
    let begun = Arc::new(AtomicUsize::new(0));
    let opts = PrepareOptions::default().with_cache_dir(&cache);
    std::fs::write(src.join("model-00002-of-00002.safetensors"), [255u8; 16]).unwrap();
    let err = prepare(Input::Dir(&src), &scale(&begun, 1), &opts).unwrap_err();
    assert!(
        format!("{err:#}").contains("model-00002-of-00002"),
        "{err:#}"
    );
    let base = std::fs::read_dir(cache.join("models/local"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let left: Vec<String> = std::fs::read_dir(&base)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !n.ends_with(".lock"))
        .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
    let _ = std::fs::remove_dir_all(&src);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn test_parse_header_makes_offsets_absolute() {
    let header = br#"{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[4,16]}}"#;
    let t = tensor::parse_header("f.safetensors", header).unwrap();
    let w = &t["w"];
    assert_eq!(
        (w.dtype, w.shape.as_slice()),
        (Dtype::BF16, &[2usize, 3][..])
    );
    let base = 8 + header.len() as u64;
    assert_eq!((w.start, w.end), (base + 4, base + 16));
    assert!(tensor::parse_header("f", b"[1]").is_err());
    let max = u64::MAX;
    let wraps = format!(r#"{{"w":{{"dtype":"U8","shape":[1],"data_offsets":[0,{max}]}}}}"#);
    let err = tensor::parse_header("f", wraps.as_bytes()).unwrap_err();
    assert!(format!("{err:#}").contains("overflow"), "{err:#}");
}

#[test]
fn test_a_tensor_past_the_end_of_its_file_is_refused() {
    let dir = temp("past-end");
    // A header claiming a terabyte for a tensor in a file of a few bytes.
    let header =
        br#"{"w":{"dtype":"U8","shape":[1099511627776],"data_offsets":[0,1099511627776]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[0; 4]);
    std::fs::write(dir.join("model.safetensors"), &file).unwrap();
    let out = temp("past-end-out");
    let err = tensor::convert_source(
        &tensor::LocalDir(&dir),
        &out,
        &Scale {
            begun: Arc::default(),
            version: 1,
        },
        &|_| {},
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("past the end"), "{err:#}");
    std::fs::remove_dir_all(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&out);
}

#[cfg(feature = "download")]
mod download {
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

    /// The commit the test server lists.
    const COMMIT: &str = "c0ffee0000000000000000000000000000000000";

    /// Serves the files in `dir` as `org/model` at [`COMMIT`], listing `sha_override`
    /// in place of a file's real hash when given. Returns the endpoint and the request log.
    fn serve(dir: &Path, sha_override: Option<(&str, &str)>) -> (String, Seen) {
        serve_at(dir, sha_override, COMMIT)
    }

    /// [`serve`], listing `commit` as the commit.
    fn serve_at(dir: &Path, sha_override: Option<(&str, &str)>, commit: &str) -> (String, Seen) {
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
                    serde_json::json!({"rfilename": name, "size": bytes.len(), "blobId": sha[..40].to_owned()})
                }
            })
            .collect();
        let listing = serde_json::json!({"sha": commit, "siblings": siblings}).to_string();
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
                let (status, body): (&str, Vec<u8>) =
                    if path.starts_with("/api/models/org/model/revision/main") {
                        ("200 OK", listing.clone().into_bytes())
                    } else if let Some(name) =
                        path.strip_prefix(format!("/org/model/resolve/{COMMIT}/").as_str())
                    {
                        match files.get(name) {
                            Some(bytes) => {
                                match range.as_deref().and_then(|r| r.strip_prefix("bytes=")) {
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
                                }
                            }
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
        assert_eq!(remote.commit(), COMMIT);

        let snap = fetch(&remote, &|n| n != "README.md", &|_| {}).unwrap();
        assert_eq!(
            snap,
            hub.join(format!("models--org--model/snapshots/{COMMIT}"))
        );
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
        assert_eq!(
            out,
            cache.join(format!("models/models--org--model/{COMMIT}/scale-v1"))
        );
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
    fn test_a_listing_that_could_leave_the_cache_is_refused() {
        let src = temp("hostile-src");
        let hub = temp("hostile-hub");
        checkpoint(&src);
        let repo = Repo::new("org/model");
        // A commit that is a path, and a file hash that is a path.
        let (endpoint, _) = serve_at(&src, None, "../../../escape");
        let err = RemoteRepo::open(&repo, &options(&endpoint, &hub))
            .err()
            .unwrap();
        assert!(
            format!("{err:#}").contains("not a 40-character hex commit"),
            "{err:#}"
        );
        let (endpoint, _) = serve(
            &src,
            Some(("model-00001-of-00002.safetensors", "../../../escape")),
        );
        let err = RemoteRepo::open(&repo, &options(&endpoint, &hub))
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("not a hex hash"), "{err:#}");
        assert!(!hub.exists() || std::fs::read_dir(&hub).unwrap().next().is_none());
        let _ = std::fs::remove_dir_all(&src);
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
                .join(format!("models/models--org--model/{COMMIT}/scale-v1"))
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
        let id = std::env::var("TEENY_HUB_REPO")
            .unwrap_or_else(|_| "google/functiongemma-270m-it".into());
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
}
