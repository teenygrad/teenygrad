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
}

#[cfg(feature = "download")]
#[path = "download_tests.rs"]
mod download_tests;
