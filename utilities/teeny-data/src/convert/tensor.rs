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

//! Per-tensor conversion, streamed: [`TensorConverter`] and the driver that runs one over
//! a [`CheckpointSource`], a folder on disk or a repository on the hub.
//!
//! A safetensors file is an 8-byte header length, a JSON header giving every tensor's
//! dtype, shape and byte range, then the data. So once the headers are read, each shard
//! can be read once, start to end, converting every tensor as its bytes complete. Only
//! one tensor (and the small side inputs a converter asks for up front) is in memory at
//! a time, and from the hub the original never touches the disk.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};
use safetensors::Dtype;
use sha2::Digest;

/// A tensor a converter reads: borrowed from the shard being streamed.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its element type.
    pub dtype: Dtype,
    /// Its shape.
    pub shape: &'a [usize],
    /// Its bytes, little-endian, as the file stores them.
    pub data: &'a [u8],
}

/// A tensor a converter writes.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// Its name in the output.
    pub name: String,
    /// Its element type.
    pub dtype: Dtype,
    /// Its shape.
    pub shape: Vec<usize>,
    /// Its bytes, little-endian.
    pub data: Vec<u8>,
}

impl Tensor {
    /// An f32 tensor of `values`, shaped `shape`.
    pub fn f32(name: impl Into<String>, shape: Vec<usize>, values: &[f32]) -> Self {
        Self {
            name: name.into(),
            dtype: Dtype::F32,
            shape,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// Borrows it as a [`TensorRef`].
    pub fn as_ref(&self) -> TensorRef<'_> {
        TensorRef {
            name: &self.name,
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

impl safetensors::View for &Tensor {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// Where a tensor sits in a checkpoint, from its shard's header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Its element type.
    pub dtype: Dtype,
    /// Its shape.
    pub shape: Vec<usize>,
    /// The shard holding it.
    pub file: String,
    /// Its first byte in the shard, from the start of the file.
    pub start: u64,
    /// One past its last byte, from the start of the file.
    pub end: u64,
}

/// What a [`TensorConverter`] knows about a checkpoint before reading any tensor.
pub struct SourceInfo<'a> {
    /// The output folder, already holding the checkpoint's small files (`config.json`,
    /// the tokenizer, ...), so a converter can read its configuration from there.
    pub dir: &'a Path,
    /// Every tensor in the checkpoint, by name.
    pub tensors: &'a BTreeMap<String, TensorInfo>,
}

/// The side inputs a [`TensorJob`] asked for, read before streaming began.
#[derive(Debug, Default)]
pub struct SideInputs {
    tensors: HashMap<String, Tensor>,
}

impl SideInputs {
    /// The side input `name`, if it was asked for and exists.
    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        self.tensors.get(name).map(Tensor::as_ref)
    }

    /// [`Self::get`], as an error naming the tensor when it is missing.
    pub fn require(&self, name: &str) -> anyhow::Result<TensorRef<'_>> {
        self.get(name)
            .with_context(|| format!("side input {name} is not in the checkpoint"))
    }
}

/// A conversion that works one tensor at a time, so it can run on a checkpoint as it
/// streams in. [`Converter::tensors`](super::Converter::tensors) returns one to opt in.
pub trait TensorConverter: Send + Sync {
    /// Starts converting a checkpoint, given its tensor list and configuration.
    fn begin(&self, source: &SourceInfo<'_>) -> anyhow::Result<Box<dyn TensorJob>>;

    /// Whether the non-tensor file `name` belongs in the output (copied as it is):
    /// by default the top-level JSON, Jinja, text and tokenizer-model files, except the
    /// shard index, which the output writes afresh.
    fn wants_file(&self, name: &str) -> bool {
        default_wants_file(name)
    }

    /// The largest output shard to write, in bytes; a shard closes once it passes this.
    fn max_shard_bytes(&self) -> u64 {
        2 << 30
    }
}

/// [`TensorConverter::wants_file`]'s default.
pub fn default_wants_file(name: &str) -> bool {
    if name.contains('/') || name == INDEX {
        return false;
    }
    matches!(
        Path::new(name).extension().and_then(|e| e.to_str()),
        Some("json" | "jinja" | "txt" | "model" | "tiktoken")
    )
}

/// One conversion of one checkpoint, from [`TensorConverter::begin`].
pub trait TensorJob: Send {
    /// Tensors needed before streaming starts, by name: small ones another tensor's
    /// conversion depends on (a per-expert scale, say). They are read up front with
    /// range requests, and are streamed past [`Self::convert`] again later like any other.
    fn side_inputs(&self) -> Vec<String> {
        Vec::new()
    }

    /// The output tensors for one input tensor; none drops it.
    fn convert(&mut self, tensor: TensorRef<'_>, side: &SideInputs) -> anyhow::Result<Vec<Tensor>>;

    /// Output tensors written after every input has been seen (a format marker, say).
    fn finish(&mut self, side: &SideInputs) -> anyhow::Result<Vec<Tensor>> {
        let _ = side;
        Ok(Vec::new())
    }
}

/// The shard index file of a sharded checkpoint.
pub const INDEX: &str = "model.safetensors.index.json";

/// A checkpoint's files, wherever they are: read in byte ranges, or streamed whole.
pub trait CheckpointSource: Sync {
    /// Names it in messages.
    fn describe(&self) -> String;
    /// Every file it holds, as paths relative to its root.
    fn file_names(&self) -> anyhow::Result<Vec<String>>;
    /// `len` bytes of `name` from `start`.
    fn read_range(&self, name: &str, start: u64, len: u64) -> anyhow::Result<Vec<u8>>;
    /// The whole of `name`, as a stream.
    fn open_file(&self, name: &str) -> anyhow::Result<Box<dyn Read + Send + '_>>;
    /// The size of `name`, when known without reading it.
    fn size(&self, name: &str) -> Option<u64>;
    /// The SHA-256 `name` must have, when known: streamed files are checked against it.
    fn sha256(&self, name: &str) -> Option<String> {
        let _ = name;
        None
    }
}

/// A checkpoint in a folder on disk.
pub struct LocalDir<'a>(pub &'a Path);

impl CheckpointSource for LocalDir<'_> {
    fn describe(&self) -> String {
        self.0.display().to_string()
    }

    fn file_names(&self) -> anyhow::Result<Vec<String>> {
        let mut names: Vec<String> = std::fs::read_dir(self.0)
            .with_context(|| format!("listing {}", self.0.display()))?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .filter_map(|e| e.file_name().to_str().map(str::to_owned))
            .collect();
        names.sort();
        Ok(names)
    }

    fn read_range(&self, name: &str, start: u64, len: u64) -> anyhow::Result<Vec<u8>> {
        use std::io::{Seek, SeekFrom};
        let path = self.0.join(name);
        let mut f =
            std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        f.seek(SeekFrom::Start(start))
            .with_context(|| format!("seeking to byte {start} of {}", path.display()))?;
        let mut buf = vec![0u8; len as usize];
        f.read_exact(&mut buf).with_context(|| {
            format!(
                "reading {len} bytes from byte {start} of {}",
                path.display()
            )
        })?;
        Ok(buf)
    }

    fn open_file(&self, name: &str) -> anyhow::Result<Box<dyn Read + Send + '_>> {
        let path = self.0.join(name);
        let f =
            std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        Ok(Box::new(std::io::BufReader::with_capacity(8 << 20, f)))
    }

    fn size(&self, name: &str) -> Option<u64> {
        std::fs::metadata(self.0.join(name)).ok().map(|m| m.len())
    }
}

#[cfg(feature = "download")]
impl CheckpointSource for crate::hub::RemoteRepo {
    fn describe(&self) -> String {
        format!("{} at {}", self.repo().id, self.commit())
    }

    fn file_names(&self) -> anyhow::Result<Vec<String>> {
        Ok(self.files().iter().map(|f| f.name.clone()).collect())
    }

    fn read_range(&self, name: &str, start: u64, len: u64) -> anyhow::Result<Vec<u8>> {
        crate::hub::RemoteRepo::read_range(self, name, start, len)
    }

    fn open_file(&self, name: &str) -> anyhow::Result<Box<dyn Read + Send + '_>> {
        self.open_file(name)
    }

    fn size(&self, name: &str) -> Option<u64> {
        self.file(name).ok().and_then(|f| f.size)
    }

    fn sha256(&self, name: &str) -> Option<String> {
        self.file(name).ok().and_then(|f| f.sha256.clone())
    }
}

/// Largest safetensors header accepted, as the format's reference reader limits it.
const MAX_HEADER: u64 = 100 * 1024 * 1024;

/// The tensors in a safetensors header (the JSON after the 8-byte length), with their
/// byte ranges made absolute: the data starts at `8 + header.len()`.
pub fn parse_header(file: &str, header: &[u8]) -> anyhow::Result<BTreeMap<String, TensorInfo>> {
    #[derive(serde::Deserialize)]
    struct Entry {
        dtype: Dtype,
        shape: Vec<usize>,
        data_offsets: [u64; 2],
    }
    let base = 8 + header.len() as u64;
    let json: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header)
        .with_context(|| format!("{file}: header is not a JSON object"))?;
    let mut out = BTreeMap::new();
    for (name, value) in json {
        if name == "__metadata__" {
            continue;
        }
        let e: Entry = serde_json::from_value(value)
            .with_context(|| format!("{file}: tensor {name} has a malformed header entry"))?;
        let [start, end] = e.data_offsets;
        ensure!(
            start <= end,
            "{file}: tensor {name} ends before it starts ({start}..{end})"
        );
        // Checked: the offsets are the file's own numbers, and a hostile header could
        // pick ones that overflow and wrap past the start.
        let (Some(start), Some(end)) = (base.checked_add(start), base.checked_add(end)) else {
            bail!("{file}: tensor {name}'s offsets {start}..{end} overflow");
        };
        out.insert(
            name,
            TensorInfo {
                dtype: e.dtype,
                shape: e.shape,
                file: file.to_owned(),
                start,
                end,
            },
        );
    }
    Ok(out)
}

/// Reads the header of shard `file`, with two range reads.
fn read_header(
    source: &dyn CheckpointSource,
    file: &str,
) -> anyhow::Result<(u64, BTreeMap<String, TensorInfo>)> {
    let len = source.read_range(file, 0, 8)?;
    let len = u64::from_le_bytes(len.try_into().expect("read 8 bytes"));
    ensure!(
        len <= MAX_HEADER,
        "{file}: header length {len} is above the {MAX_HEADER}-byte limit; is it a safetensors file?"
    );
    let header = source.read_range(file, 8, len)?;
    let tensors = parse_header(file, &header)?;
    // Every tensor's bytes are allocated at the size its header gives, so a header that
    // claims more than the file holds is refused here rather than at the allocation.
    if let Some(size) = source.size(file)
        && let Some((name, t)) = tensors.iter().find(|(_, t)| t.end > size)
    {
        bail!(
            "{file}: tensor {name} ends at byte {}, past the end of the {size}-byte file",
            t.end
        );
    }
    Ok((len, tensors))
}

/// A reader that hashes what passes through it.
struct Hashing<R> {
    inner: R,
    hasher: sha2::Sha256,
    read: u64,
}

impl<R: Read> Read for Hashing<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        self.read += n as u64;
        Ok(n)
    }
}

/// Writes output tensors into shards of about `max_bytes`, then the index.
struct ShardWriter<'a> {
    dir: &'a Path,
    max_bytes: u64,
    pending: Vec<Tensor>,
    pending_bytes: u64,
    shards: usize,
    index: BTreeMap<String, String>,
    total: u64,
}

impl<'a> ShardWriter<'a> {
    fn new(dir: &'a Path, max_bytes: u64) -> Self {
        Self {
            dir,
            max_bytes,
            pending: Vec::new(),
            pending_bytes: 0,
            shards: 0,
            index: BTreeMap::new(),
            total: 0,
        }
    }

    fn add(&mut self, tensors: Vec<Tensor>) -> anyhow::Result<()> {
        for t in tensors {
            let want = t.shape.iter().product::<usize>() * t.dtype.bitsize() / 8;
            ensure!(
                t.data.len() == want,
                "output tensor {} is {:?} {:?}, which is {want} bytes, but holds {}",
                t.name,
                t.dtype,
                t.shape,
                t.data.len()
            );
            ensure!(
                !self.index.contains_key(&t.name) && !self.pending.iter().any(|p| p.name == t.name),
                "output tensor {} is written twice",
                t.name
            );
            self.pending_bytes += t.data.len() as u64;
            self.pending.push(t);
            if self.pending_bytes >= self.max_bytes {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> anyhow::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        self.shards += 1;
        let name = format!("converted-{:05}.safetensors", self.shards);
        let path = self.dir.join(&name);
        safetensors::serialize_to_file(
            self.pending.iter().map(|t| (t.name.clone(), t)),
            None,
            &path,
        )
        .with_context(|| format!("writing {}", path.display()))?;
        for t in self.pending.drain(..) {
            self.index.insert(t.name, name.clone());
        }
        self.total += self.pending_bytes;
        self.pending_bytes = 0;
        Ok(())
    }

    fn finish(mut self) -> anyhow::Result<()> {
        self.flush()?;
        let index = serde_json::json!({
            "metadata": { "total_size": self.total },
            "weight_map": self.index,
        });
        let path = self.dir.join(INDEX);
        std::fs::write(&path, serde_json::to_string_pretty(&index)?)
            .with_context(|| format!("writing {}", path.display()))
    }
}

/// Progress is reported this often while streaming, in bytes.
const REPORT_EVERY: u64 = 1 << 30;

/// Converts the checkpoint in `source` into the folder `dst` with `converter`: copies the
/// small files it wants, reads the side inputs, then streams every shard once, start to
/// end, writing the converted tensors as `converted-NNNNN.safetensors` shards and an index.
///
/// Every streamed shard whose hash the source knows is checked once it has been read; a
/// mismatch is an error, so a caller writing into a temporary folder keeps nothing corrupt.
pub fn convert_source(
    source: &dyn CheckpointSource,
    dst: &Path,
    converter: &dyn TensorConverter,
    progress: &dyn Fn(&str),
) -> anyhow::Result<()> {
    std::fs::create_dir_all(dst).with_context(|| format!("creating {}", dst.display()))?;
    let names = source.file_names()?;
    for name in names.iter().filter(|n| converter.wants_file(n)) {
        let out: PathBuf = dst.join(name);
        let mut r = source.open_file(name)?;
        let mut f =
            std::fs::File::create(&out).with_context(|| format!("creating {}", out.display()))?;
        std::io::copy(&mut r, &mut f)
            .with_context(|| format!("copying {name} from {}", source.describe()))?;
    }

    let shards: Vec<&String> = names
        .iter()
        .filter(|n| !n.contains('/') && n.ends_with(".safetensors"))
        .collect();
    ensure!(
        !shards.is_empty(),
        "{} holds no .safetensors files",
        source.describe()
    );
    let mut headers = Vec::with_capacity(shards.len());
    let mut tensors = BTreeMap::new();
    for shard in &shards {
        let (len, header) = read_header(source, shard)?;
        for (name, info) in &header {
            if let Some(prev) = tensors.insert(name.clone(), info.clone()) {
                bail!("tensor {name} is in both {} and {shard}", prev.file);
            }
        }
        headers.push((shard.as_str(), len, header));
    }

    let mut job = converter.begin(&SourceInfo {
        dir: dst,
        tensors: &tensors,
    })?;
    let mut side = SideInputs::default();
    for name in job.side_inputs() {
        let Some(info) = tensors.get(&name) else {
            continue;
        };
        let data = source.read_range(&info.file, info.start, info.end - info.start)?;
        side.tensors.insert(
            name.clone(),
            Tensor {
                name,
                dtype: info.dtype,
                shape: info.shape.clone(),
                data,
            },
        );
    }

    let mut writer = ShardWriter::new(dst, converter.max_shard_bytes());
    let count = headers.len();
    for (i, (shard, header_len, header)) in headers.into_iter().enumerate() {
        progress(&format!(
            "converting {shard} ({} of {count}) from {}",
            i + 1,
            source.describe()
        ));
        let size = source.size(shard);
        let mut r = Hashing {
            inner: source.open_file(shard)?,
            hasher: sha2::Sha256::new(),
            read: 0,
        };
        let mut len = [0u8; 8];
        r.read_exact(&mut len)
            .with_context(|| format!("reading {shard}"))?;
        ensure!(
            u64::from_le_bytes(len) == header_len,
            "{shard} changed while it was read: its header length differs"
        );
        let mut order: Vec<(&String, &TensorInfo)> = header.iter().collect();
        order.sort_by_key(|(_, t)| t.start);
        let mut next_report = REPORT_EVERY;
        for (name, info) in order {
            ensure!(
                info.start >= r.read,
                "{shard}: tensor {name} overlaps the one before it"
            );
            let gap = info.start - r.read;
            std::io::copy(&mut (&mut r).take(gap), &mut std::io::sink())
                .with_context(|| format!("reading {shard}"))?;
            // Grown as the stream delivers it, not reserved at the size the header
            // claims: a header can claim more than the stream holds.
            let want = info.end - info.start;
            let mut data = Vec::with_capacity(want.min(64 << 20) as usize);
            (&mut r)
                .take(want)
                .read_to_end(&mut data)
                .with_context(|| format!("reading tensor {name} from {shard}"))?;
            ensure!(
                data.len() as u64 == want,
                "{shard} ended inside tensor {name}: {} of its {want} bytes",
                data.len()
            );
            let out = job
                .convert(
                    TensorRef {
                        name,
                        dtype: info.dtype,
                        shape: &info.shape,
                        data: &data,
                    },
                    &side,
                )
                .with_context(|| format!("converting {name}"))?;
            drop(data);
            writer.add(out)?;
            if r.read >= next_report {
                progress(&format!("converting {shard}: {}", fraction(r.read, size)));
                next_report += REPORT_EVERY;
            }
        }
        std::io::copy(&mut r, &mut std::io::sink()).with_context(|| format!("reading {shard}"))?;
        if let Some(size) = size {
            ensure!(
                r.read == size,
                "{shard}: read {} bytes, but it is {size}",
                r.read
            );
        }
        if let Some(want) = source.sha256(shard) {
            let got = hex(&r.hasher.finalize());
            ensure!(
                got == want,
                "{shard} is corrupt: SHA-256 {got}, expected {want}"
            );
        }
    }
    writer.add(job.finish(&side)?)?;
    writer.finish()
}

/// `read` of `total` as GB and a percentage.
pub(crate) fn fraction(read: u64, total: Option<u64>) -> String {
    match total {
        Some(t) if t > 0 => format!(
            "{:.1} of {:.1} GB ({:.0}%)",
            read as f64 / 1e9,
            t as f64 / 1e9,
            read as f64 * 100.0 / t as f64
        ),
        _ => format!("{:.1} GB", read as f64 / 1e9),
    }
}

/// Lower-case hex of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}
