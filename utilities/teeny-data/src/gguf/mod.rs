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

//! A GGUF file: its metadata and its tensors, mapped and decoded on request.
//!
//! Models that ship only as GGUF have no original checkpoint to translate back to, so
//! they read llama.cpp's tensor names and GGML's `ne` order directly.
//!
//! A model split by `llama-gguf-split` (`name-00001-of-00003.gguf`, ...) opens from its
//! first file: the metadata is the first file's, the tensors are all the files'.

use std::collections::HashMap;
use std::path::Path;

use memmap2::Mmap;

mod iq_tables;
pub mod quants;

use self::quants::Kind;

/// A metadata value.
#[derive(Debug, Clone)]
pub enum Value {
    /// Any of GGUF's integer types.
    Int(i64),
    /// `f32` or `f64`.
    Float(f64),
    /// A bool.
    Bool(bool),
    /// A UTF-8 string.
    Str(String),
    /// An array of one type.
    Array(Vec<Value>),
}

/// One tensor's place in the file.
#[derive(Debug, Clone)]
pub struct Info {
    /// GGML's `ne`: innermost (contiguous) dimension first.
    pub ne: Vec<usize>,
    /// How its elements are stored.
    pub kind: Kind,
    /// Which file of a split model holds it.
    file: usize,
    /// From the start of that file's data section.
    offset: usize,
}

impl Info {
    /// Elements in the tensor.
    pub fn elements(&self) -> usize {
        self.ne.iter().product()
    }
    /// Elements in one contiguous row (`ne[0]`).
    pub fn row(&self) -> usize {
        self.ne[0]
    }
}

/// One mapped file: the map and where its data section starts.
struct File {
    map: Mmap,
    data: usize,
}

/// A memory-mapped GGUF model, in one file or split across several: its metadata, and
/// where each tensor is.
pub struct Gguf {
    files: Vec<File>,
    /// The metadata, by key.
    pub meta: HashMap<String, Value>,
    /// Each tensor's place, by name.
    pub tensors: HashMap<String, Info>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> anyhow::Result<&[u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| anyhow::anyhow!("the GGUF header ends early"))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn fixed<const N: usize>(&mut self) -> anyhow::Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }
    fn len(&mut self) -> anyhow::Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(self.fixed()?))?)
    }
    fn string(&mut self) -> anyhow::Result<String> {
        let n = self.len()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, kind: u32) -> anyhow::Result<Value> {
        Ok(match kind {
            0 => Value::Int(i64::from(self.fixed::<1>()?[0])),
            1 => Value::Int(i64::from(self.fixed::<1>()?[0] as i8)),
            2 => Value::Int(i64::from(u16::from_le_bytes(self.fixed()?))),
            3 => Value::Int(i64::from(i16::from_le_bytes(self.fixed()?))),
            4 => Value::Int(i64::from(self.u32()?)),
            5 => Value::Int(i64::from(i32::from_le_bytes(self.fixed()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.fixed()?))),
            7 => Value::Bool(self.fixed::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let inner = self.u32()?;
                let n = self.len()?;
                Value::Array(
                    (0..n)
                        .map(|_| self.value(inner))
                        .collect::<anyhow::Result<_>>()?,
                )
            }
            10 => Value::Int(i64::try_from(u64::from_le_bytes(self.fixed()?))?),
            11 => Value::Int(i64::from_le_bytes(self.fixed()?)),
            12 => Value::Float(f64::from_le_bytes(self.fixed()?)),
            other => anyhow::bail!("unknown GGUF metadata type {other}"),
        })
    }
}

impl Gguf {
    /// The model GGUF in `dir` (or `dir` itself when it is a file): for a split model,
    /// its first file.
    pub fn find(dir: &Path) -> anyhow::Result<std::path::PathBuf> {
        if dir.is_file() {
            return Ok(dir.to_path_buf());
        }
        let mut found: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                !["mmproj", "imatrix"].iter().any(|s| name.starts_with(s))
            })
            // A split model opens from its first file.
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                !name.contains("-of-") || name.contains("-00001-of-")
            })
            .collect();
        found.sort();
        found
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("no .gguf file in {}", dir.display()))
    }

    /// Opens a GGUF file; for a split model, its first file, which brings the rest.
    ///
    /// # Errors
    /// If a file is missing, is not a GGUF, or its tensors run past its end.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let (file, meta, mut tensors) = Self::parse(path, 0)?;
        let mut files = vec![file];
        let count = match meta.get("split.count") {
            Some(Value::Int(n)) => usize::try_from(*n)?,
            _ => 1,
        };
        for no in 1..count {
            let sibling = Self::split_path(path, no, count)?;
            let (file, _, more) = Self::parse(&sibling, no)?;
            files.push(file);
            for (name, info) in more {
                anyhow::ensure!(
                    tensors.insert(name.clone(), info).is_none(),
                    "{name} is in more than one file of {}",
                    path.display()
                );
            }
        }
        if let Some(Value::Int(n)) = meta.get("split.tensors.count") {
            anyhow::ensure!(
                tensors.len() == usize::try_from(*n)?,
                "{} names {n} tensors across its {count} files, but they hold {}",
                path.display(),
                tensors.len()
            );
        }
        Ok(Self {
            files,
            meta,
            tensors,
        })
    }

    /// File `no` (from 0) of the `count` files of a split model whose first is `first`:
    /// `name-00001-of-00003.gguf` gives `name-00002-of-00003.gguf`.
    fn split_path(first: &Path, no: usize, count: usize) -> anyhow::Result<std::path::PathBuf> {
        let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let suffix = format!("-00001-of-{count:05}.gguf");
        let stem = name.strip_suffix(&suffix).ok_or_else(|| {
            anyhow::anyhow!(
                "{} is split into {count} files, but is not named like its first (*{suffix})",
                first.display()
            )
        })?;
        Ok(first.with_file_name(format!("{stem}-{:05}-of-{count:05}.gguf", no + 1)))
    }

    /// Maps one file and reads its header; its tensors are tagged as file `no`.
    #[allow(clippy::type_complexity)]
    fn parse(
        path: &Path,
        no: usize,
    ) -> anyhow::Result<(File, HashMap<String, Value>, HashMap<String, Info>)> {
        let f = std::fs::File::open(path)
            .map_err(|e| anyhow::anyhow!("opening {}: {e}", path.display()))?;
        // Safety: the file is read-only for the life of the process.
        let map = unsafe { Mmap::map(&f) }
            .map_err(|e| anyhow::anyhow!("mapping {}: {e}", path.display()))?;
        let mut c = Cursor { bytes: &map, at: 0 };
        anyhow::ensure!(
            c.take(4)? == b"GGUF",
            "{} is not a GGUF file",
            path.display()
        );
        let version = c.u32()?;
        anyhow::ensure!(version >= 2, "GGUF version {version} is too old");
        let count = c.len()?;
        let keys = c.len()?;
        let mut meta = HashMap::with_capacity(keys);
        for _ in 0..keys {
            let key = c.string()?;
            let kind = c.u32()?;
            meta.insert(key, c.value(kind)?);
        }
        let align = match meta.get("general.alignment") {
            Some(Value::Int(a)) => usize::try_from(*a)?,
            _ => 32,
        };
        let mut tensors = HashMap::with_capacity(count);
        for _ in 0..count {
            let name = c.string()?;
            let dims = c.u32()? as usize;
            let ne = (0..dims)
                .map(|_| c.len())
                .collect::<anyhow::Result<Vec<_>>>()?;
            let kind = Kind::from_ggml(c.u32()?).map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
            let offset = c.len()?;
            tensors.insert(
                name,
                Info {
                    ne,
                    kind,
                    file: no,
                    offset,
                },
            );
        }
        let data = c.at.div_ceil(align) * align;
        for (name, info) in &tensors {
            let end = data + info.offset + info.kind.bytes(info.elements())?;
            anyhow::ensure!(
                end <= map.len(),
                "{name} runs past the end of {}",
                path.display()
            );
        }
        Ok((File { map, data }, meta, tensors))
    }

    /// Where the tensor `name` is.
    ///
    /// # Errors
    /// If there is no such tensor.
    pub fn info(&self, name: &str) -> anyhow::Result<&Info> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no tensor {name} in the GGUF"))
    }

    /// A tensor's encoded bytes.
    pub fn raw(&self, name: &str) -> anyhow::Result<&[u8]> {
        let info = self.info(name)?;
        let file = &self.files[info.file];
        let start = file.data + info.offset;
        Ok(&file.map[start..start + info.kind.bytes(info.elements())?])
    }

    /// A whole tensor decoded to f32, in GGML order.
    pub fn f32(&self, name: &str) -> anyhow::Result<Vec<f32>> {
        let info = self.info(name)?;
        let mut out = Vec::new();
        quants::decode(info.kind, self.raw(name)?, &mut out);
        Ok(out)
    }

    /// Rows `[first, first + count)` of a tensor (rows of `ne[0]`), decoded to f32.
    /// An expert's slice of a stacked expert tensor is a run of rows.
    pub fn rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
        out: &mut Vec<f32>,
    ) -> anyhow::Result<()> {
        let info = self.info(name)?;
        let row_bytes = info.kind.bytes(info.row())?;
        let raw = self.raw(name)?;
        let bytes = raw
            .get(first * row_bytes..(first + count) * row_bytes)
            .ok_or_else(|| anyhow::anyhow!("{name}: rows {first}+{count} out of range"))?;
        quants::decode(info.kind, bytes, out);
        Ok(())
    }

    /// The metadata value `key`.
    ///
    /// # Errors
    /// If there is no such key.
    pub fn get(&self, key: &str) -> anyhow::Result<&Value> {
        self.meta
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("no metadata key {key} in the GGUF"))
    }

    /// The integer `key`.
    ///
    /// # Errors
    /// If the key is missing or not an integer.
    pub fn int(&self, key: &str) -> anyhow::Result<i64> {
        match self.get(key)? {
            Value::Int(v) => Ok(*v),
            other => anyhow::bail!("{key} is {other:?}, not an integer"),
        }
    }

    /// The integer `key`, as a size.
    ///
    /// # Errors
    /// If the key is missing, not an integer, or negative.
    pub fn usize(&self, key: &str) -> anyhow::Result<usize> {
        Ok(usize::try_from(self.int(key)?)?)
    }

    /// The number `key` (an integer is widened).
    ///
    /// # Errors
    /// If the key is missing or not a number.
    pub fn float(&self, key: &str) -> anyhow::Result<f64> {
        match self.get(key)? {
            Value::Float(v) => Ok(*v),
            Value::Int(v) => Ok(*v as f64),
            other => anyhow::bail!("{key} is {other:?}, not a number"),
        }
    }

    /// The string `key`.
    ///
    /// # Errors
    /// If the key is missing or not a string.
    pub fn str(&self, key: &str) -> anyhow::Result<&str> {
        match self.get(key)? {
            Value::Str(v) => Ok(v),
            other => anyhow::bail!("{key} is {other:?}, not a string"),
        }
    }

    /// The array `key`.
    ///
    /// # Errors
    /// If the key is missing or not an array.
    pub fn array(&self, key: &str) -> anyhow::Result<&[Value]> {
        match self.get(key)? {
            Value::Array(v) => Ok(v),
            other => anyhow::bail!("{key} is {other:?}, not an array"),
        }
    }

    /// The array of bools `key`.
    ///
    /// # Errors
    /// If the key is missing or not an array of bools.
    pub fn bools(&self, key: &str) -> anyhow::Result<Vec<bool>> {
        self.array(key)?
            .iter()
            .map(|v| match v {
                Value::Bool(b) => Ok(*b),
                other => anyhow::bail!("{key} holds {other:?}, not a bool"),
            })
            .collect()
    }

    /// The array of strings `key`.
    ///
    /// # Errors
    /// If the key is missing or not an array of strings.
    pub fn strings(&self, key: &str) -> anyhow::Result<Vec<&str>> {
        self.array(key)?
            .iter()
            .map(|v| match v {
                Value::Str(s) => Ok(s.as_str()),
                other => anyhow::bail!("{key} holds {other:?}, not a string"),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a GGUF v3 file the way llama.cpp lays one out: header, metadata, tensor
    /// infos, then the data at the next multiple of `general.alignment`.
    struct Writer(Vec<u8>);

    impl Writer {
        fn header(tensors: u64, keys: u64) -> Self {
            let mut w = Self(b"GGUF".to_vec());
            w.u32(3);
            w.u64(tensors);
            w.u64(keys);
            w
        }
        fn u32(&mut self, v: u32) {
            self.0.extend(v.to_le_bytes());
        }
        fn u64(&mut self, v: u64) {
            self.0.extend(v.to_le_bytes());
        }
        fn str(&mut self, s: &str) {
            self.u64(s.len() as u64);
            self.0.extend(s.as_bytes());
        }
        fn key(&mut self, key: &str, kind: u32) {
            self.str(key);
            self.u32(kind);
        }
        fn pad(&mut self, align: usize) {
            self.0.resize(self.0.len().div_ceil(align) * align, 0);
        }
        fn save(&self) -> (tempdir::Dir, std::path::PathBuf) {
            let dir = tempdir::Dir::new();
            let path = dir.0.join("model.gguf");
            std::fs::write(&path, &self.0).unwrap();
            (dir, path)
        }
    }

    /// A directory removed when the test ends.
    mod tempdir {
        pub struct Dir(pub std::path::PathBuf);
        impl Dir {
            pub fn new() -> Self {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dir =
                    std::env::temp_dir().join(format!("teeny-gguf-{}-{n}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                Self(dir)
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    fn sample() -> Writer {
        let mut w = Writer::header(1, 4);
        w.key("general.architecture", 8);
        w.str("test");
        w.key("test.block_count", 4);
        w.u32(2);
        w.key("test.rope.freq_base", 6);
        w.0.extend(10000f32.to_le_bytes());
        w.key("tokenizer.ggml.tokens", 9);
        w.u32(8);
        w.u64(2);
        w.str("a");
        w.str("b");
        // A 3x2 f32 matrix: ne = [3, 2], so rows of 3.
        w.str("w");
        w.u32(2);
        w.u64(3);
        w.u64(2);
        w.u32(0);
        w.u64(0);
        w.pad(32);
        for v in [1f32, 2., 3., 4., 5., 6.] {
            w.0.extend(v.to_le_bytes());
        }
        w
    }

    #[test]
    fn test_a_gguf_file_s_metadata_and_tensors_read_back() {
        let (_dir, path) = sample().save();
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.str("general.architecture").unwrap(), "test");
        assert_eq!(g.usize("test.block_count").unwrap(), 2);
        assert_eq!(g.float("test.rope.freq_base").unwrap(), 10000.0);
        assert_eq!(g.strings("tokenizer.ggml.tokens").unwrap(), ["a", "b"]);
        let info = g.info("w").unwrap();
        assert_eq!((info.elements(), info.row()), (6, 3));
        assert_eq!(g.f32("w").unwrap(), [1., 2., 3., 4., 5., 6.]);
    }

    /// One file of a model split in two: `w` (3x2) in the first, `v` (2) in the second.
    fn split_file(no: u64) -> Writer {
        let mut w = Writer::header(1, if no == 0 { 4 } else { 1 });
        if no == 0 {
            w.key("general.architecture", 8);
            w.str("test");
            w.key("split.count", 2);
            w.0.extend(2u16.to_le_bytes());
            w.key("split.tensors.count", 5);
            w.0.extend(2i32.to_le_bytes());
        }
        w.key("split.no", 2);
        w.0.extend((no as u16).to_le_bytes());
        let (name, ne, values): (&str, &[u64], &[f32]) = if no == 0 {
            ("w", &[3, 2], &[1., 2., 3., 4., 5., 6.])
        } else {
            ("v", &[2], &[7., 8.])
        };
        w.str(name);
        w.u32(ne.len() as u32);
        ne.iter().for_each(|&d| w.u64(d));
        w.u32(0);
        w.u64(0);
        w.pad(32);
        values.iter().for_each(|v| w.0.extend(v.to_le_bytes()));
        w
    }

    #[test]
    fn test_a_split_model_opens_from_its_first_file() {
        let dir = tempdir::Dir::new();
        for no in 0..2 {
            let path = dir.0.join(format!("m-{:05}-of-00002.gguf", no + 1));
            std::fs::write(path, &split_file(no).0).unwrap();
        }
        let first = Gguf::find(&dir.0).unwrap();
        assert!(
            first.ends_with("m-00001-of-00002.gguf"),
            "{}",
            first.display()
        );
        let g = Gguf::open(&first).unwrap();
        assert_eq!(g.str("general.architecture").unwrap(), "test");
        assert_eq!(g.f32("w").unwrap(), [1., 2., 3., 4., 5., 6.]);
        assert_eq!(g.f32("v").unwrap(), [7., 8.]);

        std::fs::remove_file(dir.0.join("m-00002-of-00002.gguf")).unwrap();
        let err = Gguf::open(&first).err().unwrap().to_string();
        assert!(err.contains("m-00002-of-00002.gguf"), "{err}");
    }

    #[test]
    fn test_wrong_types_and_missing_names_are_errors() {
        let (_dir, path) = sample().save();
        let g = Gguf::open(&path).unwrap();
        assert!(g.int("general.architecture").is_err());
        assert!(g.get("test.missing").is_err());
        assert!(g.info("missing").is_err());
    }

    #[test]
    fn test_bad_magic_and_truncated_files_are_rejected() {
        let mut w = sample();
        w.0[..4].copy_from_slice(b"GGUX");
        let (_dir, path) = w.save();
        assert!(Gguf::open(&path).is_err());

        let mut w = sample();
        w.0.truncate(w.0.len() - 4);
        let (_dir, path) = w.save();
        let err = Gguf::open(&path).err().unwrap().to_string();
        assert!(err.contains("past the end"), "{err}");
    }

    #[test]
    fn test_an_unknown_quantisation_is_rejected() {
        let mut w = sample();
        // The tensor's GGML type follows its two u64 dims.
        let name =
            w.0.windows(9)
                .position(|b| b == b"\x01\0\0\0\0\0\0\0w")
                .unwrap()
                + 9;
        let at = name + 4 + 16;
        w.0[at..at + 4].copy_from_slice(&99u32.to_le_bytes());
        let (_dir, path) = w.save();
        let err = Gguf::open(&path).err().unwrap().to_string();
        assert!(err.contains("not supported"), "{err}");
    }
}
