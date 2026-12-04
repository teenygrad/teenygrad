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
//! GigaChat4 ships only as GGUF (llama.cpp's `gigachat4` architecture), so unlike
//! Inkling-2 nothing is translated back to an original checkpoint: the model reads
//! llama.cpp's names and GGML's `ne` order directly.

use std::collections::HashMap;
use std::path::Path;

use memmap2::Mmap;

use super::quants::{self, Kind};

/// A metadata value.
#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

/// One tensor's place in the file.
#[derive(Debug, Clone)]
pub struct Info {
    /// GGML's `ne`: innermost (contiguous) dimension first.
    pub ne: Vec<usize>,
    pub kind: Kind,
    /// From the start of the data section.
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

pub struct Gguf {
    map: Mmap,
    data: usize,
    pub meta: HashMap<String, Value>,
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
    /// The model GGUF in `dir` (or `dir` itself when it is a file).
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
            .collect();
        found.sort();
        found
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("no .gguf file in {}", dir.display()))
    }

    pub fn open(path: &Path) -> anyhow::Result<Self> {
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
            tensors.insert(name, Info { ne, kind, offset });
        }
        let data = c.at.div_ceil(align) * align;
        let g = Self {
            map,
            data,
            meta,
            tensors,
        };
        for (name, info) in &g.tensors {
            let end = g.data + info.offset + info.kind.bytes(info.elements())?;
            anyhow::ensure!(end <= g.map.len(), "{name} runs past the end of the file");
        }
        Ok(g)
    }

    pub fn info(&self, name: &str) -> anyhow::Result<&Info> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no tensor {name} in the GGUF"))
    }

    /// A tensor's encoded bytes.
    pub fn raw(&self, name: &str) -> anyhow::Result<&[u8]> {
        let info = self.info(name)?;
        let start = self.data + info.offset;
        Ok(&self.map[start..start + info.kind.bytes(info.elements())?])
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

    pub fn get(&self, key: &str) -> anyhow::Result<&Value> {
        self.meta
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("no metadata key {key} in the GGUF"))
    }

    pub fn int(&self, key: &str) -> anyhow::Result<i64> {
        match self.get(key)? {
            Value::Int(v) => Ok(*v),
            other => anyhow::bail!("{key} is {other:?}, not an integer"),
        }
    }

    pub fn usize(&self, key: &str) -> anyhow::Result<usize> {
        Ok(usize::try_from(self.int(key)?)?)
    }

    pub fn float(&self, key: &str) -> anyhow::Result<f64> {
        match self.get(key)? {
            Value::Float(v) => Ok(*v),
            Value::Int(v) => Ok(*v as f64),
            other => anyhow::bail!("{key} is {other:?}, not a number"),
        }
    }

    pub fn str(&self, key: &str) -> anyhow::Result<&str> {
        match self.get(key)? {
            Value::Str(v) => Ok(v),
            other => anyhow::bail!("{key} is {other:?}, not a string"),
        }
    }

    pub fn array(&self, key: &str) -> anyhow::Result<&[Value]> {
        match self.get(key)? {
            Value::Array(v) => Ok(v),
            other => anyhow::bail!("{key} is {other:?}, not an array"),
        }
    }

    pub fn bools(&self, key: &str) -> anyhow::Result<Vec<bool>> {
        self.array(key)?
            .iter()
            .map(|v| match v {
                Value::Bool(b) => Ok(*b),
                other => anyhow::bail!("{key} holds {other:?}, not a bool"),
            })
            .collect()
    }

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
