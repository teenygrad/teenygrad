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

//! Memory-mapped `.safetensors` file loading.
//!
//! [`SafeTensors::from_pretrained`] maps a file and parses its header once. Nothing else is
//! read until a tensor is asked for, and then only that tensor's pages:
//!
//! - [`SafeTensors::bytes`] lends a tensor's stored bytes, in their stored dtype.
//! - [`SafeTensors::f32_slice`] lends an `F32` tensor as `&[f32]`, with no copy.
//! - [`SafeTensors::to_f32`] borrows an `F32` tensor the same way and widens a `BF16` or
//!   `F16` one, so a loader holds one converted tensor at a time instead of the whole model.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::Context;
use memmap2::{Mmap, MmapOptions};
use safetensors::tensor::Metadata;

use crate::error::Result;

pub use safetensors::Dtype;
pub use safetensors::tensor::TensorInfo;

/// A memory-mapped `.safetensors` file, with its header parsed.
pub struct SafeTensors {
    path: PathBuf,
    mmap: Mmap,
    /// Offset of the first data byte: past the 8-byte length and the JSON header.
    data_start: usize,
    metadata: Metadata,
}

impl std::fmt::Debug for SafeTensors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafeTensors")
            .field("path", &self.path)
            .field("bytes", &self.mmap.len())
            .finish_non_exhaustive()
    }
}

impl SafeTensors {
    /// Opens and memory-maps the `.safetensors` file at `path`, and parses its header.
    ///
    /// The header is checked the way `safetensors` checks it: every tensor's byte range
    /// must lie inside the file and match its dtype and shape. Tensor data is not read.
    pub fn from_pretrained(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // Safety: a checkpoint is read-only for the life of the process. A file changed
        // underneath would be a torn read, as for any mapped file.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        let (header_len, metadata) = safetensors::SafeTensors::read_metadata(&mmap)
            .with_context(|| format!("parsing the safetensors header of {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start: 8 + header_len,
            metadata,
        })
    }

    /// The file this was mapped from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The `safetensors` crate's view of the mapped file, for iterating its tensors.
    /// It parses the header again; [`Self::info`] and [`Self::bytes`] don't.
    pub fn tensors(&self) -> Result<safetensors::SafeTensors<'_>> {
        Ok(safetensors::SafeTensors::deserialize(&self.mmap)?)
    }

    /// The names of the tensors in the file, in the order their data is stored.
    pub fn names(&self) -> Vec<String> {
        self.metadata.offset_keys()
    }

    /// The number of tensors in the file.
    pub fn len(&self) -> usize {
        self.metadata.tensors().len()
    }

    /// Whether the file holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the file has a tensor called `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.metadata.info(name).is_some()
    }

    /// The dtype, shape and byte range of the tensor called `name`.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.metadata.info(name)
    }

    /// The header's `__metadata__` string map, empty when the file has none.
    pub fn metadata(&self) -> HashMap<String, String> {
        self.metadata.metadata().clone().unwrap_or_default()
    }

    /// The stored bytes of the tensor called `name`, borrowed from the mapping.
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let (begin, end) = self.info(name)?.data_offsets;
        // `read_metadata` checked that every range lies inside the file.
        self.mmap
            .get(self.data_start + begin..self.data_start + end)
    }

    /// An `F32` tensor as `&[f32]`, borrowed from the mapping without a copy.
    ///
    /// `None` when there is no such tensor, it isn't `F32`, its bytes aren't 4-aligned in
    /// the file, or this is a big-endian host (safetensors stores little-endian).
    pub fn f32_slice(&self, name: &str) -> Option<&[f32]> {
        if self.info(name)?.dtype != Dtype::F32 || cfg!(target_endian = "big") {
            return None;
        }
        let bytes = self.bytes(name)?;
        // Safety: every bit pattern is a valid f32, and `align_to` only hands back the
        // aligned middle, which is all of it when the prefix and suffix are empty.
        let (pre, mid, post) = unsafe { bytes.align_to::<f32>() };
        (pre.is_empty() && post.is_empty()).then_some(mid)
    }

    /// The tensor called `name` as f32: borrowed from the mapping when it is a 4-aligned
    /// `F32` tensor, otherwise read and widened from `F32`, `F16` or `BF16`.
    pub fn to_f32(&self, name: &str) -> Result<Cow<'_, [f32]>> {
        if let Some(values) = self.f32_slice(name) {
            return Ok(Cow::Borrowed(values));
        }
        let info = self
            .info(name)
            .with_context(|| format!("{} has no tensor called {name}", self.path.display()))?;
        let bytes = self.bytes(name).unwrap_or_default();
        let values = widen_to_f32(info.dtype, bytes).with_context(|| {
            format!(
                "tensor {name} in {} is {:?}, which can't be read as f32 \
                 (F32, F16 and BF16 can)",
                self.path.display(),
                info.dtype
            )
        })?;
        Ok(Cow::Owned(values))
    }
}

/// Widens little-endian `F32`, `F16` or `BF16` bytes to f32; `None` for any other dtype.
pub fn widen_to_f32(dtype: Dtype, bytes: &[u8]) -> Option<Vec<f32>> {
    Some(match dtype {
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a safetensors file with an f32, a bf16, an f16 and a u8 tensor, plus a
    /// `__metadata__` entry, and returns its path.
    fn fixture(dir: &Path) -> PathBuf {
        use safetensors::tensor::TensorView;
        let f32s: Vec<u8> = [1.5f32, -2.0, 3.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16s: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let f16s: Vec<u8> = [0.5f32, 4.0]
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let u8s = vec![7u8, 9];
        let tensors = [
            (
                "a.f32",
                TensorView::new(Dtype::F32, vec![3], &f32s).unwrap(),
            ),
            (
                "b.bf16",
                TensorView::new(Dtype::BF16, vec![2], &bf16s).unwrap(),
            ),
            (
                "c.f16",
                TensorView::new(Dtype::F16, vec![2, 1], &f16s).unwrap(),
            ),
            ("d.u8", TensorView::new(Dtype::U8, vec![2], &u8s).unwrap()),
        ];
        let meta = HashMap::from([("format".to_string(), "pt".to_string())]);
        let path = dir.join("model.safetensors");
        safetensors::serialize_to_file(tensors, Some(meta), &path).unwrap();
        path
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "teeny-data-safetensors-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_reads_header_and_tensors() {
        let dir = scratch("header");
        let st = SafeTensors::from_pretrained(&fixture(&dir)).unwrap();
        assert_eq!(st.len(), 4);
        assert!(st.contains("b.bf16") && !st.contains("missing"));
        let mut names = st.names();
        names.sort();
        assert_eq!(names, ["a.f32", "b.bf16", "c.f16", "d.u8"]);
        assert_eq!(st.info("c.f16").unwrap().shape, [2, 1]);
        assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
        assert_eq!(st.bytes("d.u8"), Some(&[7u8, 9][..]));
        assert_eq!(st.tensors().unwrap().len(), 4);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn test_to_f32_borrows_f32_and_widens_halves() {
        let dir = scratch("to-f32");
        let st = SafeTensors::from_pretrained(&fixture(&dir)).unwrap();
        // safetensors aligns each tensor, so an f32 tensor is lent from the mapping.
        assert_eq!(st.f32_slice("a.f32"), Some(&[1.5f32, -2.0, 3.25][..]));
        assert!(matches!(st.to_f32("a.f32").unwrap(), Cow::Borrowed(_)));
        assert_eq!(st.f32_slice("b.bf16"), None);
        assert_eq!(&*st.to_f32("b.bf16").unwrap(), &[1.5f32, -2.0]);
        assert_eq!(&*st.to_f32("c.f16").unwrap(), &[0.5f32, 4.0]);
        let err = st.to_f32("d.u8").unwrap_err().to_string();
        assert!(err.contains("d.u8") && err.contains("U8"), "{err}");
        let err = st.to_f32("missing").unwrap_err().to_string();
        assert!(err.contains("no tensor called missing"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn test_rejects_a_truncated_file() {
        let dir = scratch("truncated");
        let path = fixture(&dir);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let err = format!("{:#}", SafeTensors::from_pretrained(&path).unwrap_err());
        assert!(err.contains("parsing the safetensors header"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }
}
