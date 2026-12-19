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

//! Checks that a launch stays within the `i32` values kernels count and index with.
//!
//! Extents, strides and offsets into a contiguous tensor never exceed its element count,
//! so checking that count covers them all.

use alloc::{format, string::String, vec::Vec};

/// A value a kernel would hold in an `i32`, and that does not fit one.
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
#[error("{what} is {value}, beyond the {} a kernel's i32 can hold", i32::MAX)]
pub struct IndexRangeError {
    /// What the value is.
    pub what: String,
    /// The value.
    pub value: u128,
}

/// Fails if `value` does not fit an `i32`. `what` is only called to report a failure.
pub fn check_value(value: u128, what: impl FnOnce() -> String) -> Result<(), IndexRangeError> {
    if value > i32::MAX as u128 {
        return Err(IndexRangeError {
            what: what(),
            value,
        });
    }
    Ok(())
}

/// The product of `values`, saturating; 0 if any is 0, however large the rest are.
pub fn product(values: &[usize]) -> u128 {
    if values.contains(&0) {
        return 0;
    }
    values
        .iter()
        .fold(1, |acc: u128, &v| acc.saturating_mul(v as u128))
}

/// Fails if a kernel indexing `shape` in units of `1 / units` of an element (4 for the
/// bytes of an f32) would leave the `i32` range.
pub fn check_tensor(what: &str, shape: &[usize], units: usize) -> Result<(), IndexRangeError> {
    let value = product(shape).saturating_mul(units as u128);
    check_value(value, || match units {
        1 => format!("the element count of {what} {shape:?}"),
        _ => format!("the count of {units} units to an element of {what} {shape:?}"),
    })
}

/// [`check_tensor`] over a launch's tensors, with parameters indexed in `param_units`.
pub fn check_launch(
    inputs: &[&[usize]],
    params: &[Vec<usize>],
    output: &[usize],
    param_units: usize,
) -> Result<(), IndexRangeError> {
    for (i, shape) in inputs.iter().enumerate() {
        check_tensor(&format!("input {i}"), shape, 1)?;
    }
    for (i, shape) in params.iter().enumerate() {
        check_tensor(&format!("parameter {i}"), shape, param_units)?;
    }
    check_tensor("the output", output, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{string::ToString, vec};

    const MAX: usize = i32::MAX as usize;

    #[test]
    fn test_a_tensor_at_the_i32_limit_is_accepted() {
        assert_eq!(check_tensor("x", &[MAX], 1), Ok(()));
        assert_eq!(check_tensor("x", &[MAX / 4], 4), Ok(()));
    }

    #[test]
    fn test_a_tensor_beyond_i32_is_refused_by_name() {
        let e = check_tensor("input 0", &[1 << 16, 1 << 15], 1).expect_err("2^31 elements");
        assert_eq!(
            e.to_string(),
            "the element count of input 0 [65536, 32768] is 2147483648, beyond the \
             2147483647 a kernel's i32 can hold"
        );
        assert!(check_tensor("x", &[MAX / 4 + 1], 4).is_err());
    }

    #[test]
    fn test_an_empty_tensor_and_an_overflowing_product() {
        assert_eq!(
            check_tensor("x", &[usize::MAX, usize::MAX, usize::MAX, 0], 1),
            Ok(())
        );
        assert!(check_tensor("x", &[usize::MAX; 4], 1).is_err());
    }

    #[test]
    fn test_every_tensor_of_a_launch_is_checked() {
        let big: &[usize] = &[MAX + 1];
        let ok: &[usize] = &[4];
        assert!(check_launch(&[ok], &[vec![4]], ok, 1).is_ok());
        assert!(check_launch(&[ok, big], &[], ok, 1).is_err());
        assert!(check_launch(&[ok], &[vec![4], vec![MAX + 1]], ok, 1).is_err());
        assert!(check_launch(&[ok], &[], big, 1).is_err());
    }
}
