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

//! The units a device launches on, and the events a launch on one signals.
//!
//! A device has one unit or several. A GPU, or a CPU run as one pool of threads, is one unit,
//! the whole device. A CPU whose cores differ, such as the SpacemiT K3's X100 and A100 cores,
//! has a unit per group of like cores, each running kernels compiled for its own capability.
//! [`crate::device::Device::units`] lists them, and [`crate::device::Device::launch_on`]
//! launches on one.

use alloc::string::String;

/// A unit of a device, by its index in [`crate::device::Device::units`].
///
/// Ids are local to one process: a plan stored on disk names units, and their ids are looked
/// up by name when it is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct UnitId(pub u16);

impl UnitId {
    /// The whole device: unit 0, what [`crate::device::Device::launch`] runs on.
    pub const WHOLE_DEVICE: UnitId = UnitId(0);
}

impl core::fmt::Display for UnitId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "unit {}", self.0)
    }
}

/// Where a unit's buffers live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryDomain {
    /// This process's memory: every CPU unit shares it.
    Host,
    /// A device's own memory, such as a GPU's, by device index.
    Device(u16),
}

/// A unit a device launches on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitInfo {
    /// The unit's id.
    pub id: UnitId,
    /// The unit's name: `device` for the whole device, a core group's name (`x100`), or a GPU's
    /// (`cuda:0`).
    pub name: String,
    /// The capability the unit's kernels are compiled for, as the backend's target spells it;
    /// `None` for the device's default target.
    pub capability: Option<String>,
    /// How many threads run a launch on the unit, where that means anything (CPU units).
    pub threads: usize,
    /// Where the unit's buffers live.
    pub domain: MemoryDomain,
}

impl UnitInfo {
    /// Unit 0, the whole device, running kernels for its default target with `threads` threads
    /// on memory `domain`.
    pub fn whole_device(threads: usize, domain: MemoryDomain) -> Self {
        Self {
            id: UnitId::WHOLE_DEVICE,
            name: String::from("device"),
            capability: None,
            threads,
            domain,
        }
    }
}

/// The event of a launch that has already finished: what a device that launches synchronously
/// returns from [`crate::device::Device::launch_on`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Finished;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_whole_device_is_unit_zero() {
        let unit = UnitInfo::whole_device(8, MemoryDomain::Host);
        assert_eq!(unit.id, UnitId::WHOLE_DEVICE);
        assert_eq!(unit.id, UnitId(0));
        assert_eq!(unit.name, "device");
        assert_eq!(unit.capability, None);
        assert_eq!(alloc::format!("{}", UnitId(3)), "unit 3");
    }
}
