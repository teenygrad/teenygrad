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

//! The compiled-in backend's [`teeny_core::device::stream::Stream`], which
//! [`crate::model::RuntimeModel::capture`] records a pass on, and
//! [`crate::model::RuntimeModel::capture_training_step`] a training step. An uncaptured
//! `backward` issues its work on a stream too, without recording it.
//!
//! The streams themselves are the drivers': teeny-cuda's records a CUDA graph and replays it
//! with one graph launch; the CPU drivers' (teeny-elf's `HostStream`) records nothing, runs
//! work as it is issued, and a replay issues the work again.

/// The compiled-in backend's stream.
pub type Stream<'a> = <crate::Device<'a> as teeny_core::device::Device<'a>>::Stream;

/// What the compiled-in backend's stream records.
pub type Recording<'a> = <Stream<'a> as teeny_core::device::stream::Stream<'a>>::Recording;

/// Whether the compiled-in backend's stream records work for a replay. When `false`, work runs
/// as it is issued and replaying means issuing it again.
pub const CAPTURES: bool =
    <Stream<'static> as teeny_core::device::stream::Stream<'static>>::RECORDS;
