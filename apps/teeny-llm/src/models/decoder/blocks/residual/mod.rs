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

//! Residual streams wider than the model: Qwen4's hyper-connections, which every block
//! reads and writes through, and its per-layer n-gram embedding, which one layer adds to
//! them. Only Qwen4 has them so far, so there is no trait yet.

mod hyper_connections;
mod ple;

pub use hyper_connections::{HcMix, HyperConnections};
pub use ple::{PleHash, PleInjection, PleKinds, PleOut, PleTable};
