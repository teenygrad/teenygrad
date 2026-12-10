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

/// `teeny-wasm`'s result alias.
pub type Result<T> = anyhow::Result<T>;

/// Errors produced by `teeny-wasm`.
#[derive(thiserror::Error, Debug)]
pub enum Error {
    /// A capability string didn't match any known wasm feature level.
    #[error("unknown wasm capability: {0}")]
    UnknownCapability(String),

    /// The Node runner exited unsuccessfully.
    #[error("node kernel runner failed ({status}): {stderr}")]
    NodeFailed {
        /// Its exit status.
        status: String,
        /// Its standard error.
        stderr: String,
    },
}
