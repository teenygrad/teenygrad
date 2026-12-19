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

//! Models without weights, for testing and for trying the API: each answers by a simple
//! rule (the chat model echoes the last user message), runs no network and needs no
//! device, so its answers are exact and cheap. Each is also the reference implementation
//! of its domain's trait. `teeny-api --echo` serves them.

mod chat;
mod completion;
mod embedding;
mod moderation;

pub use chat::EchoChatModel;
pub use completion::EchoCompletionModel;
pub use embedding::EchoEmbeddingModel;
pub use moderation::EchoModerationModel;
