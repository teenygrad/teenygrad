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

//! `teeny-webapp`: a browser UI for [`teeny-api`], embedded in one binary.
//!
//! The UI is a Vue app (in `ui/`), built by the build script with npm and embedded with
//! [memory-serve](https://docs.rs/memory-serve) ([`ui`]). It has two views:
//!
//! - **Chat**, with a model teeny-api serves: a system prompt, max tokens, temperature, and
//!   OpenAI-style tool declarations, whose calls it shows for you to answer with each result;
//! - **Console**, following teeny-api's `/v1/events`: the models loading and served, and
//!   each API request as it starts and finishes.
//!
//! [`app`] serves the UI (with ETags, and brotli or gzip in release builds) and
//! `/config.json`, which tells it where teeny-api is; the browser
//! then talks to teeny-api directly (over HTTP, and a websocket for the events), so this
//! server holds no models and proxies nothing.
//!
//! [`teeny-api`]: https://docs.teenygrad.org/api/teenygrad/teeny_api/

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::header,
    response::{IntoResponse, Response},
    routing::get,
};
use memory_serve::{Asset, CacheControl, MemoryServe};

/// Every file of the UI build, as the build script had memory-serve embed it.
static UI_ASSETS: &[Asset] = include!(concat!(env!("OUT_DIR"), "/ui_assets.rs"));

/// The Vue app's own routes (`ui/src/router/index.ts`), served its page so a reload or a
/// link lands in the app. Any other path that is not a file of the build is a 404.
pub const APP_ROUTES: [&str; 2] = ["/chat", "/console"];

/// The UI build, as memory-serve serves it: `index.html` on `/` and on [`APP_ROUTES`], and
/// each file of the build on its path. The page is never cached without revalidating; the
/// rest, hashed by Vite, revalidate after a week (memory-serve's default), cheaply by ETag.
pub fn ui() -> MemoryServe {
    APP_ROUTES.iter().fold(
        MemoryServe::new(UI_ASSETS)
            .index_file(Some("/index.html"))
            .html_cache_control(CacheControl::NoCache),
        |ui, route| ui.add_alias(route, "/index.html"),
    )
}

/// How the UI is configured.
#[derive(Debug, Clone)]
pub struct Config {
    /// Where teeny-api is (`http://127.0.0.1:8000`), as the browser reaches it.
    pub api_url: String,
}

/// The router serving the UI, configured by `config`: `/config.json` and [`ui`].
pub fn app(config: Config) -> Router {
    Router::new()
        .route("/config.json", get(config_json))
        .with_state(Arc::new(config))
        .merge(ui().into_router())
}

async fn config_json(State(config): State<Arc<Config>>) -> Response {
    (
        [(header::CACHE_CONTROL, "no-cache")],
        Json(serde_json::json!({ "apiUrl": config.api_url })),
    )
        .into_response()
}
