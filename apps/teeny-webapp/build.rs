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

//! Builds the Vue app in `ui/` with npm and has memory-serve embed it (compressed in release
//! builds): writes `$OUT_DIR/ui_assets.rs`, the list of its files as memory-serve assets,
//! which `src/lib.rs` includes and serves.
//!
//! `TEENY_WEBAPP_UI=skip` (or building on docs.rs) embeds a placeholder page instead, for
//! builds without Node that don't need the UI (API docs).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs, io};

/// The UI's inputs: a change to any rebuilds it.
const INPUTS: [&str; 9] = [
    "src",
    "public",
    "index.html",
    "env.d.ts",
    "package.json",
    "package-lock.json",
    "vite.config.ts",
    "tsconfig.app.json",
    "tsconfig.json",
];

const PLACEHOLDER: &str = "<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"UTF-8\"><title>teenygrad</title></head>\n<body><p>This teeny-webapp was built without its UI (<code>TEENY_WEBAPP_UI=skip</code>). Rebuild it with Node installed to embed the app.</p></body>\n</html>\n";

fn main() {
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let ui = manifest.join("ui");
    for input in INPUTS {
        println!("cargo::rerun-if-changed=ui/{input}");
    }
    println!("cargo::rerun-if-env-changed=TEENY_WEBAPP_UI");
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    println!("cargo::rerun-if-env-changed=MEMORY_SERVE_QUIET");

    let skip =
        env::var("TEENY_WEBAPP_UI").is_ok_and(|v| v == "skip") || env::var_os("DOCS_RS").is_some();
    // Each mode has its own folder, so a placeholder build never embeds an earlier build's
    // files alongside the placeholder page.
    let dist = out.join(if skip { "placeholder" } else { "dist" });
    if skip {
        if dist.exists() {
            fs::remove_dir_all(&dist).expect("clearing the placeholder's folder");
        }
        fs::create_dir_all(&dist).expect("creating the placeholder's folder");
        fs::write(dist.join("index.html"), PLACEHOLDER).expect("writing the placeholder page");
    } else {
        build(&ui, &dist);
    }

    // Not `memory_serve::load_directory`: it tells cargo to watch `dist`, which this script
    // has just rewritten, so cargo would rerun it (and npm) on every build. `assets_to_code`
    // embeds the same way without that. Embedded in every profile: by default a debug build
    // would read the files from OUT_DIR at runtime, so its binary would only run here.
    let dist = fs::canonicalize(&dist).expect("resolving the UI build's folder");
    let assets = memory_serve::assets_to_code(&dist.to_string_lossy(), &dist, &out, true, log);
    fs::write(out.join("ui_assets.rs"), assets).expect("writing ui_assets.rs");
}

/// memory-serve's log: a cargo warning for every file it embeds, on every build, so quiet
/// unless asked for with `MEMORY_SERVE_QUIET=0`.
fn log(message: &str) {
    if env::var("MEMORY_SERVE_QUIET").is_ok_and(|v| v == "0") {
        println!("cargo::warning={message}");
    }
}

/// Runs `npm` in `ui` with `args`, failing the build with what went wrong.
fn npm(ui: &Path, args: &[&str]) {
    let program = if cfg!(windows) { "npm.cmd" } else { "npm" };
    match Command::new(program).args(args).current_dir(ui).status() {
        Ok(status) if status.success() => {}
        Ok(status) => panic!(
            "`npm {}` in {} failed ({status})",
            args.join(" "),
            ui.display()
        ),
        Err(e) if e.kind() == io::ErrorKind::NotFound => panic!(
            "teeny-webapp builds its UI with npm, which isn't installed: install Node \
             (^20.19 or >=22.12), or set TEENY_WEBAPP_UI=skip to embed a placeholder page"
        ),
        Err(e) => panic!("running `npm {}`: {e}", args.join(" ")),
    }
}

/// Whether `ui`'s dependencies need (re)installing: never installed, or installed before
/// the lock file last changed.
fn stale_dependencies(ui: &Path) -> bool {
    let modified = |p: PathBuf| fs::metadata(p).and_then(|m| m.modified()).ok();
    match (
        modified(ui.join("node_modules/.package-lock.json")),
        modified(ui.join("package-lock.json")),
    ) {
        (Some(installed), Some(locked)) => installed < locked,
        _ => true,
    }
}

/// Builds the app in `ui` into `dist`.
fn build(ui: &Path, dist: &Path) {
    if stale_dependencies(ui) {
        npm(ui, &["ci", "--no-audit", "--no-fund"]);
    }
    let out_dir = dist.display().to_string();
    npm(
        ui,
        &[
            "run",
            "build-only",
            "--",
            "--outDir",
            &out_dir,
            "--emptyOutDir",
        ],
    );
}
