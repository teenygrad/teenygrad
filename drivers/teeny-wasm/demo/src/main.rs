//! Runs the demo natively; the slice is then evaluated in plain Rust (no wasm kernel).

#[cfg(target_os = "linux")]
use nsh_platform_linux as platform;
#[cfg(target_os = "macos")]
use nsh_platform_macos as platform;
#[cfg(target_os = "windows")]
use nsh_platform_windows as platform;

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
fn main() -> impl std::process::Termination {
    env_logger::init();
    platform::run_app(
        platform::AppSource::Rust(platform::Root::of::<teeny_wasm_demo::App>()),
        platform::AppOptions {
            title: "teeny-wasm SDF demo".to_owned(),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            app_id: "org.teenygrad.wasmdemo".to_owned(),
            size: (720, 820),
            ..Default::default()
        },
    )
}

/// The web build uses the library (`App`); this binary is only for desktops.
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn main() {}
