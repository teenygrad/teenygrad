extern crate bindgen;

use std::env;
use std::path::PathBuf;

/// Compiles each `native/*.cu` to PTX in `OUT_DIR`, for [`teeny_cuda::native`]: hand-
/// written kernels an op may run in place of its Triton one. Each file's kernel is
/// the `extern "C"` entry `<file stem>_native`, of 128 threads. Without nvcc the
/// kernels are left out, with a warning, and the ops keep their Triton kernels.
fn build_native_kernels(out: &std::path::Path) {
    println!("cargo:rerun-if-changed=native");
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());
    let Ok(entries) = std::fs::read_dir("native") else {
        return;
    };
    for entry in entries.flatten() {
        let src = entry.path();
        if src.extension().is_none_or(|e| e != "cu") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        let raw = out.join(format!("{stem}.raw.ptx"));
        // compute_80 PTX, which the driver compiles for the GPU at load, unless the
        // file's first line asks for a newer target (`// teeny:arch=compute_89` for FP8
        // tensor cores); no fast math, so the arithmetic is what the source says.
        let arch = std::fs::read_to_string(&src)
            .ok()
            .and_then(|text| {
                let first = text.lines().next()?.trim().strip_prefix("// teeny:arch=")?.to_string();
                Some(first)
            })
            .unwrap_or_else(|| "compute_80".to_string());
        let status = std::process::Command::new(&nvcc)
            .args(["-ptx", &format!("-arch={arch}"), "-O3", "-o"])
            .arg(&raw)
            .arg(&src)
            .status();
        match status {
            Ok(s) if s.success() => {
                let ptx = std::fs::read_to_string(&raw).expect("reading nvcc's PTX");
                let meta = format!("// meta:name={stem}_native\n// meta:num_warps=4\n// meta:shared=0\n");
                std::fs::write(out.join(format!("{stem}.ptx")), meta + &ptx).expect("writing the PTX");
            }
            other => println!(
                "cargo:warning=native CUDA kernel {} not built ({other:?}); its op keeps the Triton kernel",
                src.display()
            ),
        }
    }
}

fn main() {
    build_native_kernels(&PathBuf::from(env::var("OUT_DIR").unwrap()));
    let cuda_include_dir =
        env::var("CUDA_INCLUDE_DIR").unwrap_or_else(|_| "/usr/local/cuda/include".to_string());
    let cuda_lib_dir =
        env::var("CUDA_LIB_DIR").unwrap_or_else(|_| "/usr/local/cuda/lib64".to_string());

    // Tell cargo to look for shared libraries in the specified directory
    println!("cargo:rustc-link-search={cuda_lib_dir}");
    println!("cargo:rustc-link-search={cuda_lib_dir}/stubs");

    // Tell cargo to tell rustc to link the cuda and nvrtc libraries
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=nvrtc");
    println!("cargo:rustc-link-lib=nvptxcompiler_static");

    // Tell cargo to invalidate the built crate whenever the wrapper changes
    println!("cargo:rerun-if-changed=wrapper.h");

    // The bindgen::Builder is the main entry point
    // to bindgen, and lets you build up options for
    // the resulting bindings.
    let bindings = bindgen::Builder::default()
        .clang_arg(format!("-I{cuda_include_dir}"))
        // The input header we would like to generate
        // bindings for.
        .header("wrapper.h")
        // derive default trait whenever possible
        .derive_default(true)
        // CUDA headers use Doxygen @code blocks which Markdown treats as
        // indented code, causing rustdoc to compile them as Rust doctests.
        .generate_comments(false)
        // filter functions which make use of u128 due to FFI ABI issues
        .blocklist_function("strtold")
        .blocklist_function("qecvt")
        .blocklist_function("qfcvt")
        .blocklist_function("qgcvt")
        .blocklist_function("qecvt_r")
        .blocklist_function("qfcvt_r")
        // The CUDA headers pull in <stdlib.h>, whose allocator declarations bindgen emits with
        // `c_ulong` for `size_t`. Rust 1.99's `suspicious_runtime_symbol_definitions` lint flags
        // `malloc`/`realloc` declared with anything but std's exact signature. Nothing here calls
        // them, so leave the C allocator out of the bindings.
        .blocklist_function("malloc|calloc|realloc|free|aligned_alloc|posix_memalign|valloc|pvalloc|memalign|reallocarray")
        // Tell cargo to invalidate the built crate whenever any of the
        // included header files changed.
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        // Finish the builder and generate the bindings.
        .generate()
        // Unwrap the Result and panic on failure.
        .expect("Unable to generate bindings");

    // Write the bindings to the $OUT_DIR/bindings.rs file.
    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Couldn't write bindings!");

    // Detect which cudaGetDeviceProperties variant the headers expose.
    // CUDA 12.x aarch64 headers omit the backward-compat alias and expose only
    // cudaGetDeviceProperties_v2; x86_64 headers expose both names.
    println!("cargo::rustc-check-cfg=cfg(cuda_props_v2)");
    let bindings_content =
        std::fs::read_to_string(out_path.join("bindings.rs")).unwrap_or_default();
    if bindings_content.contains("fn cudaGetDeviceProperties_v2(") {
        println!("cargo:rustc-cfg=cuda_props_v2");
    }

    let bindings_dir = out_path.display();
    println!("Bindings written to {bindings_dir}")
}
