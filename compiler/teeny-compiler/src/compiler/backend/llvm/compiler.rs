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

use std::fs::{File, create_dir_all};
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

use anyhow::Context;
use derive_more::Display;
use sha2::{Digest, Sha256};
use teeny_core::compiler::{Compiler, CompilerOptions, Target};
use teeny_core::device::program::Kernel;
use tracing::info;

use crate::errors::Result;

/// `teenyc`'s own diagnostic verbosity, from least to most verbose.
///
/// Passed to `teenyc` via `RUSTC_LOG` (its standard rustc-derived logging env var), scoped to
/// just the MLIR backend's `tracing` target (`rustc_codegen_llvm::mlir`) so unrelated `rustc`
/// internals stay quiet. At `Debug`, the MLIR backend logs each pipeline stage's IR once (ttir,
/// ttgpuir, llir, llvmir, ptx/asm). At `Trace`, it additionally logs IR before/after every
/// individual MLIR pass within ttir/ttgpuir/llir — much more output.
///
/// `teenyc`'s captured stderr is relayed back through this process's own `tracing` (see
/// [`LlvmCompiler::compile`]), so it lands wherever the caller's subscriber routes `teeny_compiler`
/// events — it is not printed directly to the terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub enum LogLevel {
    /// `error`.
    #[display("error")]
    Error,
    /// `warn`.
    #[display("warn")]
    Warn,
    /// `info`.
    #[display("info")]
    Info,
    /// `debug`.
    #[display("debug")]
    Debug,
    /// `trace`.
    #[display("trace")]
    Trace,
}

impl std::str::FromStr for LogLevel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "error" => Ok(Self::Error),
            "warn" => Ok(Self::Warn),
            "info" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            "trace" => Ok(Self::Trace),
            other => Err(format!(
                "unknown log level '{other}'; expected one of error, warn, info, debug, trace"
            )),
        }
    }
}

/// `tracing` target `teenyc`'s MLIR backend logs pipeline-stage IR under; see [`LogLevel`].
const TEENYC_MLIR_LOG_TARGET: &str = "rustc_codegen_llvm::mlir";

/// Default `--target` triple: NVIDIA GPUs via the MLIR/Triton CUDA backend. See
/// [`LlvmCompiler::with_target_triple`].
const DEFAULT_TARGET_TRIPLE: &str = "nvptx64-nvidia-cuda";

/// Where an [`LlvmCompiler`] gets its `teenyc` binary.
#[derive(Debug, Clone)]
enum Teenyc {
    /// An explicit path, given to [`LlvmCompiler::new`].
    Path(PathBuf),
    /// Resolved via [`crate::compiler::find_teenyc`] the first time a kernel actually needs
    /// compiling, so a deployed binary that only ever hits the kernel cache needs neither
    /// `teenyc` nor `rustup` (see [`LlvmCompiler::with_default_teenyc`]).
    Find,
}

impl Teenyc {
    /// The `teenyc` binary to compile with, or an error saying why there is none -- only
    /// called once a kernel has missed the cache.
    fn resolve(&self) -> Result<PathBuf> {
        let path = match self {
            Self::Path(path) => path.clone(),
            Self::Find => crate::compiler::find_teenyc()
                .context("kernel not cached, and no teenyc to compile it with")?,
        };
        anyhow::ensure!(
            path.exists(),
            "kernel not cached and teenyc not found at {path:?}; \
             set TEENYC_PATH to a valid teenyc binary"
        );
        Ok(path)
    }
}

/// Compiles kernels by shelling out to the custom `teenyc` compiler (`-Zcodegen-backend=mlir`)
/// at runtime. See [`crate::compiler::find_teenyc`] for how its path is resolved, and the crate
/// docs for the `cargo-teeny` setup this requires.
#[derive(Debug, Clone)]
pub struct LlvmCompiler {
    teenyc: Teenyc,
    cache_dir: PathBuf,
    target_triple: String,
    target_cpu: Option<String>,
    target_features: Vec<String>,
    ptx_version: Option<u32>,
    log_level: Option<LogLevel>,
}

impl LlvmCompiler {
    /// Creates a compiler that invokes the `teenyc` binary at `teenyc_path`, caching compiled
    /// kernels under `cache_dir` (created if it doesn't exist).
    ///
    /// `ptx_version` defaults from `$TEENYC_PTX_VERSION` if set (parse failures are ignored,
    /// falling back to `None`/teenyc's own default). This matters beyond the compile itself:
    /// [`Compiler::compile`]'s cache-key hash folds in `ptx_version`, so a JIT/runtime call site
    /// that never explicitly calls [`Self::with_ptx_version`] — e.g. a deployed binary just
    /// looking up an AOT-precompiled kernel cache, with no live `teenyc` to fall back to — must
    /// still agree with whatever override `cargo teeny package --options ptx-version=NN` used at
    /// AOT time, or every lookup misses. Reading the env var here means one `.env` entry (see
    /// `TEENYC_PTX_VERSION` in the deployed package's env) keeps both sides in sync without every
    /// call site having to thread the value through by hand.
    ///
    /// `log_level` similarly defaults from `$TEENYC_LOG_LEVEL` if set (parse failures are
    /// ignored, falling back to `None`) — this lets any call site, including ones that don't
    /// (or can't, e.g. the CUDA `compile_kernel` helper in `teeny-cuda`)
    /// call [`Self::with_log_level`] directly, turn on pipeline-stage logging via the environment.
    pub fn new(teenyc_path: impl Into<PathBuf>, cache_dir: impl Into<PathBuf>) -> Result<Self> {
        Self::with_teenyc(Teenyc::Path(teenyc_path.into()), cache_dir.into())
    }

    /// Like [`Self::new`], but resolves `teenyc` via [`crate::compiler::find_teenyc`] only when
    /// a kernel isn't already in `cache_dir` -- so cache hits work on a machine with no `teenyc`
    /// or `rustup` at all, e.g. a board running a `cargo teeny package` bundle.
    pub fn with_default_teenyc(cache_dir: impl Into<PathBuf>) -> Result<Self> {
        Self::with_teenyc(Teenyc::Find, cache_dir.into())
    }

    fn with_teenyc(teenyc: Teenyc, cache_dir: PathBuf) -> Result<Self> {
        if !cache_dir.exists() {
            create_dir_all(&cache_dir)?;
        }

        let ptx_version = std::env::var("TEENYC_PTX_VERSION").ok().and_then(|v| {
            v.parse().ok().or_else(|| {
                tracing::warn!(value = %v, "TEENYC_PTX_VERSION is not a valid u32; ignoring");
                None
            })
        });

        let log_level = std::env::var("TEENYC_LOG_LEVEL").ok().and_then(|v| {
            v.parse().ok().or_else(|| {
                tracing::warn!(value = %v, "TEENYC_LOG_LEVEL is not a valid log level; ignoring");
                None
            })
        });

        Ok(Self {
            teenyc,
            cache_dir,
            target_triple: DEFAULT_TARGET_TRIPLE.to_string(),
            target_cpu: None,
            target_features: Vec::new(),
            ptx_version,
            log_level,
        })
    }

    /// Sets the `--target` triple passed to `teenyc`, selecting which Triton backend (Cuda,
    /// Riscv) compiles the kernel -- see `rustc_codegen_llvm::mlir::target::resolve` in the
    /// `teeny` compiler fork. Defaults to `"nvptx64-nvidia-cuda"`.
    ///
    /// For RISC-V, use `"riscv64-generic"` together with [`Self::with_target_cpu`] set to a
    /// chip identifier (e.g. `spacemit-k3`, `generic-rvv1.0`) -- not an LLVM `-mcpu` value; the
    /// RISC-V path doesn't go through LLVM's RISC-V codegen at all yet, and is currently a stub
    /// that fails every compile until real Triton RISC-V codegen exists.
    pub fn with_target_triple(mut self, target_triple: impl Into<String>) -> Self {
        self.target_triple = target_triple.into();
        self
    }

    /// Sets the target CPU/architecture (e.g. `sm_90` for CUDA, `spacemit-k3` for RISC-V)
    /// passed to `teenyc` as `-Ctarget-cpu`. What values are valid depends on
    /// [`Self::with_target_triple`]'s backend.
    pub fn with_target_cpu(mut self, cpu: impl Into<String>) -> Self {
        self.target_cpu = Some(cpu.into());
        self
    }

    /// Sets LLVM target features passed to `teenyc` as `-Ctarget-feature=+a,+b`.
    ///
    /// Each entry is a bare feature name; the `+` is added here. This is how a chip's
    /// vector width reaches the backend: RVV's ISA string does not carry `zvl###b`, so
    /// without `zvl256b` LLVM must assume the 128-bit minimum and halves every vector
    /// operation on a 256-bit part.
    pub fn with_target_features<I, F>(mut self, features: I) -> Self
    where
        I: IntoIterator<Item = F>,
        F: Into<String>,
    {
        self.target_features = features.into_iter().map(Into::into).collect();
        self
    }

    /// Override the PTX ISA version `teenyc` stamps into the generated PTX
    /// (encoded as `major*10 + minor`, e.g. `82` for `8.2`), via
    /// `TEENYC_PTX_VERSION`. Without this, `teenyc` picks a conservative
    /// default from the target capability — set this when the deployment
    /// target's exact CUDA version is known and needs a precise match.
    pub fn with_ptx_version(mut self, ptx_version: u32) -> Self {
        self.ptx_version = Some(ptx_version);
        self
    }

    /// The extension of the binary `teenyc` emits for this target, named for what the file is.
    /// `--emit=obj` gets the backend's final binary: on the CPU backends (RISC-V, x86_64) that
    /// is an ELF shared object linked by `teenyc` and loaded with `dlopen`, so it is `.so`, since
    /// a `.o` name invites linking it again (#120). On wasm32 it is a linked `.wasm` module.
    /// CUDA's PTX keeps `.o`.
    fn binary_extension(&self) -> &'static str {
        if self.target_triple.starts_with("wasm32") {
            return "wasm";
        }
        if self.target_triple.starts_with("nvptx") {
            "o"
        } else {
            "so"
        }
    }

    /// The folder under the cache this compiler's kernels go in: `<backend>/<target>`, for
    /// example `cuda/sm_89`, `riscv/spacemit-k3-x100` or `x86/x86-64-v3`. The backend comes
    /// from the target triple; the target is the target CPU (`default` when unset), with a
    /// short hash of the features for x86's `native`, whose features are the machine's own.
    /// Both are made safe as folder names by [`crate::compiler::cache_segment`]. Only the
    /// folder: the file name's hash still covers everything the binary depends on.
    pub fn target_dir(&self) -> PathBuf {
        let triple = self.target_triple.as_str();
        let backend = if triple.starts_with("nvptx") {
            "cuda".to_string()
        } else if triple.starts_with("riscv") {
            "riscv".to_string()
        } else if triple.starts_with("x86_64") {
            "x86".to_string()
        } else if triple.starts_with("aarch64") {
            "arm".to_string()
        } else {
            triple.split('-').next().unwrap_or(triple).to_string()
        };
        let cpu = self.target_cpu.as_deref().unwrap_or("default");
        let target = if cpu == "native" {
            let mut h = Sha256::new();
            for feature in &self.target_features {
                h.update(feature.as_bytes());
                h.update(b",");
            }
            let hash: String = h.finalize()[..4]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            format!("native-{hash}")
        } else {
            cpu.to_string()
        };
        PathBuf::from(crate::compiler::cache_segment(&backend))
            .join(crate::compiler::cache_segment(&target))
    }

    /// Sets `teenyc`'s diagnostic verbosity (see [`LogLevel`]). Left unset (the default),
    /// `teenyc` uses its own default (roughly `warn`) and no pipeline-stage IR is captured.
    pub fn with_log_level(mut self, log_level: LogLevel) -> Self {
        self.log_level = Some(log_level);
        self
    }
}

impl Compiler for LlvmCompiler {
    fn compile(
        &self,
        kernel: &impl Kernel,
        _target: &impl Target,
        options: &CompilerOptions,
    ) -> Result<String> {
        anyhow::ensure!(
            options.emit_bin || options.emit_asm,
            "CompilerOptions requests no output; set emit_bin and/or emit_asm"
        );

        // Hash the kernel id together with target cpu and ptx version so that
        // different targets/overrides each get their own cache entry. target_cpu's
        // vocabulary never overlaps between backends (sm_XX for CUDA, chip names for
        // RISC-V, LLVM x86 cpu names for x86_64), so it alone already disambiguates
        // target_triple too. x86_64's `native` is told apart per machine by the
        // host features it is compiled with, which are hashed here.
        let effective_id = {
            let mut h = Sha256::new();
            h.update(kernel.id().as_bytes());
            if let Some(cpu) = &self.target_cpu {
                h.update(cpu.as_bytes());
            }
            for feature in &self.target_features {
                h.update(feature.as_bytes());
            }
            if let Some(ptx_version) = self.ptx_version {
                h.update(ptx_version.to_le_bytes());
            }
            h.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let kernel_file_name = format!("{}_{}", kernel.name(), effective_id);
        // Each backend and target in a folder of its own (`cuda/sm_89/`), so one target's
        // kernels can be found, cleared or packaged without the others.
        let dir = self.cache_dir.join(self.target_dir());
        create_dir_all(&dir)?;
        let kernel_file = dir.join(&kernel_file_name).with_extension("rs");
        let binary_extension = self.binary_extension();
        let output_file = dir
            .join(kernel_file_name.clone())
            .with_extension(binary_extension);
        // The generated assembly, kept next to the binary for snapshot tests
        // (see `teeny_test::read_compiled_asm`). For RISC-V the binary is a linked
        // shared library, so it is the only readable form of the kernel's code.
        let asm_file = output_file.with_extension("s");
        // Only the artifacts actually requested gate the cache: asking for assembly alone
        // must not recompile just because no object was ever produced, and vice versa.
        let requires_compilation = || {
            options.force
                || (options.emit_bin && !output_file.exists())
                || (options.emit_asm && !asm_file.exists())
        };

        if requires_compilation() {
            let teenyc_path = self.teenyc.resolve()?;

            // Two callers compiling the *same* kernel hash concurrently (e.g. under `cargo
            // test`'s default parallelism) must not both write `kernel_file`/invoke `teenyc`
            // at once -- that races on the shared source path and can corrupt the output.
            // A lock file scoped to this exact hash serializes only that collision: unrelated
            // hashes use different lock files and keep compiling fully in parallel. The lock
            // file itself is intentionally never deleted -- unlinking it here would race a
            // concurrent locker into flock'ing a since-replaced inode, defeating the lock.
            let lock_path = dir.join(format!("{kernel_file_name}.lock"));
            let mut lock = fd_lock::RwLock::new(File::create(&lock_path)?);
            let _guard = lock.write()?;

            // Double-check after acquiring the lock: if another process compiled (and
            // released the lock for) this exact hash while we were waiting, reuse its
            // output rather than redundantly recompiling. This -- not just avoiding the
            // corrupted-write symptom -- is the actual point of taking the lock.
            if requires_compilation() {
                let mut file = File::create(&kernel_file)?;

                info!("Writing kernel code to file");
                file.write_all(teeny_triton::triton_lang::TRITON.as_bytes())?;
                file.write_all(kernel.source().as_bytes())?;

                // Compile to a unique per-process temp path and atomically rename it into
                // place afterwards (POSIX `rename` is atomic within the same directory), so
                // any reader of `output_file` never observes a partial write.
                let tmp_output_file = dir.join(format!(
                    "{kernel_file_name}.{binary_extension}.tmp.{}",
                    std::process::id()
                ));
                let tmp_asm_file =
                    dir.join(format!("{kernel_file_name}.s.tmp.{}", std::process::id()));

                // Ask `teenyc` only for the requested artifacts -- emitting an object the
                // caller does not want costs a full codegen (and, on RISC-V, link) pass.
                let mut emit = Vec::new();
                if options.emit_bin {
                    emit.push(format!("obj={}", tmp_output_file.display()));
                }
                if options.emit_asm {
                    emit.push(format!("asm={}", tmp_asm_file.display()));
                }

                let mut cmd = Command::new(&teenyc_path);
                cmd.arg(&kernel_file)
                    .arg("-Copt-level=3")
                    .arg("-Zcodegen-backend=mlir")
                    .arg(format!("--emit={}", emit.join(",")))
                    .arg(format!("--target={}", self.target_triple))
                    .arg("--crate-type=lib")
                    .arg("-C")
                    .arg("overflow-checks=off")
                    // Kernels are `no_core` and never unwind. The CUDA and RISC-V target specs
                    // abort on panic already; `x86_64-unknown-linux-gnu` unwinds by default,
                    // which would need lang items a kernel crate doesn't have.
                    .arg("-Cpanic=abort")
                    .arg("--frontend=triton")
                    .current_dir(&dir)
                    // `-Zcodegen-backend` is an unstable flag; `teenyc` is distributed on the
                    // "stable" channel (real version numbers, normal feature-gating), so without
                    // this it refuses with "the option `Z` is only accepted on the nightly
                    // compiler". `RUSTC_BOOTSTRAP=1` is the standard, narrowly-scoped way to permit
                    // specific unstable flags against a stable-channel compiler (the same mechanism
                    // rustc's own bootstrap, bindgen, and miri's installer rely on) without needing
                    // to distribute `teenyc` itself as a nightly build.
                    .env("RUSTC_BOOTSTRAP", "1");
                if let Some(cpu) = &self.target_cpu {
                    cmd.arg(format!("-Ctarget-cpu={cpu}"));
                }
                if !self.target_features.is_empty() {
                    let features: Vec<String> = self
                        .target_features
                        .iter()
                        .map(|f| format!("+{f}"))
                        .collect();
                    cmd.arg(format!("-Ctarget-feature={}", features.join(",")));
                    // `cfg(target_feature)` has only the features rustc knows, which leaves out
                    // vendor extensions such as SpacemiT's IME. A kernel picks its code for
                    // one with `cfg(kernel_feature = "...")`.
                    for feature in &self.target_features {
                        cmd.arg(format!("--cfg=kernel_feature=\"{feature}\""));
                    }
                }
                if let Some(ptx_version) = self.ptx_version {
                    cmd.env("TEENYC_PTX_VERSION", ptx_version.to_string());
                }
                if let Some(log_level) = self.log_level {
                    cmd.env("RUSTC_LOG", format!("{TEENYC_MLIR_LOG_TARGET}={log_level}"));
                }
                let output = cmd.output()?;

                // `teenyc`'s own tracing subscriber writes to its stderr; relay it through this
                // process's tracing rather than printing directly, so it's filterable/routable like
                // any other event here. Only worth the string conversion when logging was requested.
                if self.log_level.is_some() {
                    for line in String::from_utf8_lossy(&output.stderr).lines() {
                        tracing::debug!(target: "teeny_compiler::llvm::teenyc", "{line}");
                    }
                }

                if !output.status.success() {
                    let _ = std::fs::remove_file(&tmp_output_file);
                    let _ = std::fs::remove_file(&tmp_asm_file);
                    let _ = std::fs::remove_file(tmp_output_file.with_extension("mlir"));
                    let _ = std::fs::remove_file(tmp_asm_file.with_extension("mlir"));
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    anyhow::bail!("rustc exited with status {}\n{}", output.status, stderr);
                }

                // `teenyc` also writes a `.mlir` sidecar next to the object file (the
                // pre-Triton MLIR source, useful for pipeline debugging via `debug = true`
                // above -- not read by the `*_asm` snapshot tests, which assert on the
                // generated assembly instead, since that's the part that's actually
                // target-specific) -- derived from whichever output path `teenyc` was given, so
                // it needs the same temp-then-rename treatment. It may not exist for every
                // invocation, hence the existence check rather than treating a missing file as
                // an error.
                let tmp_mlir_file = if options.emit_bin {
                    tmp_output_file.with_extension("mlir")
                } else {
                    tmp_asm_file.with_extension("mlir")
                };
                if tmp_mlir_file.exists() {
                    std::fs::rename(&tmp_mlir_file, output_file.with_extension("mlir"))?;
                }

                // Rename the assembly before the object: `requires_compilation`
                // treats a missing `.s` as uncached, so a reader never sees an
                // object whose assembly is still being moved into place.
                if options.emit_asm {
                    std::fs::rename(&tmp_asm_file, &asm_file)?;
                }
                if options.emit_bin {
                    std::fs::rename(&tmp_output_file, &output_file)?;
                }
            }
        }

        // The object is what callers load and launch; when it wasn't requested, the assembly is
        // the only artifact there is. Both share a stem, so either lets a caller derive the
        // other by extension (see `teeny_test::read_compiled_asm`).
        let artifact = if options.emit_bin {
            &output_file
        } else {
            &asm_file
        };
        Ok(artifact.to_string_lossy().to_string())
    }
}
