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

//! `teeny-bench`: benchmark a teenygrad chat model's prompt processing and generation.

use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use teeny_bench::{ApiTarget, LocalTarget, Target, Test, Workload};
use teeny_llm::testing::EchoChatModel;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Output {
    /// A markdown table, llama-bench style.
    Md,
    /// Everything, every run included.
    Json,
}

#[derive(Debug, Parser)]
#[command(version, about, args_conflicts_with_subcommands = true)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// A model to load and benchmark in this process, by tag. The choices are the models
    /// this build includes (`--features functiongemma3,cuda`).
    #[arg(long, short, ignore_case = true, value_parser = model_parser(), conflicts_with_all = ["echo", "api_url"])]
    model: Option<teeny_llm::models::Model>,

    /// The weights folder for `--model`. Defaults to its snapshot in the Hugging Face cache.
    #[arg(long, requires = "model")]
    model_dir: Option<std::path::PathBuf>,

    /// The longest conversation, in tokens, the model keeps (its KV cache).
    #[arg(long, requires = "model")]
    context: Option<u32>,

    /// Run `--model` across these devices rather than one: `cuda:0,x86`. Needs a build with
    /// `cuda` and `x86`, and `--cpu-experts` or `--placement auto`; cap the GPU with
    /// `TEENY_MEMORY=cuda:0:10GiB`. Only inkling2 splits.
    #[arg(long, requires = "model")]
    devices: Option<String>,

    /// With `--devices`: run the expert FFNs of this many layers on the CPU and the rest on
    /// the GPU, like llama.cpp's `--n-cpu-moe`.
    #[arg(long, requires = "devices", conflicts_with = "placement")]
    cpu_experts: Option<usize>,

    /// With `--devices`: `auto` places every op from timings tuned on both devices, under
    /// the GPU's `TEENY_MEMORY` limit less `--gpu-headroom`; `cpu` runs every op on the CPU
    /// through the same split path, as a reference.
    #[arg(long, requires = "devices", value_parser = ["auto", "cpu"])]
    placement: Option<String>,

    /// With `--placement auto`: write each op's tuned timings on the GPU and the CPU, and
    /// the side it was placed on, to this file as tab-separated values.
    #[arg(long, requires = "placement")]
    placement_table: Option<std::path::PathBuf>,

    /// With `--placement auto`: the GiB of the GPU's limit left for activations, inputs and
    /// buffers rather than weights and KV caches.
    #[arg(long, default_value_t = 1.5)]
    gpu_headroom: f64,

    /// Benchmark the echo chat model in this process (to try the tool; its numbers mean
    /// nothing).
    #[arg(long, conflicts_with = "api_url")]
    echo: bool,

    /// Benchmark a model a running teeny-api serves (`http://127.0.0.1:8000`).
    #[arg(long)]
    api_url: Option<String>,

    /// The model to ask teeny-api for. Defaults to the first it lists.
    #[arg(long, requires = "api_url")]
    api_model: Option<String>,

    /// Prompt processing tests: the prompt lengths, in tokens (multiples of 16 suit
    /// FunctionGemma, which runs prompts in 16-token chunks).
    #[arg(long, short, value_delimiter = ',', default_value = "64,256")]
    prompt: Vec<u32>,

    /// Generation tests: the tokens to generate.
    #[arg(long = "gen", short = 'n', value_delimiter = ',', default_value = "64")]
    generate: Vec<u32>,

    /// Measured runs per test.
    #[arg(long, short, default_value_t = 5)]
    repetitions: u32,

    /// Unmeasured runs per test first.
    #[arg(long, default_value_t = 1)]
    warmup: u32,

    /// How to report.
    #[arg(long, short, value_enum, default_value_t = Output::Md)]
    output: Output,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Measure the model's kernels on each of the device's units, into the Tune DB
    /// (`$TEENYC_CACHE_DIR/tune/<fingerprint>/kernels.jsonl`), for placement. Uses random
    /// weights, so only the model's config is read. Keys already measured are skipped.
    Tune(TuneArgs),
}

#[derive(Debug, clap::Args)]
struct TuneArgs {
    /// The model, by tag.
    #[arg(long, short, ignore_case = true, value_parser = model_parser())]
    model: teeny_llm::models::Model,

    /// The weights folder. Defaults to its snapshot in the Hugging Face cache.
    #[arg(long)]
    model_dir: Option<std::path::PathBuf>,

    /// The KV cache length the graphs are compiled for.
    #[arg(long)]
    context: Option<u32>,

    /// The prompt length to tune for, in tokens: its chunks, its remainder and decoding's
    /// single token are measured, and no other length.
    #[arg(long, short, default_value_t = 64)]
    prompt: u32,

    /// The longest one launch's timing may take, in milliseconds.
    #[arg(long, default_value_t = 2000)]
    budget_ms: u64,
}

#[cfg(not(any(feature = "functiongemma3", feature = "inkling2")))]
fn tune(_args: &TuneArgs) -> anyhow::Result<()> {
    anyhow::bail!(
        "this build has no model to tune; rebuild with e.g. --features functiongemma3,x86"
    )
}

#[cfg(any(feature = "functiongemma3", feature = "inkling2"))]
fn tune(args: &TuneArgs) -> anyhow::Result<()> {
    let model = args.model;
    let mut options = teeny_llm::models::LoadOptions::default()
        .with_progress(move |what| eprintln!("[{model}] {what}"));
    if let Some(dir) = &args.model_dir {
        options = options.with_model_dir(dir.clone());
    }
    if let Some(n) = args.context {
        options = options.with_context_length(n);
    }
    let tune = teeny_llm::models::tune::TuneOptions {
        budget: std::time::Duration::from_millis(args.budget_ms),
        ..Default::default()
    };
    let started = Instant::now();
    let report = model
        .tune(&options, args.prompt, &tune)
        .with_context(|| format!("tuning {model}"))?;
    println!(
        "tuned {} nodes ({} lines), skipped {} already measured, in {:.1?}",
        report.tuned,
        report.written,
        report.skipped,
        started.elapsed()
    );
    Ok(())
}

fn model_parser() -> impl clap::builder::TypedValueParser<Value = teeny_llm::models::Model> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(teeny_llm::models::Model::tags())
        .try_map(|tag| tag.parse::<teeny_llm::models::Model>())
}

/// The backend this build runs models on.
fn backend() -> &'static str {
    if cfg!(feature = "qemu") {
        "riscv under qemu"
    } else if cfg!(feature = "riscv") {
        "riscv"
    } else if cfg!(feature = "x86") {
        "x86"
    } else if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(all(feature = "host", target_arch = "x86_64")) {
        "x86 (host)"
    } else if cfg!(all(feature = "host", target_arch = "riscv64")) {
        "riscv (host)"
    } else {
        "no backend"
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if let Some(Command::Tune(tune_args)) = &args.command {
        return tune(tune_args);
    }
    let mut load_ms = None;
    let target: Box<dyn Target> = if let Some(url) = &args.api_url {
        Box::new(ApiTarget::connect(url, args.api_model.as_deref()).await?)
    } else if let Some(model) = args.model {
        let mut options = teeny_llm::models::LoadOptions::default()
            .with_progress(move |what| eprintln!("[{model}] {what}"));
        if let Some(dir) = &args.model_dir {
            options = options.with_model_dir(dir.clone());
        }
        if let Some(n) = args.context {
            options = options.with_context_length(n);
        }
        if let Some(devices) = &args.devices {
            use teeny_llm::models::{SplitOptions, SplitPlacement};
            let placement = match (args.cpu_experts, args.placement.as_deref()) {
                (Some(n), _) => SplitPlacement::CpuExperts(n),
                (None, Some("cpu")) => SplitPlacement::AllOnCpu,
                (None, Some(_)) => SplitPlacement::Auto {
                    headroom: (args.gpu_headroom * (1u64 << 30) as f64) as u64,
                    table: args.placement_table.clone(),
                },
                (None, None) => {
                    anyhow::bail!("--devices needs --cpu-experts <n> or --placement auto")
                }
            };
            options = options.with_split(SplitOptions {
                devices: devices.clone(),
                placement,
            });
        }
        let started = Instant::now();
        let loaded = tokio::task::spawn_blocking(move || model.load(&options))
            .await
            .context("the loading thread panicked")?
            .with_context(|| format!("loading {model}"))?;
        load_ms = Some(started.elapsed().as_secs_f64() * 1e3);
        let chat = loaded
            .chat
            .with_context(|| format!("{model} serves no chat API"))?;
        let label = match &args.devices {
            Some(devices) => format!("in-process, across {devices}"),
            None => format!("in-process, {}", backend()),
        };
        Box::new(LocalTarget::new(chat, &label))
    } else if args.echo {
        Box::new(LocalTarget::new(Arc::new(EchoChatModel), "in-process"))
    } else {
        anyhow::bail!(
            "nothing to benchmark: pass --model <tag> (this build has: {}), --echo, or --api-url",
            match teeny_llm::models::Model::tags() {
                tags if tags.is_empty() =>
                    "none; rebuild with e.g. --features functiongemma3,cuda".to_owned(),
                tags => tags.join(", "),
            }
        );
    };

    let tests = args
        .prompt
        .iter()
        .map(|&n| Test::Prompt(n))
        .chain(args.generate.iter().map(|&n| Test::Generation(n)))
        .collect();
    let workload = Workload {
        tests,
        repetitions: args.repetitions,
        warmup: args.warmup,
    };
    let report = teeny_bench::run(target.as_ref(), &workload, load_ms, |what| {
        eprintln!("{what}")
    })
    .await?;
    match args.output {
        Output::Md => print!("{}", report.markdown()),
        Output::Json => println!("{}", serde_json::to_string_pretty(&report)?),
    }
    Ok(())
}
