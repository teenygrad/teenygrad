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

//! Any model this build includes, in the terminal, on whichever backend the build selects
//! (CUDA, or RISC-V on a board), in one of two modes:
//!
//! ```text
//! cargo run --release -p teeny-llm --example chat -- [--model functiongemma3] [--tools tools.json]
//! cargo run --release -p teeny-llm --example chat -- --mode tool \
//!     --prompt "What is the weather in Paris?"
//! cargo run --release -p teeny-llm --no-default-features --features inkling2,riscv \
//!     --example chat -- --model inkling2 --model-dir <checkpoint> --effort none
//! ```
//!
//! `--model` picks the model by tag, `family:size` or the family alone for its default size
//! (`functiongemma3` for `functiongemma3:270m`, `inkling2` for `inkling2:mini`); it defaults
//! to the first model the build includes. The weights come from the local Hugging Face cache
//! unless `--model-dir` names a folder; built with the `download` feature, a model that is
//! not cached is downloaded (`--offline` stops that). A model whose checkpoint needs
//! converting, like Inkling-2, is converted once and cached in `~/.cache/teeny`
//! (`$TEENY_CACHE`); `--prepare-only` does just that and prints the folder, with no device,
//! so a host can prepare a board's weights. The model is loaded with [`Model::load`] and driven
//! through [`ChatModel`], as `teeny-api` serves it, so every model chats the same way.
//!
//! **`chat`** (the default) is an interactive conversation in the terminal. Type a request.
//! For a model that calls tools, when it calls a demo tool the chat runs it: `get_weather`
//! asks Open-Meteo (needs `curl` and internet), `set_timer` counts down and says when it is
//! done, and `send_message` appends to `~/functiongemma-outbox.txt`. For any other tool, or
//! with `--manual-tools`, you play the tool: type its result (JSON, or plain text) and the
//! model answers from it; an empty line skips the call. Commands: `/reset` clears the
//! conversation, `/quit` exits. Each turn sends the whole conversation, and the model keeps
//! every cached token that still matches, so a turn only processes what is new.
//!
//! **`tool`** answers one `--prompt` and prints the function calls the model chooses,
//! without running them. **`--prompt` in chat mode** answers that one request and exits.
//!
//! `--tools` is a JSON list of OpenAI-style function declarations (default: the demo tools
//! above), for models that call tools. `--effort` sets how hard a reasoning model thinks.
//!
//! **Ahead-of-time builds.** `--device` (with `--options`, `--cache-dir` and `--force`, as
//! teeny-cli's `AotArgs` define them) compiles every kernel of the step graphs into the cache
//! and exits, without loading the weights or the tokenizer. This is what `cargo teeny package`
//! runs on the host to give a board without `teenyc` its kernels. FunctionGemma supports it
//! so far:
//!
//! ```text
//! cargo teeny package --target spacemit-k3 -p teeny-llm --example chat \
//!     --no-default-features --features functiongemma3,riscv --dest dist/functiongemma-k3
//! ```
//!
//! The kernels take the token count and the context length at launch, so one build serves
//! any `--context`.
//!
//! Decoding is greedy.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use futures::StreamExt;
use serde_json::{Value, json};
use teeny_llm::chat::{
    AssistantMessage, Capabilities, ChatEvent, ChatModel, ChatRequest, ChatUsage, Message,
    ReasoningEffort, Tool, ToolCall, ToolCallKind, ToolKind,
};
use teeny_llm::models::{Download, LoadOptions, Model};
use teeny_llm::timings::Timings;

/// `--model`'s parser: the tags of the models in this build, as [`Model`]s.
fn model_parser() -> impl clap::builder::TypedValueParser<Value = Model> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(Model::tags()).try_map(|tag| tag.parse::<Model>())
}

/// What the example does with the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Mode {
    /// A conversation in the terminal that runs the demo tools.
    Chat,
    /// One request: print the function calls the model chooses.
    Tool,
}

/// How hard a reasoning model thinks before it answers (`--effort`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
}

impl From<Effort> for ReasoningEffort {
    fn from(e: Effort) -> Self {
        match e {
            Effort::None => ReasoningEffort::None,
            Effort::Minimal => ReasoningEffort::Minimal,
            Effort::Low => ReasoningEffort::Low,
            Effort::Medium => ReasoningEffort::Medium,
            Effort::High => ReasoningEffort::High,
        }
    }
}

#[derive(Parser)]
struct Args {
    /// The model to run, by tag (`family:size`, or the family for its default size); the
    /// choices are the models this build includes. Defaults to the first of them.
    #[arg(long, ignore_case = true, value_parser = model_parser())]
    model: Option<Model>,
    /// The model's weights folder. Defaults to the model's snapshot in the local Hugging
    /// Face cache. A checkpoint that needs converting is converted once and cached.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Never download weights, even in a build with the `download` feature.
    #[arg(long)]
    offline: bool,
    /// `chat` for a conversation, `tool` for a single request's function calls.
    #[arg(long, value_enum, default_value_t = Mode::Chat)]
    mode: Mode,
    /// The request. Required in `tool` mode; in `chat` mode, answer it and exit.
    #[arg(long, required_if_eq("mode", "tool"))]
    prompt: Option<String>,
    /// A JSON file with the tool declarations (OpenAI style), for models that call tools.
    /// Defaults to a few demo tools: weather, timer, messaging.
    #[arg(long)]
    tools: Option<PathBuf>,
    /// In `chat` mode, type each tool's result yourself rather than running the demo
    /// tools for real.
    #[arg(long)]
    manual_tools: bool,
    /// An optional system prompt.
    #[arg(long)]
    system: Option<String>,
    /// How hard a reasoning model thinks before it answers.
    #[arg(long, value_enum)]
    effort: Option<Effort>,
    /// Conversation length limit in tokens (the KV cache size). Defaults to the model's
    /// own (1024 for both models so far).
    #[arg(long)]
    context: Option<u32>,
    /// Most tokens per reply. Without it a reply runs until the model ends it, or the
    /// context is full.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Load the model, compile its kernels and exit, with the target and cache folder
    /// from `TEENYC_CAPABILITY` and `TEENYC_CACHE_DIR`. `--device` does the same for an
    /// ahead-of-time build without loading the weights.
    #[arg(long)]
    compile_only: bool,
    /// Find, download (with the `download` feature) and convert the model's weights, and
    /// exit. Prints the folder ready to load on stdout's first line, then the files in it
    /// that loading reads, one per line. Needs no device, so a host can prepare a board's
    /// weights: `cargo teeny package --model` copies those files into the package's `data/`.
    #[arg(long, conflicts_with_all = ["compile_only", "prompt"])]
    prepare_only: bool,
    #[command(flatten)]
    aot: Aot,
}

/// The ahead-of-time compile flags `cargo teeny aot` and `cargo teeny package` pass
/// (teeny-cli's `AotArgs`). With `--device`, the example compiles its kernels and exits.
#[derive(clap::Args)]
struct Aot {
    /// Compile every kernel for this backend into the cache and exit, without loading the
    /// weights. It must be the backend this build is for (`cuda`, `riscv` or `x86`).
    #[arg(long)]
    device: Option<String>,
    /// Compiler options as `key=value` pairs; `capability=<name>` picks the target (for
    /// example `capability=spacemit-k3`, `capability=sm_90`, `capability=x86-64-v3`), and
    /// `units=<capability>,...` adds the capabilities of a CPU's core groups, whose kernels are
    /// compiled into the same cache (`units=spacemit-k3-x100,spacemit-k3-a100`).
    /// `plans=<dir>` names a kernel cache holding a board's plans (`cargo teeny tune`): the
    /// groups' kernels are then only those the plans place.
    #[arg(long, requires = "device")]
    options: Option<String>,
    /// Where to write the compiled kernels (default: `TEENYC_CACHE_DIR`).
    #[arg(long, requires = "device")]
    cache_dir: Option<PathBuf>,
    /// Recompile kernels that are already cached.
    #[arg(long, requires = "device")]
    force: bool,
}

/// The ahead-of-time build of `--device`: compiles the model's step kernels for each of
/// `--options`' capabilities into `--cache-dir`, loading only the model config. teeny-runtime
/// parses the options and runs the passes, as it does for every binary cargo-teeny packages.
fn aot(args: &Args, model: Model, device: &str) -> anyhow::Result<()> {
    #[cfg(any(feature = "functiongemma3", feature = "inkling2"))]
    {
        // SAFETY: `main` calls this before anything starts another thread.
        let built = unsafe {
            teeny_runtime::aot::build(
                device,
                args.aot.options.as_deref(),
                args.aot.cache_dir.as_deref(),
                |_| precompile(args, model, device),
            )
        }?;
        for pass in &built.passes {
            println!(
                "compiled {model} kernels for {device} ({}) in {:.1} s (context {}) into {}",
                pass.capability.as_deref().unwrap_or("default capability"),
                pass.elapsed.as_secs_f64(),
                pass.output,
                built.cache_dir.display(),
            );
            if pass.left_out > 0 {
                println!("left out {} kernels no plan places", pass.left_out);
            }
        }
        Ok(())
    }
    // A build without a model has no runtime; `precompile` says so.
    #[cfg(not(any(feature = "functiongemma3", feature = "inkling2")))]
    precompile(args, model, device).map(|_| ())
}

/// How to find, download and load the model, from the command line.
fn load_options(args: &Args) -> LoadOptions {
    let mut options = LoadOptions::default().with_progress(|what| eprintln!("  [{what}]"));
    if let Some(dir) = &args.model_dir {
        options = options.with_model_dir(dir);
    }
    if args.offline {
        options = options.with_download(Download::Never);
    }
    options
}

/// Compiles `model`'s step kernels into the cache, returning the context length they were
/// compiled at. Each model that supports ahead-of-time builds has an arm here.
fn precompile(args: &Args, model: Model, device: &str) -> anyhow::Result<u32> {
    match model {
        #[cfg(feature = "functiongemma3")]
        Model::FunctionGemma3 => {
            use teeny_llm::models::decoder::runner::CompiledStep;
            use teeny_llm::models::functiongemma::GemmaConfig;
            use teeny_llm::models::functiongemma::serve::{CHUNK, DEFAULT_CONTEXT};
            use teeny_runtime as runtime;

            anyhow::ensure!(
                device == runtime::BACKEND_NAME,
                "--device {device}: this build compiles for {}; rebuild with the `{device}` \
                 feature",
                runtime::BACKEND_NAME
            );
            let context = args.context.unwrap_or(DEFAULT_CONTEXT);
            let model_dir = model.prepare(&load_options(args))?;
            let spec = GemmaConfig::load(&model_dir.join("config.json"))?.decoder();
            let device = runtime::open()?;
            for tokens in [CHUNK, 1] {
                CompiledStep::precompile(&device, &spec, tokens, context as usize, args.aot.force)?;
            }
            Ok(context)
        }
        #[cfg(feature = "inkling2")]
        Model::Inkling2Mini => {
            use teeny_llm::models::inkling2::serve::DEFAULT_CONTEXT;
            use teeny_llm::models::inkling2::{Inkling2Config, engine};
            use teeny_runtime as runtime;

            anyhow::ensure!(
                device == runtime::BACKEND_NAME,
                "--device {device}: this build compiles for {}; rebuild with the `{device}` \
                 feature",
                runtime::BACKEND_NAME
            );
            let context = args.context.unwrap_or(DEFAULT_CONTEXT);
            let model_dir = model.prepare(&load_options(args))?;
            let cfg = Inkling2Config::load(&model_dir.join("config.json"))?.text_config;
            let device = runtime::open()?;
            engine::precompile(&device, &cfg, context as usize, args.aot.force)?;
            Ok(context)
        }
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (args, device);
            anyhow::bail!(
                "--device: ahead-of-time builds aren't supported for {model} yet; on a board \
                 with teenyc, --compile-only compiles its kernels by loading it"
            )
        }
    }
}

/// One generation's measurements as one line: prompt and decode speed, and how much of
/// the context the conversation uses.
fn report(timings: &Timings, usage: &ChatUsage, context_total: u32) -> String {
    format!(
        "  [{} new prompt tokens in {:.2} s ({:.1} tokens/s); first token after {:.2} s; \
         {} tokens out at {:.1} tokens/s decode; context {}/{}]",
        timings.prompt_tokens,
        timings.prompt.as_secs_f64(),
        timings.prompt_tokens_per_second(),
        timings.first_token.as_secs_f64(),
        timings.generated_tokens,
        timings.generation_tokens_per_second(),
        usage.prompt_tokens + usage.completion_tokens,
        context_total
    )
}

/// The model's chat handle and what it will be asked.
struct Session {
    chat: Arc<dyn ChatModel>,
    capabilities: Capabilities,
    id: String,
    tools: Vec<Tool>,
    effort: Option<ReasoningEffort>,
    max_tokens: Option<u32>,
}

impl Session {
    /// Generates one reply to `messages`, streamed to stdout after `model> `, with its
    /// timings on stderr. Returns the reply: its text and any tool calls.
    async fn reply(&self, messages: &[Message]) -> anyhow::Result<AssistantMessage> {
        let request = ChatRequest {
            model: self.id.clone(),
            messages: messages.to_vec(),
            tools: self.tools.clone(),
            reasoning_effort: self.effort,
            max_completion_tokens: self.max_tokens,
            include_usage: true,
            ..ChatRequest::default()
        };
        print!("model> ");
        std::io::stdout().flush()?;
        let mut stream = self.chat.chat_checked(request).await?;
        let mut text = String::new();
        // Tool calls arrive in pieces, keyed by their index in the reply.
        let mut calls: BTreeMap<u32, ToolCall> = BTreeMap::new();
        let (mut timings, mut usage) = (Timings::default(), ChatUsage::default());
        while let Some(event) = stream.next().await {
            match event? {
                ChatEvent::Delta { delta, .. } => {
                    if let Some(piece) = delta.content {
                        print!("{piece}");
                        std::io::stdout().flush()?;
                        text.push_str(&piece);
                    }
                    for d in delta.tool_calls {
                        let call = calls.entry(d.index).or_insert_with(|| ToolCall {
                            id: String::new(),
                            name: String::new(),
                            kind: ToolCallKind::Function,
                            input: String::new(),
                        });
                        if let Some(id) = d.id {
                            call.id = id;
                        }
                        if let Some(name) = d.name {
                            call.name = name;
                        }
                        call.input.push_str(&d.input);
                    }
                }
                ChatEvent::Timings(t) => timings = t,
                ChatEvent::Usage(u) => usage = u,
                ChatEvent::Finish { .. } => {}
            }
        }
        println!();
        eprintln!(
            "{}",
            report(&timings, &usage, self.capabilities.context_length)
        );
        let tool_calls: Vec<ToolCall> = calls.into_values().collect();
        Ok(AssistantMessage {
            // A turn that calls tools is recorded as its calls alone, as the chat
            // templates render it.
            content: (tool_calls.is_empty()).then(|| text.trim().to_string()),
            tool_calls,
            ..AssistantMessage::default()
        })
    }
}

fn demo_tools() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "get_weather", "description": "Get current weather for a city",
            "parameters": {"type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"]}}},
        {"type": "function", "function": {
            "name": "set_timer", "description": "Start a countdown timer",
            "parameters": {"type": "object",
                "properties": {
                    "minutes": {"type": "integer", "description": "Length in minutes"},
                    "label": {"type": "string", "description": "What the timer is for"}},
                "required": ["minutes"]}}},
        {"type": "function", "function": {
            "name": "send_message", "description": "Send a text message to a contact",
            "parameters": {"type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Contact name"},
                    "text": {"type": "string", "description": "Message body"}},
                "required": ["to", "text"]}}}
    ])
}

/// OpenAI-style function declarations as [`Tool`]s.
fn parse_tools(decls: &Value) -> anyhow::Result<Vec<Tool>> {
    decls
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("--tools: expected a JSON list of tool declarations"))?
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let f = &t["function"];
            let name = f["name"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("--tools[{i}]: no function.name"))?;
            Ok(Tool {
                name: name.to_string(),
                description: f["description"].as_str().map(str::to_string),
                kind: ToolKind::Function {
                    parameters: f.get("parameters").cloned(),
                    strict: f["strict"].as_bool().unwrap_or(false),
                },
            })
        })
        .collect()
}

/// Runs a demo tool for real: `get_weather` asks Open-Meteo (through `curl`), `set_timer`
/// starts a countdown that prints when it ends, and `send_message` appends to
/// `~/functiongemma-outbox.txt` (there is no messaging service to send through). `None` for
/// any other tool, which the user then answers.
fn run_tool(name: &str, args: &Value) -> Option<Value> {
    let text = |key: &str| {
        args.get(key)
            .map(|v| v.as_str().map_or(v.to_string(), str::to_string))
    };
    Some(match name {
        #[cfg(feature = "functiongemma3")]
        "get_weather" => {
            use teeny_llm::models::functiongemma::tools;
            tools::weather(&text("city")?)
                .map(|r| tools::model_view(&r))
                .unwrap_or_else(|e| json!({"error": e.to_string()}))
        }
        "set_timer" => {
            let minutes: f64 = text("minutes")?.trim().parse().ok()?;
            let label = text("label").unwrap_or_else(|| "timer".into());
            let secs = (minutes * 60.0).max(0.0) as u64;
            let ends = std::time::SystemTime::now() + std::time::Duration::from_secs(secs);
            let ends = ends.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() % 86400;
            let ends = format!("{:02}:{:02} UTC", ends / 3600, ends / 60 % 60);
            let l = label.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(secs));
                println!("\n  [timer '{l}' ({minutes} min) is done]");
            });
            json!({"status": "started", "minutes": minutes, "label": label, "ends_at": ends})
        }
        "send_message" => {
            let (to, body) = (text("to")?, text("text").unwrap_or_default());
            let path = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_default()
                .join("functiongemma-outbox.txt");
            let saved = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .and_then(|mut f| writeln!(f, "to {to}: {body}"));
            match saved {
                Ok(()) => json!({"status": "sent", "to": to, "text": body}),
                Err(e) => json!({"status": "failed", "error": e.to_string()}),
            }
        }
        _ => return None,
    })
}

fn read_line(prompt: &str) -> anyhow::Result<Option<String>> {
    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim_end_matches(['\n', '\r']).to_string()))
}

/// A call's JSON arguments, or its raw text when the model wrote invalid JSON.
fn call_args(call: &ToolCall) -> Value {
    serde_json::from_str(&call.input).unwrap_or_else(|_| Value::String(call.input.clone()))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let model = match args.model.or_else(|| Model::ALL.first().copied()) {
        Some(m) => m,
        None => anyhow::bail!(
            "this build includes no models; rebuild with a model feature and a backend (for \
             example --features functiongemma3,cuda, or --no-default-features --features \
             inkling2,riscv or inkling2,x86)"
        ),
    };
    if args.prepare_only {
        let dir = model.prepare(&load_options(&args))?;
        println!("{}", dir.display());
        for file in model.weight_files(&dir)? {
            println!("{file}");
        }
        return Ok(());
    }
    if let Some(device) = &args.aot.device {
        return aot(&args, model, device);
    }

    let mut options = load_options(&args);
    if let Some(tokens) = args.context {
        options = options.with_context_length(tokens);
    }
    let t0 = Instant::now();
    let loaded = model.load(&options)?;
    let chat = loaded
        .chat
        .clone()
        .ok_or_else(|| anyhow::anyhow!("{model} does not serve chat"))?;
    let capabilities = chat.capabilities();

    // Tools and effort only go to a model that takes them; asking for them otherwise is
    // an error rather than silently ignored.
    let calls_tools = capabilities.tools.functions;
    anyhow::ensure!(
        calls_tools || (args.mode == Mode::Chat && args.tools.is_none() && !args.manual_tools),
        "{model} does not call tools, so --mode tool, --tools and --manual-tools don't apply"
    );
    anyhow::ensure!(
        capabilities.reasoning || args.effort.is_none(),
        "{model} does not take a reasoning effort, so --effort doesn't apply"
    );
    let tools = match (&args.tools, calls_tools) {
        (Some(p), _) => parse_tools(&serde_json::from_str(&std::fs::read_to_string(p)?)?)?,
        (None, true) => parse_tools(&demo_tools())?,
        (None, false) => Vec::new(),
    };

    let spec = model.spec();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    eprintln!(
        "{} ({model}, {} parameters, {}) ready in {:.1} s.{}{}",
        spec.display_name,
        loaded
            .parameters
            .map_or_else(|| "?".to_string(), |p| p.to_string()),
        spec.architecture,
        t0.elapsed().as_secs_f64(),
        if names.is_empty() {
            String::new()
        } else {
            format!(" Tools: {}.", names.join(", "))
        },
        if args.mode == Mode::Chat && args.prompt.is_none() {
            " /reset, /quit."
        } else {
            ""
        }
    );
    if args.compile_only {
        println!("kernels compiled (--compile-only)");
        return Ok(());
    }

    let session = Session {
        id: chat.info().id,
        chat,
        capabilities,
        tools,
        effort: args.effort.map(Into::into),
        max_tokens: args.max_tokens,
    };
    let base: Vec<Message> = args.system.iter().map(Message::system).collect();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        match args.mode {
            Mode::Chat => chat_loop(&session, &base, &args).await,
            Mode::Tool => {
                let mut messages = base;
                messages.push(Message::user(args.prompt.as_deref().unwrap_or_default()));
                let reply = session.reply(&messages).await?;
                for call in &reply.tool_calls {
                    println!("call: {}({})", call.name, call_args(call));
                }
                Ok(())
            }
        }
    })
}

/// The conversation of `chat` mode: interactive, or the one `--prompt`.
async fn chat_loop(session: &Session, base: &[Message], args: &Args) -> anyhow::Result<()> {
    let mut messages = base.to_vec();
    let mut one_shot = args.prompt.clone();
    loop {
        let line = match one_shot.take() {
            Some(p) => p,
            None if args.prompt.is_some() => break,
            None => match read_line("you> ")? {
                Some(l) => l,
                None => break,
            },
        };
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                messages = base.to_vec();
                eprintln!("  [conversation cleared]");
                continue;
            }
            _ => {}
        }
        messages.push(Message::user(line));
        let mut reply = session.reply(&messages).await?;

        // Function calls: run the tool (or the user plays it), then the model answers.
        let mut rounds = 0;
        loop {
            let calls = reply.tool_calls.clone();
            if calls.is_empty() || rounds == 4 {
                if calls.is_empty() {
                    messages.push(Message::Assistant(reply));
                }
                break;
            }
            rounds += 1;
            messages.push(Message::Assistant(reply));
            let mut answered = false;
            for c in &calls {
                let call = call_args(c);
                println!("  call: {}({call})", c.name);
                if let Some(result) = (!args.manual_tools)
                    .then(|| run_tool(&c.name, &call))
                    .flatten()
                {
                    println!("  {} -> {result}", c.name);
                    messages.push(Message::Tool {
                        tool_call_id: c.id.clone(),
                        content: result.to_string(),
                    });
                    answered = true;
                    continue;
                }
                let Some(result) = read_line(&format!("  {} result> ", c.name))? else {
                    return Ok(());
                };
                if result.trim().is_empty() {
                    continue;
                }
                messages.push(Message::Tool {
                    tool_call_id: c.id.clone(),
                    content: result,
                });
                answered = true;
            }
            if !answered {
                break;
            }
            reply = session.reply(&messages).await?;
        }
    }
    Ok(())
}
