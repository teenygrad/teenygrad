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

//! FunctionGemma end to end against PyTorch (FP64): the prompt as one step, then
//! greedy decoding one token per step over the KV cache. Every step's logits are
//! compared, and the greedy tokens must match exactly.
//!
//! Needs the model (`GEMMA_MODEL_DIR`, the Hugging Face snapshot folder) and fixtures
//! from `tests/fixtures/functiongemma/gen_reference.py` (`GEMMA_FIXTURES`); ignored by default.

use std::path::PathBuf;
use std::sync::Arc;

use teeny_llm::models::decoder::runner::{CompiledStep, Session, Weights, argmax};
use teeny_llm::models::functiongemma::GemmaConfig;
use teeny_runtime as runtime;

fn ids(path: &PathBuf) -> Vec<u32> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect()
}

fn f32s(path: &PathBuf) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Max |got - want| over the logits, and over their range for scale.
fn diff(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "logits length");
    let mut max = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "non-finite logit at {i}");
        max = max.max((g - w).abs());
    }
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    (max, scale)
}

/// The prompt `gen_reference.py` renders, built in Rust with the model's own chat
/// template and tokenizer, must give the same token ids.
#[test]
#[ignore = "needs GEMMA_MODEL_DIR and GEMMA_FIXTURES (gated model, fixtures not committed)"]
fn test_chat_template_matches_transformers() -> anyhow::Result<()> {
    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let fix = PathBuf::from(std::env::var("GEMMA_FIXTURES").expect("set GEMMA_FIXTURES"));
    let chat = teeny_llm::models::functiongemma::chat::Chat::load(&model_dir)?;
    let messages =
        serde_json::json!([{"role": "user", "content": "What is the weather in Paris?"}]);
    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]);
    let got = chat.prompt(&messages, &tools)?;
    let want = ids(&fix.join("prompt_ids.txt"));
    if got != want {
        println!("rendered: {:?}", chat.render(&messages, &tools)?);
    }
    assert_eq!(got, want, "prompt token ids differ from transformers'");

    let text = chat.decode(&ids(&fix.join("generated_ids.txt")))?;
    let calls = teeny_llm::models::functiongemma::chat::parse_calls(&text)?;
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].args, serde_json::json!({"city": "Paris"}));
    Ok(())
}

#[test]
#[ignore = "needs GEMMA_MODEL_DIR and GEMMA_FIXTURES (gated model, fixtures not committed)"]
fn test_functiongemma_matches_pytorch() -> anyhow::Result<()> {
    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let fix = PathBuf::from(std::env::var("GEMMA_FIXTURES").expect("set GEMMA_FIXTURES"));
    let steps: usize = std::env::var("GEMMA_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let spec = Arc::new(GemmaConfig::load(&model_dir.join("config.json"))?.decoder());
    let weights = Weights::load(&model_dir.join("model.safetensors"))?;
    let prompt = ids(&fix.join("prompt_ids.txt"));
    let want_ids = ids(&fix.join("generated_ids.txt"));
    let steps = steps.min(want_ids.len());

    let device = runtime::open()?;
    let capacity = (prompt.len() + want_ids.len()).next_multiple_of(64);
    let mut session = Session::new(spec.clone(), capacity);
    let mut prefill = CompiledStep::new(
        &device,
        &spec,
        &weights,
        prompt.len(),
        capacity,
        &session.past(),
    )?;
    let mut decode = CompiledStep::new(&device, &spec, &weights, 1, capacity, &session.past())?;

    let mut worst = 0.0f32;
    let mut logits = session.step(&device, &mut prefill, &prompt)?;
    for (i, &want_id) in want_ids.iter().enumerate().take(steps) {
        let want = f32s(&fix.join(format!("logits_{i}.bin")));
        let (d, scale) = diff(&logits, &want);
        let tok = argmax(&logits);
        println!(
            "step {i}: max |{} - torch| = {d:e} (max |logit| {scale:.2}), token {tok} (torch {})",
            runtime::BACKEND_NAME,
            want_id
        );
        worst = worst.max(d);
        assert_eq!(tok, want_id, "step {i}: greedy token differs");
        assert!(d < 1e-2, "step {i}: logits off by {d:e}");
        if i + 1 < steps {
            logits = session.step(&device, &mut decode, &[tok])?;
        }
    }
    println!("worst logit difference over {steps} steps: {worst:e}");
    Ok(())
}

/// A cache cut back to the prefix a new prompt shares gives the same logits as a fresh one:
/// the rows past the prefix are rewritten, and none of the old ones is read.
#[test]
#[ignore = "needs GEMMA_MODEL_DIR and GEMMA_FIXTURES (gated model, fixtures not committed)"]
fn test_functiongemma_reuses_a_truncated_prefix() -> anyhow::Result<()> {
    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let fix = PathBuf::from(std::env::var("GEMMA_FIXTURES").expect("set GEMMA_FIXTURES"));
    let spec = Arc::new(GemmaConfig::load(&model_dir.join("config.json"))?.decoder());
    let weights = Weights::load(&model_dir.join("model.safetensors"))?;
    let first = ids(&fix.join("prompt_ids.txt"));
    // The same start, then other tokens, and fewer of them.
    let shared = first.len() / 2;
    let mut second = first[..shared].to_vec();
    second.extend(first[shared..].iter().rev().skip(3));

    let device = runtime::open()?;
    let capacity = first.len().next_multiple_of(64);
    let mut session = Session::new(spec.clone(), capacity);
    let mut chunk = CompiledStep::new(&device, &spec, &weights, 8, capacity, &session.past())?;
    let mut one = CompiledStep::new(&device, &spec, &weights, 1, capacity, &session.past())?;

    let fresh = session.feed(&device, &mut chunk, &mut one, &second)?;
    session.cache.clear();
    session.feed(&device, &mut chunk, &mut one, &first)?;
    assert!(session.cache.shared(&second) >= shared);
    let reused = session.feed(&device, &mut chunk, &mut one, &second)?;
    let (d, scale) = diff(&reused, &fresh);
    println!("reused against fresh: {d:e} (max |logit| {scale:.2})");
    assert_eq!(argmax(&reused), argmax(&fresh));
    // The two split the prompt into steps differently, so they round differently.
    assert!(d < 1e-2, "logits off by {d:e}");
    Ok(())
}

/// FunctionGemma through the factory and the chat API: loaded with `Model::load`, its chat
/// handle validated against and asked about the weather with one tool offered, it must call that tool
/// for the city. A second turn with the tool's result must reuse the cached prompt.
#[tokio::test]
#[ignore = "needs GEMMA_MODEL_DIR (gated model)"]
async fn test_functiongemma_serves_chat_with_tool_calls() -> anyhow::Result<()> {
    use teeny_llm::chat::{
        AssistantMessage, ChatFinishReason, ChatModel, ChatRequest, Message, Tool, ToolKind,
        collect, validate,
    };
    use teeny_llm::models::{LoadOptions, Model};

    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let options = LoadOptions::default()
        .with_model_dir(model_dir)
        .with_context_length(512)
        .with_progress(|s| eprintln!("  [{s}]"));
    let loaded =
        tokio::task::spawn_blocking(move || Model::FunctionGemma3.load(&options)).await??;
    assert!(loaded.parameters.is_some_and(|p| p > 200_000_000));
    let tokenizer = loaded
        .tokenizer
        .clone()
        .expect("FunctionGemma has a tokenizer");
    assert!(tokenizer.count("What is the weather in Paris?")? > 0);
    let chat: Arc<dyn ChatModel> = loaded.chat.clone().expect("FunctionGemma serves chat");
    let id = Model::FunctionGemma3.tag();
    let ask = async |request: ChatRequest| {
        validate(id, &chat.capabilities(), &request)?;
        collect(id, 1, chat.chat(request).await?).await
    };

    let weather = Tool {
        name: "get_weather".into(),
        description: Some("Get current weather".into()),
        kind: ToolKind::Function {
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            })),
            strict: false,
        },
    };
    let mut request = ChatRequest {
        model: id.into(),
        messages: vec![Message::user("What is the weather in Paris?")],
        tools: vec![weather],
        max_completion_tokens: Some(64),
        include_usage: true,
        ..ChatRequest::default()
    };
    let first = ask(request.clone()).await?;
    let t = first
        .timings
        .clone()
        .expect("FunctionGemma measures its generation");
    println!(
        "first turn: {} prompt tokens at {:.1} tokens/s, first token after {:.0?}, {} tokens at \
         {:.1} tokens/s (p50 {:.1?}, p99 {:.1?})",
        t.prompt_tokens,
        t.prompt_tokens_per_second(),
        t.first_token,
        t.generated_tokens,
        t.generation_tokens_per_second(),
        t.latency_percentile(50.0).unwrap_or_default(),
        t.latency_percentile(99.0).unwrap_or_default(),
    );
    assert_eq!(t.prompt_tokens + t.cached_tokens, first.usage.prompt_tokens);
    assert_eq!(t.generated_tokens, first.usage.completion_tokens);
    assert_eq!(t.token_latencies.len() + 1, t.generated_tokens as usize);
    assert!(!t.prompt.is_zero() && t.first_token >= t.prompt, "{t:?}");
    assert!(t.generation_tokens_per_second() > 0.0, "{t:?}");
    let choice = &first.choices[0];
    assert_eq!(
        choice.finish_reason,
        ChatFinishReason::ToolCalls,
        "{choice:?}"
    );
    let call = &choice.message.tool_calls[0];
    assert_eq!(call.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&call.input)?,
        serde_json::json!({"city": "Paris"})
    );

    request.messages.push(Message::Assistant(AssistantMessage {
        tool_calls: choice.message.tool_calls.clone(),
        ..AssistantMessage::default()
    }));
    request.messages.push(Message::Tool {
        tool_call_id: call.id.clone(),
        content: r#"{"temperature_c": 18, "conditions": "sunny"}"#.into(),
    });
    let second = ask(request).await?;
    println!("second turn: {:?}", second.choices[0].message.content);
    assert!(
        second.usage.cached_prompt_tokens >= first.usage.prompt_tokens / 2,
        "the second turn should reuse the first's KV cache: {:?}",
        second.usage
    );
    let t2 = second
        .timings
        .expect("FunctionGemma measures its generation");
    assert_eq!(
        t2.cached_tokens, second.usage.cached_prompt_tokens,
        "{t2:?}"
    );
    Ok(())
}

/// FunctionGemma across the GPU and the CPU (teenygrad#474): a whole layer and another's MLP
/// pinned to the x86 CPU, the rest on CUDA, must match PyTorch as the GPU alone does.
#[cfg(all(feature = "cuda", feature = "x86"))]
#[test]
#[ignore = "needs GEMMA_MODEL_DIR and GEMMA_FIXTURES (gated model, fixtures not committed)"]
fn test_functiongemma_split_across_gpu_and_cpu_matches_pytorch() -> anyhow::Result<()> {
    use teeny_core::device::backend::Backend;
    use teeny_runtime::backends::{Cuda, X86};
    use teeny_runtime::model::Pins;
    use teeny_runtime::split::{OnDevice, SplitDevice};

    let model_dir = PathBuf::from(std::env::var("GEMMA_MODEL_DIR").expect("set GEMMA_MODEL_DIR"));
    let fix = PathBuf::from(std::env::var("GEMMA_FIXTURES").expect("set GEMMA_FIXTURES"));
    let steps: usize = std::env::var("GEMMA_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);

    let spec = Arc::new(GemmaConfig::load(&model_dir.join("config.json"))?.decoder());
    let weights = Weights::load(&model_dir.join("model.safetensors"))?;
    let prompt = ids(&fix.join("prompt_ids.txt"));
    let want_ids = ids(&fix.join("generated_ids.txt"));
    let steps = steps.min(want_ids.len());

    let gpu = runtime::open()?;
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let gpu_side = OnDevice::<Cuda>::new(&gpu, <Cuda as Backend>::default_target(&gpu)?)?;
    let cpu_side = OnDevice::<X86>::new(&cpu, <X86 as Backend>::default_target(&cpu)?)?;
    let devices: [&dyn SplitDevice<'_>; 2] = [&gpu_side, &cpu_side];
    let pins = Pins::parse("model.layers.1.*=x86, model.layers.4.mlp.*=x86")?;

    let capacity = (prompt.len() + want_ids.len()).next_multiple_of(64);
    let mut session = Session::new(spec.clone(), capacity);
    let mut prefill = CompiledStep::new_split(
        &devices,
        &spec,
        &weights,
        prompt.len(),
        capacity,
        &session.past(),
        &pins,
    )?;
    let mut decode = CompiledStep::new_split(
        &devices,
        &spec,
        &weights,
        1,
        capacity,
        &session.past(),
        &pins,
    )?;
    let split = decode.split().expect("a split step");
    println!(
        "segments {:?}, {} values passed between them per step, {} of them on the GPU",
        split.segments(),
        split.crossings(),
        split.device_crossings()
    );
    assert!(
        split.segments().iter().any(|&(d, _)| d == "x86"),
        "some ops run on the CPU: {:?}",
        split.segments()
    );
    assert!(split.crossings() >= 2, "values cross to the CPU and back");

    session.allocate(&gpu, &decode)?;
    for (l, [k, v]) in session.cache.cache().layers().iter().enumerate() {
        let want = if l == 1 { "host" } else { "cuda:0" };
        assert_eq!(
            (k.domain(), v.domain()),
            (want, want),
            "layer {l}'s KV cache"
        );
    }

    let mut worst = 0.0f32;
    let mut logits = session.step(&gpu, &mut prefill, &prompt)?;
    for (i, &want_id) in want_ids.iter().enumerate().take(steps) {
        let want = f32s(&fix.join(format!("logits_{i}.bin")));
        let (d, scale) = diff(&logits, &want);
        let tok = argmax(&logits);
        println!(
            "step {i}: max |split - torch| = {d:e} (max |logit| {scale:.2}), token {tok} (torch {want_id})"
        );
        worst = worst.max(d);
        assert_eq!(tok, want_id, "step {i}: greedy token differs");
        assert!(d < 1e-2, "step {i}: logits off by {d:e}");
        if i + 1 < steps {
            logits = session.step(&gpu, &mut decode, &[tok])?;
        }
    }
    println!("worst logit difference over {steps} steps: {worst:e}");

    // The gate keeps the split only if it beats the GPU alone; on this split, whose CPU
    // segments wait on every crossing, it is not expected to.
    let (_, kept) = CompiledStep::new_split_if_faster(
        &devices,
        &spec,
        &weights,
        1,
        capacity,
        &session.past(),
        &pins,
        5,
    )?;
    println!("decode step: {kept:?}");
    match kept {
        teeny_runtime::split::Kept::Split { split, alone } => assert!(split < alone),
        teeny_runtime::split::Kept::Alone { split, alone } => assert!(split >= alone),
    }
    Ok(())
}
