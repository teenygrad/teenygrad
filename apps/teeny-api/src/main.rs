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

//! `teeny-api`: serve teenygrad LLM inference over an OpenAI-compatible HTTP API.

use std::{net::SocketAddr, sync::Arc};

use anyhow::Context;
use axum::http::{HeaderName, HeaderValue};
use clap::Parser;
#[cfg(any(feature = "llm", feature = "piper"))]
use teeny_api::ServerEvent;
use teeny_api::{Engine, Events, ModelEngine, ServedModel};
#[cfg(feature = "audio")]
use teeny_audio::testing::{EchoSpeechModel, EchoTranscriptionModel};
#[cfg(feature = "image")]
use teeny_image::testing::EchoImageModel;
#[cfg(feature = "llm")]
use teeny_llm::{
    models::{LoadOptions, LoadedModel, Model},
    testing::{EchoChatModel, EchoCompletionModel, EchoEmbeddingModel, EchoModerationModel},
};
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Address to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: std::net::IpAddr,

    /// Port to listen on.
    #[arg(long, short, default_value_t = 8000)]
    port: u16,

    /// A model to serve, by tag (`family:size`, or the family for its default size).
    /// Repeat it to serve several. The choices are the models this build includes.
    #[cfg(feature = "llm")]
    #[arg(long = "model", short, ignore_case = true, value_parser = model_parser())]
    models: Vec<Model>,

    /// The weights folder, when serving one model. Defaults to the model's snapshot in
    /// the local Hugging Face cache.
    #[cfg(feature = "llm")]
    #[arg(long)]
    model_dir: Option<std::path::PathBuf>,

    /// The longest conversation, in tokens, each model keeps (its KV cache). Defaults to
    /// each model's own.
    #[cfg(feature = "llm")]
    #[arg(long)]
    context: Option<u32>,

    /// A browser origin allowed to call the API (`http://localhost:8080`, teeny-webapp's
    /// default). Repeat it for several. Without it, any origin may: the API takes no
    /// credentials, so cross-origin calls can do nothing a direct one couldn't.
    #[arg(long = "allow-origin", value_name = "ORIGIN")]
    allow_origins: Vec<String>,

    /// Also serve the echo models of the APIs this build includes, for trying them without
    /// weights: `teeny-echo` for chat, which echoes the last user message,
    /// `teeny-echo-complete` for text completions, which repeats the prompt,
    /// `teeny-echo-embed` for embeddings, `teeny-echo-moderate` for moderations, which
    /// flags the categories a text names as `flag:<category>` (with `llm`);
    /// `teeny-echo-transcribe` for transcriptions, which describes the recording, and
    /// `teeny-echo-speak` for speech, which beeps once a word (with `audio`);
    /// `teeny-echo-image` for images, which paints the prompt as a colour (with `image`).
    #[arg(long)]
    echo: bool,

    /// A Piper voice to speak in, by name (`ru_RU-irina-medium`): `<name>.safetensors` and
    /// `<name>.json` in `--piper-dir`, converted from Piper's ONNX. Repeat it for several;
    /// the first is the default. They are served as the speech model `piper`.
    #[cfg(feature = "piper")]
    #[arg(long = "piper-voice", value_name = "NAME")]
    piper_voices: Vec<String>,

    /// The folder of converted Piper voices.
    #[cfg(feature = "piper")]
    #[arg(long, default_value = "models/piper")]
    piper_dir: std::path::PathBuf,

    /// A Vosk TTS model to serve as the speech model `vosk` (`vosk-model-tts-ru-0.9-multi`),
    /// converted by `vosk-convert.py` into `--vosk-dir`. Its speakers are the voices
    /// `ru_RU-vosk-0` .. `ru_RU-vosk-4`.
    #[cfg(feature = "vosk")]
    #[arg(long, value_name = "NAME")]
    vosk_model: Option<String>,

    /// The folder of converted Vosk models.
    #[cfg(feature = "vosk")]
    #[arg(long, default_value = "models/vosk")]
    vosk_dir: std::path::PathBuf,

    /// The default Vosk speaker (3 and 4 are male, 0 to 2 female).
    #[cfg(feature = "vosk")]
    #[arg(long, default_value_t = 4)]
    vosk_speaker: usize,

    /// espeak-ng's data folder (Piper ships one); defaults to `<piper-dir>/espeak-ng-data`
    /// if it exists, else libespeak-ng's own.
    #[cfg(feature = "piper")]
    #[arg(long)]
    espeak_data: Option<std::path::PathBuf>,
}

/// Compiles the Vosk model `args` names on a blocking thread and adds it to `engine` as the
/// speech model `vosk`.
#[cfg(feature = "vosk")]
async fn load_vosk(args: &Args, engine: &ModelEngine, events: &Events) -> anyhow::Result<()> {
    use teeny_audio::speech::vosk::{VoskLimits, VoskSpeech};
    let Some(name) = args.vosk_model.clone() else {
        return Ok(());
    };
    let dir = args.vosk_dir.clone();
    let speaker = args.vosk_speaker;
    tracing::info!(model = %name, dir = %dir.display(), "loading vosk");
    events.publish(ServerEvent::ModelLoading {
        model: VoskSpeech::MODEL_ID.to_owned(),
        detail: format!("compiling {name}"),
    });
    let loaded = tokio::task::spawn_blocking(move || {
        VoskSpeech::load(dir, name, VoskLimits::default(), speaker)
    })
    .await
    .context("the vosk loading thread panicked")
    .and_then(|r| r.context("loading the vosk model"));
    let speech = match loaded {
        Ok(s) => s,
        Err(e) => {
            events.publish(ServerEvent::ModelFailed {
                model: VoskSpeech::MODEL_ID.to_owned(),
                error: format!("{e:#}"),
            });
            return Err(e);
        }
    };
    let served = ServedModel::from_speech(Arc::new(speech));
    let info = served.info.clone();
    engine.add(served)?;
    tracing::info!("vosk loaded");
    events.publish(ServerEvent::ModelAdded { model: info.into() });
    Ok(())
}

/// Compiles the Piper voices `args` names on a blocking thread and adds them to `engine`
/// as the speech model `piper`. The server is already listening.
#[cfg(feature = "piper")]
async fn load_piper(args: &Args, engine: &ModelEngine, events: &Events) -> anyhow::Result<()> {
    use teeny_audio::speech::piper::{EspeakNg, Limits, PiperSpeech};
    if args.piper_voices.is_empty() {
        return Ok(());
    }
    let dir = args.piper_dir.clone();
    let names = args.piper_voices.clone();
    let espeak = args.espeak_data.clone().or_else(|| {
        let d = dir.join("espeak-ng-data");
        d.is_dir().then_some(d)
    });
    tracing::info!(voices = ?names, dir = %dir.display(), "loading piper");
    events.publish(ServerEvent::ModelLoading {
        model: PiperSpeech::MODEL_ID.to_owned(),
        detail: format!("compiling {}", names.join(", ")),
    });
    let loaded = tokio::task::spawn_blocking(move || {
        let phonemizer = EspeakNg::new(espeak.as_deref())?;
        PiperSpeech::load(dir, names, Limits::default(), Arc::new(phonemizer))
    })
    .await
    .context("the piper loading thread panicked")
    .and_then(|r| r.context("loading the piper voices"));
    let speech = match loaded {
        Ok(s) => s,
        Err(e) => {
            events.publish(ServerEvent::ModelFailed {
                model: PiperSpeech::MODEL_ID.to_owned(),
                error: format!("{e:#}"),
            });
            return Err(e);
        }
    };
    let served = ServedModel::from_speech(Arc::new(speech));
    let info = served.info.clone();
    engine.add(served)?;
    tracing::info!("piper loaded");
    events.publish(ServerEvent::ModelAdded { model: info.into() });
    Ok(())
}

#[cfg(feature = "llm")]
fn model_parser() -> impl clap::builder::TypedValueParser<Value = Model> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(Model::tags()).try_map(|tag| tag.parse::<Model>())
}

/// Loads the models `args` names, one after another on a blocking thread (loading
/// compiles kernels), adding each to `engine` once it is ready and telling `events`
/// how it goes. The server is already listening.
#[cfg(feature = "llm")]
async fn load_models(args: &Args, engine: &ModelEngine, events: &Events) -> anyhow::Result<()> {
    for &model in &args.models {
        let progress = events.clone();
        let mut options = LoadOptions::default().with_progress(move |what| {
            tracing::info!(%model, "{what}");
            progress.publish(ServerEvent::ModelLoading {
                model: model.tag().to_owned(),
                detail: what.to_owned(),
            });
        });
        if let Some(dir) = &args.model_dir {
            options = options.with_model_dir(dir.clone());
        }
        if let Some(n) = args.context {
            options = options.with_context_length(n);
        }
        tracing::info!(%model, "loading");
        events.publish(ServerEvent::ModelLoading {
            model: model.tag().to_owned(),
            detail: "loading".to_owned(),
        });
        let loaded = tokio::task::spawn_blocking(move || model.load(&options))
            .await
            .context("the loading thread panicked")
            .and_then(|r| r.with_context(|| format!("loading {model}")));
        let m = match loaded {
            Ok(m) => m,
            Err(e) => {
                events.publish(ServerEvent::ModelFailed {
                    model: model.tag().to_owned(),
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };
        tracing::info!(%model, parameters = ?m.parameters, "loaded");
        let served = ServedModel::from(m);
        let info = served.info.clone();
        engine.add(served)?;
        events.publish(ServerEvent::ModelAdded { model: info.into() });
    }
    Ok(())
}

/// The echo models of every API this build includes.
fn echo_models() -> Vec<ServedModel> {
    #[allow(unused_mut)]
    let mut echo: Vec<ServedModel> = Vec::new();
    #[cfg(feature = "llm")]
    echo.extend(
        [
            LoadedModel::from_chat(Arc::new(EchoChatModel)),
            LoadedModel::from_completion(Arc::new(EchoCompletionModel)),
            LoadedModel::from_embedding(Arc::new(EchoEmbeddingModel)),
            LoadedModel::from_moderation(Arc::new(EchoModerationModel)),
        ]
        .map(ServedModel::from),
    );
    #[cfg(feature = "audio")]
    echo.extend([
        ServedModel::from_transcription(Arc::new(EchoTranscriptionModel)),
        ServedModel::from_speech(Arc::new(EchoSpeechModel)),
    ]);
    #[cfg(feature = "image")]
    echo.extend([ServedModel::from_images(Arc::new(EchoImageModel))]);
    echo
}

/// The CORS policy `args` asks for, so browser apps on other origins (teeny-webapp) can call
/// the API. Responses expose `x-request-id`.
fn cors(args: &Args) -> anyhow::Result<CorsLayer> {
    let origins = if args.allow_origins.is_empty() {
        AllowOrigin::any()
    } else {
        let parsed: Result<Vec<HeaderValue>, _> = args
            .allow_origins
            .iter()
            .map(|o| HeaderValue::from_str(o.trim_end_matches('/')))
            .collect();
        AllowOrigin::list(
            parsed.context("--allow-origin must be an origin, like http://localhost:8080")?,
        )
    };
    Ok(CorsLayer::new()
        .allow_origin(origins)
        .allow_methods(AllowMethods::any())
        .allow_headers(AllowHeaders::any())
        .expose_headers([HeaderName::from_static("x-request-id")]))
}

/// Checks `args` names something to serve.
fn check_args(args: &Args) -> anyhow::Result<()> {
    #[cfg(feature = "llm")]
    {
        anyhow::ensure!(
            args.model_dir.is_none() || args.models.len() == 1,
            "--model-dir names one model's weights; give exactly one --model with it"
        );
        if !args.models.is_empty() {
            return Ok(());
        }
    }
    #[cfg(feature = "piper")]
    if !args.piper_voices.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "vosk")]
    if args.vosk_model.is_some() {
        return Ok(());
    }
    anyhow::ensure!(args.echo, "nothing to serve: {}", nothing_to_serve());
    Ok(())
}

/// What to pass to serve something.
fn nothing_to_serve() -> String {
    #[cfg(feature = "llm")]
    {
        let tags = Model::tags();
        if tags.is_empty() {
            "pass --echo; this build includes no models (rebuild with a model feature, e.g. \
             --features functiongemma3,cuda)"
                .to_owned()
        } else {
            format!("pass --model <tag> (one of {}) or --echo", tags.join(", "))
        }
    }
    #[cfg(not(feature = "llm"))]
    "pass --echo".to_owned()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let addr = SocketAddr::new(args.host, args.port);

    check_args(&args)?;
    let engine = Arc::new(ModelEngine::new(if args.echo {
        echo_models()
    } else {
        Vec::new()
    })?);
    let events = Events::new();

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}; is another server using the port?"))?;
    let models: Vec<String> = engine.models().into_iter().map(|m| m.id).collect();
    tracing::info!(%addr, ?models, "teeny-api listening");

    let api: Arc<dyn Engine> = engine.clone();
    let app = teeny_api::router(api, events.clone()).layer(cors(&args)?);
    let serve = axum::serve(listener, app).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("shutting down");
    });
    // The models load while the server listens, so `/v1/events` shows their progress;
    // one failing to load stops the server, as it would have before listening.
    let loading = async {
        #[cfg(feature = "piper")]
        load_piper(&args, &engine, &events).await?;
        #[cfg(feature = "vosk")]
        load_vosk(&args, &engine, &events).await?;
        #[cfg(feature = "llm")]
        load_models(&args, &engine, &events).await?;
        let _ = (&engine, &events);
        std::future::pending::<anyhow::Result<()>>().await
    };
    tokio::select! {
        served = serve => served.context("server error"),
        failed = loading => failed,
    }
}
