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

//! End-to-end MNIST training + evaluation demo.
//!
//! Architecture: LeNet-5 (valid-conv variant): Conv→ReLU→AvgPool ×2, then
//!               Linear(256→120)→ReLU→Linear(120→84)→ReLU→Linear(84→10).
//!               No padding, no bias; raw logits (no final softmax).
//! Loss:         cross-entropy (numerically stable log-sum-exp variant), on the host.
//! Optimiser:    AdamW with decoupled weight decay.
//!
//! Steps performed:
//!   1. Download the HuggingFace MNIST parquet files (cached in TEENY_DATA_DIR).
//!   2. Load the full train/test sets into host memory (PNG decode, one-time cost).
//!   3. Trace LeNet-5 and compile it for training with teeny-runtime's `RuntimeModel`.
//!   4. Compile the AdamW kernel.
//!   5. Initialise weights with Kaiming-uniform and upload to device.
//!   6. Train for N_EPOCHS, printing loss every 200 steps.
//!   7. Evaluate on the test set and print final accuracy.
//!
//! Runs on teeny-runtime's backend: CUDA, as teeny-vision's dev-dependencies set it.
//!
//! Environment variables:
//!   TEENYC_PATH       — (optional) path to the teenyc binary; auto-detected via a
//!                       `rustup`-linked toolchain otherwise (see `teeny_compiler::compiler::find_teenyc`)
//!   TEENY_DATA_DIR    — (optional) cache dir for MNIST parquet  [/tmp/teenygrad_cache]
//!   TEENYC_CACHE_DIR   — (optional) cache dir for compiled kernels [/tmp/teenyc_cache]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use rand::RngExt;
use teeny_core::{
    graph::{DtypeRepr, SymTensor},
    model::LoweringMode,
    nn::Layer,
};
use teeny_kernels::{graph::TritonLowering, nn::optim::adam::AdamwStep};
use teeny_runtime::model::{AdamW, AdamwProgram, RuntimeModel};
use teeny_vision::mnist::{MnistDataset, mnist_lenet5};
use tokio::io::AsyncWriteExt;

// ── Hyper-parameters ──────────────────────────────────────────────────────────

const BATCH_SIZE: usize = 64;
const N_EPOCHS: usize = 5;
const N_CLASSES: usize = 10;

/// Block size for the AdamW kernel.
const ADAMW_BLOCK_SIZE: i32 = 1024;

const LR: f32 = 1e-3;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;
const WEIGHT_DECAY: f32 = 1e-2;

// ── Entry point ───────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<()> {
    // ── 1. Download MNIST parquet files ──────────────────────────────────────
    let data_dir = PathBuf::from(
        env::var("TEENY_DATA_DIR").unwrap_or_else(|_| "/tmp/teenygrad_cache".to_string()),
    );
    download_data(&data_dir).await?;
    let train_path = data_dir.join("mnist/mnist-train.parquet");
    let test_path = data_dir.join("mnist/mnist-test.parquet");

    // ── 2. Load all data into host memory ─────────────────────────────────────
    println!("[1/8] loading MNIST (PNG decode) …");
    let train_ds = MnistDataset::open(&train_path)
        .with_context(|| format!("failed to open {}", train_path.display()))?;
    let test_ds = MnistDataset::open(&test_path)
        .with_context(|| format!("failed to open {}", test_path.display()))?;
    println!("      train: {} samples", train_ds.len());
    println!("      test : {} samples", test_ds.len());

    let train_all = train_ds.read_batch(0, train_ds.len())?;
    let test_all = test_ds.read_batch(0, test_ds.len())?;

    // Round down to the nearest complete batch.
    let n_train_batches = train_all.batch_size / BATCH_SIZE;
    let n_test_batches = test_all.batch_size / BATCH_SIZE;
    let n_train = n_train_batches * BATCH_SIZE;
    let n_test = n_test_batches * BATCH_SIZE;
    println!(
        "      using {} train / {} test samples ({} / {} batches)",
        n_train, n_test, n_train_batches, n_test_batches
    );

    // ── 3. Open the device ────────────────────────────────────────────────────
    println!("[2/8] opening the {} device …", teeny_runtime::BACKEND_NAME);
    let device = teeny_runtime::open()?;
    let target = teeny_runtime::default_target(&device)?;

    // ── 4. Trace + compile LeNet-5 ───────────────────────────────────────────
    // Training mode: `RuntimeModel` compiles backward kernels only then, and the
    // lowering keeps every op differentiable (a biased Conv2d, say, stays a
    // convolution plus a bias add rather than one fused forward-only kernel).
    println!("[3/8] tracing + compiling LeNet-5 graph …");
    let (input, graph) = SymTensor::input(DtypeRepr::F32, vec![None, Some(1), Some(28), Some(28)]);
    let logits_node = Layer::call(&mnist_lenet5::<f32>(), input).node_id;
    let graph = graph.borrow();
    println!("      graph: {} nodes", graph.nodes.len());

    let mut model = RuntimeModel::compile(
        &device,
        &graph,
        &TritonLowering::new(),
        LoweringMode::Training,
        &target,
        BATCH_SIZE,
        false,
    )?;
    let logits_node = model.graph_to_dag()[logits_node];
    println!("      compiled {} DAG nodes", model.len());

    // ── 5. Initialise weights ─────────────────────────────────────────────────
    println!("[4/8] uploading Kaiming-uniform weights …");
    let mut n_params = 0usize;
    for node in 0..model.len() {
        for slot in 0.. {
            let Some(shape) = model.param_shape(node, slot).map(<[usize]>::to_vec) else {
                break;
            };
            let data = kaiming_uniform(&shape);
            n_params += data.len();
            model.load_param_f32(node, slot, &data)?;
        }
    }
    println!("      {n_params} trainable parameters");

    // ── 6. Compile the AdamW kernel ───────────────────────────────────────────
    println!("[5/8] compiling the AdamW kernel …");
    let adamw = AdamwProgram::load(
        &teeny_runtime::compile_kernel(&AdamwStep::new(ADAMW_BLOCK_SIZE), &target, false, false)?,
        ADAMW_BLOCK_SIZE as usize,
    )?;
    let hyper = AdamW {
        lr: LR,
        beta1: BETA1,
        beta2: BETA2,
        eps: EPS,
        weight_decay: WEIGHT_DECAY,
    };
    println!("      done.");

    // ── 7. Training loop ──────────────────────────────────────────────────────
    println!("[6/8] training for {N_EPOCHS} epochs …");
    println!();

    for epoch in 0..N_EPOCHS {
        let mut epoch_loss = 0.0_f32;

        for batch_idx in 0..n_train_batches {
            let start = batch_idx * BATCH_SIZE;
            let img_slice = &train_all.images[start * 784..(start + BATCH_SIZE) * 784];
            let lbl_slice = &train_all.labels[start..start + BATCH_SIZE];

            model.zero_grad()?;

            // Forward pass, holding every activation for the backward.
            let logits = model
                .forward_train(&device, &[img_slice], &[logits_node])?
                .remove(0);

            // Cross-entropy, and its gradient with respect to the logits.
            let (batch_loss, dlogits) = cross_entropy(&logits, lbl_slice);
            epoch_loss += batch_loss;

            // Model backward: propagate gradients through the LeNet-5 layers.
            model.backward(&device, &[(logits_node, &dlogits)])?;

            // AdamW parameter update.
            model.adamw_step(&device, &adamw, &hyper)?;

            if (batch_idx + 1) % 200 == 0 || batch_idx + 1 == n_train_batches {
                println!(
                    "  epoch {}/{N_EPOCHS}  step {:>4}/{n_train_batches}  loss={batch_loss:.4}",
                    epoch + 1,
                    batch_idx + 1,
                );
            }
        }

        println!(
            "  ─── epoch {}/{N_EPOCHS} complete: avg_loss={:.4} ───",
            epoch + 1,
            epoch_loss / n_train_batches as f32,
        );
        println!();
    }

    // ── 8. Test evaluation ────────────────────────────────────────────────────
    println!("[7/8] evaluating on test set …");
    let mut total_correct = 0usize;

    for batch_idx in 0..n_test_batches {
        let start = batch_idx * BATCH_SIZE;
        let img_slice = &test_all.images[start * 784..(start + BATCH_SIZE) * 784];
        let lbl_slice = &test_all.labels[start..start + BATCH_SIZE];

        let logits = model.run(&device, &[img_slice], &[logits_node])?.remove(0);
        for (i, &label) in lbl_slice.iter().enumerate() {
            let row = &logits[i * N_CLASSES..(i + 1) * N_CLASSES];
            if argmax(row) == label as usize {
                total_correct += 1;
            }
        }
    }

    let total_test = n_test_batches * BATCH_SIZE;

    // ── 9. Results ────────────────────────────────────────────────────────────
    println!("[8/8] done.");
    println!();
    println!(
        "  Test accuracy: {total_correct}/{total_test}  ({:.2}%)",
        100.0 * total_correct as f32 / total_test as f32
    );
    println!();

    Ok(())
}

// ── Loss ──────────────────────────────────────────────────────────────────────

/// The mean cross-entropy of `logits` (`[batch, N_CLASSES]`) against `labels`, and its
/// gradient with respect to the logits: `(softmax(x) - one_hot(label)) / batch`.
fn cross_entropy(logits: &[f32], labels: &[u8]) -> (f32, Vec<f32>) {
    let batch = labels.len();
    let mut loss = 0.0_f32;
    let mut grad = vec![0.0_f32; logits.len()];
    for (i, &label) in labels.iter().enumerate() {
        let row = &logits[i * N_CLASSES..(i + 1) * N_CLASSES];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&v| (v - max).exp()).sum();
        loss += max + sum.ln() - row[label as usize];
        for (c, &v) in row.iter().enumerate() {
            let p = (v - max).exp() / sum;
            let target = if c == label as usize { 1.0 } else { 0.0 };
            grad[i * N_CLASSES + c] = (p - target) / batch as f32;
        }
    }
    (loss / batch as f32, grad)
}

// ── Weight initialisation ─────────────────────────────────────────────────────

/// Kaiming-uniform initialisation: `bound = sqrt(6 / fan_in)`, uniform in `[-bound, bound]`.
fn kaiming_uniform(shape: &[usize]) -> Vec<f32> {
    let fan_in: usize = if shape.len() >= 2 {
        shape[1..].iter().product()
    } else {
        shape[0]
    };
    let bound = (6.0_f32 / fan_in as f32).sqrt();
    let n: usize = shape.iter().product();
    let mut rng = rand::rng();
    (0..n)
        .map(|_| rng.random::<f32>() * 2.0 * bound - bound)
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// ── Download helpers ──────────────────────────────────────────────────────────

async fn download_data(cache_dir: &Path) -> Result<()> {
    const TEST_URL: &str = "https://huggingface.co/datasets/ylecun/mnist/resolve/main/mnist/test-00000-of-00001.parquet?download=true";
    const TRAIN_URL: &str = "https://huggingface.co/datasets/ylecun/mnist/resolve/main/mnist/train-00000-of-00001.parquet?download=true";

    download_if_not_exists(TEST_URL, &cache_dir.join("mnist/mnist-test.parquet")).await?;
    download_if_not_exists(TRAIN_URL, &cache_dir.join("mnist/mnist-train.parquet")).await?;
    Ok(())
}

async fn download_if_not_exists(url: &str, path: &Path) -> Result<()> {
    if path.exists() {
        return Ok(());
    }

    let mut response = reqwest::get(url).await?;
    response.error_for_status_ref()?;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("download");
    let total = response.content_length().unwrap_or(0);
    let bar = if total > 0 {
        let b = ProgressBar::new(total);
        b.set_style(
            ProgressStyle::with_template(
                "{msg} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
            )?
            .progress_chars("##-"),
        );
        b
    } else {
        let b = ProgressBar::new_spinner();
        b.set_style(ProgressStyle::with_template(
            "{msg} {spinner} {bytes} downloaded",
        )?);
        b.enable_steady_tick(std::time::Duration::from_millis(120));
        b
    };
    bar.set_message(format!("Downloading {file_name}"));

    let mut file = tokio::fs::File::create(path).await?;
    while let Some(chunk) = response.chunk().await? {
        file.write_all(&chunk).await?;
        bar.inc(chunk.len() as u64);
    }
    file.flush().await?;
    bar.finish_with_message(format!("Downloaded {file_name}"));
    Ok(())
}
