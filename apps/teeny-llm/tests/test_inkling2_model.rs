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

//! Inkling-2's MoE block as a whole graph: several ops lowered together, run on the
//! device, and compared with a host reference. The per-kernel tests live in
//! `test_inkling2_kernels.rs`; this checks that they compose and that the weight
//! slots carry the checkpoint's names.

// Wherever kernels can launch: CUDA, qemu, or natively on a riscv64 host (the board) or an
// x86_64 one. `riscv` or `x86` alone on another host only compiles kernels, so these compile
// out there.
#![cfg(all(
    feature = "inkling2",
    any(
        feature = "cuda",
        feature = "qemu",
        all(riscv_backend, target_arch = "riscv64"),
        all(x86_backend, target_arch = "x86_64")
    )
))]

use std::cell::RefCell;
use std::rc::Rc;

use teeny_core::graph::{DtypeRepr, Graph, Op, SymTensor};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_llm::models::inkling2::config::Inkling2TextConfig;
use teeny_llm::models::inkling2::kernels::attention::PastLen;
use teeny_llm::models::inkling2::model::{
    LayerInputs, build_controller, build_embed, build_head, build_layer, build_message_block,
    build_moe, build_router,
};
use teeny_llm::models::inkling2::runner::{Quant, checkpoint_name, quant_of};
use teeny_llm::models::inkling2::session::message_states;
use teeny_runtime as runtime;
use teeny_runtime::model::RuntimeModel;

/// Deterministic values in `[-1, 1)`.
/// `values`, truncated to bf16: weights for a `.weight_bf16` slot, so the device's
/// packed copy and a host reference see the same numbers.
fn bf16_values(n: usize, seed: u64) -> Vec<f32> {
    values(n, seed)
        .iter()
        .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
        .collect()
}

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: output length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{what}: element {i} is {g}, expected {w} (tolerance {tol})"
        );
    }
}

/// Builds a graph from `inputs`, runs it, and loads parameters BY NAME, so a slot
/// whose scope is wrong fails the test rather than silently taking another's data.
struct GraphRun {
    first: SymTensor,
    graph: Rc<RefCell<Graph>>,
}

impl GraphRun {
    fn new(shape: &[usize]) -> Self {
        let (first, graph) =
            SymTensor::input(DtypeRepr::F32, shape.iter().map(|d| Some(*d)).collect());
        Self { first, graph }
    }

    fn input(&self, shape: &[usize]) -> SymTensor {
        let shape: Vec<Option<usize>> = shape.iter().map(|&d| Some(d)).collect();
        let node_id =
            self.graph
                .borrow_mut()
                .add_node(Op::Input, vec![], DtypeRepr::F32, shape.clone());
        SymTensor {
            node_id,
            graph: self.graph.clone(),
            dtype: DtypeRepr::F32,
            shape,
        }
    }

    /// The graph's parameter slot names, which also proves it lowers and compiles.
    fn slot_names(&self) -> Vec<String> {
        let graph: &Graph = &self.graph.borrow();
        let lowering = TritonLowering::new();
        lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .expect("lowering the graph");
        let device = runtime::open().expect("opening the device");
        let target = runtime::default_target(&device).expect("the device's target");
        let model = RuntimeModel::compile(
            &device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            self.first.shape[0].unwrap_or(1),
            false,
        )
        .expect("compiling the graph through teenyc");
        model.param_info_named().map(|(n, _, _)| n).collect()
    }

    /// Compiles once, asks the model for its slots, fills them from a checkpoint,
    /// and runs. One compile rather than the two `slot_names` then `run` would cost,
    /// which matters when the parameters are hundreds of megabytes.
    fn run_from_checkpoint(
        &self,
        out: &SymTensor,
        feeds: &[&[f32]],
        ck: &mut teeny_llm::models::inkling2::weights::Checkpoint,
        layer: usize,
    ) -> Vec<f32> {
        let graph: &Graph = &self.graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .expect("lowering the graph");
        let device = runtime::open().expect("opening the device");
        let target = runtime::default_target(&device).expect("the device's target");
        let mut model = RuntimeModel::compile(
            &device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            self.first.shape[0].unwrap_or(1),
            false,
        )
        .expect("compiling the graph through teenyc");

        let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
        let names: Vec<String> = slots.iter().map(|(n, _, _)| n.clone()).collect();
        let missing = teeny_llm::models::inkling2::load::missing(ck, &names, layer);
        assert!(missing.is_empty(), "layer {layer} is missing {missing:?}");
        let values = teeny_llm::models::inkling2::load::read(
            ck,
            &names,
            &declared_shapes(&model, &slots),
            layer,
        )
        .expect("reading the layer's parameters");
        let by_name: std::collections::HashMap<&str, &[f32]> = values
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        for (name, node, idx) in &slots {
            model
                .load_param_f32(*node, *idx, by_name[name.as_str()])
                .unwrap_or_else(|e| panic!("loading {name}: {e}"));
        }
        let mut got = model
            .run(&device, feeds, &[graph_to_dag[out.node_id]])
            .expect("running the layer");
        got.remove(0)
    }

    /// As `run_from_checkpoint`, returning several outputs instead of one.
    fn run_many_from_checkpoint(
        &self,
        outs: &[&SymTensor],
        feeds: &[&[f32]],
        ck: &mut teeny_llm::models::inkling2::weights::Checkpoint,
        layer: usize,
    ) -> Vec<Vec<f32>> {
        let graph: &Graph = &self.graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .expect("lowering the graph");
        let device = runtime::open().expect("opening the device");
        let target = runtime::default_target(&device).expect("the device's target");
        let mut model = RuntimeModel::compile(
            &device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            self.first.shape[0].unwrap_or(1),
            false,
        )
        .expect("compiling the graph through teenyc");
        let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
        let names: Vec<String> = slots.iter().map(|(n, _, _)| n.clone()).collect();
        let values = teeny_llm::models::inkling2::load::read(
            ck,
            &names,
            &declared_shapes(&model, &slots),
            layer,
        )
        .expect("reading the layer's parameters");
        let by_name: std::collections::HashMap<&str, &[f32]> = values
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        for (name, node, idx) in &slots {
            model
                .load_param_f32(*node, *idx, by_name[name.as_str()])
                .unwrap_or_else(|e| panic!("loading {name}: {e}"));
        }
        let ids: Vec<usize> = outs.iter().map(|o| graph_to_dag[o.node_id]).collect();
        model.run(&device, feeds, &ids).expect("running the layer")
    }

    fn run(&self, out: &SymTensor, feeds: &[&[f32]], params: &[(&str, &[f32])]) -> Vec<f32> {
        let graph: &Graph = &self.graph.borrow();
        let lowering = TritonLowering::new();
        let (_, graph_to_dag) = lowering
            .lower_with_mapping(graph, LoweringMode::Inference)
            .expect("lowering the graph");
        let device = runtime::open().expect("opening the device");
        let target = runtime::default_target(&device).expect("the device's target");
        let rows = self.first.shape[0].unwrap_or(1);
        let mut model = RuntimeModel::compile(
            &device,
            graph,
            &lowering,
            LoweringMode::Inference,
            &target,
            rows,
            false,
        )
        .expect("compiling the graph through teenyc");
        let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
        assert_eq!(
            slots.len(),
            params.len(),
            "parameter slots are {:?}, expected {:?}",
            slots.iter().map(|s| &s.0).collect::<Vec<_>>(),
            params.iter().map(|p| p.0).collect::<Vec<_>>()
        );
        for (name, node, idx) in &slots {
            let packed;
            let data = match params.iter().find(|(n, _)| n == name) {
                Some(&(_, data)) => data,
                None => {
                    packed = pack_bf16_slot(name, params, model.param_shape(*node, *idx))
                        .unwrap_or_else(|| {
                            panic!(
                                "no data for slot {name}; the graph names its slots {:?}",
                                slots.iter().map(|s| &s.0).collect::<Vec<_>>()
                            )
                        });
                    &packed
                }
            };
            model
                .load_param_f32(*node, *idx, data)
                .expect("loading a parameter");
        }
        let mut got = model
            .run(&device, feeds, &[graph_to_dag[out.node_id]])
            .expect("running the graph");
        got.remove(0)
    }
}

fn test_config() -> Inkling2TextConfig {
    let base = std::env::var("INKLING2_FIXTURES")
        .unwrap_or_else(|_| format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR")));
    let path = std::path::Path::new(&base).join("inkling2-mini-config.json");
    let mut cfg = teeny_llm::models::inkling2::Inkling2Config::load(&path)
        .expect("the shipped config")
        .text_config;
    // The real widths are far too large to run under qemu; the structure is what is
    // under test, so shrink everything the block touches. Both widths stay multiples
    // of 16, which the experts' int8 activation quantiser (`QuantRowsQ8Op`) needs.
    cfg.hidden_size = 32;
    cfg.intermediate_size = 16;
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 3;
    cfg
}

/// Route, gather, activate, gather, combine, as one lowered graph.
#[test]
fn test_moe_block_matches_a_host_reference() {
    let cfg = test_config();
    let (t, hid, inter) = (2usize, cfg.hidden_size, cfg.intermediate_size);
    let (e, k) = (cfg.n_routed_experts, cfg.num_experts_per_tok);
    let scale = cfg.route_scale as f32;

    let x = values(t * hid, 81);
    let gate_w = values(e * hid, 82);
    let gate_b = vec![0.0f32; e];
    let w13 = values(e * 2 * inter * hid, 83);
    let w2 = values(e * hid * inter, 84);

    // The router runs first: the host needs its decision to pack the ids for the
    // down projection, which is why the two are separate graphs.
    let gr = GraphRun::new(&[t, hid]);
    let rout = build_router::<f32>(&cfg, &gr.first);
    let routed = gr.run(
        &rout,
        &[&x],
        &[("mlp.gate.weight", &gate_w), ("mlp.gate.bias", &gate_b)],
    );

    let gm = GraphRun::new(&[t, hid]);
    let routed_in = gm.input(&[t, 2 * k]);
    let out = build_moe::<f32>(&cfg, &gm.first, &routed_in, None);
    let got = gm.run(
        &out,
        &[&x, &routed],
        &[
            ("mlp.experts.weight", &w13),
            ("mlp.experts_down.weight", &w2),
        ],
    );

    // Host reference, driven by the routing the device actually chose.
    let cap = |v: f32, c: f32| (v / c).tanh() * c;
    let (gcap, ucap) = (cfg.mlp_gate_softcap as f32, cfg.mlp_up_softcap as f32);
    let mut want = vec![0.0f32; t * hid];
    for tok in 0..t {
        for slot in 0..k {
            let ex = routed[tok * 2 * k + k + slot] as usize;
            let w = routed[tok * 2 * k + slot];
            let gu: Vec<f32> = (0..2 * inter)
                .map(|r| {
                    (0..hid)
                        .map(|c| x[tok * hid + c] * w13[(ex * 2 * inter + r) * hid + c])
                        .sum()
                })
                .collect();
            let a: Vec<f32> = (0..inter)
                .map(|r| {
                    // gate and up are interleaved down w13's rows, not two halves
                    let (g, u) = (gu[2 * r], gu[2 * r + 1]);
                    cap(g, gcap) * (1.0 / (1.0 + (-g).exp())) * cap(u, ucap)
                })
                .collect();
            for (c, o) in want[tok * hid..(tok + 1) * hid].iter_mut().enumerate() {
                *o += w
                    * (0..inter)
                        .map(|r| a[r] * w2[(ex * hid + c) * inter + r])
                        .sum::<f32>();
            }
        }
    }
    assert_close("moe block", &got, &want, 2e-3);

    // The router's own output is sane: ids in range, weights summing to route_scale.
    for tok in 0..t {
        let sum: f32 = routed[tok * 2 * k..tok * 2 * k + k].iter().sum();
        assert!(
            (sum - scale).abs() < 1e-3,
            "weights sum to {sum}, not {scale}"
        );
        for slot in 0..k {
            let id = routed[tok * 2 * k + k + slot];
            assert!(
                id >= 0.0 && (id as usize) < e,
                "expert id {id} out of range"
            );
        }
    }
}

/// Pins the controller's slot names. Three of them differ from the checkpoint's by
/// a dot where it has an underscore (`down.weight` against `down_weight`), because
/// Linear4Op always names its parameter `weight`. The loader has to map these three;
/// the attention slots need no mapping. This test is what tells us if that changes.
#[test]
fn test_controller_slot_names() {
    let cfg = test_config();
    let t = 2usize;
    let g = GraphRun::new(&[t, cfg.hidden_size]);
    let msg = g.input(&[t, cfg.hidden_size]);
    let out = build_controller::<f32>(&cfg, "attn", &g.first, &msg);
    let h = values(t * cfg.hidden_size, 131);
    let m = values(t * cfg.hidden_size, 132);
    let rank = cfg.loop_config.gate_rank;
    let down = values(rank * 2 * cfg.hidden_size, 133);
    let fw = values(cfg.hidden_size * rank, 134);
    let gw = values(cfg.hidden_size * rank, 135);
    let got = g.run(
        &out,
        &[&h, &m],
        &[
            // checkpoint: controllers.attn.down_weight
            ("controllers.attn.down.weight", &down),
            // checkpoint: controllers.attn.forget_weight
            ("controllers.attn.forget.weight", &fw),
            // checkpoint: controllers.attn.gain_weight
            ("controllers.attn.gain.weight", &gw),
        ],
    );
    assert_eq!(got.len(), t * cfg.hidden_size);
}

/// Builds the cross-pass message block, runs it, and checks its parameter slots are
/// the two top-level checkpoint tensors.
///
/// The messages are what passes 2 and 3 of the looped core consume, so this is the
/// piece that takes a step from 24 layer executions to 48.
#[test]
fn test_message_block_builds_and_names_the_cross_pass_tensors() {
    let cfg = test_config();
    let hid = cfg.hidden_size;
    let t = 2usize;
    let n_loop = cfg.loop_config.core_end - cfg.loop_config.core_start;
    let n_states = message_states(&cfg).max(1);
    let rows = 2 * n_loop;

    let g = GraphRun::new(&[t * n_states, hid]);
    let partial = g.input(&[t, hid]);
    let msgs = build_message_block::<f32>(&cfg, &g.first, &partial, n_states);
    assert_eq!(msgs.len(), n_loop, "one set of messages per loop layer");

    // Every op reads one row of one of the two shared tensors through its
    // `query_index`, so each slot takes the whole [2 * n_loop, hidden] tensor.
    let queries = values(rows * hid, 161);
    let kv_queries = values(rows * hid, 162);
    let states = values(t * n_states * hid, 163);
    let part = values(t * hid, 164);

    // One slot per op: four per loop layer, all reading one of the two tensors.
    let names: Vec<String> = (0..n_loop)
        .flat_map(|l| {
            [
                format!("cross_pass.queries_{l}_0.query"),
                format!("cross_pass.kv_queries_{l}_1.query"),
                format!("cross_pass.kv_queries_{l}_2.query"),
                format!("cross_pass.queries_{l}_3.query"),
            ]
        })
        .collect();
    let params: Vec<(&str, &[f32])> = names
        .iter()
        .map(|n| {
            let data: &[f32] = if n.contains("kv_queries") {
                &kv_queries
            } else {
                &queries
            };
            (n.as_str(), data)
        })
        .collect();

    let got = g.run(&msgs[0][0], &[&states, &part], &params);
    assert_eq!(got.len(), t * hid);
    assert!(got.iter().all(|v| v.is_finite()), "finite messages");

    // And the slot names resolve to the checkpoint's own tensors.
    assert_eq!(
        checkpoint_name("cross_pass.queries_0_0.query", 7),
        "model.llm.middle_cycle_cross_pass_queries"
    );
    assert_eq!(
        checkpoint_name("cross_pass.kv_queries_11_2.query", 7),
        "model.llm.middle_cycle_cross_pass_kv_queries"
    );
}

/// Builds a whole decoder layer, lowers it, and runs it.
///
/// This does not check the numbers against a host reference of the full layer, which
/// would be a second implementation of everything the per-kernel tests already pin.
/// What it does check is that the layer is **connected**: every op reachable, every
/// weight slot accounted for, and a finite result out the other end. An earlier draft
/// passed its convolutions a host tensor instead of the attention output, which left
/// attention dangling in the graph; that would fail here on the slot list.
#[test]
fn test_decoder_layer_builds_and_runs() {
    let mut cfg = test_config();
    cfg.n_layers_per_attn_res_block = 6;
    cfg.sliding_window_size = 8;
    cfg.local_layer_ids = vec![1];
    let (t, hid) = (2usize, cfg.hidden_size);
    let (states, past, cache) = (2usize, 3usize, 8usize);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;

    let g = GraphRun::new(&[t, hid]);
    let block_states = g.input(&[t * states, hid]);
    let k_hist = g.input(&[kw, nkv * hd]);
    let v_hist = g.input(&[kw, nkv * hd]);
    let attn_hist = g.input(&[kw, hid]);
    let mlp_hist = g.input(&[kw, hid]);
    let k_cache = g.input(&[cache, nkv * hd]);
    let v_cache = g.input(&[cache, nkv * hd]);

    let past_len = PastLen::default();
    past_len.set(past);
    let inputs = LayerInputs {
        x: &g.first,
        block_states: &block_states,
        n_states: states,
        mlp_block_states: &block_states,
        mlp_n_states: states,
        k_hist: &k_hist,
        v_hist: &v_hist,
        attn_hist: &attn_hist,
        mlp_hist: &mlp_hist,
        k_cache: &k_cache,
        v_cache: &v_cache,
        messages: None,
        msg_scale: None,
        bias_width: None,
    };
    // Layer 1: not a block boundary, so the residual is the sum, and it slides.
    let out = build_layer::<f32>(&cfg, 1, &inputs, past_len);
    let out = out.out;
    assert_eq!(
        out.shape,
        vec![Some(t), Some(hid)],
        "a layer returns [T, hidden]"
    );

    let names = g.slot_names();
    for expected in [
        // Layer 1 is not a dynamic layer, so it has ONE attention query, not three.
        "attn_res.attn_queries_0.query",
        "attn_res.mlp_queries_0.query",
        "attn_norm.weight",
        // The attention projections are int8 lanes; the sink projection stays bf16.
        "attn.wq_du.weight_i8",
        "attn.wk_dv.weight_i8",
        "attn.wv_dv.weight_i8",
        "attn.wo_ud.weight_i8",
        "attn.gate_attn.weight_i8",
        "attn.attn_sink_proj.weight_bf16",
        "attn.wr_du.weight_i8",
        "attn.q_l2_clip.scale",
        "attn.rel_l2_clip.scale",
        "attn_sconv.weight",
        "mlp_norm.weight",
        // The experts' NVFP4 weights interleaved by rows, with their E4M3 block
        // scales as bytes, for the integer projection.
        "mlp.experts.weight_rows",
        "mlp.experts.byte_scale_rows",
        "mlp.experts_down.weight_rows",
        "mlp_sconv.weight",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "the layer has no slot {expected}; it has {names:?}"
        );
    }
}

/// The last layer of each block is built differently: three input norms instead of
/// one, and convolutions whose taps are projected from the layer input.
///
/// A layer that quietly used the static form would still compile and run, so this
/// checks the SLOTS, which is what the checkpoint actually constrains.
#[test]
fn test_the_last_layer_of_a_block_convolves_dynamically() {
    let mut cfg = test_config();
    cfg.n_layers_per_attn_res_block = 6;
    cfg.local_layer_ids = vec![];
    let (t, hid) = (2usize, cfg.hidden_size);
    let (states, past, cache) = (2usize, 3usize, 8usize);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;

    // Layer 5 is the last of the first block; layer 4 is not.
    for (layer, dynamic) in [(5usize, true), (4usize, false)] {
        let g = GraphRun::new(&[t, hid]);
        let block_states = g.input(&[t * states, hid]);
        let k_hist = g.input(&[kw, nkv * hd]);
        let v_hist = g.input(&[kw, nkv * hd]);
        let attn_hist = g.input(&[kw, hid]);
        let mlp_hist = g.input(&[kw, hid]);
        let k_cache = g.input(&[cache, nkv * hd]);
        let v_cache = g.input(&[cache, nkv * hd]);
        let past_len = PastLen::default();
        past_len.set(past);
        let inputs = LayerInputs {
            x: &g.first,
            block_states: &block_states,
            n_states: states,
            mlp_block_states: &block_states,
            mlp_n_states: states,
            k_hist: &k_hist,
            v_hist: &v_hist,
            attn_hist: &attn_hist,
            mlp_hist: &mlp_hist,
            k_cache: &k_cache,
            v_cache: &v_cache,
            messages: None,
            msg_scale: None,
            bias_width: None,
        };
        let _ = build_layer::<f32>(&cfg, layer, &inputs, past_len);
        let names = g.slot_names();
        let has = |n: &str| names.iter().any(|x| x == n);

        if dynamic {
            assert!(
                has("q_input_norm.weight"),
                "layer {layer} needs three input norms"
            );
            assert!(has("k_input_norm.weight"));
            assert!(has("v_input_norm.weight"));
            assert!(!has("attn_norm.weight"), "layer {layer} has no attn_norm");
            assert!(
                has("attn.k_sconv.static_w"),
                "layer {layer} convolves dynamically"
            );
            assert!(has("attn.k_sconv.weight_proj.weight_i8"));
            assert!(has("attn.v_sconv.static_w"));
            assert!(
                !has("attn.k_sconv.weight"),
                "layer {layer} has no static filter"
            );
        } else {
            assert!(has("attn_norm.weight"), "layer {layer} needs attn_norm");
            assert!(
                has("attn.k_sconv.weight"),
                "layer {layer} convolves statically"
            );
            assert!(!has("q_input_norm.weight"));
            assert!(!has("attn.k_sconv.static_w"));
        }
        // Both kinds keep the layer-level convolutions static.
        assert!(
            has("attn_sconv.weight"),
            "layer {layer} keeps a static attn_sconv"
        );
        assert!(has("mlp_sconv.weight"));
    }
}

/// A layer in the MXFP8 range builds the MXFP8 gather, which has no `scale2`.
#[test]
fn test_the_last_layers_use_the_mxfp8_gather() {
    let mut cfg = test_config();
    // The MXFP8 projection reads both widths in multiples of 128 (four 32-wide scale
    // blocks). This only builds the layers, so the size costs nothing.
    cfg.hidden_size = 128;
    cfg.intermediate_size = 128;
    let (t, hid) = (2usize, cfg.hidden_size);
    let (states, past, cache) = (2usize, 3usize, 8usize);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;

    // Layer 2 is NVFP4; layer 22 of 24 is MXFP8.
    for (layer, mxfp8) in [(2usize, false), (cfg.num_hidden_layers - 2, true)] {
        assert_eq!(
            quant_of(&cfg, layer) == Quant::Mxfp8,
            mxfp8,
            "layer {layer} quantisation"
        );
        let g = GraphRun::new(&[t, hid]);
        let block_states = g.input(&[t * states, hid]);
        let k_hist = g.input(&[kw, nkv * hd]);
        let v_hist = g.input(&[kw, nkv * hd]);
        let attn_hist = g.input(&[kw, hid]);
        let mlp_hist = g.input(&[kw, hid]);
        let k_cache = g.input(&[cache, nkv * hd]);
        let v_cache = g.input(&[cache, nkv * hd]);
        let past_len = PastLen::default();
        past_len.set(past);
        let inputs = LayerInputs {
            x: &g.first,
            block_states: &block_states,
            n_states: states,
            mlp_block_states: &block_states,
            mlp_n_states: states,
            k_hist: &k_hist,
            v_hist: &v_hist,
            attn_hist: &attn_hist,
            mlp_hist: &mlp_hist,
            k_cache: &k_cache,
            v_cache: &v_cache,
            messages: None,
            msg_scale: None,
            bias_width: None,
        };
        let _ = build_layer::<f32>(&cfg, layer, &inputs, past_len);
        let names = g.slot_names();
        let has = |n: &str| names.iter().any(|x| x == n);
        assert!(
            has("mlp.experts.weight_rows"),
            "layer {layer} needs expert weights; it has {names:?}"
        );
        // NVFP4 keeps its E4M3 block scales as bytes; MXFP8 its E8M0 bytes. Both are
        // interleaved by rows, like the weights.
        assert!(
            has(if mxfp8 {
                "mlp.experts.scale_rows"
            } else {
                "mlp.experts.byte_scale_rows"
            }),
            "layer {layer} needs block scales"
        );
        assert!(
            !has("mlp.experts.scale2"),
            "the per-expert scale is folded into the block scale now (layer {layer})"
        );
    }
}

/// The embedding is a plain lookup followed by `embed_norm`, NOT Gemma's
/// sqrt(hidden) scaling.
#[test]
fn test_embedding_looks_up_and_norms_without_scaling() {
    let mut cfg = test_config();
    cfg.vocab_size = 8;
    cfg.hidden_size = 4;
    let (vocab, hid) = (cfg.vocab_size, cfg.hidden_size);
    let table = bf16_values(vocab * hid, 171);
    let w = values(hid, 172);
    let ids = [3.0f32, 0.0, 7.0];

    let g = GraphRun::new(&[ids.len()]);
    let out = build_embed::<f32>(&cfg, &g.first);
    let got = g.run(
        &out,
        &[&ids],
        &[("embed.weight", &table), ("embed_norm.weight", &w)],
    );

    let want: Vec<f32> = ids
        .iter()
        .flat_map(|id| {
            let row = &table[*id as usize * hid..(*id as usize + 1) * hid];
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
            (0..hid).map(|i| row[i] / rms * w[i]).collect::<Vec<_>>()
        })
        .collect();
    assert_close("embed", &got, &want, 1e-4);

    // Gemma would have multiplied by sqrt(hidden); this must not.
    let scaled: Vec<f32> = want.iter().map(|v| v * (hid as f32).sqrt()).collect();
    assert!(
        got.iter().zip(&scaled).any(|(a, b)| (a - b).abs() > 1e-3),
        "the embedding must not be scaled by sqrt(hidden)"
    );
}

/// The head gives every row its logits (decode passes one row, verification all),
/// divided by the muP multiplier, then softcapped.
#[test]
fn test_head_scales_by_mup_and_softcaps() {
    let mut cfg = test_config();
    // Linear4Op needs out features divisible by 4; the real vocab, 201024, is.
    cfg.vocab_size = 8;
    cfg.hidden_size = 4;
    cfg.final_logit_softcapping = Some(30.0);
    let (vocab, hid, t) = (cfg.vocab_size, cfg.hidden_size, 3usize);
    let mup = 16.0f64;

    let x = values(t * hid, 173);
    let norm_w = values(hid, 174);
    // Large enough that the softcap bites.
    // Times 300, a power of two short of exact, so scale by 256 to stay bf16-exact.
    let unembed: Vec<f32> = bf16_values(vocab * hid, 175)
        .iter()
        .map(|v| v * 256.0)
        .collect();

    // No block states: the final residual then attends over the partial alone.
    let g = GraphRun::new(&[0, hid]);
    let partial = g.input(&[t, hid]);
    let out = build_head::<f32>(&cfg, &partial, &g.first, 0, mup);
    let out_q = values(hid, 176);
    // Feeds are in input-creation order: the empty block states, then the partial.
    let no_blocks: Vec<f32> = Vec::new();
    let got = g.run(
        &out,
        &[&no_blocks, &x],
        // The head opens with the final block-attention residual, which has its
        // own query even when there are no committed block states.
        &[
            ("attn_res.output_query_0.query", &out_q),
            ("norm.weight", &norm_w),
            ("unembed.weight", &unembed),
        ],
    );
    assert_eq!(got.len(), t * vocab, "every row gets a distribution");

    let want: Vec<f32> = x
        .chunks(hid)
        .flat_map(|row| {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
            let normed: Vec<f32> = (0..hid).map(|i| row[i] / rms * norm_w[i]).collect();
            (0..vocab)
                .map(|n| {
                    let dot: f32 = (0..hid).map(|k| normed[k] * unembed[n * hid + k]).sum();
                    let scaled = dot / mup as f32;
                    (scaled / 30.0).tanh() * 30.0
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_close("head", &got, &want, 1e-3);
    assert!(
        got.iter().all(|v| v.abs() <= 30.0 + 1e-3),
        "every logit must sit inside the cap"
    );
}

/// Measures the real decode speed: compile and load **once**, then run the same
/// layer graph many times and time only the runs.
///
/// The earlier numbers (around 156 s per token) came from a loop that called
/// `GraphRun::new` per layer per token, so every one of them recompiled 24 graphs
/// through teenyc. That conflated compile with execute and could not answer how fast
/// the model actually runs. This separates them.
///
/// A token is 48 layer executions, so the implied rate is `1 / (48 * per_execution)`,
/// plus the host's state-carrying between layers, which this does not measure.
#[test]
#[ignore = "needs the 20.2 GB checkpoint; set INKLING2_MODEL_DIR"]
fn test_layer_execution_speed() {
    use std::time::Instant;
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");
    let runs: usize = std::env::var("INKLING2_BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let layer: usize = std::env::var("INKLING2_BENCH_LAYER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let (t, hid) = (1usize, cfg.hidden_size);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;
    let cache = 8usize;

    let g = GraphRun::new(&[t, hid]);
    let block_states = g.input(&[0, hid]);
    // Layer 0 is a block boundary, so between the attention and the MLP the layer
    // appends its own input; the MLP residual attends over a stack one deeper.
    let mlp_block_states = g.input(&[1, hid]);
    let k_hist = g.input(&[kw, nkv * hd]);
    let v_hist = g.input(&[kw, nkv * hd]);
    let attn_hist = g.input(&[kw, hid]);
    let mlp_hist = g.input(&[kw, hid]);
    let k_cache = g.input(&[cache, nkv * hd]);
    let v_cache = g.input(&[cache, nkv * hd]);
    let past = PastLen::default();
    past.set(0);
    let inputs = LayerInputs {
        x: &g.first,
        block_states: &block_states,
        n_states: 0,
        mlp_block_states: &mlp_block_states,
        mlp_n_states: 1,
        k_hist: &k_hist,
        v_hist: &v_hist,
        attn_hist: &attn_hist,
        mlp_hist: &mlp_hist,
        k_cache: &k_cache,
        v_cache: &v_cache,
        messages: None,
        msg_scale: None,
        bias_width: None,
    };
    let out = build_layer::<f32>(&cfg, layer, &inputs, past);
    let out = out.out;

    // ---- compile, timed on its own -------------------------------------------
    let t_compile = Instant::now();
    let graph: &Graph = &g.graph.borrow();
    let lowering = TritonLowering::new();
    let (_, graph_to_dag) = lowering
        .lower_with_mapping(graph, LoweringMode::Inference)
        .expect("lowering");
    let device = runtime::open().expect("opening the device");
    let target = runtime::default_target(&device).expect("the device's target");
    let mut model = RuntimeModel::compile(
        &device,
        graph,
        &lowering,
        LoweringMode::Inference,
        &target,
        t,
        false,
    )
    .expect("compiling through teenyc");
    let compile_s = t_compile.elapsed().as_secs_f64();

    // ---- load the weights, timed on its own ----------------------------------
    let t_load = Instant::now();
    let slots: Vec<(String, usize, usize)> = model.param_info_named().collect();
    let names: Vec<String> = slots.iter().map(|(n, _, _)| n.clone()).collect();
    let values = teeny_llm::models::inkling2::load::read(
        &mut ck,
        &names,
        &declared_shapes(&model, &slots),
        layer,
    )
    .expect("reading the layer's parameters");
    let by_name: std::collections::HashMap<&str, &[f32]> = values
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    let mut bytes = 0usize;
    for (name, node, idx) in &slots {
        let data = by_name[name.as_str()];
        bytes += data.len() * 4;
        model
            .load_param_f32(*node, *idx, data)
            .unwrap_or_else(|e| panic!("loading {name}: {e}"));
    }
    let load_s = t_load.elapsed().as_secs_f64();

    // ---- run repeatedly, the only thing that counts --------------------------
    let embed = ck.param("model.llm.embed.weight").expect("the embedding");
    let row = &embed[5000 * hid..5001 * hid];
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
    let x: Vec<f32> = row.iter().map(|v| v / rms).collect();
    drop(embed);
    let zeros_kv = vec![0.0f32; kw * nkv * hd];
    let zeros_h = vec![0.0f32; kw * hid];
    let cache_kv = vec![0.0f32; cache * nkv * hd];
    let empty: Vec<f32> = Vec::new();
    // In input-creation order. Layer 0 is a boundary, so the MLP's stack holds the
    // layer input; without this feed every later one lands in the wrong buffer.
    let feeds: Vec<&[f32]> = vec![
        &x, &empty, &x, &zeros_kv, &zeros_kv, &zeros_h, &zeros_h, &cache_kv, &cache_kv,
    ];
    let outs = [graph_to_dag[out.node_id]];

    // One warm-up run, not counted: the first touch of 500 MB of weights faults it in.
    model.run(&device, &feeds, &outs).expect("the warm-up run");

    // With INKLING2_BENCH_TRACE the runtime prints each node's own time, which is how
    // you find which op owns the layer's cost rather than guessing from totals.
    if std::env::var_os("INKLING2_BENCH_TRACE").is_some() {
        model.set_trace(true);
        model.run(&device, &feeds, &outs).expect("the traced run");
        model.set_trace(false);
    }

    let mut each = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let got = model.run(&device, &feeds, &outs).expect("a timed run");
        each.push(t0.elapsed().as_secs_f64());
        assert_eq!(got[0].len(), t * hid);
    }
    each.sort_by(|a, b| a.partial_cmp(b).expect("no NaN timings"));
    let median = each[each.len() / 2];
    let best = each[0];
    let executions = 48.0; // a token is 48 layer executions, from 24 weight sets

    println!("layer {layer} on {} tokens, {runs} runs", t);
    println!("  compile      {compile_s:8.2} s   (once per graph, cached after)");
    println!(
        "  load         {load_s:8.2} s   ({:.0} MB of parameters)",
        bytes as f64 / 1e6
    );
    println!("  execute      {:8.3} s   median (best {best:.3})", median);
    println!(
        "  implied      {:8.3} s/token over {executions:.0} executions = {:.4} tokens/s",
        median * executions,
        1.0 / (median * executions)
    );
}

/// Layer 0 of the real model, with its real weights, on one token.
///
/// Ignored: needs the 20.2 GB checkpoint. Point `INKLING2_MODEL_DIR` at it.
///
/// This is the first time arithmetic runs on trained weights rather than on
/// `values()`. It checks what a shape test cannot: that the output is finite, that
/// it is not all zero, and that it sits in a plausible range. A layer that silently
/// read the wrong bytes would usually fail one of those.
#[test]
#[ignore = "needs the 20.2 GB checkpoint; set INKLING2_MODEL_DIR"]
fn test_layer_zero_runs_on_real_weights() {
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");

    let (t, hid) = (1usize, cfg.hidden_size);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;
    let cache = 8usize;

    // Layer 0: no committed block states, an empty cache, a cold convolution window.
    let g = GraphRun::new(&[t, hid]);
    let block_states = g.input(&[0, hid]);
    // Layer 0 is a block boundary, so between the attention and the MLP the layer
    // appends its own input; the MLP residual attends over a stack one deeper.
    let mlp_block_states = g.input(&[1, hid]);
    let k_hist = g.input(&[kw, nkv * hd]);
    let v_hist = g.input(&[kw, nkv * hd]);
    let attn_hist = g.input(&[kw, hid]);
    let mlp_hist = g.input(&[kw, hid]);
    let k_cache = g.input(&[cache, nkv * hd]);
    let v_cache = g.input(&[cache, nkv * hd]);
    let past = PastLen::default();
    past.set(0);
    let inputs = LayerInputs {
        x: &g.first,
        block_states: &block_states,
        n_states: 0,
        mlp_block_states: &mlp_block_states,
        mlp_n_states: 1,
        k_hist: &k_hist,
        v_hist: &v_hist,
        attn_hist: &attn_hist,
        mlp_hist: &mlp_hist,
        k_cache: &k_cache,
        v_cache: &v_cache,
        messages: None,
        msg_scale: None,
        bias_width: None,
    };
    let out = build_layer::<f32>(&cfg, 0, &inputs, past);
    let out = out.out;
    assert_eq!(out.shape, vec![Some(t), Some(hid)]);

    // The real embedding for a token, exactly as build_embed computes it: the lookup,
    // RMS-normalised, then scaled by embed_norm. Leaving the scale off makes any
    // comparison against a reference meaningless, since the layer gets a different
    // input than the model would ever give it.
    let token = 5000usize;
    let x: Vec<f32> = {
        let embed = ck
            .param("model.llm.embed.weight")
            .expect("the embedding table");
        let row = &embed[token * hid..(token + 1) * hid];
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
        let scaled: Vec<f32> = row.iter().map(|v| v / rms).collect();
        drop(embed);
        let enorm = ck.param("model.llm.embed_norm.weight").expect("embed_norm");
        scaled
            .iter()
            .zip(enorm.iter())
            .map(|(v, w)| v * w)
            .collect()
    };

    let zeros_kv = vec![0.0f32; kw * nkv * hd];
    let zeros_h = vec![0.0f32; kw * hid];
    let cache_kv = vec![0.0f32; cache * nkv * hd];
    let empty: Vec<f32> = Vec::new();
    let got = g.run_from_checkpoint(
        &out,
        &[
            &x, &empty, &zeros_kv, &zeros_kv, &zeros_h, &zeros_h, &cache_kv, &cache_kv,
        ],
        &mut ck,
        0,
    );

    assert_eq!(got.len(), t * hid, "a layer returns [T, hidden]");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "every output must be finite"
    );
    let absmax = got.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let nonzero = got.iter().filter(|v| v.abs() > 1e-12).count();
    println!(
        "layer 0: absmax {absmax:.4}, nonzero {nonzero} of {}, mean {:.6}, first4 {:?}",
        got.len(),
        got.iter().sum::<f32>() / got.len() as f32,
        &got[..4]
    );
    // Against transformers' own decoder layer driven with the same weights, when that
    // reference has been generated (tests/scripts/inkling2-ref-layer.py).
    let reference = std::path::Path::new("/tmp/inkling2-ref-layer0.bin");
    if let Ok(bytes) = std::fs::read(reference) {
        let want: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(want.len(), got.len(), "reference length");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max);
        println!("  vs reference: worst relative error {worst:.6}");
    }
    assert!(
        nonzero > got.len() / 2,
        "most outputs should be non-zero, got {nonzero}"
    );
    assert!(
        absmax > 1e-4 && absmax < 1.0e4,
        "the output should be plausibly scaled, absmax was {absmax}"
    );
}

/// One token through all 24 layers of the real model, then the head.
///
/// Ignored: needs the checkpoint, and takes tens of minutes under qemu.
///
/// **One pass, not three.** The looped core's later passes need the cross-pass
/// messages, and the checkpoint holds those as `middle_cycle_cross_pass_queries` and
/// `_kv_queries`, two `[24, 2304]` tensors that no reachable source maps onto the
/// reference's `(loop_layers, 4, hidden)` message queries. Pass 0 takes no messages,
/// so this walks the plan's pass-0 steps and skips the rest. It is the whole stack
/// apart from the loop: both layer shapes, both quantisations, block states,
/// boundaries, the embedding and the head.
#[test]
#[ignore = "needs the checkpoint and tens of minutes; set INKLING2_MODEL_DIR"]
fn test_one_token_through_every_layer_once() {
    use std::time::Instant;
    use teeny_llm::models::inkling2::runner::{State, argmax, plan};
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let full = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config");
    let cfg = full.text_config.clone();
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");

    let (t, hid) = (1usize, cfg.hidden_size);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;
    let cache = 8usize;
    let past = PastLen::default();
    past.set(0);
    let mut state = State::new(&cfg, cache);

    // Embed one token, as build_embed does: a lookup then embed_norm.
    let token = 5000usize;
    let embed = ck
        .param("model.llm.embed.weight")
        .expect("the embedding table");
    let enorm = ck.param("model.llm.embed_norm.weight").expect("embed_norm");
    let row = &embed[token * hid..(token + 1) * hid];
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
    let mut x: Vec<f32> = (0..hid).map(|i| row[i] / rms * enorm[i]).collect();
    drop(embed);

    let zeros_kv = vec![0.0f32; kw * nkv * hd];
    let zeros_h = vec![0.0f32; kw * hid];
    let cache_kv = vec![0.0f32; cache * nkv * hd];

    let started = Instant::now();
    let mut ran = 0usize;
    for step in plan(&cfg) {
        // Pass 0 and the layers outside the core; the later passes need messages.
        if step.pass.is_some_and(|p| p > 0) {
            continue;
        }
        let block_input = state.block_input(t);
        let n_states = state.n_blocks();

        let g = GraphRun::new(&[t, hid]);
        let block_states = g.input(&[t * n_states, hid]);
        let k_hist = g.input(&[kw, nkv * hd]);
        let v_hist = g.input(&[kw, nkv * hd]);
        let attn_hist = g.input(&[kw, hid]);
        let mlp_hist = g.input(&[kw, hid]);
        let k_cache = g.input(&[cache, nkv * hd]);
        let v_cache = g.input(&[cache, nkv * hd]);
        let inputs = LayerInputs {
            x: &g.first,
            block_states: &block_states,
            n_states,
            mlp_block_states: &block_states,
            mlp_n_states: n_states,
            k_hist: &k_hist,
            v_hist: &v_hist,
            attn_hist: &attn_hist,
            mlp_hist: &mlp_hist,
            k_cache: &k_cache,
            v_cache: &v_cache,
            messages: None,
            msg_scale: None,
            bias_width: None,
        };
        let out = build_layer::<f32>(&cfg, step.layer, &inputs, past.clone());
        let out = out.out;
        let next = g.run_from_checkpoint(
            &out,
            &[
                &x,
                &block_input,
                &zeros_kv,
                &zeros_kv,
                &zeros_h,
                &zeros_h,
                &cache_kv,
                &cache_kv,
            ],
            &mut ck,
            step.layer,
        );
        assert_eq!(next.len(), t * hid, "layer {} output width", step.layer);
        assert!(
            next.iter().all(|v| v.is_finite()),
            "layer {} produced a non-finite value",
            step.layer
        );
        // A boundary layer's INPUT joins the block states, not its output.
        if step.is_boundary {
            state.push_block(&x);
        }
        x = next;
        ran += 1;
        let absmax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        println!(
            "layer {:2} done in {:>6.1}s, absmax {absmax:8.3}, blocks {}",
            step.layer,
            started.elapsed().as_secs_f32(),
            state.n_blocks()
        );
    }
    assert_eq!(
        ran, cfg.num_hidden_layers,
        "every layer runs once in pass 0"
    );

    // The head: final norm, unembed, muP, softcap.
    let gh = GraphRun::new(&[0, hid]);
    let gh_x = gh.input(&[t, hid]);
    let logits_sym = build_head::<f32>(&cfg, &gh_x, &gh.first, 0, 16.0);
    let norm_w = ck.param("model.llm.norm.weight").expect("final norm");
    let unembed = ck.param("model.llm.unembed.weight").expect("unembed");
    let logits = gh.run(
        &logits_sym,
        &[&x],
        &[("norm.weight", &norm_w), ("unembed.weight", &unembed)],
    );

    assert_eq!(
        logits.len(),
        cfg.vocab_size,
        "one distribution over the vocabulary"
    );
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "every logit must be finite"
    );
    let cap = full.text_config.final_logit_softcapping.unwrap_or(30.0) as f32;
    assert!(
        logits.iter().all(|v| v.abs() <= cap + 1e-3),
        "every logit must sit inside the softcap"
    );
    let best = argmax(&logits);
    let top = logits[best as usize];
    let mean = logits.iter().sum::<f32>() / logits.len() as f32;
    println!(
        "token {token} -> {best}, logit {top:.4}, mean {mean:.4}, in {:.0}s",
        started.elapsed().as_secs_f32()
    );
    assert!(
        (best as usize) < cfg.unpadded_vocab_size,
        "the chosen id {best} is outside the real vocabulary"
    );
    assert!(
        top > mean + 1e-3,
        "the top logit should stand above the mean"
    );
}

/// Diagnostics: does the stack actually transform its input, and does every token
/// echo itself?
///
/// The first run echoed its input (token 5000 in, 5000 out) with a weak margin,
/// which is consistent both with reasonable behaviour on a context-free single token
/// and with a near-identity stack whose unembedding is matching a residual stream
/// that still looks like the input embedding. Two measurements separate them:
///
/// - the **cosine between the final hidden state and the input embedding**. Near 1
///   means the 24 layers barely moved the residual stream.
/// - **several tokens**. If every one echoes itself, that points at the unembedding
///   reading the embedding rather than at the model predicting.
#[test]
#[ignore = "needs the checkpoint; set INKLING2_MODEL_DIR"]
fn test_what_the_stack_does_to_a_few_tokens() {
    use std::time::Instant;
    use teeny_llm::models::inkling2::runner::{State, argmax, plan};
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");

    let (t, hid) = (1usize, cfg.hidden_size);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;
    let cache = 8usize;
    let zeros_kv = vec![0.0f32; kw * nkv * hd];
    let zeros_h = vec![0.0f32; kw * hid];
    let cache_kv = vec![0.0f32; cache * nkv * hd];

    let embed = ck.param("model.llm.embed.weight").expect("embeddings");
    let enorm = ck.param("model.llm.embed_norm.weight").expect("embed_norm");
    let norm_w = ck.param("model.llm.norm.weight").expect("final norm");
    let unembed = ck.param("model.llm.unembed.weight").expect("unembed");

    let cosine = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nb = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        dot / (na * nb + 1e-20)
    };

    let tokens = [5000usize, 100, 42, 100_000];
    let mut finals: Vec<Vec<f32>> = Vec::new();
    let mut echoes = 0usize;
    for &token in &tokens {
        let started = Instant::now();
        let row: Vec<f32> = embed[token * hid..(token + 1) * hid].to_vec();
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / hid as f32 + 1e-6).sqrt();
        let mut x: Vec<f32> = (0..hid).map(|i| row[i] / rms * enorm[i]).collect();
        let entry = x.clone();
        let mut state = State::new(&cfg, cache);

        for step in plan(&cfg) {
            if step.pass.is_some_and(|p| p > 0) {
                continue;
            }
            let block_input = state.block_input(t);
            let n_states = state.n_blocks();
            let g = GraphRun::new(&[t, hid]);
            let bs = g.input(&[t * n_states, hid]);
            let kh = g.input(&[kw, nkv * hd]);
            let vh = g.input(&[kw, nkv * hd]);
            let ah = g.input(&[kw, hid]);
            let mh = g.input(&[kw, hid]);
            let kc = g.input(&[cache, nkv * hd]);
            let vc = g.input(&[cache, nkv * hd]);
            let past = PastLen::default();
            past.set(0);
            let inputs = LayerInputs {
                x: &g.first,
                block_states: &bs,
                n_states,
                mlp_block_states: &bs,
                mlp_n_states: n_states,
                k_hist: &kh,
                v_hist: &vh,
                attn_hist: &ah,
                mlp_hist: &mh,
                k_cache: &kc,
                v_cache: &vc,
                messages: None,
                msg_scale: None,
                bias_width: None,
            };
            let out = build_layer::<f32>(&cfg, step.layer, &inputs, past);
            let out = out.out;
            let next = g.run_from_checkpoint(
                &out,
                &[
                    &x,
                    &block_input,
                    &zeros_kv,
                    &zeros_kv,
                    &zeros_h,
                    &zeros_h,
                    &cache_kv,
                    &cache_kv,
                ],
                &mut ck,
                step.layer,
            );
            if step.is_boundary {
                state.push_block(&x);
            }
            x = next;
        }

        let gh = GraphRun::new(&[0, hid]);
        let gh_x = gh.input(&[t, hid]);
        let sym = build_head::<f32>(&cfg, &gh_x, &gh.first, 0, 16.0);
        let empty_blocks: Vec<f32> = Vec::new();
        let out_query = ck
            .param("model.llm.attn_res.output_query")
            .expect("the head's block-attention query");
        let logits = gh.run(
            &sym,
            &[&empty_blocks, &x],
            &[
                ("norm.weight", &norm_w),
                ("unembed.weight", &unembed),
                ("attn_res.output_query_0.query", &out_query),
            ],
        );
        let best = argmax(&logits) as usize;
        let mean = logits.iter().sum::<f32>() / logits.len() as f32;
        let cos_in = cosine(&x, &entry);
        let cos_raw = cosine(&x, &row);
        if best == token {
            echoes += 1;
        }
        println!(
            "token {token:6} -> {best:6} {} | logit {:7.4} mean {:7.4} | cos(final, entry) {cos_in:+.4} cos(final, embed) {cos_raw:+.4} | {:.0}s",
            if best == token { "ECHO" } else { "    " },
            logits[best],
            mean,
            started.elapsed().as_secs_f32()
        );
        assert!(
            x.iter().all(|v| v.is_finite()),
            "token {token} gave a non-finite state"
        );
        finals.push(x);
    }

    // Different inputs must give different final states, or the stack is ignoring
    // its input entirely.
    let across = cosine(&finals[0], &finals[1]);
    println!(
        "cos(final[{}], final[{}]) = {across:+.4}",
        tokens[0], tokens[1]
    );
    assert!(
        across < 0.999,
        "two different tokens produced near-identical states ({across}); the stack ignores its input"
    );
    println!("{echoes} of {} tokens echoed their input", tokens.len());
}

/// The chat template and tokenizer against what `apply_chat_template` produced.
///
/// The fixture was generated once by transformers (see
/// `tests/scripts/inkling2-gen-reference.py`'s sibling in the session that added it); this
/// checks minijinja renders the same text and the tokenizer gives the same ids, which
/// is the part a hand-rolled prompt builder gets wrong silently.
#[test]
#[ignore = "needs the checkpoint's 26 MB tokenizer.json; set INKLING2_MODEL_DIR"]
fn test_chat_template_matches_apply_chat_template() {
    use teeny_llm::models::inkling2::chat::Chat;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let chat = Chat::load(std::path::Path::new(&dir)).expect("loading the tokenizer");

    let base = std::env::var("INKLING2_FIXTURES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
        });
    let raw = std::fs::read_to_string(base.join("reference/inkling2-chat.json"))
        .expect("the chat fixture");

    // The fixture is {"messages": [...], "text": "...", "ids": [...], "eos_id": n}.
    let want_ids: Vec<u32> = {
        let at = raw.find("\"ids\"").expect("ids in the fixture");
        let open = raw[at..].find('[').expect("an array") + at;
        let close = raw[open..].find(']').expect("a close") + open;
        raw[open + 1..close]
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect()
    };
    let eos: u32 = {
        let at = raw.find("\"eos_id\"").expect("eos_id");
        raw[at..]
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .expect("a number")
    };
    assert_eq!(chat.eos, eos, "the end-of-sampling token");

    let messages = serde_json::json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ]);
    // prompt() appends the token that opens the model's turn; the fixture is what
    // apply_chat_template renders, which stops before it.
    let got = chat
        .prompt_raw(&messages, None)
        .expect("rendering the prompt");
    assert_eq!(
        got, want_ids,
        "the rendered prompt must tokenize exactly as apply_chat_template does"
    );
}

/// Any layer, stage by stage, against transformers' own decoder layer.
///
/// `tests/scripts/inkling2-ref-layer.py N` chains layers 0..N with the real weights and
/// dumps that layer's input, its block states and every stage. This feeds our graph
/// the reference's own input, so a mismatch is this layer's and not inherited.
///
/// Set `INKLING2_REF_LAYER` to pick the layer (0 by default).
#[test]
#[ignore = "needs the checkpoint and the reference dumps; set INKLING2_MODEL_DIR"]
fn test_layer_stages_against_the_reference() {
    use teeny_llm::models::inkling2::runner::attn_queries_of;
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let n: usize = std::env::var("INKLING2_REF_LAYER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");

    let (t, hid) = (1usize, cfg.hidden_size);
    let (nkv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
    let kw = cfg.sconv_kernel_size - 1;
    let cache = 8usize;
    let stem = format!("/tmp/inkling2-ref-layer{n}");
    let load = |suffix: &str| -> Vec<f32> {
        let path = format!("{stem}{suffix}");
        std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{path}: {e} (run tests/scripts/inkling2-ref-layer.py {n})"))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };

    let x = load(".in.bin");
    let blocks = load(".blocks.bin");
    let n_states = blocks.len() / hid;
    let boundary = n.is_multiple_of(cfg.n_layers_per_attn_res_block);
    // At a boundary the layer appends its own input before the MLP's residual.
    let mlp_blocks: Vec<f32> = if boundary {
        blocks.iter().chain(x.iter()).copied().collect()
    } else {
        blocks.clone()
    };
    let mlp_n = mlp_blocks.len() / hid;
    println!(
        "layer {n}: {n_states} block states, mlp sees {mlp_n}, boundary {boundary}, \
         {} attention queries",
        attn_queries_of(&cfg, n)
    );

    let g = GraphRun::new(&[t, hid]);
    let block_states = g.input(&[n_states, hid]);
    let mlp_block_states = g.input(&[mlp_n, hid]);
    let k_hist = g.input(&[kw, nkv * hd]);
    let v_hist = g.input(&[kw, nkv * hd]);
    let attn_hist = g.input(&[kw, hid]);
    let mlp_hist = g.input(&[kw, hid]);
    let k_cache = g.input(&[cache, nkv * hd]);
    let v_cache = g.input(&[cache, nkv * hd]);
    let past = PastLen::default();
    past.set(0);
    let inputs = LayerInputs {
        x: &g.first,
        block_states: &block_states,
        n_states,
        mlp_block_states: &mlp_block_states,
        mlp_n_states: mlp_n,
        k_hist: &k_hist,
        v_hist: &v_hist,
        attn_hist: &attn_hist,
        mlp_hist: &mlp_hist,
        k_cache: &k_cache,
        v_cache: &v_cache,
        messages: None,
        msg_scale: None,
        bias_width: None,
    };
    let layer = build_layer::<f32>(&cfg, n, &inputs, past);

    let zeros_kv = vec![0.0f32; kw * nkv * hd];
    let zeros_h = vec![0.0f32; kw * hid];
    let cache_kv = vec![0.0f32; cache * nkv * hd];
    let got = g.run_many_from_checkpoint(
        &[
            &layer.out,
            &layer.conv_in[2],
            &layer.conv_in[3],
            &layer.k,
            &layer.v,
        ],
        &[
            &x,
            &blocks,
            &mlp_blocks,
            &zeros_kv,
            &zeros_kv,
            &zeros_h,
            &zeros_h,
            &cache_kv,
            &cache_kv,
        ],
        &mut ck,
        n,
    );

    let mut worst_overall = 0.0f32;
    for (label, mine, suffix) in [
        ("k", &got[3], ".k.bin"),
        ("v", &got[4], ".v.bin"),
        ("attn", &got[1], ".attn.bin"),
        ("moe", &got[2], ".moe.bin"),
        ("out", &got[0], ".bin"),
    ] {
        let want = load(suffix);
        let worst = mine
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max);
        worst_overall = worst_overall.max(worst);
        println!(
            "{label:6} worst relative error {worst:.6}  mine {:?} want {:?}",
            &mine[..3],
            &want[..3]
        );
    }
    assert!(
        worst_overall < 1e-3,
        "layer {n} diverges from the reference by {worst_overall}"
    );
}

/// The query projection and the relative-position bias of layer 0, fed the reference's
/// own normalised hidden states, against the reference's own values.
///
/// Narrows what `test_layer_zero_stages_against_the_reference` localises: the keys and
/// values already match bit for bit, so what is left between the layer input and the
/// attention output is the query, the bias, the sinks and the attention itself.
#[test]
#[ignore = "needs the checkpoint and the reference dumps; set INKLING2_MODEL_DIR"]
fn test_layer_zero_query_and_bias_against_the_reference() {
    use teeny_llm::models::inkling2::model::{build_q_proj, build_rel_bias};
    use teeny_llm::models::inkling2::weights::Checkpoint;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");
    let hid = cfg.hidden_size;

    let load = |name: &str| -> Vec<f32> {
        std::fs::read(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };
    let normed = load("/tmp/inkling2-ref-layer0.attn_norm.bin");
    assert_eq!(normed.len(), hid);

    let report = |label: &str, mine: &[f32], want: &[f32]| {
        let worst = mine
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max);
        println!(
            "{label:6} len {} vs {}; worst relative error {worst:.5}; mine {:?} want {:?}",
            mine.len(),
            want.len(),
            &mine[..3.min(mine.len())],
            &want[..3.min(want.len())]
        );
    };

    {
        let g = GraphRun::new(&[1, hid]);
        // build_attention wraps both of these in its own scope, and the slot names
        // the loader resolves come from the scope.
        let q = {
            let _a = teeny_llm::models::inkling2::naming::name_scope("attn");
            build_q_proj::<f32>(&cfg, &g.first)
        };
        let got = g.run_many_from_checkpoint(&[&q], &[&normed], &mut ck, 0);
        report("q", &got[0], &load("/tmp/inkling2-ref-layer0.q.bin"));
    }
    {
        let g = GraphRun::new(&[1, hid]);
        let past = PastLen::default();
        past.set(0);
        let b = {
            let _a = teeny_llm::models::inkling2::naming::name_scope("attn");
            build_rel_bias::<f32>(&cfg, &g.first, past, None)
        };
        let got = g.run_many_from_checkpoint(&[&b], &[&normed], &mut ck, 0);
        report("bias", &got[0], &load("/tmp/inkling2-ref-layer0.bias.bin"));
    }
}

/// One token through the whole model, against the reference's own forward pass.
///
/// `tests/scripts/inkling2-ref-full.py` writes `/tmp/inkling2-ref-full.bin`: the logits
/// transformers produces for the same token, running the pre-core layers, the core
/// three times with cross-pass messages, the post-core layers and the head. This is
/// the only test that exercises the loop, which the per-layer tests cannot reach.
#[test]
#[ignore = "needs the checkpoint and /tmp/inkling2-ref-full.bin; set INKLING2_MODEL_DIR"]
fn test_one_token_logits_against_the_reference() {
    use teeny_llm::models::inkling2::engine::Engine;
    use teeny_llm::models::inkling2::weights::Checkpoint;
    use teeny_runtime as runtime;

    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("the checkpoint's config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");
    let token: u32 = std::env::var("INKLING2_REF_TOKEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5000);

    let ref_path =
        std::env::var("INKLING2_REF_BIN").unwrap_or_else(|_| "/tmp/inkling2-ref-full.bin".into());
    let want: Vec<f32> = std::fs::read(&ref_path)
        .unwrap_or_else(|e| panic!("{ref_path}: {e} (run tests/scripts/inkling2-ref-full.py)"))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();

    // INKLING2_REF_TOKENS steps a whole sequence, one token at a time, and compares
    // the last one's logits. That is what exercises the KV cache, the convolution
    // windows and the per-token block reset; a single token leaves all three empty.
    let tokens: Vec<u32> = match std::env::var("INKLING2_REF_TOKENS") {
        Ok(v) => v.split(',').filter_map(|t| t.trim().parse().ok()).collect(),
        Err(_) => vec![token],
    };
    let device = runtime::open().expect("opening the device");
    let mut engine =
        Engine::load(&device, cfg.clone(), 1.0, &mut ck, 32).expect("loading the model");
    let mut got = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        got = engine.step(&device, *t).expect("a token");
        println!("  stepped {}/{} (token {t})", i + 1, tokens.len());
    }

    // If the reference traced its layer executions, say which one first diverged:
    // the whole-model comparison tells you that something is wrong, this tells you
    // where. Each row is one execution's output, in plan order.
    if tokens.len() == 1
        && let Ok(bytes) = std::fs::read(ref_path.replace(".bin", ".trace.bin"))
    {
        let want_trace: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let mine_path = std::env::var("INKLING2_TRACE")
            .expect("the reference traced its layers; set INKLING2_TRACE=<file> to trace ours");
        let mine_trace: Vec<f32> = std::fs::read(&mine_path)
            .unwrap_or_else(|e| panic!("{mine_path}: {e} (INKLING2_TRACE should have written it)"))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let hid = cfg.hidden_size;
        let n = (want_trace.len() / hid).min(mine_trace.len() / hid);
        println!("tracing {n} layer executions");
        for e in 0..n {
            let (a, b) = (
                &mine_trace[e * hid..(e + 1) * hid],
                &want_trace[e * hid..(e + 1) * hid],
            );
            let worst = a
                .iter()
                .zip(b)
                .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
                .fold(0.0f32, f32::max);
            if worst > 1e-3 {
                println!("  FIRST DIVERGENCE at execution {e}: worst {worst:.5}");
                println!("    mine {:?}", &a[..3]);
                println!("    want {:?}", &b[..3]);
                break;
            }
        }
    }

    assert_eq!(got.len(), want.len(), "logit count");
    let n = cfg.unpadded_vocab_size.min(got.len());
    let worst = got[..n]
        .iter()
        .zip(&want[..n])
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0f32, f32::max);
    let arg = |v: &[f32]| {
        v[..n].iter().enumerate().fold(
            (0usize, f32::MIN),
            |a, (i, &x)| if x > a.1 { (i, x) } else { a },
        )
    };
    let (mi, mv) = arg(&got);
    let (wi, wv) = arg(&want);
    println!("mine argmax {mi} ({mv:.4}); reference argmax {wi} ({wv:.4})");
    println!("worst relative error over {n} real logits: {worst:.6}");
    assert_eq!(
        mi, wi,
        "the model must predict the same token as the reference"
    );
    assert!(worst < 1e-2, "logits diverge by {worst}");
}

/// The data for a `<name>.weight_bf16` slot, when a test supplies the plain
/// `<name>.weight`: as the loader does ([`Source::PackedBf16`]), the f32 weight is
/// packed two bf16 values to a word, the `[rows, words]` the slot declares. The
/// values are truncated to bf16 first, so a test's f32 weights need not be exact
/// ones; a host reference on the unrounded weights stays within bf16's 2^-8.
///
/// [`Source::PackedBf16`]: teeny_llm::models::inkling2::load
fn pack_bf16_slot(
    name: &str,
    params: &[(&str, &[f32])],
    declared: Option<&[usize]>,
) -> Option<Vec<f32>> {
    let base = name
        .strip_suffix("_bf16")
        .filter(|b| b.ends_with(".weight"))?;
    let &(_, values) = params.iter().find(|(n, _)| *n == base)?;
    let declared = declared?;
    assert_eq!(
        declared.len(),
        2,
        "{name} is declared {declared:?}, expected [rows, words]"
    );
    let truncated: Vec<f32> = values
        .iter()
        .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
        .collect();
    Some(
        teeny_llm::kernels::linear::pack_bf16_halves(&truncated, declared[0], declared[1] * 2)
            .unwrap_or_else(|e| panic!("{name}: {e}")),
    )
}
/// Each slot's declared shape, which `load::read` takes alongside the names.
fn declared_shapes(
    model: &teeny_runtime::model::RuntimeModel<'_>,
    slots: &[(String, usize, usize)],
) -> Vec<Vec<usize>> {
    slots
        .iter()
        .map(|(name, node, idx)| {
            model
                .param_shape(*node, *idx)
                .unwrap_or_else(|| panic!("{name} has no declared shape"))
                .to_vec()
        })
        .collect()
}

/// Rolling a step back leaves the engine as if the rolled-back tokens never ran: each
/// generated token is stepped together with two junk tokens, the first row's logits are
/// kept, and the junk is truncated away. Greedy generation must then match plain
/// decoding token for token. This is what speculative decoding relies on to verify a
/// draft and drop what the target rejects. (It was the chat example's `--rewind-check`.)
#[test]
#[ignore = "needs the checkpoint; set INKLING2_MODEL_DIR"]
fn test_rolling_back_junk_tokens_matches_plain_decoding() {
    use teeny_llm::models::inkling2::chat::Chat;
    use teeny_llm::models::inkling2::engine::Engine;
    use teeny_llm::models::inkling2::weights::Checkpoint;

    const GENERATED: usize = 8;
    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let chat = Chat::load(dir).expect("the chat template and tokenizer");
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("config")
        .text_config;
    let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");
    let device = runtime::open().expect("the device");
    let mut engine = Engine::load(&device, cfg, 1.0, &mut ck, 256).expect("loading the engine");
    let prompt = chat
        .prompt(
            &serde_json::json!([{"role": "user", "content": "What is the capital of France?"}]),
            Some("none"),
        )
        .expect("the prompt");

    let generate = |engine: &mut Engine<'_>, rewind: bool| -> Vec<u32> {
        use teeny_llm::models::inkling2::engine::MAX_TOKENS;
        engine.reset();
        let mut logits = Vec::new();
        for tokens in prompt.chunks(MAX_TOKENS) {
            logits = engine.step_many(&device, tokens).expect("the prompt");
        }
        let mut out = Vec::new();
        for _ in 0..GENERATED {
            let next = engine.pick(&logits);
            out.push(next);
            logits = if rewind {
                engine.keep_undo(true);
                let mut rows = engine
                    .step_many_logits(&device, &[next, 13, 42])
                    .expect("a step with junk");
                engine
                    .truncate(engine.len() - 2)
                    .expect("rolling the junk back");
                rows.swap_remove(0)
            } else {
                engine.step(&device, next).expect("a step")
            };
        }
        out
    };
    let plain = generate(&mut engine, false);
    let rewound = generate(&mut engine, true);
    assert_eq!(
        rewound, plain,
        "rolling back changed what the model generates"
    );
}

/// Inkling-2 split across the GPU and the CPU (teenygrad#497) computes what the CPU alone
/// does: each graph's outputs, on the inputs the CPU's engine gave it, and the same greedy
/// tokens on its own. The splits are the experts of every layer, and of 12, on the CPU, and
/// a placement from timings, which cuts inside the MoE blocks so values a custom op sizes
/// when it runs cross between the devices.
///
/// The logits aren't compared: rounding alone moves them by up to 5% of the largest, as the
/// int8 activations and the router amplify it through the 48 layer runs, and zeroing
/// layer 3's experts moves them by 7%. On a layer's own outputs, from the same
/// inputs, the two are 0.3% and at least 23%.
///
/// Point `INKLING2_MODEL_DIR` at the converted checkpoint `teeny-bench` and `teeny-api`
/// leave under `~/.cache/teeny/models`, which is mapped. The original download is repacked
/// in memory as it loads, and doesn't fit in 32 GB here.
///
///   INKLING2_MODEL_DIR=... cargo test --release -p teeny-llm --features inkling2,cuda,x86 \
///       --test test_inkling2_model -- --ignored test_a_split_across_the_gpu_and_cpu
#[cfg(all(feature = "cuda", feature = "x86"))]
#[test]
#[ignore = "needs the checkpoint; set INKLING2_MODEL_DIR"]
fn test_a_split_across_the_gpu_and_cpu_computes_what_the_cpu_does() {
    use teeny_llm::models::inkling2::chat::Chat;
    use teeny_llm::models::inkling2::engine::{Engine, MAX_TOKENS, On, SplitPlan, plan_offload};
    use teeny_llm::models::inkling2::weights::Checkpoint;
    use teeny_runtime::offload::Side;
    use teeny_runtime::split::{SplitDevice, SplitDevices};

    const GENERATED: usize = 8;
    /// The KV caches' length; every recorded run holds a copy of its layer's.
    const CONTEXT: usize = 64;
    /// A correct split's worst layer was measured at 0.28%, and the least a layer with its
    /// experts or router zeroed was off by is 23%.
    const TOLERANCE: f32 = 1e-2;
    let dir = std::env::var("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
    let dir = std::path::Path::new(&dir);
    let chat = Chat::load(dir).expect("the chat template and tokenizer");
    let cfg = teeny_llm::models::inkling2::Inkling2Config::load(&dir.join("config.json"))
        .expect("config")
        .text_config;
    let prompt = chat
        .prompt(
            &serde_json::json!([{"role": "user", "content": "What is the capital of France?"}]),
            Some("none"),
        )
        .expect("the prompt");
    let devices = SplitDevices::open("cuda:0,x86").expect("opening the GPU and the CPU");
    let sides = devices.sides().expect("the devices");
    let refs: Vec<&dyn SplitDevice<'_>> = sides.iter().map(|s| s.as_ref()).collect();
    let load = |plan: &SplitPlan| {
        let mut ck = Checkpoint::open(dir).expect("opening the checkpoint");
        Engine::load_split(&refs, plan, cfg.clone(), 1.0, &mut ck, CONTEXT)
            .unwrap_or_else(|e| panic!("loading across the devices ({plan:?}): {e:#}"))
    };
    let experts = |n| SplitPlan::cpu_experts(&cfg, n).expect("a plan");
    let (auto, _) = plan_offload(
        &refs,
        &cfg,
        CONTEXT,
        1.0,
        17 << 29,
        &teeny_runtime::tune::TuneOptions::default(),
        &|_| {},
    )
    .expect("placing from timings");

    // What the CPU alone answers, and every graph's inputs and outputs on the way. It goes
    // before the splits load: each engine holds its own copy of the CPU's weights.
    let (mut cpu_tokens, mut runs) = (Vec::new(), Vec::new());
    {
        let mut cpu = load(&SplitPlan::AllOn(Side::Host));
        let mut step = |tokens: &[u32]| {
            let (logits, r) = cpu.step_recorded(On::Split, tokens).expect("a step");
            runs.extend(r);
            cpu.pick(&logits)
        };
        let mut next = 0;
        for tokens in prompt.chunks(MAX_TOKENS) {
            next = step(tokens);
        }
        for _ in 0..GENERATED {
            cpu_tokens.push(next);
            next = step(&[next]);
        }
    }
    for (what, plan) in [
        (
            "every layer's experts on the CPU",
            experts(cfg.num_hidden_layers),
        ),
        ("12 layers' experts on the CPU", experts(12)),
        ("placed from timings", auto),
    ] {
        let mut split = load(&plan);
        let mut worst: std::collections::BTreeMap<&str, f32> = Default::default();
        for run in &runs {
            let off = split.replay(On::Split, run).expect("repeating a run");
            let w = worst.entry(&run.graph).or_default();
            *w = w.max(off);
        }
        println!("{what}: worst relative error {worst:?}");
        assert_eq!(
            worst.len(),
            cfg.num_hidden_layers + 3,
            "{what}: every graph is compared"
        );
        for (graph, w) in &worst {
            assert!(
                *w <= TOLERANCE,
                "{what}: {graph} is off by {w:.2e} on the CPU's inputs, over {TOLERANCE:.0e}"
            );
        }

        // Then the split on its own.
        let mut logits = Vec::new();
        for tokens in prompt.chunks(MAX_TOKENS) {
            logits = split.step_many(On::Split, tokens).expect("the prompt");
        }
        let mut split_tokens = Vec::new();
        for _ in 0..GENERATED {
            let next = split.pick(&logits);
            split_tokens.push(next);
            logits = split.step(On::Split, next).expect("a step");
        }
        assert_eq!(
            split_tokens, cpu_tokens,
            "{what}: the split generated other tokens"
        );
    }
}
