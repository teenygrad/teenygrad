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

//! Inkling-2's linears on int8 activations (`INKLING2_W8A8_LINEARS=1`). One test, in a
//! binary of its own, because it sets that variable for the whole process.

#![cfg(feature = "inkling2")]

use teeny_core::graph::{DtypeRepr, Op, SymTensor};
use teeny_kernels::nn::mlp::{linear_w8a8::LinearW8a8Op, quant_token::QuantTokenI8Op};
use teeny_llm::models::inkling2::Inkling2Config;
use teeny_llm::models::inkling2::model::{build_q_proj, build_router};

/// How many quantisers and int8-by-int8 linears the query projection and the router record
/// on one activation.
fn recorded() -> (usize, usize) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/inkling2-mini-config.json"
    );
    let cfg = Inkling2Config::load(path.as_ref()).unwrap().text_config;
    let (x, graph) = SymTensor::input(DtypeRepr::F32, vec![Some(2), Some(cfg.hidden_size)]);
    build_q_proj::<f32>(&cfg, &x);
    build_router::<f32>(&cfg, &x);
    let (mut quantisers, mut linears) = (0, 0);
    for node in &graph.borrow().nodes {
        if let Op::Custom { data } = &node.op {
            quantisers += usize::from(data.downcast_ref::<QuantTokenI8Op<f32>>().is_some());
            linears += usize::from(data.downcast_ref::<LinearW8a8Op<f32>>().is_some());
        }
    }
    (quantisers, linears)
}

#[test]
fn test_w8a8_linears_are_opt_in_and_share_one_quantiser() {
    assert_eq!(recorded(), (0, 0), "off by default");
    // SAFETY: this is the binary's only test, so nothing else reads the environment now.
    unsafe { std::env::set_var("INKLING2_W8A8_LINEARS", "1") };
    assert_eq!(recorded(), (1, 2), "two linears on one activation");
}
