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

// Erased units (teenygrad#390): a Linear compiled, fed and run through `teeny_runtime::unit`,
// on the K3's two core groups under QEMU, and on a GPU next to the x86 CPU.
//
//   TEENY_RISCV_GROUPS is set by the test itself:
//   cargo test -p teeny-kernels --no-default-features --features qemu,hardware,training \
//       --test test_units
//   cargo test -p teeny-kernels --features cuda,x86,hardware,training --test test_units

#![cfg(all(
    feature = "hardware",
    any(
        all(feature = "riscv", not(feature = "cuda")),
        all(feature = "cuda", feature = "x86")
    )
))]

use teeny_core::graph::{DtypeRepr, Graph, Op};
use teeny_core::model::LoweringMode;
use teeny_kernels::graph::TritonLowering;
use teeny_runtime::model::PackedArgs;
use teeny_runtime::unit::{Unit, UnitBuffer};

const ROWS: usize = 4;
const IN: usize = 32;
const OUT: usize = 16;

/// `x [4, 32] -> Linear 32->16`, with the Linear's node.
fn graph() -> (Graph, usize) {
    let mut g = Graph::new();
    let x = g.add_node(
        Op::Input,
        vec![],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(IN)],
    );
    let linear = g.add_node(
        Op::Linear {
            in_features: IN,
            out_features: OUT,
            has_bias: true,
        },
        vec![x],
        DtypeRepr::F32,
        vec![Some(ROWS), Some(OUT)],
    );
    (g, linear)
}

/// A value in [-1, 1) that differs from one index (and `salt`) to the next.
fn value(i: usize, salt: usize) -> f32 {
    ((i * 37 + salt * 11) % 64) as f32 / 32.0 - 1.0
}

fn weight() -> Vec<f32> {
    (0..OUT * IN).map(|i| value(i, 1)).collect()
}

fn bias() -> Vec<f32> {
    (0..OUT).map(|i| value(i, 2)).collect()
}

fn input() -> Vec<f32> {
    (0..ROWS * IN).map(|i| value(i, 3)).collect()
}

/// `x W^T + b`, with `W` as `[OUT, IN]`.
fn reference() -> Vec<f32> {
    let (w, b, x) = (weight(), bias(), input());
    (0..ROWS * OUT)
        .map(|i| {
            let (r, o) = (i / OUT, i % OUT);
            b[o] + (0..IN).map(|k| x[r * IN + k] * w[o * IN + k]).sum::<f32>()
        })
        .collect()
}

/// A buffer of `data` from `unit`.
fn filled<'a>(unit: &dyn Unit<'a>, data: &[f32]) -> UnitBuffer<'a> {
    let mut buffer = unit.alloc(data.len()).expect("alloc");
    buffer.to_device(data).expect("to_device");
    buffer
}

/// The Linear compiled for `unit`, queued on it with buffers from it, and read back.
fn linear_on<'a>(unit: &dyn Unit<'a>) -> Vec<f32> {
    let (g, linear) = graph();
    let (dag, graph_to_dag) = TritonLowering::new()
        .lower_with_mapping(&g, LoweringMode::Inference)
        .expect("lowering");
    let op = &dag.node(graph_to_dag[linear]).value;
    let runtime_op = op.runtime_op().expect("the Linear runs a kernel");
    let program = unit
        .compile(op.as_ref(), false)
        .unwrap_or_else(|e| panic!("compiling for {}: {e:#}", unit.info().name));

    let (x, w, b) = (
        filled(unit, &input()),
        filled(unit, &weight()),
        filled(unit, &bias()),
    );
    let out_shape = [ROWS, OUT];
    let stride = runtime_op.forward_output_row_stride(&out_shape);
    let out = unit.alloc(ROWS * stride).expect("alloc");
    let mut args = PackedArgs::default();
    runtime_op.pack_args(
        &[(x.as_raw_ptr(), &[ROWS, IN][..])],
        &[w.as_raw_ptr(), b.as_raw_ptr()],
        out.as_raw_ptr(),
        &out_shape,
        stride as i32,
        &mut args,
    );
    unit.queue(program, runtime_op.grid(&out_shape), args)
        .unwrap_or_else(|e| panic!("queueing on {}: {e:#}", unit.info().name));
    unit.finish().expect("finish");

    let mut rows = vec![0.0; ROWS * stride];
    out.to_host(&mut rows).expect("to_host");
    rows.chunks(stride)
        .flat_map(|row| row[..OUT].iter().copied())
        .collect()
}

fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{name}[{i}] = {g}, want {w}"
        );
    }
}

/// The K3's `x100` and `a100` groups, faked under QEMU: two units of one device, so one
/// buffer type and one memory domain, each running the Linear compiled for its own cores.
#[cfg(all(feature = "riscv", not(feature = "cuda")))]
#[test]
fn test_k3_groups_still_share_a_buffer_type() {
    use teeny_core::device::topology::MemoryDomain;
    use teeny_runtime::unit::Units;

    dotenv::dotenv().ok();
    // Safety: this binary's only test, so nothing else reads the environment meanwhile.
    unsafe { std::env::set_var("TEENY_RISCV_GROUPS", "x100:1,a100:1") };
    let device = teeny_runtime::open().expect("opening the device");
    let mut units = Units::new();
    units
        .add::<teeny_runtime::backends::Riscv>(&device)
        .expect("the device's units");

    let want = reference();
    for name in ["x100", "a100"] {
        let unit = units
            .by_name(name)
            .unwrap_or_else(|| panic!("no unit {name}"));
        assert_eq!(unit.domain(), MemoryDomain::Host, "{name}");
        let buffer = unit.alloc(1).expect("alloc");
        assert!(
            matches!(buffer, UnitBuffer::Riscv(_)),
            "{name} allocated a {} buffer",
            buffer.backend()
        );
        assert_close(name, &linear_on(unit), &want);
    }
    assert_eq!(units.domains(), vec![MemoryDomain::Host]);
}

/// A GPU and the x86 CPU side by side: the GPU's unit in its own memory, the CPU's in the
/// host's, each with its own buffer type, and the same Linear agreeing on both.
#[cfg(all(feature = "cuda", feature = "x86"))]
#[test]
fn test_cuda_and_cpu_units_report_different_domains() {
    use teeny_core::device::backend::Backend;
    use teeny_core::device::topology::MemoryDomain;
    use teeny_runtime::backends::{Cuda, X86};
    use teeny_runtime::unit::Units;

    dotenv::dotenv().ok();
    let gpu = teeny_runtime::open().expect("opening the GPU");
    let cpu = <X86 as Backend>::Device::new(Default::default());
    let mut units = Units::new();
    units.add::<Cuda>(&gpu).expect("the GPU's units");
    units.add::<X86>(&cpu).expect("the CPU's units");

    let (gpu_unit, cpu_unit) = {
        let mut all = units.iter();
        (
            all.next().expect("a GPU unit"),
            all.next().expect("a CPU unit"),
        )
    };
    assert!(
        matches!(gpu_unit.domain(), MemoryDomain::Device(_)),
        "{:?}",
        gpu_unit.domain()
    );
    assert_eq!(cpu_unit.domain(), MemoryDomain::Host);
    assert_eq!(units.domains().len(), 2);
    assert!(matches!(
        gpu_unit.alloc(1).expect("alloc"),
        UnitBuffer::Cuda(_)
    ));
    assert!(matches!(
        cpu_unit.alloc(1).expect("alloc"),
        UnitBuffer::X86(_)
    ));

    let want = reference();
    assert_close("cuda", &linear_on(gpu_unit), &want);
    assert_close("x86", &linear_on(cpu_unit), &want);
}
