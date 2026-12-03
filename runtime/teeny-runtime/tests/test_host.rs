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

//! The `host` backend on the machine running the tests: opening the device succeeds exactly
//! when the CPU is one `host` supports, and the default target is the detected one.

#![cfg(all(
    feature = "host",
    not(any(feature = "cuda", feature = "riscv", feature = "x86"))
))]

use teeny_core::compiler::Target as _;

#[cfg(target_arch = "x86_64")]
#[test]
fn test_host_opens_on_a_supported_x86_cpu_and_targets_it() {
    let supported = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    let device = teeny_runtime::open();
    println!(
        "host: {:?}",
        device
            .as_ref()
            .map(|_| "supported")
            .map_err(|e| e.to_string())
    );
    assert_eq!(device.is_ok(), supported, "{:?}", device.as_ref().err());
    if let Ok(device) = device {
        assert_eq!(teeny_runtime::BACKEND_NAME, "x86");
        if std::env::var_os("TEENYC_CAPABILITY").is_none() {
            let target = teeny_runtime::default_target(&device).unwrap();
            assert_eq!(target.target_cpu().as_deref(), Some("native"));
        }
    }
}

#[cfg(target_arch = "riscv64")]
#[test]
fn test_host_opens_on_a_supported_riscv_cpu_and_targets_it() {
    let detected = teeny_riscv::host::detect();
    println!("host: {detected:?}");
    let device = teeny_runtime::open();
    assert_eq!(
        device.is_ok(),
        detected.is_ok(),
        "{:?}",
        device.as_ref().err()
    );
    if let (Ok(device), Ok(capability)) = (device, detected) {
        assert_eq!(teeny_runtime::BACKEND_NAME, "riscv");
        if std::env::var_os("TEENYC_CAPABILITY").is_none() {
            let target = teeny_runtime::default_target(&device).unwrap();
            assert_eq!(target.target_cpu(), Some(capability.to_string()));
        }
    }
}
