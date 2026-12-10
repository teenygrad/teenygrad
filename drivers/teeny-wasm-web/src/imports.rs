// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.

//! The `env` imports a kernel module is instantiated with.

use js_sys::{Object, Reflect, WebAssembly};
use wasm_bindgen::{JsCast, JsValue};

/// `{ env: { memory, <math functions the module imports> } }`. Current teenyc kernels compute
/// math in the kernel and import only their memory; older ones (or `TEENYC_WASM_LIBM_MATH=1`)
/// import libm names such as `expf`, which come from `Math`.
pub(crate) fn for_module(
    module: &WebAssembly::Module,
    memory: &WebAssembly::Memory,
) -> Result<Object, JsValue> {
    let env = Object::new();
    Reflect::set(&env, &"memory".into(), memory)?;
    let math: JsValue = Reflect::get(&js_sys::global(), &"Math".into())?;
    for imp in WebAssembly::Module::imports(module).iter() {
        let module_name = Reflect::get(&imp, &"module".into())?
            .as_string()
            .unwrap_or_default();
        let kind = Reflect::get(&imp, &"kind".into())?
            .as_string()
            .unwrap_or_default();
        if module_name != "env" || kind != "function" {
            continue;
        }
        let name = Reflect::get(&imp, &"name".into())?
            .as_string()
            .unwrap_or_default();
        // `expf` and `exp` both map to Math.exp; the wasm side rounds f32 results.
        let base = name
            .strip_suffix('f')
            .filter(|b| has(&math, b))
            .unwrap_or(&name);
        let base = match base {
            "fabs" => "abs",
            "fmin" => "min",
            "fmax" => "max",
            other => other,
        };
        let f = Reflect::get(&math, &base.into())?;
        if !f.is_function() {
            return Err(JsValue::from_str(&format!(
                "kernel imports unknown function env.{name}"
            )));
        }
        Reflect::set(&env, &name.as_str().into(), &f)?;
    }
    let imports = Object::new();
    Reflect::set(&imports, &"env".into(), &env)?;
    Ok(imports)
}

fn has(math: &JsValue, name: &str) -> bool {
    Reflect::get(math, &name.into())
        .map(|f| f.is_function())
        .unwrap_or(false)
}

/// The global `crossOriginIsolated` flag.
pub(crate) fn cross_origin_isolated() -> bool {
    Reflect::get(&js_sys::global(), &"crossOriginIsolated".into())
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// `value` as an `Object`, or an error naming `what`.
pub(crate) fn object(value: JsValue, what: &str) -> Result<Object, JsValue> {
    value
        .dyn_into::<Object>()
        .map_err(|_| JsValue::from_str(&format!("{what} is not an object")))
}
