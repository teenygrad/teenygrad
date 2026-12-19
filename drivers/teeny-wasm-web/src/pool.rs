// Copyright (c) 2026 teenygrad (https://teenygrad.org).
// Licensed under the Apache License, Version 2.0.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::{Array, Int32Array, Object, Reflect};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{Blob, BlobPropertyBag, MessageEvent, Url, Worker};

use crate::runtime::{Arg, Kernel, Runtime};
use crate::{COUNTER_ADDR, RESERVED_BYTES, WORKER_STACK_BYTES, imports};

/// A Web Worker's whole program. A worker needs a script, so this one small piece stays
/// JavaScript; it is made into a Blob URL, so an app ships no extra file. Messages:
///   { type: 'init', memory, stackTop }   the shared memory and this worker's stack
///   { type: 'load', id, module, env }    instantiate a kernel (env: names of Math imports)
///   { type: 'launch', id, entry, args, grid, chunk, counter }
///       claim `chunk` program ids at a time from the i32 at `counter` until all are done
/// Only a launch is answered, with { type: 'done' }; a failure is answered with
/// { type: 'error', message } whatever the message was.
const WORKER_JS: &str = r#"
let memory = null, stackTop = 0;
const kernels = new Map();
onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') { memory = m.memory; stackTop = m.stackTop; return; }
    if (m.type === 'load') {
      const env = { memory };
      for (const [name, base] of m.env) env[name] = Math[base];
      const ex = new WebAssembly.Instance(m.module, { env }).exports;
      if (!ex.__stack_pointer) throw new Error('kernel does not export __stack_pointer; rebuild it with a current teenyc');
      kernels.set(m.id, ex);
      return;
    }
    if (m.type === 'launch') {
      const ex = kernels.get(m.id), fn = ex[m.entry];
      ex.__stack_pointer.value = stackTop;
      const [gx, gy, gz] = m.grid, total = gx * gy * gz;
      const counter = new Int32Array(memory.buffer), slot = m.counter >> 2;
      const args = m.args, n = args.length;
      const call = [...args, 0, 0, 0, gx, gy, gz];
      for (;;) {
        const start = Atomics.add(counter, slot, m.chunk);
        if (start >= total) break;
        const end = Math.min(total, start + m.chunk);
        for (let id = start; id < end; id++) {
          call[n] = id % gx; call[n + 1] = ((id / gx) | 0) % gy; call[n + 2] = (id / (gx * gy)) | 0;
          fn.apply(null, call);
        }
      }
      postMessage({ type: 'done' });
      return;
    }
    throw new Error('unknown message ' + m.type);
  } catch (err) {
    postMessage({ type: 'error', message: String(err && err.stack || err) });
  }
};
"#;

type Done = Box<dyn FnOnce(Result<(), String>)>;

struct Inflight {
    waiting: usize,
    error: Option<String>,
    done: Option<Done>,
}

/// A [`Runtime`] on a shared memory whose launches run on Web Workers. Each worker instantiates
/// every loaded kernel on the shared memory with its own stack; a launch hands out chunks of
/// program ids from an atomic counter, so faster cores take more.
pub struct Pool {
    runtime: Runtime,
    workers: Vec<Worker>,
    inflight: Rc<RefCell<Option<Inflight>>>,
    _onmessage: Vec<Closure<dyn FnMut(MessageEvent)>>,
    script_url: String,
}

impl Pool {
    /// Starts `workers` workers on a fresh shared memory. Needs a cross-origin isolated page
    /// ([`Runtime::threads_available`]).
    pub fn new(workers: usize) -> Result<Self, JsValue> {
        if !Runtime::threads_available() {
            return Err(JsValue::from_str(
                "the page is not cross-origin isolated (COOP same-origin + COEP require-corp), so there is no shared memory for workers",
            ));
        }
        let workers = workers.max(1);
        let runtime =
            Runtime::with_base(true, RESERVED_BYTES + workers as u32 * WORKER_STACK_BYTES)?;

        let parts = Array::of1(&JsValue::from_str(WORKER_JS));
        let opts = BlobPropertyBag::new();
        opts.set_type("text/javascript");
        let blob = Blob::new_with_str_sequence_and_options(&parts, &opts)?;
        let script_url = Url::create_object_url_with_blob(&blob)?;

        let inflight: Rc<RefCell<Option<Inflight>>> = Rc::new(RefCell::new(None));
        let mut list = Vec::with_capacity(workers);
        let mut handlers = Vec::with_capacity(workers);
        for i in 0..workers {
            let worker = Worker::new(&script_url)?;
            let state = inflight.clone();
            let handler = Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| {
                let data = e.data();
                let kind = Reflect::get(&data, &"type".into())
                    .ok()
                    .and_then(|v| v.as_string())
                    .unwrap_or_default();
                let mut slot = state.borrow_mut();
                let Some(f) = slot.as_mut() else { return };
                if kind == "error" {
                    let msg = Reflect::get(&data, &"message".into())
                        .ok()
                        .and_then(|v| v.as_string())
                        .unwrap_or_default();
                    f.error.get_or_insert(format!("worker {i}: {msg}"));
                }
                f.waiting = f.waiting.saturating_sub(1);
                if f.waiting == 0 {
                    let f = slot.take().expect("inflight launch");
                    drop(slot);
                    if let Some(done) = f.done {
                        done(f.error.map_or(Ok(()), Err));
                    }
                }
            });
            worker.set_onmessage(Some(handler.as_ref().unchecked_ref()));
            let init = Object::new();
            Reflect::set(&init, &"type".into(), &"init".into())?;
            Reflect::set(&init, &"memory".into(), &runtime.memory)?;
            Reflect::set(
                &init,
                &"stackTop".into(),
                &JsValue::from(RESERVED_BYTES + (i as u32 + 1) * WORKER_STACK_BYTES),
            )?;
            worker.post_message(&init)?;
            list.push(worker);
            handlers.push(handler);
        }
        Ok(Self {
            runtime,
            workers: list,
            inflight,
            _onmessage: handlers,
            script_url,
        })
    }

    /// How many workers run launches.
    pub fn workers(&self) -> usize {
        self.workers.len()
    }

    /// The pool's runtime: allocate, upload and read tensors through it.
    pub fn runtime(&mut self) -> &mut Runtime {
        &mut self.runtime
    }

    /// Loads a kernel (built with the threaded capability) on the main thread and in every worker.
    pub fn load(&mut self, bytes: &[u8]) -> Result<Kernel, JsValue> {
        let kernel = self.runtime.load(bytes)?;
        // The Math functions the module imports, as [name, Math property] pairs.
        let env = Array::new();
        let imports = imports::for_module(&kernel.module, &self.runtime.memory)?;
        let env_obj = Reflect::get(&imports, &"env".into())?;
        for key in Object::keys(&imports::object(env_obj.clone(), "env")?).iter() {
            let name = key.as_string().unwrap_or_default();
            if name == "memory" {
                continue;
            }
            let f = Reflect::get(&env_obj, &key)?;
            let base = Reflect::get(&f, &"name".into())?;
            env.push(&Array::of2(&key, &base));
        }
        let msg = Object::new();
        Reflect::set(&msg, &"type".into(), &"load".into())?;
        Reflect::set(&msg, &"id".into(), &JsValue::from(kernel.id))?;
        Reflect::set(&msg, &"module".into(), &kernel.module)?;
        Reflect::set(&msg, &"env".into(), &env)?;
        for w in &self.workers {
            w.post_message(&msg)?;
        }
        Ok(kernel)
    }

    /// Whether a launch is running (its `done` has not been called yet). Don't free or overwrite
    /// its buffers until it finishes.
    pub fn busy(&self) -> bool {
        self.inflight.borrow().is_some()
    }

    /// Runs `entry` once per program id in `grid` across the workers, then calls `done` (on the
    /// main thread). One launch at a time: starting another before `done` ran is an error.
    pub fn launch(
        &self,
        kernel: &Kernel,
        entry: &str,
        args: &[Arg],
        grid: [u32; 3],
        done: impl FnOnce(Result<(), String>) + 'static,
    ) -> Result<(), JsValue> {
        if self.inflight.borrow().is_some() {
            return Err(JsValue::from_str(
                "a launch is already running on this pool",
            ));
        }
        kernel.entry(entry)?;
        self.runtime.make_resident(kernel);
        let total = grid.iter().product::<u32>();
        let chunk = total.div_ceil(self.workers.len() as u32 * 8).max(1);
        Int32Array::new(&self.runtime.buffer()).set_index(COUNTER_ADDR / 4, 0);

        let call_args = Array::new();
        for a in args {
            call_args.push(&a.to_js());
        }
        let msg = Object::new();
        Reflect::set(&msg, &"type".into(), &"launch".into())?;
        Reflect::set(&msg, &"id".into(), &JsValue::from(kernel.id))?;
        Reflect::set(&msg, &"entry".into(), &entry.into())?;
        Reflect::set(&msg, &"args".into(), &call_args)?;
        Reflect::set(
            &msg,
            &"grid".into(),
            &Array::of3(&grid[0].into(), &grid[1].into(), &grid[2].into()),
        )?;
        Reflect::set(&msg, &"chunk".into(), &JsValue::from(chunk))?;
        Reflect::set(&msg, &"counter".into(), &JsValue::from(COUNTER_ADDR))?;
        *self.inflight.borrow_mut() = Some(Inflight {
            waiting: self.workers.len(),
            error: None,
            done: Some(Box::new(done)),
        });
        for w in &self.workers {
            w.post_message(&msg)?;
        }
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for w in &self.workers {
            w.terminate();
        }
        let _ = Url::revoke_object_url(&self.script_url);
    }
}
