//! A slice through a neural signed distance field, evaluated by teenygrad's fused 4-layer MLP
//! WebAssembly kernel (`fused_mlp4_tanh_forward`, built by `teeny-wasm`'s `sdf_demo_kernel`
//! example) through `teeny-wasm-web`, and drawn on an NSH canvas.
//!
//! On the web the kernel runs on Web Workers ([`teeny_wasm_web::Pool`]) when the page is cross-origin
//! isolated and the kernel was compiled with threads, else on the main thread
//! ([`teeny_wasm_web::Runtime`]). Natively the same forward pass runs in plain Rust.

mod field;

use std::cell::RefCell;
use std::rc::Rc;

use nsh_core::element::desktop::window as app_window;
use nsh_core::prelude::*;

use crate::field::Field;

#[native_module("teeny-wasm-demo/native")]
fn native(registry: &mut Registry) {
    registry.register::<App>();
}

/// The fields, from the SiL site.
const FIELDS: [(&str, &[u8]); 3] = [
    ("model", include_bytes!("../fields/model.sdf")),
    ("chip", include_bytes!("../fields/chip.sdf")),
    ("terrain", include_bytes!("../fields/terrain.sdf")),
];
/// Samples per side of the slice.
const N: usize = 96;

/// A finished slice: its distances and a status line.
type Deliver = Box<dyn FnOnce(Vec<f32>, String)>;

/// Evaluates slices: the wasm kernel on the web, plain Rust elsewhere.
struct Evaluator {
    fields: Vec<Rc<Field>>,
    #[cfg(target_arch = "wasm32")]
    web: Result<web::Web, String>,
}

/// The sample points of an `N` × `N` slice at `pos` across `axis`, row-major from the top left.
fn slice_points(axis: usize, pos: f32) -> Vec<[f32; 3]> {
    (0..N * N)
        .map(|k| {
            let (i, j) = (k % N, k / N);
            let u = (i as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let v = 1.0 - (j as f32 + 0.5) / N as f32 * 2.0;
            match axis {
                2 => [u, v, pos],
                1 => [u, pos, v],
                _ => [pos, u, v],
            }
        })
        .collect()
}

/// The plain Rust forward pass over `points`, and how long it took.
fn reference(f: &Field, points: &[[f32; 3]]) -> (Vec<f32>, f64) {
    let t0 = now_ms();
    let d = points.iter().map(|p| f.eval(&f.encode(p))).collect();
    (d, now_ms() - t0)
}

impl Evaluator {
    fn new() -> Self {
        Self {
            fields: FIELDS.iter().map(|(_, b)| Rc::new(Field::parse(b).expect("embedded field parses"))).collect(),
            #[cfg(target_arch = "wasm32")]
            web: web::Web::new(),
        }
    }

    /// Evaluates a slice and hands it to `deliver`: at once on the main thread or natively, or when
    /// the worker pool finishes. Returns false (and drops `deliver`) while a pool launch is running.
    fn slice(&mut self, field: usize, axis: usize, pos: f32, deliver: Deliver) -> bool {
        let f = self.fields[field].clone();
        let points = slice_points(axis, pos);
        #[cfg(target_arch = "wasm32")]
        match self.web.as_mut() {
            Ok(web) => {
                if web.busy() {
                    return false;
                }
                let mode = web.mode();
                let fc = f.clone();
                let inputs = points.clone();
                let finish = move |d: Result<(Vec<f32>, web::Timings), String>| {
                    let (d, t) = match d {
                        Ok(d) => d,
                        Err(e) => {
                            let (r, _) = reference(&fc, &points);
                            return deliver(r, format!("kernel failed: {e}"));
                        }
                    };
                    let (r, rust_ms) = reference(&fc, &points);
                    let max_err = d.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
                    deliver(
                        d,
                        format!(
                            "{n} points on the teenygrad wasm kernel ({mode}): {:.2} ms ({:.2} µs/point)\nencode inputs {:.2} ms · copy in {:.2} ms · read out {:.2} ms\nplain Rust forward pass (encode + MLP): {rust_ms:.1} ms\nmax |kernel − Rust| over all points: {max_err:.1e}",
                            t.kernel,
                            t.kernel * 1e3 / r.len() as f64,
                            t.encode,
                            t.upload,
                            t.read,
                            n = r.len()
                        ),
                    )
                };
                if let Err(e) = web.run(field, &f, &inputs, Box::new(finish)) {
                    log_error(&e);
                }
                return true;
            }
            Err(e) => {
                let (d, ms) = reference(&f, &points);
                deliver(d, format!("wasm kernel unavailable ({e}); plain Rust: {ms:.1} ms"));
                return true;
            }
        }
        #[allow(unreachable_code)]
        {
            let (d, ms) = reference(&f, &points);
            let n = d.len();
            deliver(d, format!("{n} points in plain Rust: {ms:.1} ms (no wasm kernel natively)"));
            true
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn log_error(e: &str) {
    if let Ok(console) = js_sys::Reflect::get(&js_sys::global(), &"console".into()) {
        if let Ok(f) = js_sys::Reflect::get(&console, &"error".into()) {
            let _ = js_sys::Function::from(f).call1(&console, &e.into());
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    js_sys::Reflect::get(&js_sys::global(), &"performance".into())
        .ok()
        .and_then(|p| {
            let now = js_sys::Reflect::get(&p, &"now".into()).ok()?;
            js_sys::Function::from(now).call0(&p).ok()?.as_f64()
        })
        .unwrap_or_else(js_sys::Date::now)
}

#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

#[cfg(target_arch = "wasm32")]
mod web {
    use teeny_wasm_web::{imports_shared_memory, Arg, Kernel, Pool, Runtime};

    use crate::field::{Field, D_IN, D_OUT};
    use crate::now_ms;

    /// Where a slice's time went, in milliseconds (all on the main thread but `kernel`).
    pub struct Timings {
        /// Position encoding into the padded input rows.
        pub encode: f64,
        /// Copying the inputs into the kernels' memory.
        pub upload: f64,
        /// The launch, until its output is ready.
        pub kernel: f64,
        /// Copying the distances back out.
        pub read: f64,
    }

    const KERNEL: &[u8] = include_bytes!("../fused_mlp.wasm");
    const ENTRY: &str = include_str!("../fused_mlp.entry");
    /// Rows each program handles (the kernel's BLOCK_M).
    const BM: usize = 2;

    enum Exec {
        Main(Runtime),
        Workers(Pool),
    }

    pub struct Web {
        exec: Exec,
        kernel: Kernel,
        /// Which field's weights are uploaded, their pointers, and the allocation mark after them.
        loaded: Option<(usize, Vec<u32>, u32)>,
    }

    impl Web {
        /// The worker pool for a threaded kernel on a cross-origin isolated page, else the main
        /// thread. A threaded kernel on a page without shared memory can't run at all.
        pub fn new() -> Result<Self, String> {
            let shared = imports_shared_memory(KERNEL);
            let err = |e: js_sys::wasm_bindgen::JsValue| format!("{e:?}");
            let mut exec = if shared && Runtime::threads_available() {
                let workers = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
                    .and_then(|n| js_sys::Reflect::get(&n, &"hardwareConcurrency".into()))
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(4.0) as usize;
                Exec::Workers(Pool::new(workers.clamp(1, 8)).map_err(err)?)
            } else if shared {
                return Err("the kernel is threaded and this page is not cross-origin isolated".into());
            } else {
                Exec::Main(Runtime::new(false).map_err(err)?)
            };
            let kernel = match &mut exec {
                Exec::Main(rt) => rt.load(KERNEL),
                Exec::Workers(p) => p.load(KERNEL),
            }
            .map_err(err)?;
            Ok(Self { exec, kernel, loaded: None })
        }

        pub fn mode(&self) -> String {
            match &self.exec {
                Exec::Main(_) => "main thread".into(),
                Exec::Workers(p) => format!("{} Web Workers", p.workers()),
            }
        }

        pub fn busy(&self) -> bool {
            matches!(&self.exec, Exec::Workers(p) if p.busy())
        }

        fn runtime(&mut self) -> &mut Runtime {
            match &mut self.exec {
                Exec::Main(rt) => rt,
                Exec::Workers(p) => p.runtime(),
            }
        }

        /// Runs the kernel on `points` with `field`'s weights, and calls `done` with the
        /// distances: before returning on the main thread, when the workers finish on the pool.
        pub fn run(
            &mut self,
            index: usize,
            field: &Field,
            points: &[[f32; 3]],
            done: Box<dyn FnOnce(Result<(Vec<f32>, Timings), String>)>,
        ) -> Result<(), String> {
            if self.loaded.as_ref().map(|l| l.0) != Some(index) {
                let rt = self.runtime();
                rt.reset();
                let params = field.padded_layers().iter().map(|t| rt.upload_f32(t)).collect();
                let mark = rt.mark();
                self.loaded = Some((index, params, mark));
            }
            let (_, params, mark) = self.loaded.clone().expect("weights loaded above");
            let m = points.len();
            let t0 = now_ms();
            let mut xs = vec![0.0_f32; m * D_IN];
            for (k, p) in points.iter().enumerate() {
                let e = field.encode(p);
                xs[k * D_IN..k * D_IN + e.len()].copy_from_slice(&e);
            }
            let t1 = now_ms();
            let rt = self.runtime();
            rt.release_to(mark);
            let x = rt.upload_f32(&xs);
            let t2 = now_ms();
            let y = rt.alloc((m * D_OUT * 4) as u32);
            let view = rt.view();
            let mut args = vec![Arg::Ptr(x)];
            args.extend(params.iter().map(|&p| Arg::Ptr(p)));
            args.extend([Arg::Ptr(y), Arg::I32(m as i32)]);
            let grid = [m.div_ceil(BM) as u32, 1, 1];
            // Called when the launch finishes: on the pool that is when the last worker's message
            // reaches the main thread, so the kernel time includes the workers' round trip.
            let read = move || {
                let t3 = now_ms();
                let out = view.read_f32(y, m * D_OUT);
                let d = (0..m).map(|k| out[k * D_OUT]).collect::<Vec<f32>>();
                let timings = Timings { encode: t1 - t0, upload: t2 - t1, kernel: t3 - t2, read: now_ms() - t3 };
                (d, timings)
            };
            match &self.exec {
                Exec::Main(rt) => {
                    let r = rt.launch(&self.kernel, ENTRY.trim(), &args, grid).map_err(|e| format!("{e:?}"));
                    done(r.map(|()| read()));
                }
                Exec::Workers(p) => p
                    .launch(&self.kernel, ENTRY.trim(), &args, grid, move |r| done(r.map(|()| read())))
                    .map_err(|e| format!("{e:?}"))?,
            }
            Ok(())
        }
    }
}

/// Colours a distance like the site: orange inside, blue outside, contour bands, a dark surface.
fn color(d: f32) -> u32 {
    let band = 0.5 + 0.5 * (d * 60.0).cos();
    let t = (d.abs() * 3.0).min(1.0);
    let c = if d < 0.0 { [235.0, 120.0 + 80.0 * t, 40.0] } else { [40.0, 110.0 + 90.0 * t, 220.0] };
    let edge = if d.abs() < 0.006 { 0.0 } else { 1.0 };
    let ch = |v: f32| (edge * v * (0.75 + 0.25 * band)) as u32;
    (ch(c[0]) << 16) | (ch(c[1]) << 8) | ch(c[2])
}

fn paint(dist: &[f32], w: f32, h: f32) -> Painter {
    let side = w.min(h);
    let cell = side / N as f32;
    let (ox, oy) = ((w - side) / 2.0, (h - side) / 2.0);
    let mut p = Painter::new().fill_color(rgb(0x111111)).fill_rect(0.0, 0.0, w, h);
    for (k, &d) in dist.iter().enumerate() {
        let (i, j) = ((k % N) as f32, (k / N) as f32);
        // One pixel of overlap hides seams between cells.
        p = p.fill_color(rgb(color(d))).fill_rect(ox + i * cell, oy + j * cell, cell + 0.5, cell + 0.5);
    }
    p
}

fn button(label: impl Fn() -> String + 'static, on: impl Fn() + 'static) -> impl IntoElement {
    view()
        .role(AccessibilityRole::Button)
        .bg(rgb(0x2a2a2a))
        .on_press(on)
        .child(text(label).text_color(rgb(0xf0f0f0)))
}

#[component]
pub fn App() -> impl IntoElement {
    let eval = Rc::new(RefCell::new(Evaluator::new()));
    let field = signal(0_usize);
    let axis = signal(2_usize);
    let pos = signal(0_i32); // hundredths
    let size = signal((0.0_f32, 0.0_f32));
    let dist = signal(Vec::<f32>::new());
    let status = signal(String::new());

    // Finished slices land in a mailbox the component drains on a timer: a pool launch finishes
    // in a worker's message handler, outside NSH's reactive runtime, where signals can't be set.
    // A press while the pool is busy is remembered and computed once the running slice lands.
    let mailbox: Rc<RefCell<Option<(Vec<f32>, String)>>> = Rc::new(RefCell::new(None));
    let pending = Rc::new(std::cell::Cell::new(false));
    let compute: Rc<dyn Fn()> = {
        let eval = eval.clone();
        let pending = pending.clone();
        let mailbox = mailbox.clone();
        Rc::new(move || {
            let mb = mailbox.clone();
            let deliver: Deliver = Box::new(move |d, s| *mb.borrow_mut() = Some((d, s)));
            let started = eval.borrow_mut().slice(
                field.get_untracked(),
                axis.get_untracked(),
                pos.get_untracked() as f32 / 100.0,
                deliver,
            );
            pending.set(!started);
        })
    };
    {
        let compute = compute.clone();
        set_interval(std::time::Duration::from_millis(16), move || {
            if let Some((d, s)) = mailbox.borrow_mut().take() {
                dist.set(d);
                status.set(s);
            }
            if pending.get() {
                compute();
            }
        });
    }
    compute();

    let content = move || {
        let mut controls = view().flex_row().items_center();
        for (i, (name, _)) in FIELDS.iter().enumerate() {
            let c = compute.clone();
            controls = controls.child(button(
                move || if field.get() == i { format!("[{name}]") } else { format!(" {name} ") },
                move || {
                    field.set(i);
                    c();
                },
            ));
        }
        for (i, name) in ["x", "y", "z"].iter().enumerate() {
            let c = compute.clone();
            controls = controls.child(button(
                move || if axis.get() == i { format!("[{name}]") } else { format!(" {name} ") },
                move || {
                    axis.set(i);
                    c();
                },
            ));
        }
        for (delta, label) in [(-10, " −0.1 "), (10, " +0.1 ")] {
            let c = compute.clone();
            controls = controls.child(button(
                move || label.to_string(),
                move || {
                    pos.update(|p| *p = (*p + delta).clamp(-100, 100));
                    c();
                },
            ));
        }
        controls = controls.child(text(move || format!("  slice at {:+.2}", pos.get() as f32 / 100.0)).text_color(rgb(0xd0d0d0)));

        view()
            .size_full()
            .flex_1()
            .bg(rgb(0x111111))
            .child(text("teenygrad · fused MLP WebAssembly kernel · neural SDF slice").text_color(rgb(0xf2f2f2)))
            .child(controls)
            .child(
                canvas(move || {
                    let (w, h) = size.get();
                    paint(&dist.get(), w, h)
                })
                .flex_1()
                .on_layout(move |b: &Bounds<Points>| size.set((b.size.width.0, b.size.height.0))),
            )
            .child(text(move || status.get()).text_color(rgb(0xc8c8c8)))
    };
    app_window().id("main").content(content)
}
