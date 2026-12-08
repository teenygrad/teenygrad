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

/// Evaluates slices: the wasm kernel on the web, plain Rust elsewhere.
struct Evaluator {
    fields: Vec<Field>,
    #[cfg(target_arch = "wasm32")]
    web: Option<web::Web>,
    status: String,
}

impl Evaluator {
    fn new() -> Self {
        let fields = FIELDS.iter().map(|(_, b)| Field::parse(b).expect("embedded field parses")).collect();
        #[cfg(target_arch = "wasm32")]
        let (web, status) = match web::Web::new() {
            Ok(w) => (Some(w), String::new()),
            Err(e) => (None, format!("wasm kernel unavailable ({e}); using plain Rust")),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let status = String::new();
        Self {
            fields,
            #[cfg(target_arch = "wasm32")]
            web,
            status,
        }
    }

    /// The distances on an `N` × `N` slice at `pos` across `axis`, row-major from the top left.
    fn slice(&mut self, field: usize, axis: usize, pos: f32) -> Vec<f32> {
        let f = &self.fields[field];
        let points: Vec<[f32; 3]> = (0..N * N)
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
            .collect();
        let t0 = now_ms();
        let reference = |p: &[f32; 3]| f.eval(&f.encode(p));
        #[cfg(target_arch = "wasm32")]
        if let Some(web) = self.web.as_mut() {
            match web.run(field, f, &points) {
                Ok(d) => {
                    let t1 = now_ms();
                    let max_err = (0..points.len())
                        .step_by(97)
                        .map(|k| (d[k] - reference(&points[k])).abs())
                        .fold(0.0_f32, f32::max);
                    let t2 = now_ms();
                    for p in &points {
                        std::hint::black_box(reference(p));
                    }
                    let t3 = now_ms();
                    self.status = format!(
                        "{} points on the teenygrad wasm kernel ({}): {:.1} ms\nplain Rust forward pass: {:.1} ms\nmax |kernel − Rust| on sampled points: {:.1e}",
                        points.len(),
                        web.mode(),
                        t1 - t0,
                        t3 - t2,
                        max_err
                    );
                    return d;
                }
                Err(e) => self.status = format!("kernel failed: {e}"),
            }
        }
        let d: Vec<f32> = points.iter().map(reference).collect();
        self.status = format!("{} points in plain Rust: {:.1} ms (no wasm kernel natively)", points.len(), now_ms() - t0);
        d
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
    use std::cell::RefCell;
    use std::rc::Rc;

    use teeny_wasm_web::{imports_shared_memory, Arg, Kernel, Pool, Runtime};

    use crate::field::{Field, D_HID, D_IN, D_OUT};

    const KERNEL: &[u8] = include_bytes!("../fused_mlp.wasm");
    const ENTRY: &str = include_str!("../fused_mlp.entry");
    /// Rows each program handles (the kernel's BLOCK_M).
    const BM: usize = 2;

    enum Exec {
        Main(Runtime),
        #[allow(dead_code)]
        Workers(Pool),
    }

    pub struct Web {
        exec: Exec,
        kernel: Kernel,
        /// Which field's weights are uploaded, and their pointers.
        loaded: Option<(usize, Vec<u32>, u32)>,
        last: Rc<RefCell<Option<String>>>,
    }

    impl Web {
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
                return Err("the kernel needs shared memory, and this page is not cross-origin isolated".into());
            } else {
                Exec::Main(Runtime::new(false).map_err(err)?)
            };
            let kernel = match &mut exec {
                Exec::Main(rt) => rt.load(KERNEL),
                Exec::Workers(p) => p.load(KERNEL),
            }
            .map_err(err)?;
            Ok(Self { exec, kernel, loaded: None, last: Rc::new(RefCell::new(None)) })
        }

        pub fn mode(&self) -> String {
            match &self.exec {
                Exec::Main(_) => "main thread".into(),
                Exec::Workers(p) => format!("{} Web Workers", p.workers()),
            }
        }

        fn runtime(&mut self) -> &mut Runtime {
            match &mut self.exec {
                Exec::Main(rt) => rt,
                Exec::Workers(p) => p.runtime(),
            }
        }

        /// The kernel's distances for `points`, with `field`'s weights.
        pub fn run(&mut self, index: usize, field: &Field, points: &[[f32; 3]]) -> Result<Vec<f32>, String> {
            if self.loaded.as_ref().map(|l| l.0) != Some(index) {
                let rt = self.runtime();
                rt.reset();
                let params = field.padded_layers().iter().map(|t| rt.upload_f32(t)).collect();
                let mark = rt.mark();
                self.loaded = Some((index, params, mark));
            }
            let (_, params, mark) = self.loaded.clone().unwrap();
            let m = points.len();
            let mut xs = vec![0.0_f32; m * D_IN];
            for (k, p) in points.iter().enumerate() {
                let e = field.encode(p);
                xs[k * D_IN..k * D_IN + e.len()].copy_from_slice(&e);
            }
            let rt = self.runtime();
            rt.release_to(mark);
            let x = rt.upload_f32(&xs);
            let y = rt.alloc((m * D_OUT * 4) as u32);
            let _ = D_HID;
            let mut args = vec![Arg::Ptr(x)];
            args.extend(params.iter().map(|&p| Arg::Ptr(p)));
            args.extend([Arg::Ptr(y), Arg::I32(m as i32)]);
            let grid = [m.div_ceil(BM) as u32, 1, 1];
            match &self.exec {
                Exec::Main(rt) => rt.launch(&self.kernel, ENTRY.trim(), &args, grid).map_err(|e| format!("{e:?}"))?,
                Exec::Workers(p) => {
                    // A pool launch finishes asynchronously; the demo shows the previous frame's
                    // result until it lands. Kept simple: block-free, results read next call.
                    let last = self.last.clone();
                    p.launch(&self.kernel, ENTRY.trim(), &args, grid, move |r| {
                        *last.borrow_mut() = r.err();
                    })
                    .map_err(|e| format!("{e:?}"))?;
                }
            }
            let out = self.runtime().read_f32(y, m * D_OUT);
            Ok((0..m).map(|k| out[k * D_OUT]).collect())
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

    let compute = {
        let eval = eval.clone();
        move || {
            let mut e = eval.borrow_mut();
            let d = e.slice(field.get_untracked(), axis.get_untracked(), pos.get_untracked() as f32 / 100.0);
            dist.set(d);
            status.set(e.status.clone());
        }
    };
    compute();
    let compute = Rc::new(compute);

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
