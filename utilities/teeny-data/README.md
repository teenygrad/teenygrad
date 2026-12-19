# teeny-data

Data loading for [teenygrad](https://teenygrad.org):

- **`hub`**: finds model snapshots in the Hugging Face cache and, with the `download` feature,
  downloads them (resumable, hash-checked) or reads their files remotely with range requests.
- **`convert`**: converts a checkpoint once and caches the result. Model crates implement
  `Converter`; one with a per-tensor form (`TensorConverter`) can run on a checkpoint streamed
  from the hub, so only the converted copy reaches the disk. `prepare` runs a chain of converters
  under a lock, renames output into place only when complete, and versions the cache.
- **`safetensors`**: memory-mapped `.safetensors` files.
- **`dataset`** (default feature): CSV datasets over HTTP.

Without default features the crate is pure Rust, so it cross-compiles for boards; `download`
adds an HTTP client whose TLS stack builds C code.

## Prerequisites

- **Rust**: any stable or nightly toolchain. No system-library or custom-compiler dependencies.

## Getting started

```toml
[dependencies]
teeny-data = "0"
```

See the module docs for the APIs.

## License

Apache-2.0. See [LICENSE](https://github.com/teenygrad/teenygrad/blob/main/LICENSE).
