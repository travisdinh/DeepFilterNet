# Changelog

## Unreleased (0.5.7)

Toolchain and dependency modernization. The `deep-filter` CLI output for DeepFilterNet3 and
DeepFilterNet3 low-latency matches the previous release within 1e-4 (max abs difference about 3e-5).
The DeepFilterNet2 ONNX archives still fail to load in tract at the ERB decoder, as before.

### Breaking

- **Python >= 3.10** (was >= 3.8). Python 3.8 and 3.9 are no longer supported; wheels are built for
  cp310 to cp313. numpy >= 1.26. pytorch >= 2.4 (tested with 2.11).
- **Rust >= 1.91** (MSRV, declared as `rust-version` in every crate and checked in CI).
- Audio file I/O in the Python package uses `soundfile` instead of torchaudio `load`/`save`/`info`
  (torchaudio >= 2.9 removed them). `torchaudio` is still used for resampling and filters.
- Checkpoints are loaded with `torch.load(..., weights_only=True)`.
- Data loading with a fixed seed draws different random streams than before because `rand` moved
  from 0.8 to 0.9. Training runs are not bit-reproducible across this change.

### Dependencies

- Rust: tract 0.21 -> 0.23, ndarray 0.15 -> 0.17, rubato 0.14/0.15 -> 5.1, rand 0.8 -> 0.9,
  thiserror 1 -> 2, wasm-bindgen 0.2.87 -> 0.2.130, pyo3 and numpy 0.20 -> 0.30,
  hdf5 (git revision) -> `hdf5-metno` 0.15 from crates.io.
- Demo: iced 0.12 -> 0.14, cpal 0.15 -> 0.18, ringbuf 0.3 -> 0.6 (fixes RUSTSEC-2026-0293).
  The `static mut` globals in the demo and the LADSPA plugin are now `Mutex`/`Arc` state.
- `cargo audit` reports 0 vulnerabilities (12 before).

### CI and release

- Release wheels: cp310 to cp313 with maturin >= 1.9, < 2.
- GitHub Actions use current runner images and run the Rust build on stable and on the MSRV.
- The wasm package is built with a `wasm-bindgen` CLI pinned to the version in `Cargo.lock`.
