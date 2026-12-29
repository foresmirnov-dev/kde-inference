# libkde-inference

Vendor-neutral local ML inference library for KDE / Qt 6 applications on Linux.

`libkde-inference` separates KDE applications from hardware-specific ML runtimes. Applications link **only** against `libkde-inference.so.0` (Qt 6 + `libdl`) and load standard `.onnx` models from a shared XDG catalog (`~/.local/share/ai-models/`). Hardware backends are discovered dynamically via `dlopen` plugins at runtime.

## Key Properties

- **Zero vendor lock-in:** applications never link directly to `libopenvino`, `libonnxruntime`, CUDA, ROCm, or vendor SDKs.
- **Dynamic backend plugins:**
  - `libkde_inference_openvino.so` — Intel NPU / Intel Arc GPU / CPU via OpenVINO (with persistent compiled-graph caching in `~/.cache/kde-inference/` and automatic NPU guard for dynamic ONNX shapes).
  - `libkde_inference_ort.so` — NVIDIA CUDA / AMD ROCm / MIGraphX / CPU via ONNX Runtime with automatic graceful fallback to CPU.
- **Shared model catalog:** resolves hardware-agnostic `.onnx` models from `~/.local/share/ai-models/` (optionally via the `npud` D-Bus broker `org.local.NpuBroker1`, with a zero-dependency local XDG fallback).
- **Cooperative accelerator scheduling:** optional RAII `AcceleratorLease` (`realtime`, `interactive`, `background`) so background indexing never starves live microphone denoising or interactive UI tools.

## Verified 4-Backend Benchmarks (Intel Core Ultra 255H + Arc 140T + Intel NPU)

Measured via `kde-inferctl matrix` on the exact same `.onnx` files without recompiling applications:

| Model | `openvino:NPU` | `openvino:GPU` | `openvino:CPU` | `onnxruntime:CPU` |
| :--- | :---: | :---: | :---: | :---: |
| `face-yunet` (`640×640`) | 18.0 ms | **3.76 ms** | 13.7 ms | 15.5 ms |
| `matting-u2netp` (`320×320`) | 71.6 ms | **14.2 ms** | 141.7 ms | 193.9 ms |
| `audio-dfn3` (`40 ms` frame, `pipewire-npu-denoise`) | **8.84 ms** (RTF 0.22) | 25.24 ms | 26.26 ms | 84.84 ms |

Numerical parity between `OpenVINO` and `ONNX Runtime` plugins is verified in `ctest` (`maxDiff < 1e-3`).

## Build & Install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

Verify discovered backends and run a live matrix check:

```bash
kde-inferctl backends
kde-inferctl matrix
```

## Using in a CMake / Qt 6 Application

```cmake
find_package(KdeInference REQUIRED)
target_link_libraries(my_app PRIVATE KdeInference::KdeInference)
```

See [examples/quickstart.cpp](examples/quickstart.cpp) for a minimal complete program.

## Ecosystem Showcase Applications

All built on `libkde-inference` with zero direct linkage to vendor ML runtimes:

1. **`kfilemetadata-ai-ocr`** — KFileMetaData / Baloo extractor plugin enabling native full-text search inside images, screenshots, and scanned PDFs directly from **Dolphin** and **KRunner** (dynamic multi-script OCR packs).
2. **`spectacle-npu`** — Smart screenshot tool: multilingual OCR, 1-click background cutout, and interactive face/PII/secrets redaction (`Gitleaks` MIT + `GLiNER-Multi-PII` Apache-2.0).
3. **`pipewire-npu-denoise`** — Real-time PipeWire virtual microphone noise suppression (`DeepFilterNet3`).
4. **`npud`** — Lightweight Rust D-Bus priority broker and shared XDG model catalog (`~/.local/share/ai-models/`).

## License

- Library & plugins: `LGPL-2.0-or-later`
- Build scripts: `BSD-3-Clause`
