# libkde-inference

Vendor-neutral local ML inference library for KDE / Qt 6 applications on Linux.

`libkde-inference` separates KDE applications from hardware-specific ML runtimes. Applications link **only** against `libkde-inference.so.0` (Qt 6 + `libdl`) and load standard `.onnx` models from a shared XDG catalog (`~/.local/share/ai-models/`). Hardware backends are discovered dynamically via `dlopen` plugins over a **stable pure-C11 plugin ABI (`plugin_c_abi.h`)**.

## Key Properties

- **Zero vendor lock-in:** applications never link directly to `libopenvino`, `libonnxruntime`, CUDA, ROCm, or vendor SDKs.
- **Stable C11 plugin ABI (`KDE_INFERENCE_PLUGIN_ABI_VERSION = 1`):** backend `.so` plugins export a single C symbol `kde_inference_plugin_v1_entry` returning a versioned `KdeInferencePluginVTable` (`abi_version` + `struct_size`). No C++ STL types, Qt objects, or C++ exceptions cross the `.so` boundary — distro packagers can rebuild plugins independently across compiler / `libstdc++` upgrades without breaking the host library.
- **Full tensor type & scalar support:** C11 ABI and C++ API support `F32`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U8`, `BOOL` and 0D scalars (`rank == 0 -> 1 element`).
- **Thread-safe inference:** OpenVINO plugin uses a thread-safe `ov::InferRequest` pool for concurrent calls; plugin outputs are always freed inside the owning plugin via `free_outputs()`.
- **Unified user preferences (`~/.config/kde-local-airc`):** when a caller requests `DeviceKind::Auto` / `backend = "auto"` and no `KDE_INFERENCE_DEVICE` / `KDE_INFERENCE_BACKEND` environment override is set, `Engine::loadModel()` reads `[Inference] PreferredDevice` and `[Inference] PreferredBackend` from `~/.config/kde-local-airc` (KConfig format, with fallback to `~/.config/kde-local-ai.conf`).
- **Shared model catalog & optional `npud`:** resolves `.onnx` models from `~/.local/share/ai-models/` (and `/usr/local/share/ai-models/`, `/usr/share/ai-models/`), optionally coordinated by `npud` (`org.local.NpuBroker1`). When `npud` is not running, `AcceleratorLease::acquire()` is a safe no-op; when queued, lease waiting runs on an isolated private D-Bus thread without ever calling `QCoreApplication::processEvents()`.

## Stable C11 Plugin ABI (For Distro Maintainers & Third-Party Backends)

The plugin boundary is defined in [include/kde_inference/plugin_c_abi.h](include/kde_inference/plugin_c_abi.h), which compiles cleanly under strict ISO C11 (`gcc -std=c11 -Wall -Wextra -Werror -Wpedantic`) with zero C++ or Qt headers:

- **Single exported entry point:** `const KdeInferencePluginVTable *kde_inference_plugin_v1_entry(void);`
- **Layout & version negotiation:** the loader checks `abi_version == 1` and `struct_size >= sizeof(KdeInferencePluginVTable)` before invoking any callback, cleanly rejecting incompatible or legacy `.so` files with a diagnostic log instead of UB.
- **Exception-free boundary:** every vtable function returns `KdeInferStatus` (`KdeInferErrorCode` + `char err_buf[512]`); all C++ exceptions inside OpenVINO or ONNX Runtime are caught inside the plugin.
- **Memory ownership:** all output buffers returned by `run_session()` are released by the same plugin's `free_outputs()` callback, and every `Session` holds a `std::shared_ptr` to its loaded plugin handle.

## Supported Backends & Accelerators

Backends are built automatically when their development headers/libraries are present at configure time and loaded dynamically at runtime:

| Backend Plugin | Hardware / Execution Provider | Device Selection | Notes |
| :--- | :--- | :--- | :--- |
| `libkde_inference_openvino.so` | **Intel NPU** (Core Ultra) | `openvino:NPU` | Persistent compiled-graph cache in `~/.cache/kde-inference/`; automatic NPU guard falls back to GPU/CPU on unsupported dynamic ONNX shapes. |
| `libkde_inference_openvino.so` | **Intel Arc / Integrated GPU** | `openvino:GPU` | Supports `preferFloat32` precision hint for ViT / quantized graphs. |
| `libkde_inference_openvino.so` | **x86_64 / ARM CPU** | `openvino:CPU` | Always available when OpenVINO runtime is installed; thread-safe `ov::InferRequest` pool. |
| `libkde_inference_ort.so` | **NVIDIA GPU (CUDA)** | `onnxruntime:CUDA` | Uses `CUDAExecutionProvider` when built into the system ONNX Runtime package. |
| `libkde_inference_ort.so` | **AMD GPU (ROCm)** | `onnxruntime:ROCm` | Uses `ROCMExecutionProvider` when built into the system ONNX Runtime package. |
| `libkde_inference_ort.so` | **AMD GPU (MIGraphX)** | `onnxruntime:MIGraphX` | Uses `MIGraphXExecutionProvider` when available in ONNX Runtime. |
| `libkde_inference_ort.so` | **CPU (XNNPACK)** | `onnxruntime:XNNPACK` | Automatically attached on CPU when `XnnpackExecutionProvider` is compiled in. |
| `libkde_inference_ort.so` | **CPU (fallback)** | `onnxruntime:CPU` | Universal fallback with `DisableCpuMemArena()` and bounded intra-op threads to avoid unbounded RSS growth in long-lived daemons. |
| `libkde_inference_ort.so` | **WebGPU EP (optional hook)** | `onnxruntime:WebGPU` | Passive hook: attached via `AppendExecutionProvider("WebGPU", {})` **only** if the installed ONNX Runtime was custom-built with Dawn/WebGPU enabled (`WebGpuExecutionProvider` present in `Ort::GetAvailableProviders()`). Standard Linux distro ORT packages do **not** ship WebGPU/Dawn by default and fall back cleanly to CUDA/ROCm/MIGraphX/XNNPACK/CPU. |

> **Note:** On AMD integrated GPUs without ROCm/MIGraphX (or a custom Dawn-enabled ORT build), ONNX Runtime falls back cleanly to XNNPACK/CPU. If any accelerated Execution Provider fails to initialize a specific model graph, the plugin logs a diagnostic and automatically retries on CPU.

## Verified 4-Backend Benchmarks (Intel Core Ultra 255H + Arc 140T + Intel NPU)

Measured via `kde-inferctl matrix <model.onnx>` on the exact same `.onnx` files without recompiling applications:

| Model | `openvino:NPU` | `openvino:GPU` | `openvino:CPU` | `onnxruntime:CPU` |
| :--- | :---: | :---: | :---: | :---: |
| `face-yunet` (`640×640`) | 18.0 ms | **3.76 ms** | 13.7 ms | 15.5 ms |
| `matting-u2netp` (`320×320`) | 71.6 ms | **14.2 ms** | 141.7 ms | 193.9 ms |
| `audio-dfn3` (`40 ms` frame, `pipewire-npu-denoise`) | **8.84 ms** (RTF 0.22) | 25.24 ms | 26.26 ms | 84.84 ms |

Numerical parity between `OpenVINO` and `ONNX Runtime` plugins is verified in `ctest` (`maxDiff < 1e-3` for FP32 CPU & GPU+FP32; `< 5e-3` for FP16 NPU), alongside `test_c_abi` (compiled strictly as ISO C11).

## Build Dependencies

Requires a C11/C++20 compiler, CMake >= 3.22, Qt 6 (`Core`, `DBus`, and `Test` for tests), plus at least one ML backend (`OpenVINO` and/or `ONNX Runtime`):

**Ubuntu / Debian:**
```bash
sudo apt install build-essential cmake pkg-config qt6-base-dev
# Optional backends (install at least one):
# - ONNX Runtime: libonnxruntime-dev (or official ONNX Runtime C++ release tarball)
# - OpenVINO: Intel OpenVINO APT repository (openvino / libopenvino-dev)
```

**Fedora:**
```bash
sudo dnf install gcc gcc-c++ cmake pkgconf-pkg-config qt6-qtbase-devel
# Optional backends (install at least one):
# - ONNX Runtime: onnxruntime-devel (or official ONNX Runtime C++ release)
# - OpenVINO: openvino-devel (or Intel OpenVINO repository)
```

**Arch Linux / CachyOS:**
```bash
sudo pacman -S base-devel cmake pkgconf qt6-base
# Optional backends (install at least one):
sudo pacman -S onnxruntime           # or onnxruntime-cuda / onnxruntime-rocm
# OpenVINO: openvino (AUR or Intel repository)
```

## Build & Install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j2
ctest --test-dir build --output-on-failure
cmake --install build
```

Verify discovered backends and benchmark any `.onnx` model across all available plugins and devices:

```bash
kde-inferctl backends
kde-inferctl bench /path/to/model.onnx --backend auto --device auto --runs 20
kde-inferctl matrix /path/to/model.onnx
```

## Using in a CMake / Qt 6 Application

```cmake
find_package(KdeInference REQUIRED)
target_link_libraries(my_app PRIVATE KdeInference::KdeInference)
```

See [examples/quickstart.cpp](examples/quickstart.cpp) for a minimal complete program.

## Ecosystem Showcase Applications

All built on `libkde-inference` with zero direct linkage to vendor ML runtimes:

1. **[`kde-visual-search`](https://github.com/foresmirnov-dev/kde-visual-search)** — Local semantic media search (photos, graphics, screenshots, video keyframes & speech, audio/voice recordings, and hybrid Baloo documents) for **Dolphin** (`aisearch:/`), **KRunner**, and **System Settings** (`kcm_smartsearch`).
2. **[`kfilemetadata-ai-ocr`](https://github.com/foresmirnov-dev/kfilemetadata-ai-ocr)** — KFileMetaData / Baloo extractor plugin enabling native full-text search inside images, screenshots, multi-page TIFFs, and scanned PDFs directly from **Dolphin** and **KRunner** (dynamic multi-script OCR packs).
3. **`spectacle-npu`** *(companion prototype)* — Smart screenshot tool: multilingual OCR, 1-click background cutout, and interactive face/PII/secrets redaction.
4. **`pipewire-npu-denoise`** *(companion prototype)* — Real-time PipeWire virtual microphone noise suppression (`DeepFilterNet3`).
5. **`npud`** *(optional)* — Lightweight D-Bus priority broker and shared XDG model catalog (`~/.local/share/ai-models/`).

## License

- Library & plugins: `LGPL-2.0-or-later` (`LICENSES/LGPL-2.0-or-later.txt`)
- Build scripts: `BSD-3-Clause` (`LICENSES/BSD-3-Clause.txt`)
