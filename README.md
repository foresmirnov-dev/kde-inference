# libkde-inference

Vendor-neutral local ML inference library for KDE / Qt 6 applications on Linux.

`libkde-inference` separates KDE applications from hardware-specific ML runtimes. Applications link **only** against `libkde-inference.so.0` (Qt 6 + `libdl`) and load standard `.onnx` models from a shared XDG catalog (`~/.local/share/ai-models/`). Hardware backends are discovered dynamically via `dlopen` plugins at runtime.

## Key Properties

- **Zero vendor lock-in:** applications never link directly to `libopenvino`, `libonnxruntime`, CUDA, ROCm, or vendor SDKs.
- **Dynamic backend plugins:** runtime-loaded `dlopen` modules for OpenVINO and ONNX Runtime with graceful fallback to CPU.
- **Shared model catalog:** resolves hardware-agnostic `.onnx` models from `~/.local/share/ai-models/` (and system `/usr/local/share/ai-models/`, `/usr/share/ai-models/`), optionally via the `npud` D-Bus broker (`org.local.NpuBroker1`).
- **Optional cooperative scheduling (`npud`):** `npud` is completely optional. When `npud` is not installed or not running, `AcceleratorLease::acquire()` is a safe no-op that succeeds immediately so applications run inference directly without requiring any daemon. When `npud` is active, RAII `AcceleratorLease` (`realtime`, `interactive`, `background`) coordinates shared accelerator access so background indexing does not starve live audio or interactive tools.

## Supported Backends & Accelerators

Backends are built automatically when their development headers/libraries are present at configure time and loaded dynamically at runtime:

| Backend Plugin | Hardware / Execution Provider | Device Selection | Notes |
| :--- | :--- | :--- | :--- |
| `libkde_inference_openvino.so` | **Intel NPU** (Core Ultra) | `openvino:NPU` | Persistent compiled-graph cache in `~/.cache/kde-inference/`; automatic NPU guard falls back to GPU/CPU on unsupported dynamic ONNX shapes. |
| `libkde_inference_openvino.so` | **Intel Arc / Integrated GPU** | `openvino:GPU` | Supports `preferFloat32` precision hint for ViT / quantized graphs. |
| `libkde_inference_openvino.so` | **x86_64 / ARM CPU** | `openvino:CPU` | Always available when OpenVINO runtime is installed. |
| `libkde_inference_ort.so` | **NVIDIA GPU (CUDA)** | `onnxruntime:CUDA` | Uses `CUDAExecutionProvider` when built into the system ONNX Runtime package. |
| `libkde_inference_ort.so` | **AMD GPU (ROCm)** | `onnxruntime:ROCm` | Uses `ROCMExecutionProvider` when built into the system ONNX Runtime package. |
| `libkde_inference_ort.so` | **AMD GPU (MIGraphX)** | `onnxruntime:MIGraphX` | Uses `MIGraphXExecutionProvider` when available in ONNX Runtime. |
| `libkde_inference_ort.so` | **CPU (XNNPACK)** | `onnxruntime:XNNPACK` | Automatically attached on CPU when `XnnpackExecutionProvider` is compiled in. |
| `libkde_inference_ort.so` | **CPU (fallback)** | `onnxruntime:CPU` | Universal fallback with `DisableCpuMemArena()` and bounded intra-op threads to avoid unbounded RSS growth in long-lived daemons. |

> **Note:** On AMD integrated GPUs without ROCm/MIGraphX support, ONNX Runtime falls back cleanly to XNNPACK/CPU. If an accelerated Execution Provider fails to initialize a specific model graph, the plugin automatically retries on CPU.

## Verified 4-Backend Benchmarks (Intel Core Ultra 255H + Arc 140T + Intel NPU)

Measured via `kde-inferctl matrix <model.onnx>` on the exact same `.onnx` files without recompiling applications:

| Model | `openvino:NPU` | `openvino:GPU` | `openvino:CPU` | `onnxruntime:CPU` |
| :--- | :---: | :---: | :---: | :---: |
| `face-yunet` (`640×640`) | 18.0 ms | **3.76 ms** | 13.7 ms | 15.5 ms |
| `matting-u2netp` (`320×320`) | 71.6 ms | **14.2 ms** | 141.7 ms | 193.9 ms |
| `audio-dfn3` (`40 ms` frame, `pipewire-npu-denoise`) | **8.84 ms** (RTF 0.22) | 25.24 ms | 26.26 ms | 84.84 ms |

Numerical parity between `OpenVINO` and `ONNX Runtime` plugins is verified in `ctest` (`maxDiff < 1e-3`).

## Build Dependencies

Requires a C++20 compiler, CMake >= 3.22, Qt 6 (`Core`, `DBus`, and `Test` for tests), plus at least one ML backend (`OpenVINO` and/or `ONNX Runtime`):

**Ubuntu / Debian:**
```bash
sudo apt install build-essential cmake pkg-config qt6-base-dev
# Optional backends (install at least one):
# - ONNX Runtime: libonnxruntime-dev (or official ONNX Runtime C++ release tarball)
# - OpenVINO: Intel OpenVINO APT repository (openvino / libopenvino-dev)
```

**Fedora:**
```bash
sudo dnf install gcc-c++ cmake pkgconf-pkg-config qt6-qtbase-devel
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
cmake --build build -j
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
