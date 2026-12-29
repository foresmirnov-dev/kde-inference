/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#ifndef KDE_INFERENCE_PLUGIN_C_ABI_H
#define KDE_INFERENCE_PLUGIN_C_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Stable C11 ABI for dlopen()-loaded kde-inference backend plugins.
 *
 * Design guarantees for Linux distribution packagers:
 *  - Pure ISO C11 header (zero C++ or Qt headers).
 *  - No C++ standard library types (std::string, std::vector, etc.) or C++
 *    exceptions ever cross the .so boundary.
 *  - Versioned vtable with `abi_version` and `struct_size` so host and plugin
 *    validate binary compatibility before calling through function pointers.
 *  - Memory ownership: the host NEVER calls free() on plugin-allocated buffers.
 *    All outputs returned by `run_session()` MUST be released by calling the
 *    same plugin's `free_outputs()`.
 *  - Scalar convention: `rank == 0` denotes a 0D scalar tensor (1 element;
 *    `byte_size` equals the element byte width).
 */

#define KDE_INFERENCE_PLUGIN_ABI_VERSION 1u
#define KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL "kde_inference_plugin_v1_entry"

#define KDE_INFER_ERR_BUF_SIZE 512u
#define KDE_INFER_MAX_DEVICES 16u
#define KDE_INFER_MAX_PROVIDERS 32u
#define KDE_INFER_MAX_NAME_LEN 128u

/* Bitmask flags for KdeInferSessionOptions::flags */
#define KDE_INFER_SESSION_FLAG_NONE 0u
#define KDE_INFER_SESSION_FLAG_PREFER_FLOAT32 (1u << 0)

#if defined(__GNUC__) || defined(__clang__)
#define KDE_INFER_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define KDE_INFER_PLUGIN_EXPORT
#endif

typedef struct KdeInferBackendHandle KdeInferBackendHandle;
typedef struct KdeInferSessionHandle KdeInferSessionHandle;

typedef enum KdeInferErrorCode {
    KDE_INFER_OK = 0,
    KDE_INFER_ERR_INVALID_ARG = 1,
    KDE_INFER_ERR_NOT_FOUND = 2,
    KDE_INFER_ERR_UNSUPPORTED = 3,
    KDE_INFER_ERR_RUNTIME = 4,
    KDE_INFER_ERR_OUT_OF_MEMORY = 5,
    KDE_INFER_ERR_ABI_MISMATCH = 6,
    KDE_INFER_ERR_INTERNAL = 7
} KdeInferErrorCode;

typedef enum KdeInferElementType {
    KDE_INFER_ELEMENT_F32 = 0,
    KDE_INFER_ELEMENT_I64 = 1,
    KDE_INFER_ELEMENT_BOOL = 2,
    KDE_INFER_ELEMENT_F16 = 3,
    KDE_INFER_ELEMENT_BF16 = 4,
    KDE_INFER_ELEMENT_I32 = 5,
    KDE_INFER_ELEMENT_I16 = 6,
    KDE_INFER_ELEMENT_I8 = 7,
    KDE_INFER_ELEMENT_U8 = 8
} KdeInferElementType;

typedef enum KdeInferDeviceKind {
    KDE_INFER_DEVICE_AUTO = 0,
    KDE_INFER_DEVICE_NPU = 1,
    KDE_INFER_DEVICE_GPU = 2,
    KDE_INFER_DEVICE_CPU = 3
} KdeInferDeviceKind;

typedef struct KdeInferStatus {
    KdeInferErrorCode code;
    char err_buf[KDE_INFER_ERR_BUF_SIZE];
} KdeInferStatus;

typedef struct KdeInferDeviceList {
    uint32_t struct_size;
    uint32_t device_count;
    KdeInferDeviceKind devices[KDE_INFER_MAX_DEVICES];
    uint32_t provider_count;
    char providers[KDE_INFER_MAX_PROVIDERS][KDE_INFER_MAX_NAME_LEN];
} KdeInferDeviceList;

typedef struct KdeInferStaticShape {
    /* Input tensor name, or NULL / "" for single-input models. */
    const char *input_name;
    const int64_t *dims;
    size_t rank;
} KdeInferStaticShape;

typedef struct KdeInferSessionOptions {
    uint32_t struct_size;
    KdeInferDeviceKind device_preference;
    /* Optional cache directory path (UTF-8, NULL or "" to disable). */
    const char *cache_dir;
    const KdeInferStaticShape *static_shapes;
    size_t static_shape_count;
    int32_t intra_op_threads;
    /* Bitmask of KDE_INFER_SESSION_FLAG_*. */
    uint32_t flags;
} KdeInferSessionOptions;

typedef struct KdeInferTensorSpec {
    /* Owned by session handle; valid until destroy_session(). */
    const char *name;
    KdeInferElementType type;
    /* Dimensions (-1 for dynamic); NULL when rank == 0 (0D scalar). */
    const int64_t *shape;
    size_t rank;
} KdeInferTensorSpec;

typedef struct KdeInferSessionInfo {
    uint32_t struct_size;
    KdeInferDeviceKind active_device;
    /* Owned by session handle (e.g. "openvino:NPU", "onnxruntime:CPU"). */
    const char *active_device_label;
    double compile_seconds;
    const KdeInferTensorSpec *inputs;
    size_t input_count;
    const KdeInferTensorSpec *outputs;
    size_t output_count;
} KdeInferSessionInfo;

typedef struct KdeInferTensorView {
    /* Inputs: NULL or "" binds positionally. Outputs: plugin-owned until free_outputs(). */
    const char *name;
    KdeInferElementType type;
    /* NULL allowed when rank == 0 (0D scalar = 1 element). */
    const int64_t *shape;
    size_t rank;
    const void *data;
    size_t byte_size;
} KdeInferTensorView;

typedef struct KdeInferencePluginVTable {
    uint32_t abi_version;
    uint32_t struct_size;
    const char *backend_id;
    const char *display_name;
    int32_t priority;

    KdeInferStatus (*create_backend)(KdeInferBackendHandle **out_backend);
    void (*destroy_backend)(KdeInferBackendHandle *backend);

    /* Returns non-zero if this backend handles the lowercase file extension (e.g. ".onnx"). */
    int (*supports_extension)(const KdeInferBackendHandle *backend, const char *ext);

    KdeInferStatus (*list_devices)(const KdeInferBackendHandle *backend,
                                   KdeInferDeviceList *out_list);

    KdeInferStatus (*create_session)(KdeInferBackendHandle *backend,
                                     const char *model_path,
                                     const KdeInferSessionOptions *options,
                                     KdeInferSessionHandle **out_session);
    void (*destroy_session)(KdeInferSessionHandle *session);

    KdeInferStatus (*get_session_info)(const KdeInferSessionHandle *session,
                                       KdeInferSessionInfo *out_info);

    KdeInferStatus (*run_session)(KdeInferSessionHandle *session,
                                  const KdeInferTensorView *inputs,
                                  size_t input_count,
                                  const char *const *output_names,
                                  size_t output_name_count,
                                  KdeInferTensorView **out_outputs,
                                  size_t *out_output_count);

    void (*free_outputs)(KdeInferSessionHandle *session,
                         KdeInferTensorView *outputs,
                         size_t output_count);
} KdeInferencePluginVTable;

typedef const KdeInferencePluginVTable *(*KdeInferencePluginEntryFn)(void);

/* Single exported C entry point required in every v1 plugin .so. */
KDE_INFER_PLUGIN_EXPORT const KdeInferencePluginVTable *kde_inference_plugin_v1_entry(void);

#ifdef __cplusplus
}
#endif

#endif /* KDE_INFERENCE_PLUGIN_C_ABI_H */
