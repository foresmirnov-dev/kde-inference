/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#define _POSIX_C_SOURCE 200809L

/* Pure ISO C11 verification of the plugin ABI contract (zero C++ / Qt headers). */
#include "kde_inference/plugin_c_abi.h"

#include <dirent.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int has_suffix(const char *str, const char *suffix)
{
    size_t str_len = strlen(str);
    size_t suf_len = strlen(suffix);
    if (str_len < suf_len) {
        return 0;
    }
    return strcmp(str + (str_len - suf_len), suffix) == 0;
}

static int verify_plugin_so(const char *so_path, const char *optional_model_path)
{
    printf("[test_c_abi] Loading plugin: %s\n", so_path);
    void *handle = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "[test_c_abi] FAIL: dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    dlerror();
    void *sym = dlsym(handle, KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL);
    const char *dl_err = dlerror();
    if (!sym || dl_err) {
        fprintf(stderr, "[test_c_abi] FAIL: dlsym(%s) failed: %s\n",
                KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL, dl_err ? dl_err : "null symbol");
        dlclose(handle);
        return 1;
    }

    KdeInferencePluginEntryFn entry_fn = NULL;
    memcpy(&entry_fn, &sym, sizeof(entry_fn));
    const KdeInferencePluginVTable *vt = entry_fn();
    if (!vt) {
        fprintf(stderr, "[test_c_abi] FAIL: entry function returned NULL vtable\n");
        dlclose(handle);
        return 1;
    }

    if (vt->abi_version != KDE_INFERENCE_PLUGIN_ABI_VERSION) {
        fprintf(stderr, "[test_c_abi] FAIL: abi_version=%u expected=%u\n",
                vt->abi_version, KDE_INFERENCE_PLUGIN_ABI_VERSION);
        dlclose(handle);
        return 1;
    }

    if (vt->struct_size < sizeof(KdeInferencePluginVTable)) {
        fprintf(stderr, "[test_c_abi] FAIL: struct_size=%u expected>=%zu\n",
                vt->struct_size, sizeof(KdeInferencePluginVTable));
        dlclose(handle);
        return 1;
    }

    if (!vt->backend_id || vt->backend_id[0] == '\0' || !vt->display_name ||
        !vt->create_backend || !vt->destroy_backend || !vt->supports_extension ||
        !vt->list_devices || !vt->create_session || !vt->destroy_session ||
        !vt->get_session_info || !vt->run_session || !vt->free_outputs) {
        fprintf(stderr, "[test_c_abi] FAIL: vtable has NULL metadata or callback\n");
        dlclose(handle);
        return 1;
    }

    printf("[test_c_abi]   backend_id=%s display_name=\"%s\" abi_version=%u struct_size=%u\n",
           vt->backend_id, vt->display_name, vt->abi_version, vt->struct_size);

    KdeInferBackendHandle *backend = NULL;
    KdeInferStatus st = vt->create_backend(&backend);
    if (st.code != KDE_INFER_OK || !backend) {
        fprintf(stderr, "[test_c_abi] FAIL: create_backend failed (code=%d, err=%s)\n",
                (int)st.code, st.err_buf);
        dlclose(handle);
        return 1;
    }

    if (!vt->supports_extension(backend, ".onnx")) {
        fprintf(stderr, "[test_c_abi] FAIL: backend %s must support .onnx\n", vt->backend_id);
        vt->destroy_backend(backend);
        dlclose(handle);
        return 1;
    }

    KdeInferDeviceList dev_list;
    memset(&dev_list, 0, sizeof(dev_list));
    dev_list.struct_size = sizeof(dev_list);
    st = vt->list_devices(backend, &dev_list);
    if (st.code != KDE_INFER_OK || dev_list.device_count == 0 || dev_list.provider_count == 0) {
        fprintf(stderr, "[test_c_abi] FAIL: list_devices failed (code=%d, devs=%u, provs=%u, err=%s)\n",
                (int)st.code, dev_list.device_count, dev_list.provider_count, st.err_buf);
        vt->destroy_backend(backend);
        dlclose(handle);
        return 1;
    }

    printf("[test_c_abi]   devices=%u providers=%u (", dev_list.device_count, dev_list.provider_count);
    for (uint32_t i = 0; i < dev_list.provider_count; ++i) {
        printf("%s%s", i > 0 ? ", " : "", dev_list.providers[i]);
    }
    printf(")\n");

    /* Verify C++ exceptions NEVER cross the C ABI boundary on missing model files. */
    KdeInferSessionOptions opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = sizeof(opts);
    opts.device_preference = KDE_INFER_DEVICE_CPU;

    KdeInferSessionHandle *bad_sess = NULL;
    st = vt->create_session(backend, "/nonexistent/kde_inference_missing_model.onnx", &opts, &bad_sess);
    if (st.code == KDE_INFER_OK || bad_sess != NULL || st.err_buf[0] == '\0') {
        fprintf(stderr, "[test_c_abi] FAIL: missing model must return non-OK KdeInferStatus with error message\n");
        if (bad_sess) {
            vt->destroy_session(bad_sess);
        }
        vt->destroy_backend(backend);
        dlclose(handle);
        return 1;
    }
    printf("[test_c_abi]   missing model safely returned C status code=%d: %s\n", (int)st.code, st.err_buf);

    /* Verify struct_size validation catches ABI mismatch cleanly. */
    KdeInferSessionOptions tiny_opts;
    memset(&tiny_opts, 0, sizeof(tiny_opts));
    tiny_opts.struct_size = 4u;
    st = vt->create_session(backend, "/nonexistent/kde_inference_missing_model.onnx", &tiny_opts, &bad_sess);
    if (st.code != KDE_INFER_ERR_ABI_MISMATCH || bad_sess != NULL) {
        fprintf(stderr, "[test_c_abi] FAIL: truncated options struct_size must return KDE_INFER_ERR_ABI_MISMATCH (got %d)\n",
                (int)st.code);
        if (bad_sess) {
            vt->destroy_session(bad_sess);
        }
        vt->destroy_backend(backend);
        dlclose(handle);
        return 1;
    }

    /* Optional end-to-end pure-C11 inference check when a shared .onnx model is available. */
    if (optional_model_path && optional_model_path[0] != '\0') {
        KdeInferSessionHandle *sess = NULL;
        st = vt->create_session(backend, optional_model_path, &opts, &sess);
        if (st.code != KDE_INFER_OK || !sess) {
            fprintf(stderr, "[test_c_abi] FAIL: create_session(%s) failed (code=%d, err=%s)\n",
                    optional_model_path, (int)st.code, st.err_buf);
            vt->destroy_backend(backend);
            dlclose(handle);
            return 1;
        }

        KdeInferSessionInfo sinfo;
        memset(&sinfo, 0, sizeof(sinfo));
        sinfo.struct_size = sizeof(sinfo);
        st = vt->get_session_info(sess, &sinfo);
        if (st.code != KDE_INFER_OK || !sinfo.active_device_label || sinfo.input_count == 0 || sinfo.output_count == 0) {
            fprintf(stderr, "[test_c_abi] FAIL: get_session_info failed (code=%d, err=%s)\n",
                    (int)st.code, st.err_buf);
            vt->destroy_session(sess);
            vt->destroy_backend(backend);
            dlclose(handle);
            return 1;
        }

        const int64_t in_shape[4] = {1, 3, 640, 640};
        const size_t n_elems = (size_t)(1 * 3 * 640 * 640);
        float *buf = (float *)calloc(n_elems, sizeof(float));
        if (!buf) {
            fprintf(stderr, "[test_c_abi] FAIL: calloc failed\n");
            vt->destroy_session(sess);
            vt->destroy_backend(backend);
            dlclose(handle);
            return 1;
        }

        KdeInferTensorView in_view;
        memset(&in_view, 0, sizeof(in_view));
        in_view.name = NULL;
        in_view.type = KDE_INFER_ELEMENT_F32;
        in_view.shape = in_shape;
        in_view.rank = 4;
        in_view.data = buf;
        in_view.byte_size = n_elems * sizeof(float);

        /* Compile-time check of full element type enum + 0D scalar tensor view layout in pure C11. */
        {
            const KdeInferElementType all_types[9] = {
                KDE_INFER_ELEMENT_F32,  KDE_INFER_ELEMENT_F16, KDE_INFER_ELEMENT_BF16,
                KDE_INFER_ELEMENT_I64,  KDE_INFER_ELEMENT_I32, KDE_INFER_ELEMENT_I16,
                KDE_INFER_ELEMENT_I8,   KDE_INFER_ELEMENT_U8,  KDE_INFER_ELEMENT_BOOL,
            };
            float scalar_val = 1.0f;
            KdeInferTensorView scalar_view = { NULL, all_types[0], NULL, 0, &scalar_val, sizeof(scalar_val) };
            if (scalar_view.rank != 0 || scalar_view.byte_size != sizeof(float) || all_types[8] != KDE_INFER_ELEMENT_BOOL) {
                fprintf(stderr, "[test_c_abi] FAIL: scalar view or element enum check failed\n");
                free(buf);
                vt->destroy_session(sess);
                vt->destroy_backend(backend);
                dlclose(handle);
                return 1;
            }
        }

        const char *out_names[1] = {"cls_8"};
        KdeInferTensorView *outputs = NULL;
        size_t output_count = 0;
        st = vt->run_session(sess, &in_view, 1, out_names, 1, &outputs, &output_count);
        free(buf);
        if (st.code != KDE_INFER_OK || output_count != 1 || !outputs || outputs[0].byte_size == 0) {
            fprintf(stderr, "[test_c_abi] FAIL: run_session failed (code=%d, out_count=%zu, err=%s)\n",
                    (int)st.code, output_count, st.err_buf);
            if (outputs) {
                vt->free_outputs(sess, outputs, output_count);
            }
            vt->destroy_session(sess);
            vt->destroy_backend(backend);
            dlclose(handle);
            return 1;
        }
        printf("[test_c_abi]   end-to-end pure C11 run_session on %s succeeded (label=%s, out=%s, bytes=%zu)\n",
               optional_model_path, sinfo.active_device_label, outputs[0].name, outputs[0].byte_size);

        vt->free_outputs(sess, outputs, output_count);
        vt->destroy_session(sess);
    }

    vt->destroy_backend(backend);
    /* Do not dlclose OpenVINO/ORT plugins if static thread-pools might race on exit?
       Verify clean teardown via dlclose in standalone C ABI test. */
    dlclose(handle);
    return 0;
}

int main(int argc, char **argv)
{
    const char *plugin_dir = (argc >= 2 && argv[1] && argv[1][0] != '\0')
        ? argv[1]
        : getenv("KDE_INFERENCE_PLUGIN_DIR");
    if (!plugin_dir || plugin_dir[0] == '\0') {
        fprintf(stderr, "[test_c_abi] Usage: %s <plugin_dir>\n", argv[0]);
        return 2;
    }

    /* Probe optional shared YuNet model for full end-to-end pure-C11 inference check. */
    char model_path[1024];
    model_path[0] = '\0';
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        snprintf(model_path, sizeof(model_path),
                 "%s/.local/share/ai-models/vision/face_detection_yunet_2023mar.onnx", home);
        FILE *f = fopen(model_path, "rb");
        if (f) {
            fclose(f);
        } else {
            model_path[0] = '\0';
        }
    }

    DIR *dir = opendir(plugin_dir);
    if (!dir) {
        fprintf(stderr, "[test_c_abi] FAIL: cannot open plugin dir: %s\n", plugin_dir);
        return 1;
    }

    int tested = 0;
    int failures = 0;
    struct dirent *ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (!has_suffix(ent->d_name, ".so")) {
            continue;
        }
        char full_path[1024];
        snprintf(full_path, sizeof(full_path), "%s/%s", plugin_dir, ent->d_name);
        tested++;
        if (verify_plugin_so(full_path, model_path) != 0) {
            failures++;
        }
    }
    closedir(dir);

    if (tested == 0) {
        fprintf(stderr, "[test_c_abi] FAIL: no .so plugins found in %s\n", plugin_dir);
        return 1;
    }
    if (failures > 0) {
        fprintf(stderr, "[test_c_abi] FAILED: %d/%d plugins failed C11 ABI checks\n", failures, tested);
        return 1;
    }

    printf("[test_c_abi] PASS: %d plugin(s) passed pure C11 ABI v%u verification\n",
           tested, KDE_INFERENCE_PLUGIN_ABI_VERSION);
    return 0;
}
