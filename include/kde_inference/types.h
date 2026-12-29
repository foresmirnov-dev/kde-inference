/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace KdeInference
{

enum class ElementType {
    Float32 = 0,
    Int64 = 1,
    Bool = 2,
    Float16 = 3,
    BFloat16 = 4,
    Int32 = 5,
    Int16 = 6,
    Int8 = 7,
    UInt8 = 8,
};

enum class DeviceKind {
    Auto,
    Npu,
    Gpu,
    Cpu,
};

inline const char *deviceKindName(DeviceKind d)
{
    switch (d) {
    case DeviceKind::Auto: return "AUTO";
    case DeviceKind::Npu: return "NPU";
    case DeviceKind::Gpu: return "GPU";
    case DeviceKind::Cpu: return "CPU";
    }
    return "CPU";
}

inline DeviceKind parseDeviceKind(const std::string &s)
{
    if (s == "NPU" || s == "npu") return DeviceKind::Npu;
    if (s == "GPU" || s == "gpu") return DeviceKind::Gpu;
    if (s == "CPU" || s == "cpu") return DeviceKind::Cpu;
    return DeviceKind::Auto;
}

inline std::size_t elementByteSize(ElementType t)
{
    switch (t) {
    case ElementType::Float32: return sizeof(float);
    case ElementType::Int64: return sizeof(int64_t);
    case ElementType::Bool: return sizeof(uint8_t);
    case ElementType::Float16: return sizeof(uint16_t);
    case ElementType::BFloat16: return sizeof(uint16_t);
    case ElementType::Int32: return sizeof(int32_t);
    case ElementType::Int16: return sizeof(int16_t);
    case ElementType::Int8: return sizeof(int8_t);
    case ElementType::UInt8: return sizeof(uint8_t);
    }
    return 1;
}

struct Tensor {
    ElementType type = ElementType::Float32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;

    /// Returns the number of elements represented by `shape`.
    /// An empty `shape` (rank 0) represents a 0D scalar tensor (1 element).
    std::size_t elementCount() const
    {
        if (shape.empty()) return 1;
        std::size_t n = 1;
        for (int64_t d : shape) {
            if (d <= 0) return 0;
            const auto du = static_cast<std::size_t>(d);
            if (du > std::numeric_limits<std::size_t>::max() / n) {
                throw std::overflow_error("Tensor shape element count overflow");
            }
            n *= du;
        }
        return n;
    }

    static Tensor makeFloat32(std::vector<int64_t> dims, float fill = 0.0f)
    {
        Tensor t;
        t.type = ElementType::Float32;
        t.shape = std::move(dims);
        const std::size_t n = t.elementCount();
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::overflow_error("Tensor Float32 byte size overflow");
        }
        t.bytes.resize(n * sizeof(float));
        auto *p = t.floatData();
        for (std::size_t i = 0; i < n; ++i) p[i] = fill;
        return t;
    }

    static Tensor makeInt64(std::vector<int64_t> dims, int64_t fill = 0)
    {
        Tensor t;
        t.type = ElementType::Int64;
        t.shape = std::move(dims);
        const std::size_t n = t.elementCount();
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(int64_t)) {
            throw std::overflow_error("Tensor Int64 byte size overflow");
        }
        t.bytes.resize(n * sizeof(int64_t));
        auto *p = t.int64Data();
        for (std::size_t i = 0; i < n; ++i) p[i] = fill;
        return t;
    }

    static Tensor makeInt32(std::vector<int64_t> dims, int32_t fill = 0)
    {
        Tensor t;
        t.type = ElementType::Int32;
        t.shape = std::move(dims);
        const std::size_t n = t.elementCount();
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(int32_t)) {
            throw std::overflow_error("Tensor Int32 byte size overflow");
        }
        t.bytes.resize(n * sizeof(int32_t));
        auto *p = t.int32Data();
        for (std::size_t i = 0; i < n; ++i) p[i] = fill;
        return t;
    }

    static Tensor makeUInt8(std::vector<int64_t> dims, uint8_t fill = 0)
    {
        Tensor t;
        t.type = ElementType::UInt8;
        t.shape = std::move(dims);
        const std::size_t n = t.elementCount();
        t.bytes.assign(n, fill);
        return t;
    }

    static Tensor makeBool(std::vector<int64_t> dims, uint8_t fill = 0)
    {
        Tensor t;
        t.type = ElementType::Bool;
        t.shape = std::move(dims);
        const std::size_t n = t.elementCount();
        t.bytes.assign(n, fill ? 1 : 0);
        return t;
    }

    float *floatData()
    {
        if (type != ElementType::Float32) throw std::runtime_error("Tensor is not Float32");
        return reinterpret_cast<float *>(bytes.data());
    }
    const float *floatData() const
    {
        if (type != ElementType::Float32) throw std::runtime_error("Tensor is not Float32");
        return reinterpret_cast<const float *>(bytes.data());
    }

    int64_t *int64Data()
    {
        if (type != ElementType::Int64) throw std::runtime_error("Tensor is not Int64");
        return reinterpret_cast<int64_t *>(bytes.data());
    }
    const int64_t *int64Data() const
    {
        if (type != ElementType::Int64) throw std::runtime_error("Tensor is not Int64");
        return reinterpret_cast<const int64_t *>(bytes.data());
    }

    int32_t *int32Data()
    {
        if (type != ElementType::Int32) throw std::runtime_error("Tensor is not Int32");
        return reinterpret_cast<int32_t *>(bytes.data());
    }
    const int32_t *int32Data() const
    {
        if (type != ElementType::Int32) throw std::runtime_error("Tensor is not Int32");
        return reinterpret_cast<const int32_t *>(bytes.data());
    }

    uint8_t *uint8Data()
    {
        if (type != ElementType::UInt8) throw std::runtime_error("Tensor is not UInt8");
        return bytes.data();
    }
    const uint8_t *uint8Data() const
    {
        if (type != ElementType::UInt8) throw std::runtime_error("Tensor is not UInt8");
        return bytes.data();
    }

    uint8_t *boolData()
    {
        if (type != ElementType::Bool) throw std::runtime_error("Tensor is not Bool");
        return bytes.data();
    }
    const uint8_t *boolData() const
    {
        if (type != ElementType::Bool) throw std::runtime_error("Tensor is not Bool");
        return bytes.data();
    }
};

struct TensorSpec {
    std::string name;
    ElementType type = ElementType::Float32;
    std::vector<int64_t> shape; // -1 for dynamic dimensions
};

struct SessionOptions {
    /// "auto", "openvino", or "onnxruntime"
    std::string backendPreference = "auto";
    DeviceKind devicePreference = DeviceKind::Auto;
    std::filesystem::path cacheDir;
    /// Optional static input shapes (key = input name or "" for single-input models).
    std::map<std::string, std::vector<int64_t>> staticInputShapes;
    int intraOpThreads = 0;
    /// Force FP32 accumulation on GPU backends to prevent FP16 overflow/NaN on sensitive ViT/INT8 graphs.
    bool preferFloat32 = false;
};

struct BackendInfo {
    std::string id;
    std::string displayName;
    std::vector<DeviceKind> devices;
    std::vector<std::string> providers; // e.g. ["NPU", "GPU", "CPU"] or ["CUDA", "CPU"]
    int priority = 50;
};

} // namespace KdeInference
