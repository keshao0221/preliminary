#pragma once

#include <infinicore/context/context.hpp>
#include <infinicore/tensor.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <link.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace minimax_v56 {
enum class Operation { AdaLN = 0, Residual = 1 };
constexpr std::size_t device_limit = 64;
static std::atomic<std::uint64_t> launches[device_limit][2]{};

extern "C" __attribute__((visibility("default"))) std::uint64_t
minimax_v56_adaln_launch_count(unsigned device, unsigned operation) {
    if (device >= device_limit || operation >= 2) {
        return 0;
    }
    return launches[device][operation].load(std::memory_order_relaxed);
}

class Hip {
public:
    using Load = int (*)(void **, const char *);
    using Function = int (*)(void **, void *, const char *);
    using Unload = int (*)(void *);
    using Launch = int (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           unsigned, void *, void **, void **);
    using GetDevice = int (*)(int *);

    Hip() {
        std::vector<std::string> candidates;
        dl_iterate_phdr([](dl_phdr_info *info, std::size_t, void *data) -> int {
            std::string path = info->dlpi_name ? info->dlpi_name : "";
            const auto name = path.substr(path.find_last_of('/') + 1);
            if (name == "libgalaxyhip.so" || name.find("libgalaxyhip.so.") == 0
                || name == "libamdhip64.so" || name.find("libamdhip64.so.") == 0) {
                static_cast<std::vector<std::string> *>(data)->push_back(path);
            }
            return 0;
        }, &candidates);
        if (candidates.size() != 1) {
            throw std::runtime_error("Expected one already mapped HIP library for NineToothed AdaLN");
        }
        handle_ = dlopen(candidates.front().c_str(), RTLD_NOLOAD | RTLD_NOW);
        if (!handle_) {
            throw std::runtime_error("Cannot open the already mapped HIP library");
        }
        try {
            load = symbol<Load>("hipModuleLoad");
            get_function = symbol<Function>("hipModuleGetFunction");
            unload = symbol<Unload>("hipModuleUnload");
            launch = symbol<Launch>("hipModuleLaunchKernel");
            get_device = symbol<GetDevice>("hipGetDevice");
        } catch (...) {
            dlclose(handle_);
            throw;
        }
    }

    Load load{};
    Function get_function{};
    Unload unload{};
    Launch launch{};
    GetDevice get_device{};

private:
    template <class FunctionType>
    FunctionType symbol(const char *name) {
        auto address = dlsym(handle_, name);
        if (!address) {
            throw std::runtime_error(std::string("Missing HIP function ") + name);
        }
        return reinterpret_cast<FunctionType>(address);
    }
    void *handle_{};
};

struct Kernel {
    void *module{};
    void *function{};
};

inline void check(int code, const char *action) {
    if (code != 0) {
        throw std::runtime_error(std::string("NineToothed AdaLN ") + action + " returned HIP " + std::to_string(code));
    }
}

inline Kernel get_kernel(Hip &hip, std::size_t device, Operation operation, const char *directory) {
    // Modules are retained for the model process lifetime. Unloading them
    // after rank workers exit would lose the device context that owns them.
    static std::mutex mutex;
    static std::unordered_map<std::size_t, Kernel> modules;
    const auto key = 2 * device + static_cast<std::size_t>(operation);
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = modules.find(key); it != modules.end()) {
        return it->second;
    }
    int active = -1;
    check(hip.get_device(&active), "hipGetDevice");
    if (active < 0 || static_cast<std::size_t>(active) != device) {
        throw std::runtime_error("NineToothed AdaLN HIP device differs from the InfiniCore device");
    }
    const auto name = operation == Operation::AdaLN ? "adaln" : "gated_residual";
    const auto path = std::string(directory) + "/" + name + "/kernel.hsaco";
    Kernel entry;
    check(hip.load(&entry.module, path.c_str()), "hipModuleLoad");
    try {
        check(hip.get_function(&entry.function, entry.module, (std::string("minimax_nine_") + name).c_str()),
              "hipModuleGetFunction");
        modules.emplace(key, entry);
    } catch (...) {
        hip.unload(entry.module);
        throw;
    }
    return entry;
}

struct TensorArgument {
    const void *data;
    std::int64_t rows;
    std::int64_t columns;
    std::int64_t stride_row;
    std::int64_t stride_column;
};

inline infinicore::Tensor apply(Operation operation, const infinicore::Tensor &first,
                                const infinicore::Tensor &second, const infinicore::Tensor &third) {
    static const char *directory = std::getenv("MINIMAX_H3_V56_ADALN_DIR");
    if (!directory || !*directory) {
        return {};
    }
    const auto &shape = first->shape();
    const auto &device = first->device();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] == 0 || shape[2] == 0
        || device.getType() != infinicore::Device::Type::HYGON || device.getIndex() >= device_limit
        || infinicore::context::isGraphRecording()) {
        return {};
    }
    const std::size_t columns = shape[2];
    const std::size_t column_tiles = (columns - 1) / 512 + 1;
    if (columns > std::numeric_limits<std::int64_t>::max()
        || shape[1] > std::numeric_limits<unsigned>::max() / column_tiles) {
        return {};
    }
    for (const auto *tensor : {&first, &second, &third}) {
        const auto &view = *tensor;
        if (view->shape() != shape || view->dtype() != infinicore::DataType::BF16 || view->device() != device
            || view->strides()[2] != 1 || view->strides()[1] < 0
            || (shape[1] > 1 && static_cast<std::size_t>(view->strides()[1]) < columns)) {
            return {};
        }
    }
    if (infinicore::context::getDevice() != device) {
        throw std::runtime_error("NineToothed AdaLN input device differs from the active rank device");
    }
    auto output = infinicore::Tensor::empty(shape, first->dtype(), device);
    const auto argument = [](const infinicore::Tensor &view) {
        return TensorArgument{view->data(), static_cast<std::int64_t>(view->shape()[1]),
                              static_cast<std::int64_t>(view->shape()[2]), view->strides()[1], view->strides()[2]};
    };
    std::array<TensorArgument, 4> args{argument(output), argument(first), argument(second), argument(third)};
    std::array<void *, 22> values{};
    for (std::size_t i = 0; i < args.size(); ++i) {
        auto &tensor = args[i];
        const auto offset = 5 * i;
        values[offset] = &tensor.data;
        values[offset + 1] = &tensor.rows;
        values[offset + 2] = &tensor.columns;
        values[offset + 3] = &tensor.stride_row;
        values[offset + 4] = &tensor.stride_column;
    }
    void *scratch = nullptr;
    void *profile_scratch = nullptr;
    values[20] = &scratch;
    values[21] = &profile_scratch;
    static Hip hip;
    const auto index = device.getIndex();
    const auto kernel = get_kernel(hip, index, operation, directory);
    const auto grid = static_cast<unsigned>(shape[1] * column_tiles);
    check(hip.launch(kernel.function, grid, 1, 1, 256, 1, 1, 0, infinicore::context::getStream(),
                     values.data(), nullptr), "hipModuleLaunchKernel");
    launches[index][static_cast<std::size_t>(operation)].fetch_add(1, std::memory_order_relaxed);
    return output;
}
} // namespace minimax_v56
