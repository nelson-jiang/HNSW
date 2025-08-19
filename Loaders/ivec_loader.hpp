#pragma once
#include "dataset_loader.hpp"

/** FAISS-style ground-truth neighbours:  [int32 dim][dim × int32] … */
class IvecLoader : public DatasetLoader<int> {
public:
    using DatasetLoader::DatasetLoader;

    bool next(std::vector<int>& out) override {
        std::int32_t dim;
        if (!in_.read(reinterpret_cast<char*>(&dim), 4)) return false;

        if (dim <= 0 || dim > 1'000'000)
            throw std::runtime_error("Suspicious dim in .ivec");

        out.resize(dim);
        in_.read(reinterpret_cast<char*>(out.data()), dim * sizeof(int));
        if (!in_) throw std::runtime_error("Truncated .ivec file");
        return true;
    }
};

