#pragma once
#include "dataset_loader.hpp"

/** SIFT/DEEP style binary:  [int32 dim][dim × float32] … */
class FvecLoader : public DatasetLoader<float> {
public:
    using DatasetLoader::DatasetLoader;             // inherit ctor

    bool next(std::vector<float>& out) override {
        std::int32_t dim;
        if (!in_.read(reinterpret_cast<char*>(&dim), 4)) return false; // EOF

        if (dim <= 0 || dim > 1'000'000)
            throw std::runtime_error("Suspicious dim in .fvec");

        out.resize(dim);
        in_.read(reinterpret_cast<char*>(out.data()), dim * sizeof(float));
        if (!in_) throw std::runtime_error("Truncated .fvec file");
        return true;
    }
};



