#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

/**  Tiny helper that appends one FAISS-style .ivec record per call:
 *      [int32 dim] followed by dim × int32 neighbour IDs
 */
class IvecWriter {
public:
    explicit IvecWriter(const std::string& path)
        : out_(path, std::ios::binary) {
        if (!out_) throw std::runtime_error("Cannot open " + path);
    }

    /** Append one query’s result line. */
    void push(const std::vector<int>& ids) {
        std::int32_t dim = static_cast<std::int32_t>(ids.size());
        out_.write(reinterpret_cast<char*>(&dim), 4);
        out_.write(reinterpret_cast<const char*>(ids.data()), dim * 4);
    }

private:
    std::ofstream out_;
};

