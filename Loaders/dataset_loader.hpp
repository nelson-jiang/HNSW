#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

/** Stream-oriented interface: read one vector at a time. */
template <typename T>
class DatasetLoader {
public:
    explicit DatasetLoader(const std::string& path)
        : in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("Cannot open " + path);
    }
    virtual ~DatasetLoader() = default;

    /** Returns false at EOF, true otherwise and fills `out`. */
    virtual bool next(std::vector<T>& out) = 0;

    /** Rewind so the same loader can be re-used for another pass. */
    void reset() { in_.clear(); in_.seekg(0); }

protected:
    std::ifstream in_;
};



