#pragma once
// -----------------------------------------------------------------------------
// hdf5_loader.hpp
//
// HDF5 dataset loader for ANN-benchmarks format datasets (e.g., GloVe)
// -----------------------------------------------------------------------------

#include <vector>
#include <string>
#include <hdf5.h>
#include <stdexcept>
#include <iostream>

using Point = std::vector<float>;

class HDF5Loader {
public:
    HDF5Loader(const std::string& filename) : filename_(filename) {
        // Open HDF5 file
        file_id_ = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (file_id_ < 0) {
            throw std::runtime_error("Failed to open HDF5 file: " + filename);
        }
    }
    
    ~HDF5Loader() {
        if (file_id_ >= 0) {
            H5Fclose(file_id_);
        }
    }
    
    // Load train vectors
    std::vector<Point> loadTrain() {
        return loadDataset("train");
    }
    
    // Load test vectors
    std::vector<Point> loadTest() {
        return loadDataset("test");
    }
    
    // Load ground truth neighbors
    std::vector<std::vector<int>> loadNeighbors() {
        return loadIntDataset("neighbors");
    }
    
    // Load ground truth distances (if available)
    std::vector<std::vector<float>> loadDistances() {
        // Check if distances dataset exists
        if (!datasetExists("distances")) {
            return std::vector<std::vector<float>>();
        }
        return loadFloatDataset("distances");
    }
    
    // Get dataset dimensions
    void getDatasetInfo(const std::string& dataset_name, size_t& num_vectors, size_t& dim) {
        hid_t dataset_id = H5Dopen2(file_id_, dataset_name.c_str(), H5P_DEFAULT);
        if (dataset_id < 0) {
            throw std::runtime_error("Failed to open dataset: " + dataset_name);
        }
        
        hid_t space_id = H5Dget_space(dataset_id);
        int ndims = H5Sget_simple_extent_ndims(space_id);
        
        std::vector<hsize_t> dims(ndims);
        H5Sget_simple_extent_dims(space_id, dims.data(), nullptr);
        
        if (ndims == 2) {
            num_vectors = dims[0];
            dim = dims[1];
        } else {
            throw std::runtime_error("Expected 2D dataset for " + dataset_name);
        }
        
        H5Sclose(space_id);
        H5Dclose(dataset_id);
    }
    
private:
    std::string filename_;
    hid_t file_id_;
    
    bool datasetExists(const std::string& dataset_name) {
        return H5Lexists(file_id_, dataset_name.c_str(), H5P_DEFAULT) > 0;
    }
    
    std::vector<Point> loadDataset(const std::string& dataset_name) {
        hid_t dataset_id = H5Dopen2(file_id_, dataset_name.c_str(), H5P_DEFAULT);
        if (dataset_id < 0) {
            throw std::runtime_error("Failed to open dataset: " + dataset_name);
        }
        
        // Get dimensions
        hid_t space_id = H5Dget_space(dataset_id);
        int ndims = H5Sget_simple_extent_ndims(space_id);
        std::vector<hsize_t> dims(ndims);
        H5Sget_simple_extent_dims(space_id, dims.data(), nullptr);
        
        if (ndims != 2) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Expected 2D dataset for " + dataset_name);
        }
        
        size_t num_vectors = dims[0];
        size_t dim = dims[1];
        
        // Read data
        std::vector<float> raw_data(num_vectors * dim);
        herr_t status = H5Dread(dataset_id, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, 
                                H5P_DEFAULT, raw_data.data());
        
        if (status < 0) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Failed to read dataset: " + dataset_name);
        }
        
        // Convert to vector of Points
        std::vector<Point> result(num_vectors);
        for (size_t i = 0; i < num_vectors; ++i) {
            result[i].resize(dim);
            for (size_t j = 0; j < dim; ++j) {
                result[i][j] = raw_data[i * dim + j];
            }
        }
        
        H5Sclose(space_id);
        H5Dclose(dataset_id);
        
        return result;
    }
    
    std::vector<std::vector<int>> loadIntDataset(const std::string& dataset_name) {
        hid_t dataset_id = H5Dopen2(file_id_, dataset_name.c_str(), H5P_DEFAULT);
        if (dataset_id < 0) {
            throw std::runtime_error("Failed to open dataset: " + dataset_name);
        }
        
        // Get dimensions
        hid_t space_id = H5Dget_space(dataset_id);
        int ndims = H5Sget_simple_extent_ndims(space_id);
        std::vector<hsize_t> dims(ndims);
        H5Sget_simple_extent_dims(space_id, dims.data(), nullptr);
        
        if (ndims != 2) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Expected 2D dataset for " + dataset_name);
        }
        
        size_t num_queries = dims[0];
        size_t k = dims[1];
        
        // Read data
        std::vector<int> raw_data(num_queries * k);
        herr_t status = H5Dread(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, 
                                H5P_DEFAULT, raw_data.data());
        
        if (status < 0) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Failed to read dataset: " + dataset_name);
        }
        
        // Convert to vector of vectors
        std::vector<std::vector<int>> result(num_queries);
        for (size_t i = 0; i < num_queries; ++i) {
            result[i].resize(k);
            for (size_t j = 0; j < k; ++j) {
                result[i][j] = raw_data[i * k + j];
            }
        }
        
        H5Sclose(space_id);
        H5Dclose(dataset_id);
        
        return result;
    }
    
    std::vector<std::vector<float>> loadFloatDataset(const std::string& dataset_name) {
        hid_t dataset_id = H5Dopen2(file_id_, dataset_name.c_str(), H5P_DEFAULT);
        if (dataset_id < 0) {
            throw std::runtime_error("Failed to open dataset: " + dataset_name);
        }
        
        // Get dimensions
        hid_t space_id = H5Dget_space(dataset_id);
        int ndims = H5Sget_simple_extent_ndims(space_id);
        std::vector<hsize_t> dims(ndims);
        H5Sget_simple_extent_dims(space_id, dims.data(), nullptr);
        
        if (ndims != 2) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Expected 2D dataset for " + dataset_name);
        }
        
        size_t num_queries = dims[0];
        size_t k = dims[1];
        
        // Read data
        std::vector<float> raw_data(num_queries * k);
        herr_t status = H5Dread(dataset_id, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, 
                                H5P_DEFAULT, raw_data.data());
        
        if (status < 0) {
            H5Sclose(space_id);
            H5Dclose(dataset_id);
            throw std::runtime_error("Failed to read dataset: " + dataset_name);
        }
        
        // Convert to vector of vectors
        std::vector<std::vector<float>> result(num_queries);
        for (size_t i = 0; i < num_queries; ++i) {
            result[i].resize(k);
            for (size_t j = 0; j < k; ++j) {
                result[i][j] = raw_data[i * k + j];
            }
        }
        
        H5Sclose(space_id);
        H5Dclose(dataset_id);
        
        return result;
    }
}; 