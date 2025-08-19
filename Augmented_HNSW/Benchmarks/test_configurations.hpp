#pragma once
// -----------------------------------------------------------------------------
// test_configurations.hpp
//
// Predefined test configurations to simplify HNSW Cache experiments
// -----------------------------------------------------------------------------

#include <string>
#include <vector>

struct TestConfig {
    std::string name;
    std::string description;
    
    // Core HNSW parameters
    int M;
    int ef_construction;
    int ef_search;
    int k;
    
    // Caching
    bool cache_enabled;
    
    // Heuristic selection (only one can be active)
    std::string heuristic_type;  // "none", "triangle_inequality", or "overlap"
    
    // Completion strategy (only one can be active)
    std::string completion_strategy;  // "simple_knn" or "beam_search"
    
    // Distance budget (0 = unlimited)
    int distance_budget;
};

// Predefined configurations for systematic testing
namespace TestConfigurations {
    
    // 1. Baseline configuration
    const TestConfig BASELINE = {
        "baseline",
        "Standard HNSW with moderate parameters",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        false, // cache_enabled
        "none", // heuristic_type
        "simple_knn",
        0      // unlimited budget
    };
    
    // 2. Minimal configuration (fast but lower quality)
    const TestConfig MINIMAL = {
        "minimal",
        "Minimal parameters for speed testing",
        8,     // M
        100,   // ef_construction
        50,    // ef_search
        10,    // k
        false, // cache_enabled
        "none", // heuristic_type
        "simple_knn",
        0
    };
    
    // 3. High quality configuration
    const TestConfig HIGH_QUALITY = {
        "high_quality",
        "High quality parameters for accuracy testing",
        32,    // M
        500,   // ef_construction
        500,   // ef_search
        10,    // k
        false, // cache_enabled
        "none", // heuristic_type
        "simple_knn",
        0
    };
    
    // 4. Cache-only configuration
    const TestConfig CACHE_ONLY = {
        "cache_only",
        "Baseline with caching enabled",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "none", // heuristic_type
        "simple_knn",
        0
    };
    
    // 5. Full optimization configuration
    const TestConfig FULL_OPTIMIZATION = {
        "full_optimization",
        "All optimizations enabled",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "triangle_inequality",  // heuristic_type
        "beam_search",
        0
    };
    
    // 6. Budget-constrained configurations
    const TestConfig BUDGET_1000 = {
        "budget_1000",
        "Limited to 1000 distance computations",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "triangle_inequality",  // heuristic_type
        "simple_knn",
        1000   // distance budget
    };
    
    const TestConfig BUDGET_500 = {
        "budget_500",
        "Limited to 500 distance computations",
        16,    // M
        200,   // ef_construction
        50,    // ef_search (reduced for budget)
        10,    // k
        true,  // cache_enabled
        "triangle_inequality",  // heuristic_type
        "simple_knn",
        500    // distance budget
    };
    
    // Collections for systematic testing
    const std::vector<TestConfig> CORE_CONFIGS = {
        BASELINE,
        MINIMAL,
        HIGH_QUALITY
    };
    
    const std::vector<TestConfig> OPTIMIZATION_CONFIGS = {
        BASELINE,
        CACHE_ONLY,
        FULL_OPTIMIZATION
    };
    
    const std::vector<TestConfig> BUDGET_CONFIGS = {
        BASELINE,
        BUDGET_1000,
        BUDGET_500
    };
    
    // All configurations
    const std::vector<TestConfig> ALL_CONFIGS = {
        BASELINE,
        MINIMAL,
        HIGH_QUALITY,
        CACHE_ONLY,
        FULL_OPTIMIZATION,
        BUDGET_1000,
        BUDGET_500
    };
    
    // === Experimental Configurations for Testing ===
    // These 5 configurations are designed for comparing the effectiveness
    // of different optimization strategies
    
    const TestConfig EXPERIMENT_1_NO_CACHE = {
        "no_cache_baseline",
        "Baseline HNSW without any optimizations",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        false, // cache_enabled
        "none", // heuristic_type
        "simple_knn",
        0      // unlimited budget
    };
    
    const TestConfig EXPERIMENT_2_CACHE_TI_KNN = {
        "cache_ti_knn",
        "Cache + Triangle Inequality + Simple k-NN",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "triangle_inequality",  // heuristic_type
        "simple_knn",
        0      // unlimited budget
    };
    
    const TestConfig EXPERIMENT_3_CACHE_TI_BEAM = {
        "cache_ti_beam",
        "Cache + Triangle Inequality + Beam Search",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "triangle_inequality",  // heuristic_type
        "beam_search",
        0      // unlimited budget
    };
    
    const TestConfig EXPERIMENT_4_CACHE_OVERLAP_KNN = {
        "cache_overlap_knn",
        "Cache + Overlap + Simple k-NN",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "overlap",  // heuristic_type
        "simple_knn",
        0      // unlimited budget
    };
    
    const TestConfig EXPERIMENT_5_CACHE_OVERLAP_BEAM = {
        "cache_overlap_beam",
        "Cache + Overlap + Beam Search",
        16,    // M
        200,   // ef_construction
        100,   // ef_search
        10,    // k
        true,  // cache_enabled
        "overlap",  // heuristic_type
        "beam_search",
        0      // unlimited budget
    };
    
    // Collection for the 5-configuration experiment
    const std::vector<TestConfig> EXPERIMENT_CONFIGS = {
        EXPERIMENT_1_NO_CACHE,
        EXPERIMENT_2_CACHE_TI_KNN,
        EXPERIMENT_3_CACHE_TI_BEAM,      // Now included for beam search comparison
        EXPERIMENT_4_CACHE_OVERLAP_KNN,  // Now included for overlap heuristic comparison
        EXPERIMENT_5_CACHE_OVERLAP_BEAM  // Now included for overlap + beam search
    };
}

// Helper function to apply a configuration
inline void applyConfig(const TestConfig& config) {
    // This would be implemented in your actual test code
    // Example usage:
    // HNSWCache hnsw(config.M, config.M, seed);
    // hnsw.setCachingEnabled(config.cache_enabled);
    // if (config.heuristic_type == "triangle_inequality") {
    //     manager.registerHeuristic("triangle_inequality", make_unique<TriangleInequalityHeuristic>(&hnsw));
    //     manager.setActiveHeuristic("triangle_inequality");
    // } else if (config.heuristic_type == "overlap") {
    //     manager.registerHeuristic("overlap", make_unique<OverlapHeuristic>(&hnsw));
    //     manager.setActiveHeuristic("overlap");
    // }
    // strategy_manager.setActiveStrategy(config.completion_strategy);
} 