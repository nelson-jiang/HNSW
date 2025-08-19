// -----------------------------------------------------------------------------
// benchmark_gist1m.cpp
//
// GIST1M benchmark with Recall@10 evaluation
// -----------------------------------------------------------------------------

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <set>
#include <filesystem>
#include <map>
#include <random>
#include <numeric>
#include "../../HNSW_Core/hnsw_cache.hpp"
#include "../../HNSW_Core/trail_matcher.hpp"
#include "../../HNSW_Heuristics/heuristic_manager.hpp"
#include "../../HNSW_Heuristics/heuristic_base.hpp"
#include "../../HNSW_Heuristics/triangle_inequality_heuristic.hpp"
#include "../../HNSW_Heuristics/overlap_heuristic.hpp"

#include "../../HNSW Completion Phase/completion_strategy_manager.hpp"
#include "../../HNSW Completion Phase/simple_knn_strategy.hpp"
#include "../../HNSW Completion Phase/beam_search_strategy.hpp"
#include "../../../Loaders_and_Writers/fvec_loader.hpp"
#include "../../../Loaders_and_Writers/ivec_loader.hpp"
#include "../test_configurations.hpp"

using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

// Maximum number of matched queries to use per test query
const int MAX_MATCHED_QUERIES = 50;  // Reduced from 200
const int BUDGET = 1000000;  // Essentially unlimited budget
const int CLOSEST_QUERIES = 30;  // More candidates (30 * 10 = 300)

// Structure to store benchmark results for one configuration
struct BenchmarkResult {
    string config_name;
    vector<int> ef_values;
    vector<float> recalls;
    vector<float> avg_distance_computations;
    
    // Cache statistics
    vector<float> avg_similar_queries;  // Average number of similar queries per test query
    vector<int> queries_with_matches;   // Number of queries that had at least one match
};

// Calculate recall@k
float calculateRecall(const vector<int>& predicted, const vector<int>& ground_truth, int k) {
    int matches = 0;
    for (int i = 0; i < k && i < (int)predicted.size(); ++i) {
        for (int j = 0; j < k && j < (int)ground_truth.size(); ++j) {
            if (predicted[i] == ground_truth[j]) {
                matches++;
                break;
            }
        }
    }
    return (float)matches / k;
}

// Helper function to convert vector to string for Python scripts
template<typename T>
string vectorToString(const vector<T>& vec) {
    string result;
    for (size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) result += ", ";
        result += to_string(vec[i]);
    }
    return result;
}

int main() {
    try {
        cout << "GIST1M Benchmark - Recall@10 with Cache Analysis" << endl;
        cout << "===============================================" << endl;
        
        // Paths for GIST1M dataset (adjust these to your actual paths)
        const string base_path = "../../../Datasets/gist1M/gist/gist_base.fvecs";
        const string query_path = "../../../Datasets/gist1M/gist/gist_query.fvecs";
        const string groundtruth_path = "../../../Datasets/gist1M/gist/gist_groundtruth.ivecs";
        const string learn_path = "../../../Datasets/gist1M/gist/gist_learn.fvecs";
        const string index_save_path = "gist1m_index.hnsw";
        
        // Set the results folder
        string results_folder = "18 Benchmarking Results";
        
        // Load data
        cout << "Loading GIST1M dataset..." << endl;
        vector<vector<float>> base_vectors, query_vectors, learn_vectors;
        vector<vector<int>> ground_truth;
        
        // Load base vectors
        {
            FvecLoader base_loader(base_path);
            vector<float> vec;
            while (base_loader.next(vec)) {
                base_vectors.push_back(vec);
            }
        }
        
        // Load query vectors
        {
            FvecLoader query_loader(query_path);
            vector<float> vec;
            while (query_loader.next(vec)) {
                query_vectors.push_back(vec);
            }
        }
        
        // Load learn vectors
        {
            FvecLoader learn_loader(learn_path);
            vector<float> vec;
            while (learn_loader.next(vec)) {
                learn_vectors.push_back(vec);
            }
        }
        
        // Load ground truth
        {
            IvecLoader gt_loader(groundtruth_path);
            vector<int> vec;
            while (gt_loader.next(vec)) {
                ground_truth.push_back(vec);
            }
        }
        
        cout << "Base vectors: " << base_vectors.size() << " (dimension: " << base_vectors[0].size() << ")" << endl;
        cout << "Query vectors: " << query_vectors.size() << endl;
        cout << "Learn vectors: " << learn_vectors.size() << endl;
        cout << "Ground truth loaded: " << ground_truth.size() << " queries" << endl;
        
        const int k = 10;  // for Recall@10
        const int dim = base_vectors[0].size();
        const int seed = 42;
        const int num_warmup_vectors = 500000;  // Number of learning vectors to use for warmup - ALL OF THEM!
        
        // Initialize or load HNSW index
        cout << "\nChecking for existing index..." << endl;
        
        // Use the first experiment config for index parameters
        HNSWCache index(TestConfigurations::EXPERIMENT_CONFIGS[0].M,
                        TestConfigurations::EXPERIMENT_CONFIGS[0].M * 2,  // Mmax
                        seed);
        
        if (fs::exists(index_save_path)) {
            cout << "Loading existing index from " << index_save_path << "..." << endl;
            auto load_start = high_resolution_clock::now();
            index.loadIndex(index_save_path);
            auto load_end = high_resolution_clock::now();
            auto load_time = duration_cast<seconds>(load_end - load_start).count();
            cout << "Index loaded in " << load_time << " seconds" << endl;
        } else {
            cout << "Building new index..." << endl;
            auto build_start = high_resolution_clock::now();
            
            for (size_t i = 0; i < base_vectors.size(); ++i) {
                index.insert(base_vectors[i]);
                if ((i + 1) % 10000 == 0) {
                    cout << "Added " << (i + 1) << " / " << base_vectors.size() << " vectors\r" << flush;
                }
            }
            cout << endl;
            
            auto build_end = high_resolution_clock::now();
            auto build_time = duration_cast<seconds>(build_end - build_start).count();
            cout << "Index built in " << build_time << " seconds" << endl;
            
            cout << "Saving index to " << index_save_path << "..." << endl;
            index.saveIndex(index_save_path);
            cout << "Index saved" << endl;
        }
        
        cout << "\nIndex statistics:" << endl;
        // cout << "Total points: " << index.getTotalPoints() << endl;
        cout << "M = " << TestConfigurations::EXPERIMENT_CONFIGS[0].M << endl;
        cout << "ef_construction = " << TestConfigurations::EXPERIMENT_CONFIGS[0].ef_construction << endl;
        
        // Warm up cache with learn vectors
        cout << "\nWarming up cache with learning vectors..." << endl;
        index.setCachingEnabled(true);
        auto warmup_start = high_resolution_clock::now();
        
        // Warm up with all 500,000 learning vectors
        for (int i = 0; i < num_warmup_vectors; ++i) {
            // Use dedicated warmupSearch for pure ordinary HNSW search
            index.warmupSearch(learn_vectors[i], k, 1000);  // ef=1000 for warmup
            if ((i + 1) % 10000 == 0) {
                cout << "Warmed up with " << (i + 1) << " / " << num_warmup_vectors << " vectors\r" << flush;
            }
        }
        cout << endl;
        
        auto warmup_end = high_resolution_clock::now();
        auto warmup_time = duration_cast<seconds>(warmup_end - warmup_start).count();
        cout << "Cache warmed up with " << index.getCacheSize() << " queries across " 
             << index.getUniqueGroundEntryCount() << " unique ground layer entries in " << warmup_time << " seconds" << endl;
        
        // Freeze the cache to make it static
        index.freezeCache();
        cout << "Cache frozen - no new entries will be added during testing" << endl;
        
        // Analyze trail distribution in the cache
        cout << "\nAnalyzing ground layer entry distribution in cache..." << endl;
        
        // Get ground entry counts from the cache
        auto ground_entry_counts = index.getCache().getGroundEntryCounts();
        
        // Create frequency distribution: query_count -> number of ground entries with that count
        map<int, int> frequency_distribution;
        for (const auto& [entry, count] : ground_entry_counts) {
            frequency_distribution[count]++;
        }
        
        // Print statistics
        cout << "Total unique ground layer entries: " << ground_entry_counts.size() << endl;
        cout << "Ground layer entry sharing distribution:" << endl;
        
        // Prepare data for plotting - convert to cumulative
        vector<int> x_values;  // Number of queries per ground entry
        vector<int> y_values;  // Number of ground entries with AT LEAST that many queries
        
        // First, collect all unique query counts and sort them
        set<int> unique_query_counts;
        for (const auto& [entry, count] : ground_entry_counts) {
            unique_query_counts.insert(count);
        }
        
        // Calculate cumulative counts
        int total_entries = ground_entry_counts.size();
        for (int query_count : unique_query_counts) {
            int entries_with_at_least_this_many = 0;
            for (const auto& [entry, count] : ground_entry_counts) {
                if (count >= query_count) {
                    entries_with_at_least_this_many++;
                }
            }
            x_values.push_back(query_count);
            y_values.push_back(entries_with_at_least_this_many);
            
            cout << "  " << entries_with_at_least_this_many << " ground entries are accessed by AT LEAST " 
                 << query_count << " queries" << endl;
        }
        
        // Create ground entry distribution plot
        string plot_file = results_folder + "/ground_entry_distribution.png";
        string plot_script_content = R"(
import matplotlib.pyplot as plt
import numpy as np

# Data
x_values = [)" + vectorToString(x_values) + R"(]
y_values = [)" + vectorToString(y_values) + R"(]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Linear scale plot - bar chart
bars1 = ax1.bar(x_values, y_values, color='orange', edgecolor='black', linewidth=1.2)

# Add value labels on bars
for i in range(min(10, len(x_values))):
    ax1.text(bars1[i].get_x() + bars1[i].get_width()/2, bars1[i].get_height() + max(y_values)*0.02, 
             f'{y_values[i]:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_xlabel('Number of Queries per Ground Entry', fontsize=14)
ax1.set_ylabel('Ground Entries with AT LEAST That Many Queries', fontsize=14)
ax1.set_title('Cumulative Ground Entry Distribution (Linear Scale)', fontsize=16)
ax1.grid(True, axis='y', alpha=0.3)

# Log scale plot - bar chart
bars2 = ax2.bar(x_values, y_values, color='orange', edgecolor='black', linewidth=1.2)

# Add value labels on bars for log scale
for i in range(min(15, len(x_values))):
    if i % 2 == 0:  # Show every other label to avoid crowding
        ax2.text(bars2[i].get_x() + bars2[i].get_width()/2, bars2[i].get_height() * 1.1, 
                 f'{y_values[i]}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_xlabel('Number of Queries per Ground Entry', fontsize=14)
ax2.set_ylabel('Ground Entries with AT LEAST That Many Queries (log scale)', fontsize=14)
ax2.set_title('Cumulative Ground Entry Distribution (Log Scale)', fontsize=16)
ax2.set_yscale('log')
ax2.grid(True, axis='y', alpha=0.3, which='both')

# Add statistics box
total_entries = sum(x_values)
total_queries = sum(x*y for x, y in zip(x_values, y_values))
avg_queries_per_entry = total_queries / total_entries if total_entries > 0 else 0
entries_accessed_once = x_values[0] if y_values[0] == 1 else 0
entries_accessed_multiple = total_entries - entries_accessed_once
pct_accessed_once = (entries_accessed_once / total_entries * 100) if total_entries > 0 else 0
pct_accessed_multiple = (entries_accessed_multiple / total_entries * 100) if total_entries > 0 else 0
max_queries = max(y_values) if y_values else 0

stats_text = f'Summary Statistics:\n'
stats_text += f'• Total unique ground entries: {total_entries:,}\n'
stats_text += f'• Total queries: {total_queries:,}\n'
stats_text += f'• Average queries per entry: {avg_queries_per_entry:.2f}\n'
stats_text += f'• Entries accessed only once: {entries_accessed_once:,} ({pct_accessed_once:.1f}%)\n'
stats_text += f'• Entries accessed multiple times: {entries_accessed_multiple:,} ({pct_accessed_multiple:.1f}%)\n'
stats_text += f'• Maximum queries per entry: {max_queries}'

# Add the text box between the two plots
fig.text(0.5, 0.15, stats_text, transform=fig.transFigure, 
         fontsize=12, verticalalignment='top', horizontalalignment='center',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))

plt.suptitle('GIST1M Cache Ground Layer Entry Distribution\n(All 500K Learning Vectors)', fontsize=18)
plt.tight_layout(rect=[0, 0.2, 1, 0.96])
plt.savefig('ground_entry_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("Ground layer entry distribution plot saved to ground_entry_distribution.png")
)";
        
        // Save the script
        string script_file = results_folder + "/plot_ground_entry_distribution.py";
        ofstream script_out(script_file);
        script_out << plot_script_content;
        script_out.close();
        
        // Execute the script
        string plot_cmd = "cd \"" + results_folder + "\" && python3 plot_ground_entry_distribution.py";
        system(plot_cmd.c_str());
        
        // Store results for all configurations
        vector<BenchmarkResult> all_results;
        
        // Heuristic and completion strategy managers (shared across configs)
        HeuristicManager heuristic_manager;
        TrailMatcher trail_matcher(index.getCache());
        CompletionStrategyManager strategy_manager;
        
        // Register heuristics (only register what we'll use)
        auto ti_heuristic = make_unique<TriangleInequalityHeuristic>(&index);
        heuristic_manager.registerHeuristic("triangle_inequality", std::move(ti_heuristic));
        heuristic_manager.registerHeuristic("overlap", 
            make_unique<OverlapHeuristic>(&index));
        
        // Register completion strategies (register all available)
        strategy_manager.registerStrategy("simple_knn", 
            make_unique<SimpleKNNStrategy>());
        strategy_manager.registerStrategy("beam_search", 
            make_unique<BeamSearchStrategy>());
        
        // Test configurations
        cout << "\nTesting " << TestConfigurations::EXPERIMENT_CONFIGS.size() << " configurations..." << endl;
        cout << "Configurations tested: " << TestConfigurations::EXPERIMENT_CONFIGS.size() << endl;
        
        // Global cache statistics (collected only once after warmup)
        map<int, int> test_query_match_distribution;
        bool cache_stats_collected = false;
        
        for (const auto& config : TestConfigurations::EXPERIMENT_CONFIGS) {
            cout << "\n--- Configuration: " << config.name << " ---" << endl;
            cout << "Description: " << config.description << endl;
            
            BenchmarkResult result;
            result.config_name = config.name;
            
            // Configure HNSW based on config
            index.setCachingEnabled(config.cache_enabled);
            
            // Set heuristic
            if (config.heuristic_type == "none") {
                heuristic_manager.setActiveHeuristic("");
            } else {
                heuristic_manager.setActiveHeuristic(config.heuristic_type);
            }
            
            // Set completion strategy
            strategy_manager.setActiveStrategy(config.completion_strategy);
            
            // Test with different ef values
            vector<int> ef_values = {200, 300, 400, 500, 1000};
            
            for (int ef : ef_values) {
                cout << "Testing ef=" << ef << "..." << flush;
                
                float total_recall = 0;
                float total_distance_comps = 0;
                float total_similar_queries = 0;
                int queries_with_cache_hits = 0;
                
                // Run queries
                for (size_t q = 0; q < query_vectors.size(); ++q) {
                    vector<int> results;
                    int query_distance_comps = 0;
                    
                    // Reset the index's distance tracker for this query
                    index.resetDistanceCounter();
                    
                    // Get trail first to check for cache hits
                    auto [trail, top_layer, trail_dist_comps] = index.getSearchTrail(query_vectors[q], BUDGET);
                    
                    // Find matching queries in cache
                    auto matches = trail_matcher.findMatchingQueries(trail, top_layer, MAX_MATCHED_QUERIES);
                    
                    // Track cache statistics for cache-enabled configs
                    if (config.cache_enabled) {
                        total_similar_queries += matches.size();
                        if (!matches.empty()) {
                            queries_with_cache_hits++;
                        }
                        
                        // Collect global cache stats only once
                        if (!cache_stats_collected) {
                            auto all_matches = trail_matcher.findMatchingQueries(trail, top_layer);
                            int match_count = all_matches.size();
                            test_query_match_distribution[match_count]++;
                        }
                    }
                    
                    // Always use searchKNN with appropriate managers
                    // When cache is disabled or no heuristic, pass nullptr
                    HeuristicManager* heuristic_ptr = (config.cache_enabled && 
                                                       !config.heuristic_type.empty() && 
                                                       config.heuristic_type != "none") 
                                                      ? &heuristic_manager : nullptr;
                    CompletionStrategyManager* completion_ptr = (config.cache_enabled && 
                                                                 !config.heuristic_type.empty() && 
                                                                 config.heuristic_type != "none")
                                                               ? &strategy_manager : nullptr;
                    
                    auto [search_results, full_trail, full_top_layer, full_dist_comps] = 
                        index.searchKNN(query_vectors[q], k, ef, MAX_MATCHED_QUERIES, CLOSEST_QUERIES, BUDGET,
                                      heuristic_ptr, completion_ptr);
                    results = search_results;
                    
                    // IMPORTANT: Add the trail computation distance to the total
                    // since searchKNN resets the counter and doesn't include the first trail computation
                    query_distance_comps = trail_dist_comps + full_dist_comps;
                    
                    // Calculate recall
                    float recall = calculateRecall(results, ground_truth[q], k);
                    total_recall += recall;
                    total_distance_comps += query_distance_comps;
                }
                
                // Mark that we've collected cache stats
                if (config.cache_enabled && !cache_stats_collected) {
                    cache_stats_collected = true;
                }
                
                // Store averages
                float avg_recall = total_recall / query_vectors.size();
                float avg_dist_comps = total_distance_comps / query_vectors.size();
                float avg_similar = total_similar_queries / query_vectors.size();
                
                result.ef_values.push_back(ef);
                result.recalls.push_back(avg_recall);
                result.avg_distance_computations.push_back(avg_dist_comps);
                result.avg_similar_queries.push_back(avg_similar);
                result.queries_with_matches.push_back(queries_with_cache_hits);
                
                cout << " Recall@10: " << fixed << setprecision(4) << avg_recall 
                     << ", Avg dist comps: " << avg_dist_comps;
                
                if (config.cache_enabled) {
                    cout << ", Cache hits: " << queries_with_cache_hits << "/" << query_vectors.size();
                }
                cout << endl;
            }
            
            all_results.push_back(result);
        }
        
        // Create test query match distribution plot (after testing)
        cout << "\nTest query cache hit distribution:" << endl;
        
        // Convert to cumulative for display
        map<int, int> cumulative_distribution;
        int total_test_queries = query_vectors.size();
        
        // First get all unique match counts
        set<int> unique_match_counts;
        for (const auto& [match_count, num_queries] : test_query_match_distribution) {
            unique_match_counts.insert(match_count);
        }
        
        // Calculate cumulative
        for (int match_count : unique_match_counts) {
            int queries_with_at_least = 0;
            for (const auto& [mc, nq] : test_query_match_distribution) {
                if (mc >= match_count) {
                    queries_with_at_least += nq;
                }
            }
            cumulative_distribution[match_count] = queries_with_at_least;
            cout << "  " << queries_with_at_least << " test queries found AT LEAST " 
                 << match_count << " similar warm-up queries" << endl;
        }
        
        int total_test_queries_with_matches = 0;
        if (test_query_match_distribution.find(0) != test_query_match_distribution.end()) {
            total_test_queries_with_matches = total_test_queries - test_query_match_distribution[0];
        } else {
            total_test_queries_with_matches = total_test_queries;
        }
        
        cout << "Total test queries with at least one match: " << total_test_queries_with_matches 
             << " / " << query_vectors.size() << " (" 
             << (100.0 * total_test_queries_with_matches / query_vectors.size()) << "%)" << endl;
        
        // Create test query match distribution plot
        string test_plot_file = results_folder + "/test_query_match_distribution.png";
        string test_plot_script_content = R"(
import matplotlib.pyplot as plt
import numpy as np

# Data: match_count -> number of queries with AT LEAST that many matches
data = {)";
        
        bool first = true;
        for (const auto& [match_count, num_queries] : cumulative_distribution) {
            if (!first) test_plot_script_content += ", ";
            test_plot_script_content += to_string(match_count) + ": " + to_string(num_queries);
            first = false;
        }
        
        test_plot_script_content += R"(}

# Extract and sort data
match_counts = sorted(data.keys())
query_counts = [data[mc] for mc in match_counts]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Linear scale plot - bar chart
bars1 = ax1.bar(match_counts, query_counts, color='lightcoral', edgecolor='darkred', linewidth=1.2)

# Add value labels on bars
for i in range(min(10, len(match_counts))):
    ax1.text(bars1[i].get_x() + bars1[i].get_width()/2, bars1[i].get_height() + max(query_counts)*0.02, 
             f'{query_counts[i]:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_xlabel('Number of Matches per Test Query', fontsize=14)
ax1.set_ylabel('Test Queries with AT LEAST That Many Matches', fontsize=14)
ax1.set_title('Cumulative Test Query Match Distribution (Linear Scale)', fontsize=16)
ax1.grid(True, axis='y', alpha=0.3)

# Log scale plot - bar chart
bars2 = ax2.bar(match_counts, query_counts, color='lightcoral', edgecolor='darkred', linewidth=1.2)

# Add value labels on bars for log scale
for i in range(min(15, len(match_counts))):
    if i % 2 == 0:  # Show every other label
        ax2.text(bars2[i].get_x() + bars2[i].get_width()/2, bars2[i].get_height() * 1.1, 
                 f'{query_counts[i]}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_xlabel('Number of Matches per Test Query', fontsize=14)
ax2.set_ylabel('Test Queries with AT LEAST That Many Matches (log scale)', fontsize=14)
ax2.set_title('Cumulative Test Query Match Distribution (Log Scale)', fontsize=16)
ax2.set_yscale('log')
ax2.grid(True, axis='y', alpha=0.3, which='both')

# Calculate statistics
total_test_queries = sum(query_counts)
queries_with_zero_matches = data.get(0, 0)
queries_with_matches = total_test_queries - queries_with_zero_matches
pct_with_zero = (queries_with_zero_matches / total_test_queries * 100) if total_test_queries > 0 else 0
pct_with_matches = (queries_with_matches / total_test_queries * 100) if total_test_queries > 0 else 0
queries_with_exactly_one = data.get(1, 0)
pct_exactly_one = (queries_with_exactly_one / total_test_queries * 100) if total_test_queries > 0 else 0
queries_with_2_plus = queries_with_matches - queries_with_exactly_one
pct_2_plus = (queries_with_2_plus / total_test_queries * 100) if total_test_queries > 0 else 0
avg_matches = sum(mc * qc for mc, qc in zip(match_counts, query_counts)) / total_test_queries if total_test_queries > 0 else 0

stats_text = f'Summary Statistics:\n'
stats_text += f'• Total test queries: {total_test_queries:,}\n'
stats_text += f'• Queries finding 0 matches: {queries_with_zero_matches} ({pct_with_zero:.1f}%)\n'
stats_text += f'• Queries finding exactly 1 match: {queries_with_exactly_one:,} ({pct_exactly_one:.1f}%)\n'
stats_text += f'• Queries finding 2+ matches: {queries_with_2_plus} ({pct_2_plus:.1f}%)\n'
stats_text += f'• Average matches per query: {avg_matches:.2f}'

# Add the text box between the two plots
fig.text(0.5, 0.15, stats_text, transform=fig.transFigure, 
         fontsize=12, verticalalignment='top', horizontalalignment='center',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))

plt.suptitle('GIST1M: How Many Similar Warm-up Vectors Each Test Query Found', fontsize=18)
plt.tight_layout(rect=[0, 0.2, 1, 0.96])
plt.savefig('test_query_match_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("Test query match distribution plot saved to test_query_match_distribution.png")
)";
        
        // Save and execute the test query plot script
        string test_script_file = results_folder + "/plot_test_query_distribution.py";
        ofstream test_script_out(test_script_file);
        test_script_out << test_plot_script_content;
        test_script_out.close();
        
        string test_plot_cmd = "cd \"" + results_folder + "\" && python3 plot_test_query_distribution.py";
        system(test_plot_cmd.c_str());
        
        // Generate results summary and plotting script
        cout << "\n=== RESULTS SUMMARY ===" << endl;
        for (const auto& result : all_results) {
            cout << "\nConfiguration: " << result.config_name << endl;
            cout << "Best Recall@10: " << *max_element(result.recalls.begin(), result.recalls.end()) << endl;
            cout << "Distance computations at best recall: " 
                 << result.avg_distance_computations[max_element(result.recalls.begin(), result.recalls.end()) - result.recalls.begin()] << endl;
        }
        
        // Create plotting script for recall vs distance computations
        ofstream plot_script(results_folder + "/plot_results.py");
        plot_script << "import matplotlib.pyplot as plt\n"
                   << "import numpy as np\n\n";
        
        // Add data for each configuration
        for (const auto& result : all_results) {
            plot_script << "# " << result.config_name << "\n"
                       << result.config_name << "_dist_comps = [" << vectorToString(result.avg_distance_computations) << "]\n"
                       << result.config_name << "_recalls = [" << vectorToString(result.recalls) << "]\n\n";
        }
        
        // Add plotting code
        plot_script << "plt.figure(figsize=(10, 6))\n\n";
        
        // Configuration name mapping for better labels
        plot_script << "config_labels = {\n"
                   << "    'no_cache_baseline': 'Baseline (No Cache)',\n"
                   << "    'cache_ti_knn': 'Cache + Triangle Inequality + Simple k-NN',\n"
                   << "    'cache_ti_beam': 'Cache + Triangle Inequality + Beam Search',\n"
                   << "    'cache_overlap_knn': 'Cache + Overlap + Simple k-NN',\n"
                   << "    'cache_overlap_beam': 'Cache + Overlap + Beam Search'\n"
                   << "}\n\n";
        
        // Plot each configuration
        for (size_t i = 0; i < all_results.size(); ++i) {
            const auto& result = all_results[i];
            string marker, color, label;
            
            if (result.config_name == "no_cache_baseline") {
                marker = "o";
                color = "black";
                label = "Baseline (No Cache)";
            } else if (result.config_name == "cache_ti_knn") {
                marker = "s";
                color = "blue";
                label = "Cache + Triangle Inequality + Simple k-NN";
            } else if (result.config_name == "cache_ti_beam") {
                marker = "^";
                color = "red";
                label = "Cache + Triangle Inequality + Beam Search";
            } else if (result.config_name == "cache_overlap_knn") {
                marker = "d";
                color = "green";
                label = "Cache + Overlap + Simple k-NN";
            } else if (result.config_name == "cache_overlap_beam") {
                marker = "*";
                color = "purple";
                label = "Cache + Overlap + Beam Search";
            } else {
                marker = "x";
                color = "orange";
                label = result.config_name;
            }
            
            plot_script << "plt.plot(" << result.config_name << "_dist_comps, " 
                       << result.config_name << "_recalls, "
                       << "'" << marker << "-', label='" << label << "', color='" << color 
                       << "', markersize=8, linewidth=2)\n";
        }
        
        plot_script << "\nplt.xlabel('Average Distance Computations', fontsize=14)\n"
                   << "plt.ylabel('Recall@10', fontsize=14)\n"
                   << "plt.title('GIST1M: Recall@10 vs Distance Computations\\n(5 Configurations, 10K Learning Vectors)', fontsize=16)\n"
                   << "plt.legend(fontsize=12, loc='lower right')\n"
                   << "plt.grid(True, alpha=0.3)\n"
                   << "plt.xlim(left=0)\n"  // Start from 0 for linear scale
                   << "plt.ylim(0, 1.05)\n"
                   << "plt.tight_layout()\n"
                   << "plt.savefig('recall_vs_distance_computations.png', dpi=300, bbox_inches='tight')\n"
                   << "plt.close()\n\n"
                   << "print('Recall vs Distance Computations plot saved to recall_vs_distance_computations.png')\n";
        plot_script.close();
        
        // Execute the plotting script
        string recall_plot_cmd = "cd \"" + results_folder + "\" && python3 plot_results.py";
        system(recall_plot_cmd.c_str());
        
        cout << "\n=== PLOTS GENERATED ===" << endl;
        cout << "1. " << results_folder << "/ground_entry_distribution.png - Shows how learning vectors cluster by ground layer entries" << endl;
        cout << "2. " << results_folder << "/test_query_match_distribution.png - Shows how many test queries found similar warm-up vectors" << endl;
        cout << "3. " << results_folder << "/recall_vs_distance_computations.png - Performance comparison of configurations" << endl;
        
        cout << "\n=== TIPS ===" << endl;
        cout << "1. The index is saved to '" << index_save_path << "' (run again to skip building)" << endl;
        cout << "2. Cache is pre-populated with " << num_warmup_vectors << " learning vectors (separate from test queries)" << endl;
        cout << "3. Cache is FROZEN after warm-up - test queries are NOT cached" << endl;
        cout << "4. All 1,000 test queries are evaluated - none were used for warm-up" << endl;
        cout << "5. This ensures fair comparison - all configs work with the same static cache" << endl;
        cout << "6. Delete the index file to force a complete rebuild" << endl;
        cout << "7. Maximum " << MAX_MATCHED_QUERIES << " matched queries are used per test query" << endl;
        cout << "8. Budget constraint: " << BUDGET << " distance computations per query" << endl;
        cout << "9. Using " << CLOSEST_QUERIES << " closest cached queries for heuristics" << endl;
        
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    
    return 0;
} 