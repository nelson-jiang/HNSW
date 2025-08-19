#pragma once
// -----------------------------------------------------------------------------
// heuristic_manager.hpp
//
// Manager for modular heuristics in HNSW optimization.
// Allows users to register, configure, and apply different heuristics.
// -----------------------------------------------------------------------------

#include "heuristic_base.hpp"
#include <memory>
#include <unordered_map>
#include <vector>

class HeuristicManager {
public:
    HeuristicManager() = default;
    
    // Register a heuristic
    void registerHeuristic(const std::string& name, std::unique_ptr<HeuristicBase> heuristic) {
        heuristics_[name] = std::move(heuristic);
    }
    
    // Set the active heuristic (only one can be active at a time)
    void setActiveHeuristic(const std::string& name) {
        if (name.empty() || name == "none") {
            active_heuristic_ = "";
        } else if (heuristics_.find(name) != heuristics_.end()) {
            active_heuristic_ = name;
        }
    }
    
    // Get the currently active heuristic
    std::string getActiveHeuristic() const {
        return active_heuristic_;
    }
    
    // Check if a heuristic is active
    bool isActive(const std::string& name) const {
        return active_heuristic_ == name;
    }
    
    // Get list of all registered heuristics
    std::vector<std::string> getAvailableHeuristics() const {
        std::vector<std::string> names;
        for (const auto& [name, _] : heuristics_) {
            names.push_back(name);
        }
        return names;
    }
    

    
    // Apply the active heuristic (if any)
    HeuristicResult applyEnabledHeuristics(
        const Point& query,
        const std::vector<QueryResultPair>& matching_queries,
        const std::vector<int>& initial_candidates,
        int k,
        std::function<float(const Point&, const Point&)> distance_func,
        DistanceTracker& tracker
    ) {
        HeuristicResult result;
        result.candidates = initial_candidates;
        result.distance_computations = 0;
        
        // If no heuristic is active, return initial candidates
        if (active_heuristic_.empty()) {
            return result;
        }
        
        // Find and apply the active heuristic
        auto it = heuristics_.find(active_heuristic_);
        if (it != heuristics_.end()) {
            auto& heuristic = it->second;
            
            // Check if heuristic is applicable
            if (heuristic->isApplicable(matching_queries, initial_candidates)) {
                // Apply heuristic
                result = heuristic->apply(
                    query,
                    matching_queries,
                    initial_candidates,
                    k,
                    distance_func,
                    tracker
                );
            }
        }
        
        return result;
    }
    
    // Get description of a specific heuristic
    std::string getHeuristicDescription(const std::string& name) const {
        auto it = heuristics_.find(name);
        if (it != heuristics_.end()) {
            return it->second->getDescription();
        }
        return "Heuristic not found";
    }
    
    // Get a heuristic by name (for configuration)
    HeuristicBase& getHeuristic(const std::string& name) {
        auto it = heuristics_.find(name);
        if (it == heuristics_.end()) {
            throw std::runtime_error("Heuristic not found: " + name);
        }
        return *it->second;
    }
    
    // Print summary of all heuristics
    void printSummary() const {
        std::cout << "=== Available Heuristics ===" << std::endl;
        std::cout << "Active heuristic: " << (active_heuristic_.empty() ? "none" : active_heuristic_) << std::endl;
        std::cout << std::endl;
        
        for (const auto& [name, heuristic] : heuristics_) {
            bool is_active = (name == active_heuristic_);
            std::cout << "- " << name << " [" << (is_active ? "ACTIVE" : "INACTIVE") << "]" << std::endl;
            std::cout << "  " << heuristic->getDescription() << std::endl;
            
            auto params = heuristic->getParameters();
            if (!params.empty()) {
                std::cout << "  Parameters:" << std::endl;
                for (const auto& [param_name, param_value] : params) {
                    std::cout << "    " << param_name << " = " << param_value << std::endl;
                }
            }
            std::cout << std::endl;
        }
    }
    
private:
    std::unordered_map<std::string, std::unique_ptr<HeuristicBase>> heuristics_;
    std::string active_heuristic_;  // Only one heuristic can be active at a time
}; 