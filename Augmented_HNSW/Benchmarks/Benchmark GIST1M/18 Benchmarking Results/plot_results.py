import matplotlib.pyplot as plt
import numpy as np

# no_cache_baseline
no_cache_baseline_dist_comps = [7212.387207, 10466.306641, 13162.472656, 15808.351562, 30448.294922]
no_cache_baseline_recalls = [0.878301, 0.910501, 0.932101, 0.947301, 0.974301]

# cache_ti_knn
cache_ti_knn_dist_comps = [2250.395020, 2871.148926, 3384.875977, 3891.658936, 6702.215820]
cache_ti_knn_recalls = [0.178400, 0.184400, 0.187600, 0.190300, 0.194100]

# cache_ti_beam
cache_ti_beam_dist_comps = [2250.523926, 2871.025879, 3385.084961, 3891.688965, 6702.195801]
cache_ti_beam_recalls = [0.178400, 0.184400, 0.187600, 0.190300, 0.194100]

# cache_overlap_knn
cache_overlap_knn_dist_comps = [2231.794922, 2852.387939, 3366.413086, 3872.970947, 6683.488770]
cache_overlap_knn_recalls = [0.178400, 0.184400, 0.187600, 0.190300, 0.194100]

# cache_overlap_beam
cache_overlap_beam_dist_comps = [2231.648926, 2852.647949, 3366.305908, 3872.965088, 6683.464844]
cache_overlap_beam_recalls = [0.178400, 0.184400, 0.187600, 0.190300, 0.194100]

plt.figure(figsize=(10, 6))

config_labels = {
    'no_cache_baseline': 'Baseline (No Cache)',
    'cache_ti_knn': 'Cache + Triangle Inequality + Simple k-NN',
    'cache_ti_beam': 'Cache + Triangle Inequality + Beam Search',
    'cache_overlap_knn': 'Cache + Overlap + Simple k-NN',
    'cache_overlap_beam': 'Cache + Overlap + Beam Search'
}

plt.plot(no_cache_baseline_dist_comps, no_cache_baseline_recalls, 'o-', label='Baseline (No Cache)', color='black', markersize=8, linewidth=2)
plt.plot(cache_ti_knn_dist_comps, cache_ti_knn_recalls, 's-', label='Cache + Triangle Inequality + Simple k-NN', color='blue', markersize=8, linewidth=2)
plt.plot(cache_ti_beam_dist_comps, cache_ti_beam_recalls, '^-', label='Cache + Triangle Inequality + Beam Search', color='red', markersize=8, linewidth=2)
plt.plot(cache_overlap_knn_dist_comps, cache_overlap_knn_recalls, 'd-', label='Cache + Overlap + Simple k-NN', color='green', markersize=8, linewidth=2)
plt.plot(cache_overlap_beam_dist_comps, cache_overlap_beam_recalls, '*-', label='Cache + Overlap + Beam Search', color='purple', markersize=8, linewidth=2)

plt.xlabel('Average Distance Computations', fontsize=14)
plt.ylabel('Recall@10', fontsize=14)
plt.title('GIST1M: Recall@10 vs Distance Computations\n(5 Configurations, 10K Learning Vectors)', fontsize=16)
plt.legend(fontsize=12, loc='lower right')
plt.grid(True, alpha=0.3)
plt.xlim(left=0)
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig('recall_vs_distance_computations.png', dpi=300, bbox_inches='tight')
plt.close()

print('Recall vs Distance Computations plot saved to recall_vs_distance_computations.png')
