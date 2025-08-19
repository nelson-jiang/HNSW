import matplotlib.pyplot as plt
import numpy as np

# no_cache_baseline
no_cache_baseline_dist_comps = [7212.387207, 10466.306641, 13162.472656, 15808.351562, 30448.294922]
no_cache_baseline_recalls = [0.878301, 0.910501, 0.932101, 0.947301, 0.974301]

# cache_ti_knn
cache_ti_knn_dist_comps = [6194.969238, 8921.936523, 11179.877930, 13396.143555, 25673.808594]
cache_ti_knn_recalls = [0.747700, 0.773601, 0.790200, 0.802701, 0.824000]

# cache_ti_beam
cache_ti_beam_dist_comps = [6194.969238, 8921.936523, 11179.877930, 13396.143555, 25673.808594]
cache_ti_beam_recalls = [0.747700, 0.773601, 0.790200, 0.802701, 0.824000]

# cache_overlap_knn
cache_overlap_knn_dist_comps = [6193.369141, 8920.336914, 11178.278320, 13394.543945, 25672.207031]
cache_overlap_knn_recalls = [0.747700, 0.773601, 0.790200, 0.802701, 0.824000]

# cache_overlap_beam
cache_overlap_beam_dist_comps = [6193.369141, 8920.336914, 11178.278320, 13394.543945, 25672.207031]
cache_overlap_beam_recalls = [0.747700, 0.773601, 0.790200, 0.802701, 0.824000]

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
plt.title('GIST1M: Recall@10 vs Distance Computations', fontsize=16)
plt.legend(fontsize=12, loc='lower right')
plt.grid(True, alpha=0.3)
plt.xlim(left=0)
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig('recall_vs_distance_computations.png', dpi=300, bbox_inches='tight')
plt.close()

print('Recall vs Distance Computations plot saved to recall_vs_distance_computations.png')
