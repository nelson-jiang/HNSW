
import matplotlib.pyplot as plt
import numpy as np

# Data: match_count -> number of queries with AT LEAST that many matches
data = {0: 1000, 1: 447, 2: 296, 3: 224, 4: 184, 5: 156, 6: 114, 7: 98, 8: 81, 9: 75, 10: 66, 11: 54, 12: 43, 13: 40, 14: 35, 15: 28, 17: 27, 19: 21, 20: 14, 22: 10, 35: 7}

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
