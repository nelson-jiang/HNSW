
import matplotlib.pyplot as plt
import numpy as np

# Data
x_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 35]
y_values = [6567, 1476, 630, 373, 256, 156, 116, 90, 70, 54, 40, 30, 27, 21, 16, 13, 12, 8, 7, 5, 4, 3, 2]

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

plt.suptitle('GIST1M Cache Ground Layer Entry Distribution\n(First 10K Learning Vectors)', fontsize=18)
plt.tight_layout(rect=[0, 0.2, 1, 0.96])
plt.savefig('ground_entry_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

print("Ground layer entry distribution plot saved to ground_entry_distribution.png")
