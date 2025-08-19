
import matplotlib.pyplot as plt
import numpy as np

# Data
x_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 191, 193, 194, 195, 196, 199, 200, 201, 202, 204, 205, 206, 207, 208, 211, 212, 213, 214, 215, 216, 217, 220, 222, 223, 225, 226, 227, 230, 231, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 246, 247, 249, 250, 251, 252, 257, 258, 259, 260, 261, 262, 266, 267, 270, 273, 274, 275, 276, 282, 284, 286, 291, 295, 296, 297, 299, 301, 303, 306, 307, 309, 311, 312, 313, 314, 318, 319, 326, 328, 329, 330, 333, 340, 344, 347, 350, 357, 358, 364, 366, 367, 369, 374, 376, 380, 381, 392, 397, 399, 400, 401, 405, 410, 412, 414, 421, 425, 430, 432, 437, 438, 450, 455, 465, 466, 486, 494, 497, 504, 509, 511, 526, 527, 530, 541, 568, 585, 588, 605, 611, 628, 631, 647, 653, 669, 682, 688, 697, 774, 775, 873, 915, 1036, 1137, 1160, 1237, 1351]
y_values = [66070, 41689, 30648, 24022, 19858, 16740, 14421, 12649, 11281, 10128, 9212, 8419, 7696, 7090, 6536, 6080, 5685, 5336, 5016, 4726, 4463, 4222, 3976, 3771, 3597, 3439, 3294, 3166, 3029, 2887, 2792, 2698, 2603, 2491, 2410, 2321, 2250, 2182, 2121, 2058, 1988, 1932, 1860, 1797, 1746, 1683, 1638, 1590, 1544, 1498, 1454, 1419, 1374, 1345, 1308, 1283, 1251, 1222, 1196, 1168, 1140, 1112, 1095, 1064, 1038, 1011, 986, 968, 942, 916, 897, 878, 860, 847, 827, 809, 793, 777, 768, 749, 735, 715, 698, 688, 676, 671, 665, 657, 644, 633, 625, 620, 618, 613, 602, 594, 588, 579, 568, 551, 545, 537, 531, 527, 515, 511, 508, 505, 500, 495, 488, 482, 473, 467, 463, 456, 453, 451, 447, 438, 431, 424, 420, 415, 412, 404, 402, 399, 393, 389, 384, 381, 376, 370, 365, 360, 359, 356, 352, 346, 345, 343, 341, 337, 336, 332, 329, 326, 324, 323, 319, 316, 314, 310, 302, 301, 294, 291, 289, 286, 282, 279, 274, 271, 265, 263, 261, 256, 252, 251, 250, 248, 245, 241, 240, 238, 235, 231, 229, 226, 223, 222, 221, 219, 215, 214, 212, 211, 209, 208, 207, 206, 204, 202, 200, 197, 195, 193, 190, 187, 184, 183, 180, 179, 178, 176, 175, 173, 171, 169, 168, 167, 165, 164, 162, 161, 160, 157, 155, 154, 152, 150, 149, 148, 147, 146, 144, 143, 141, 140, 139, 137, 135, 134, 132, 130, 129, 128, 127, 125, 124, 123, 121, 120, 118, 117, 114, 112, 111, 110, 107, 106, 102, 100, 96, 94, 93, 92, 91, 90, 89, 88, 86, 85, 84, 82, 81, 79, 78, 77, 76, 74, 73, 72, 71, 70, 68, 67, 66, 65, 64, 63, 62, 60, 58, 56, 55, 54, 53, 52, 51, 50, 49, 48, 46, 45, 44, 42, 40, 39, 37, 36, 35, 34, 33, 32, 31, 30, 28, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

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
