
import matplotlib.pyplot as plt
import numpy as np

# Data: match_count -> number of queries with AT LEAST that many matches
data = {0: 1000, 1: 957, 2: 900, 3: 864, 4: 826, 5: 802, 6: 779, 7: 753, 8: 722, 9: 700, 10: 680, 11: 668, 12: 649, 13: 640, 14: 626, 15: 610, 16: 593, 17: 578, 18: 566, 19: 553, 20: 541, 21: 529, 22: 518, 23: 509, 24: 502, 25: 496, 26: 491, 27: 484, 28: 475, 29: 467, 30: 456, 31: 450, 32: 444, 33: 435, 34: 429, 35: 425, 36: 418, 37: 413, 38: 408, 39: 404, 40: 401, 41: 394, 42: 390, 43: 381, 44: 376, 45: 373, 46: 364, 47: 362, 48: 357, 49: 356, 50: 352, 51: 348, 52: 345, 53: 341, 54: 340, 55: 339, 56: 338, 57: 334, 58: 329, 59: 325, 60: 323, 61: 322, 63: 320, 64: 317, 65: 314, 67: 309, 68: 308, 69: 304, 70: 301, 71: 296, 72: 294, 73: 290, 74: 288, 75: 284, 76: 281, 77: 278, 79: 276, 80: 272, 81: 267, 82: 260, 83: 258, 84: 255, 86: 251, 87: 249, 88: 247, 89: 245, 90: 244, 91: 242, 93: 241, 94: 240, 95: 237, 96: 235, 97: 234, 98: 233, 102: 232, 104: 231, 105: 230, 106: 228, 107: 227, 110: 226, 111: 225, 113: 224, 114: 222, 118: 221, 120: 220, 121: 217, 123: 216, 125: 214, 128: 212, 129: 210, 130: 207, 132: 203, 134: 202, 135: 201, 137: 200, 138: 199, 145: 197, 147: 196, 148: 191, 150: 190, 154: 188, 155: 186, 158: 181, 159: 178, 160: 176, 161: 175, 162: 173, 163: 170, 164: 169, 166: 168, 168: 167, 169: 166, 170: 165, 174: 163, 176: 162, 177: 161, 178: 160, 182: 159, 185: 157, 187: 156, 188: 155, 191: 154, 196: 152, 199: 151, 201: 150, 204: 148, 205: 147, 207: 145, 211: 144, 214: 142, 217: 141, 220: 139, 225: 135, 227: 134, 230: 133, 231: 131, 234: 130, 236: 128, 241: 127, 244: 126, 246: 125, 247: 123, 249: 122, 250: 121, 257: 120, 258: 119, 260: 118, 261: 117, 262: 113, 274: 112, 282: 111, 286: 110, 291: 108, 296: 105, 297: 103, 299: 100, 301: 96, 303: 95, 328: 93, 329: 92, 330: 90, 333: 89, 340: 88, 344: 84, 350: 83, 358: 81, 364: 78, 366: 76, 367: 74, 369: 73, 380: 71, 381: 70, 392: 69, 399: 66, 400: 64, 401: 63, 405: 61, 412: 60, 414: 59, 421: 58, 430: 56, 437: 55, 450: 54, 455: 53, 466: 51, 486: 50, 494: 48, 497: 47, 504: 46, 509: 45, 526: 44, 527: 42, 530: 40, 541: 38, 585: 37, 611: 36, 647: 35, 653: 33, 682: 31, 688: 30, 697: 27, 775: 26, 873: 24, 915: 22, 1036: 19, 1137: 14, 1160: 11, 1237: 7, 1351: 4}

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
