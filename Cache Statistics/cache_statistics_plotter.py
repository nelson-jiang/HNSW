import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


df = pd.read_csv('cache_statistics.csv', skipinitialspace=True) # read the csv file

plt.figure(figsize=(12,8)) # create the figure and axis 


# create the bar plot
bars = plt.bar(df['at_least_training_points_count'],
               df['num_gleps'],
               width=0.8,
               color='steelblue',
               edgecolor='black',
               linewidth=1.2,
               alpha=0.8
               )


# add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height, f'{int(height)}', ha='center', va='bottom',fontsize=9)



# set labels and title
plt.xlabel('Number of Training Points per GLEP (at least)', fontsize=14, fontweight='bold')
plt.ylabel('Number of GLEPs', fontsize=14, fontweight='bold')
plt.title('Cache Statistics: Distribution of Training Points per Ground Layer Entry Point (GLEP)\nCumulative "At Least" Distribution', fontsize=16, fontweight='bold')

plt.ylim(bottom=0) # set y-axis to start from 0

plt.xticks(rotation=45, ha='right')





plt.grid(True, axis='y', alpha=0.3, linestyle='--')

plt.tight_layout() # tight layout to prevent label cutoff

plt.savefig('cache_statistics_plot.png', dpi=300, bbox_inches='tight') # save the plot

plt.show() # show the plot

