import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('benchmark_results.csv', skipinitialspace=True) # read the csv file

plt.figure(figsize=(14,10)) # create figure and axis

config_styles = { # define colors are markers for each configuration
                  # this is a dictionary
    
    'baseline': {'color': 'black', 'marker': 'o', 'linestyle': '-', 'label': 'Baseline'},
    'cache + TRI + SIMPLE': {'color': 'red', 'marker': 's', 'linestyle': '--', 'label': 'Cache + TRI + Simple'},
    'cache + TRI + BEAM': {'color': 'blue', 'marker': '^', 'linestyle': '-', 'label': 'Cache + TRI + Beam'},
    'cache + OVERLAP + SIMPLE': {'color': 'green', 'marker': 'd', 'linestyle': '--', 'label': 'Cache + Overlap + Simple'},
    'cache + OVERLAP + BEAM': {'color': 'purple', 'marker': 'v', 'linestyle': '-', 'label': 'Cache + Overlap + Beam'}
}


# plot each configuration
for config_name, style in config_styles.items():

    config_data = df[df['config_name'] == config_name]

    # plot the line
    plt.plot(config_data['avg_total_dc'], config_data['avg_recall'],
             color = style['color'],
             marker=style['marker'],
             linestyle=style['linestyle'],
             label=style['label'],
             markersize=8,
             linewidth=2
            )

    
    



# set labels and title
plt.xlabel('Average Total Distance Computations', fontsize=14)
plt.ylabel('Average Recall@10', fontsize=14)
plt.title('Augmented HNSW Perfomance: Recall vs Distance Computations\n(GIST1M Dataset, 1000 Testing Queries)', fontsize=16)

# set axis limits with some padding
plt.xlim(0,11000)
plt.ylim(0,1.05)

plt.grid(True, alpha=0.3, linestyle='--') # add grid for better readability

plt.legend(loc='lower right', fontsize=11, framealpha=0.9) # add a legend



plt.tight_layout() # tight layout to prevent label cutoff

plt.savefig('benchmark_plot.png', dpi=300, bbox_inches='tight') # save the plot


plt.show() # show the plot








