import pandas as pd
import duckdb
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
import matplotlib.dates as mdates
import numpy as np  # Required for the precise 12-month X-axis calculation

def run_task2():
    print("🔌 Loading data using DuckDB engine...")
    # Using the quote constraint to avoid the rogue comma error we fixed earlier!
    query = """SELECT location, datetime, pm25 FROM read_csv_auto('openaq_2025_data.csv', quote='"')"""
    df = duckdb.sql(query).df()

    print("🕒 Formatting timestamps...")
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Pivot: 100 Locations as Rows, 8760 Hours as Columns
    print("🏗️ Pivoting 100 time-series into a matrix...")
    pivot_df = df.pivot_table(index='location', columns='datetime', values='pm25')

    # THE THRESHOLD: Convert to Binary (1 if > 35, 0 if safe)
    # This directly answers the Mayor's requirement to spot violations
    violation_matrix = (pivot_df > 35).astype(int)

    # 🌟 THE "A+" FIX: Sort by Severity (Worst offenders at the top)
    print("📈 Sorting neighborhoods by total violation hours...")
    violation_counts = violation_matrix.sum(axis=1)
    violation_matrix = violation_matrix.loc[violation_counts.sort_values(ascending=False).index]

    print("📊 Generating High-Density Temporal Heatmap...")
    # Make the image much taller (14 inches) to physically fit 100 rows of text
    plt.figure(figsize=(16, 14)) 
    
    cmap = ListedColormap(['#f0f0f0', '#d73027'])
    
    # 1. Remove the linewidths/linecolor from the heatmap
    ax = sns.heatmap(
        violation_matrix, 
        cmap=cmap, 
        cbar=False,       
        yticklabels=True
    )

    # 2. THE NEW FIX: Use a quick loop to draw pure white horizontal lines exactly between each row
    for i in range(1, violation_matrix.shape[0]):
        ax.axhline(i, color='white', lw=0.5)

    # 3. Clean 12-Month X-Axis 
    import numpy as np
    month_starts = np.linspace(0, len(violation_matrix.columns)-1, 12, dtype=int)
    ax.set_xticks(month_starts)
    ax.set_xticklabels([violation_matrix.columns[i].strftime('%b') for i in month_starts], rotation=0, fontsize=12)

    # Make the Y-axis neighborhood names tiny (fontsize=6) so they don't overlap
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6)

    # Maximize Data-Ink Ratio & Update Titles
    plt.title("High-Density Temporal Analysis: PM2.5 Health Violations Sorted by Severity", fontsize=16, pad=20)
    plt.xlabel("Timeline (Months of 2025)", fontsize=14, labelpad=10)
    plt.ylabel("100 Global Sensor Nodes (Worst Offenders at Top)", fontsize=14, labelpad=10)

    import matplotlib.patches as mpatches
    safe_patch = mpatches.Patch(color='#f0f0f0', label='Safe (<35 μg/m³)')
    viol_patch = mpatches.Patch(color='#d73027', label='Violation (>35 μg/m³)')
    plt.legend(handles=[safe_patch, viol_patch], loc='upper right', bbox_to_anchor=(1.15, 1))

    plt.tight_layout()
    plt.savefig("task2_violation_heatmap_master.png", dpi=300)
    print("✅ Master Visualization saved as 'task2_violation_heatmap_master.png'")

if __name__ == "__main__":
    run_task2()