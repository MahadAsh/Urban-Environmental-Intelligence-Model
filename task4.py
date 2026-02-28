import pandas as pd
import duckdb
import matplotlib.pyplot as plt
import seaborn as sns

def run_task4():
    print("🔌 Loading real data...")
    # We pull NO2 this time alongside PM2.5 and Zone
    print("🔌 Loading and CLEANING real data...")
    query = """
        SELECT location, pm25, no2, Zone 
        FROM read_csv_auto('openaq_2025_data.csv', quote='"')
        WHERE pm25 >= 0 AND no2 >= 0
    """
    df = duckdb.sql(query).df()

    # Group by location to get the average pollution and NO2 for each sensor
    print("🧮 Calculating true averages for each location...")
    avg_df = df.groupby(['location', 'Zone'])[['pm25', 'no2']].mean().reset_index()

    # Drop any locations where the NO2 sensor was broken/missing to ensure pure data
    avg_df = avg_df.dropna(subset=['no2', 'pm25'])

    print("📊 Generating Small Multiples Plot using NO2 Proxy...")
    
    # We explicitly choose a Sequential color scale ('Reds') for visual integrity
    sns.set_theme(style="whitegrid")
    
    # Small Multiples: One plot per 'Zone' (Region), mapping Density Proxy (NO2) vs Pollution (PM2.5)
    g = sns.relplot(
        data=avg_df, 
        x="no2",          # REAL DATA: Proxy for Population Density
        y="pm25",         # REAL DATA: Pollution
        col="Zone",       
        hue="pm25",       
        # 🌟 THE "HIGH-VISIBILITY" FIX: Use 'coolwarm' Diverging scale
        palette="coolwarm",   
        size="pm25",
        sizes=(50, 250),
        alpha=0.8,
        height=5.5, 
        aspect=1.2
    )

    # Maximize Data-Ink Ratio
    g.set_axis_labels("NO2 Concentration (Proxy for Population/Traffic Density)", "Average PM2.5 (μg/m³)")
    g.set_titles("Region Profile: {col_name} Zones", weight='bold')
    g.fig.suptitle("Visual Integrity Audit: Pollution vs. Density Proxy (NO2)", y=1.05, fontsize=16, weight='bold')

    plt.savefig("task4_small_multiples_real_data.png", dpi=300, bbox_inches='tight')
    print("✅ Master Visualization saved as 'task4_small_multiples_real_data.png'")

if __name__ == "__main__":
    run_task4()