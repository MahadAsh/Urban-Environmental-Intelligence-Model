import pandas as pd
import duckdb
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def run_task3():
    print("🔌 Loading data...")
    query = """SELECT location, datetime, pm25, Zone FROM read_csv_auto('openaq_2025_data.csv', quote='"')"""
    df = duckdb.sql(query).df()

    # 1. Select the worst Industrial Zone for the best tail analysis
    industrial_df = df[df['Zone'] == 'Industrial']
    worst_zone = industrial_df.groupby('location')['pm25'].max().idxmax()
    print(f"🏭 Selected Industrial Zone with the most extreme events: {worst_zone}")
    
    zone_data = industrial_df[industrial_df['location'] == worst_zone]['pm25'].dropna()

    # 2. The Math: 99th Percentile and Extreme Hazard Probability
    p99 = np.percentile(zone_data, 99)
    extreme_events = len(zone_data[zone_data > 200])
    total_events = len(zone_data)
    prob_extreme = (extreme_events / total_events) * 100

    print(f"\n📊 --- STATISTICAL ANALYSIS ---")
    print(f"   99th Percentile PM2.5: {p99:.2f} μg/m³")
    print(f"   Extreme Hazard (>200) Occurrences: {extreme_events} hours")
    print(f"   Probability of Extreme Hazard: {prob_extreme:.2f}%")

    # 3. The Visualization: Peaks vs. Tails (Executive Dashboard Style)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.set_style("whitegrid")

    # PLOT 1: Optimized for Peaks (Standard Histogram + KDE)
    sns.histplot(zone_data, bins=50, kde=True, ax=axes[0], color='#2c7bb6', edgecolor='white')
    axes[0].set_title("Standard Histogram (Hides extreme events)", fontsize=14, pad=15)
    axes[0].set_xlabel("PM2.5 Concentration (μg/m³)", fontsize=12)
    axes[0].set_ylabel("Frequency (Hours)", fontsize=12)
    
    # 🌟 UPGRADE 1: Shade the "Danger Zone" in red
    axes[0].axvspan(200, zone_data.max(), color='#d73027', alpha=0.15, label='Extreme Hazard Zone (>200)')
    axes[0].axvline(p99, color='#d73027', linestyle='--', label=f'99th %tile ({p99:.1f})')
    axes[0].legend()

    # PLOT 2: Optimized for Tails (ECDF Plot)
    sns.ecdfplot(zone_data, ax=axes[1], color='#d73027', linewidth=3)
    axes[1].set_title("ECDF Plot (Reveals exact probability of extreme events)", fontsize=14, pad=15)
    axes[1].set_xlabel("PM2.5 Concentration (μg/m³)", fontsize=12)
    axes[1].set_ylabel("Percentage of the Year", fontsize=12)
    
    # 🌟 UPGRADE 2: Convert complex probability decimals to simple Percentages (0% - 100%)
    import matplotlib.ticker as mtick
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    # 🌟 UPGRADE 3: Shade the danger zone here as well
    axes[1].axvspan(200, zone_data.max(), color='#d73027', alpha=0.15)
    
    # Draw crosshairs
    axes[1].axhline(0.99, color='gray', linestyle=':', alpha=0.7)
    axes[1].axvline(p99, color='#2c7bb6', linestyle='--', label=f'99th %tile ({p99:.1f})')
    axes[1].axvline(200, color='black', linestyle='-.', label='Hazard Threshold (>200)')
    
    # 🌟 UPGRADE 4: Print the final answer directly on the graph!
    axes[1].text(250, 0.4, f"WARNING:\n{prob_extreme:.1f}% of all hours\nare inside the\nExtreme Hazard Zone!", 
                 fontsize=13, color='darkred', weight='bold', 
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='darkred', boxstyle='round,pad=0.5'))

    axes[1].legend(loc='lower right')

    plt.suptitle(f"Distribution Modeling & Tail Integrity: {worst_zone}", fontsize=16, y=1.05, weight='bold')
    plt.tight_layout()
    plt.savefig("task3_distribution_tails_executive.png", dpi=300, bbox_inches='tight')
    print("\n✅ Executive Visualization saved as 'task3_distribution_tails_executive.png'")

if __name__ == "__main__":
    run_task3()