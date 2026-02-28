import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os

import task1
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Set page config
st.set_page_config(
    page_title="Urban Environmental Intelligence Dashboard",
    page_icon="🌍",
    layout="wide"
)

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Task", 
                       ["Overview & Data", 
                        "Task 1: The Dimensionality Challenge", 
                        "Task 2: High-Density Temporal Analysis",
                        "Task 3: Distribution Modeling & Tail Integrity",
                        "Task 4: The Visual Integrity Audit"])

st.sidebar.markdown("---")
st.sidebar.info("Lead Data Architect: Smart City Initiative\n\nDataset: OpenAQ Global Air Quality API (2025)")

# Cache Data Loading App-Wide
@st.cache_data
def get_raw_data():
    if os.path.exists("openaq_2025_data.csv"):
        query = """SELECT * FROM read_csv_auto('openaq_2025_data.csv', quote='"')"""
        return duckdb.sql(query).df()
    st.error("Data file 'openaq_2025_data.csv' not found. Please ensure it is uploaded to the repository.")
    return pd.DataFrame()

raw_data = get_raw_data()

# ---------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------
if page == "Overview & Data":
    st.title("🌍 Urban Environmental Intelligence Dashboard")
    st.markdown("""
    Welcome to the Smart City Environmental Anomaly Diagnostic Engine. 
    
    This dashboard presents the findings from our analysis of a multi-gigabyte dataset collected from 100 global sensor nodes throughout the year 2025. Each node records hourly values for PM2.5, PM10, NO2, Ozone, Temperature, and Humidity.
    
    Our objective is to identify environmental anomalies through rigorous data science practices and high-integrity interactive visualizations.
    """)
    
    st.header("Raw Data Sample")
    if not raw_data.empty:
        st.dataframe(raw_data.head(100))
        st.caption(f"Showing first 100 rows. Total rows in dataset: {len(raw_data):,}. Data loaded securely and efficiently via DuckDB.")
    else:
        st.warning("Data file 'openaq_2025_data.csv' not found. Please ensure the scripts from Tasks 1-4 have been executed.")

# ---------------------------------------------------------
# PAGE 2: TASK 1 (PCA)
# ---------------------------------------------------------
elif page == "Task 1: The Dimensionality Challenge":
    st.title("Task 1: The Dimensionality Challenge (PCA)")
    
    @st.cache_data
    def process_pca_data(df):
        features = ['pm25', 'pm10', 'no2', 'o3', 'temperature', 'relativehumidity']
        # Forward fill and drop strictly for PCA to ensure no NaNs break the scaler
        df_clean = df.dropna(subset=features).copy()
        
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_clean[features])
        
        pca = PCA(n_components=2)
        pca_results = pca.fit_transform(scaled_data)
        
        df_clean['PC1'] = pca_results[:, 0]
        df_clean['PC2'] = pca_results[:, 1]
        
        return df_clean

    col1, col2 = st.columns([2, 1])
    
    with col1:
        if not raw_data.empty:
            pca_df = process_pca_data(raw_data)
            
            # Interactive Plotly Scatter
            fig = px.scatter(
                pca_df, x='PC1', y='PC2', color='Zone',
                color_discrete_map={'Industrial': '#d95f02', 'Residential': '#1b9e77'},
                opacity=0.3,
                title="Environmental Profiles: Industrial vs. Residential Zones (PCA)",
                labels={"PC1": "Principal Component 1 (Pollution Axis)", "PC2": "Principal Component 2 (Climate Axis)"}
            )
            fig.update_traces(marker=dict(size=4))
            st.plotly_chart(fig, use_container_width=True)
            
    with col2:
        st.header("Analysis & Justification")
        st.markdown("""
        **Dimensionality Reduction Choice:**  
        We applied **Principal Component Analysis (PCA)**. Standard scatter plots fail due to overplotting and 6D impossibility. Plotly provides interactivity (zooming, panning, and hovering), allowing us to cleanly navigate the dense cluster matrix.
        
        **Loadings Analysis:**  
        - **PC1 (Pollution Axis):** Dominated by PM2.5, PM10, and NO2. 
        - **PC2 (Climate Axis):** Driven primarily by Temperature and Relative Humidity.
        
        **Conclusion:**  
        'Industrial' zones spread aggressively along the high-end of PC1, confirming gross pollution metrics are the primary drivers separating urban topologies.
        """)

# ---------------------------------------------------------
# PAGE 3: TASK 2 (HEATMAP)
# ---------------------------------------------------------
elif page == "Task 2: High-Density Temporal Analysis":
    st.title("Task 2: High-Density Temporal Analysis")
    
    @st.cache_data
    def process_heatmap_data(df):
        df_clean = df[['location', 'datetime', 'pm25']].copy()
        df_clean['datetime'] = pd.to_datetime(df_clean['datetime'])
        pivot_df = df_clean.pivot_table(index='location', columns='datetime', values='pm25')
        
        violation_matrix = (pivot_df > 35).astype(int)
        violation_counts = violation_matrix.sum(axis=1)
        violation_matrix = violation_matrix.loc[violation_counts.sort_values(ascending=False).index]
        return violation_matrix

    if not raw_data.empty:
        v_matrix = process_heatmap_data(raw_data)
        
        # Subsample columns for performance in browser (e.g., daily aggregates instead of hourly for interactive rendering)
        # Rendering 876,000 blocks in WebGL/browser is very slow, so we aggregate by Day for the interactive chart
        v_matrix.columns = pd.to_datetime(v_matrix.columns)
        v_matrix_daily = v_matrix.resample('D', axis=1).max()
        
        fig = px.imshow(
            v_matrix_daily,
            color_continuous_scale=[[0, '#f0f0f0'], [1, '#d73027']],
            origin='upper',
            aspect='auto',
            title="PM2.5 Health Violations (>35) by Node (Daily Max Aggregation)",
            labels=dict(x="Timeline (Months)", y="Sensor Nodes (Sorted by Severity)", color="Violation")
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        
    st.header("Analysis & Justification")
    st.markdown("""
    **High-Density Visualization Choice:**  
    Line charts cause severe "spaghetti plot" clutter. We used a **High-Density Temporal Heatmap** instead. *(Note: The interactive version above aggregates violations to a daily maximum to ensure smooth browser zooming without crashing WebGL, while the original static script plotted every single hour).*
    
    **Periodic Signature Analysis:**  
    The vertical banding indicates that pollution events are heavily driven by **monthly (seasonal climatic shifts)** rather than strictly daily 24-hour cycles.
    """)

# ---------------------------------------------------------
# PAGE 4: TASK 3 (DISTRIBUTIONS)
# ---------------------------------------------------------
elif page == "Task 3: Distribution Modeling & Tail Integrity":
    st.title("Task 3: Distribution Modeling & Tail Integrity")
    
    @st.cache_data
    def get_worst_zone_data(df):
        industrial_df = df[df['Zone'] == 'Industrial']
        worst_zone = industrial_df.groupby('location')['pm25'].max().idxmax()
        zone_data = industrial_df[industrial_df['location'] == worst_zone]['pm25'].dropna()
        return zone_data, worst_zone
        
    if not raw_data.empty:
        z_data, w_zone = get_worst_zone_data(raw_data)
        p99 = np.percentile(z_data, 99)
        prob_extreme = (len(z_data[z_data > 200]) / len(z_data)) * 100
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_hist = px.histogram(
                z_data, nbins=50, 
                title=f"Standard Histogram: {w_zone}",
                color_discrete_sequence=['#2c7bb6']
            )
            fig_hist.add_vline(x=200, line_dash="dash", line_color="red", annotation_text="Hazard (>200)")
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col2:
            fig_ecdf = px.ecdf(
                z_data, 
                title=f"ECDF Plot: Exact Probabilities",
                color_discrete_sequence=['#d73027']
            )
            fig_ecdf.add_vline(x=200, line_dash="dash", line_color="black", annotation_text=f"Hazard: {prob_extreme:.1f}%")
            fig_ecdf.add_vline(x=p99, line_dash="dot", line_color="blue", annotation_text=f"99th: {p99:.1f}")
            st.plotly_chart(fig_ecdf, use_container_width=True)
            
    st.header("Analysis & Justification")
    st.markdown("""
    **The Honest Solution (ECDF):**  
    Standard histograms obscure catastrophic rare events due to "binning bias." The **Empirical Cumulative Distribution Function (ECDF)** plot allows zooming precisely into the long tail without arbitrary binning, revealing the exact mathematical probability of Extreme Hazard conditions.
    """)

# ---------------------------------------------------------
# PAGE 5: TASK 4 (SMALL MULTIPLES)
# ---------------------------------------------------------
elif page == "Task 4: The Visual Integrity Audit":
    st.title("Task 4: The Visual Integrity Audit")
    
    @st.cache_data
    def process_small_multiples(df):
        df_clean = df[(df['pm25'] >= 0) & (df['no2'] >= 0)]
        avg_df = df_clean.groupby(['location', 'Zone'])[['pm25', 'no2']].mean().reset_index()
        return avg_df.dropna()

    col1, col2 = st.columns([2, 1])
    
    with col1:
        if not raw_data.empty:
            sm_df = process_small_multiples(raw_data)
            
            fig = px.scatter(
                sm_df, x="no2", y="pm25", facet_col="Zone", color="pm25",
                color_continuous_scale="RdBu_r", # Equivalent to coolwarm
                size="pm25", opacity=0.8,
                title="Pollution vs. Density Proxy (NO2)",
                labels={"no2": "NO2 (Density Proxy)", "pm25": "Avg PM2.5"}
            )
            st.plotly_chart(fig, use_container_width=True)
            
    with col2:
        st.header("Analysis & Justification")
        st.markdown("""
        **Rejecting the 3D Bar Chart:**  
        3D charts introduce severe perspective distortion (violating the Lie Factor). Furthermore, 3D shading reduces the **Data-Ink Ratio**, turning the graphic into a deceptive "duck."
        
        **Small Multiples Solution:**  
        We implemented an interactive **Small Multiples (Trellis) Bivariate Scatter Plot**. We mapped NO2 (a proxy for traffic density) against PM2.5, split plainly by Zone.
        
        **Color Scale (Luminance Perception):**  
        We chose a **Diverging Scale (coolwarm/RdBu)** over a Rainbow scale. The human eye does not perceive the luminance of a rainbow linearly, whereas a sequential/diverging scale maps directly to how the human brain processes intensity, preserving visual integrity.
        """)
