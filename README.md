# Urban Environmental Intelligence Dashboard

## Overview
This repository contains the full solution for the **Urban Environmental Intelligence Challenge (Data Science Assignment 2)**. The project analyzes a multi-gigabyte dataset containing hourly air quality metrics (PM2.5, PM10, NO2, Ozone, Temperature, Humidity) taken from 100 global sensor nodes throughout the year 2025 using the OpenAQ v3 API. 

The project pipeline implements rigorous data science practices, strict enforcement of the Data-Ink Ratio, and interactive visualizations to identify environmental anomalies and their causes.

## Features
- **Task 1: Dimensionality Reduction (PCA)**
  - StandardScaler and Principal Component Analysis to map 6D environmental data into a 2D cluster plot distinguishing Industrial vs. Residential zones.
- **Task 2: High-Density Temporal Analysis**
  - An interactive timeline heatmap capturing over 876,000 data points to determine peak PM2.5 > 35 µg/m³ violations and their periodic climatic signatures.
- **Task 3: Distribution Modeling & Tail Integrity**
  - ECDF plots exposing the honest probability of "Extreme Hazard" events (>200 µg/m³) vs. standard histograms.
- **Task 4: The Visual Integrity Audit**
  - Rejection of distorted 3D representations in favor of interactive Bivariate Small Multiples using scientifically accurate, luminance-safe diverging color scales.

## Technologies Used
- **Data Engineering:** `duckdb`, `pandas`, `requests` (OpenAQ API)
- **Data Science:** `scikit-learn` (PCA, Scaling), `numpy`
- **Dashboards & Visuals:** `streamlit`, `plotly`

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR-USERNAME/YOUR-REPOS-NAME.git
   cd YOUR-REPOS-NAME
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: .\venv\Scripts\activate
   ```

3. **Install the requirements:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit Dashboard:**
   ```bash
   streamlit run app.py
   ```

## Note on Dataset
The raw 31MB `openaq_2025_data.csv` is not included in this repository to adhere to best version-control practices. Upon first launch, the underlying `task1.py` script will automatically connect to the OpenAQ v3 API, paginate through the records, run necessary data-cleaning transformations, and cache the CSV locally for all future lightning-fast executions via DuckDB.
