# 🚆 Weathering The Delays

### Causal Analysis of Weather Effects on Israeli Railway Delays

> **Course:** 236003 — Introduction to Causal Inference  
> **Data Period:** January 2015 – February 2026  
> **Observations:** 20,841 station-month records across 66 stations

---

## 📌 Overview

Do weather conditions actually cause train delays in Israel? Common wisdom suggests that heat, rain, and storms wreak havoc on railway schedules — but does the data support these claims?

This project uses **Causal Forest** models (via [EconML](https://github.com/py-why/EconML)) and **DoWhy** estimators to move beyond simple correlations and estimate the *causal* effect of weather treatments on train delays and early departures across the Israeli railway network. We analyze heterogeneous treatment effects across 66 stations, 9 geographic regions, and multiple time periods — including COVID-19 and the October 7th War.

### Key Insight

> **Location and operational factors matter far more than weather.** The largest location-based effect (Jerusalem vs. Valley Route: 6.6 pp difference) dwarfs the largest weather effect (Precipitation ATE: +1.29 pp) by a factor of **4x**.

---

## 📊 Main Results

### Causal Forest: Average Treatment Effects

| Weather Treatment | Effect on Delays | Effect on Early Dep. | Direction |
|-------------------|:----------------:|:--------------------:|:---------:|
| 🌡️ High Temperature (> median) | **-0.46 pp** | +6.59 pp | Heat *reduces* delays overall |
| 🌧️ High Precipitation (> median of rainy days) | **+1.29 pp** | -4.63 pp | Rain causes delays |
| 💨 High Wind (> 75th pctl) | **+0.57 pp** | -1.78 pp | Moderate effect |
| ⛈️ Bad Weather (code ≥ 3) | **+1.21 pp** | -0.30 pp | Adverse weather causes delays |

<details>
<summary><b>🔍 Click to see detailed findings for all 12 headlines</b></summary>

#### Headline 1: "Heat Doesn't Derail Trains — It Actually Helps!"
The common assumption that heat causes delays is **wrong overall** (ATE = -0.46 pp), but **true for specific routes** like the Valley Route (+3.20 pp) and Beit Shemesh (+9.94 pp). The CATE ranges from -10.1 to +24.0, showing extreme heterogeneity.

#### Headline 2: "Valley Route — Israel's Most Weather-Vulnerable Rail Line"
The Valley Route (Beit Shean, Afula, Yokneam, Kfar Baruch) shows the strongest temperature sensitivity (+3.20 pp) and contradicts national trends for most weather treatments.

#### Headline 3: "COVID-19 Was the Best Thing for Train Punctuality"
Delays dropped from 8.46% (pre-COVID) to 3.41% during COVID-19 — a **5.05 pp improvement**. However, this likely reflects reduced train service rather than better operations.

#### Headline 4: "October 7 War Had Similar Effect to COVID on Delays"
War period delays (4.39%) were comparable to COVID (3.41%), both well below the pre-COVID baseline (8.46%).

#### Headline 5: "Kiryat Haim — Where 63% of Trains Leave EARLY"
Kiryat Haim has a 63.3% early departure rate (vs. 8.5% national average) — an operational anomaly unrelated to weather.

#### Headline 6: "Rain Really Does Cause Delays — But Only In Some Areas"
Precipitation causes delays overall (+1.29 pp), but the effect is concentrated: Valley Route (+3.12 pp) vs. Beer Sheva (-0.14 pp).

#### Headline 7: "Jerusalem — Israel's Most Reliable Rail Service"
Jerusalem achieves 97.1% on-time performance with minimal weather sensitivity (all effects < 1 pp).

#### Headline 8: "Haifa's Stations Have a Bad Weather Problem"
Haifa shows a 5.8x stronger bad weather effect (+7.01 pp on early departures) than the national average.

#### Headline 9: "Location Matters More Than Weather"
The Jerusalem-to-Valley Route gap (6.6 pp) is 4x larger than the strongest weather ATE.

#### Headline 10: "Valley Route: Rain DECREASES Delays"
On the Valley Route, precipitation *reduces* delays by 3.12 pp — the opposite of the national trend (+1.29 pp).

#### Headline 11: "Haifa Area Has +13.9 pp More Early Departures"
Haifa's 20.7% early departure rate exceeds the rest of the network by 13.9 pp.

#### Headline 12: "Peripheral Stations Show Opposite Weather Effects"
Peripheral stations show decreased delays during rain (-0.25 pp) and wind (-1.49 pp), opposite to urban stations.

</details>

---

### 📈 Key Visualizations

<table>
<tr>
<td align="center"><b>CATE Distribution & Top/Bottom Stations</b><br><img src="docs/figures/headline1_cate_distribution.png" width="400"/></td>
<td align="center"><b>Valley Route Weather Vulnerability</b><br><img src="docs/figures/headline2_valley_route.png" width="400"/></td>
</tr>
<tr>
<td align="center"><b>Time Period Comparison (COVID & War)</b><br><img src="docs/figures/headline34_time_periods.png" width="400"/></td>
<td align="center"><b>Location Effects on Delays</b><br><img src="docs/figures/headline9_location_effects.png" width="400"/></td>
</tr>
<tr>
<td align="center"><b>Precipitation by Station Group</b><br><img src="docs/figures/headline6_precipitation_by_group.png" width="400"/></td>
<td align="center"><b>Weather Effects Heatmap</b><br><img src="docs/figures/headline12_weather_heatmap.png" width="400"/></td>
</tr>
<tr>
<td align="center"><b>Jerusalem vs. Haifa Weather Effects</b><br><img src="docs/figures/headline78_jerusalem_vs_haifa.png" width="400"/></td>
<td align="center"><b>Summary: ATE by Treatment</b><br><img src="docs/figures/summary_ate_chart.png" width="400"/></td>
</tr>
</table>

---

## 🗂️ Repository Structure

```
236003Project/
├── README.md                          ← You are here
├── submission/
│   ├── WeatheringTheDelays_Analysis.ipynb   ← Main analysis notebook
│   ├── WeatheringTheDelays_Analysis.py      ← Notebook source (percent format)
│   └── train_station_weather_combined.csv   ← Full dataset (3 MB)
├── data_preparation/
│   ├── fetch_data.py                  ← Fetches train data from data.gov.il API
│   ├── fetch_weather.py               ← Fetches weather data from Open-Meteo API
│   ├── join_datasets.py               ← Merges train + weather data
│   ├── station_coordinates.py         ← GPS coordinates for all 66 stations
│   └── original_train_station_data/   ← Raw train station data
├── data_analysis/
│   ├── causal_forest_analysis/        ← Causal Forest scripts & results
│   └── general/                       ← Location, time period & station group analysis
├── conclusions_report/
│   └── conclusions_report.md          ← Detailed findings report
├── docs/figures/                      ← Graphs for README
└── full_dataset/                      ← Complete combined dataset
```

---

## 📡 Data Sources

### 1. Train Delay Data — Israel Railways (`data.gov.il`)

|  |  |
|---|---|
| **Source** | [Israel Government Open Data Portal](https://data.gov.il) |
| **API** | CKAN Datastore API (`data.gov.il/api/3/action/datastore_search`) |
| **Content** | Monthly train counts by station and status (on-time, delay, early departure) |
| **Period** | January 2015 – February 2026 |
| **Stations** | 66 active stations across the Israeli railway network |
| **Records** | 20,841 station-month observations |

### 2. Weather Data — Open-Meteo API

|  |  |
|---|---|
| **Source** | [Open-Meteo Historical Weather API](https://open-meteo.com/) |
| **Variables** | `temp_max_avg`, `temp_min_avg`, `temp_mean`, `precipitation_sum`, `rain_sum`, `windspeed_max`, `weathercode_mode` |
| **Resolution** | Monthly aggregates per station location |
| **Coordinates** | Verified GPS coordinates from Wikipedia/Wikidata for all 66 stations |

### Data Pipeline

```mermaid
graph LR
    A[data.gov.il API] -->|fetch_data.py| B[train_station_data.csv]
    C[Open-Meteo API] -->|fetch_weather.py| D[weather_data.csv]
    E[station_coordinates.py] --> D
    B --> |join_datasets.py| F[train_station_weather_combined.csv]
    D --> |join_datasets.py| F
    F --> G[Analysis Notebook]
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Conda](https://docs.conda.io/) (recommended) or pip

### Setup

```bash
# Clone the repository
git clone https://github.com/tomerrb/WeatheringTheDelays-236003Project.git
cd WeatheringTheDelays-236003Project

# Create conda environment
conda create -n project236003 python=3.10 -y
conda activate project236003

# Install dependencies
pip install pandas numpy scikit-learn econml dowhy matplotlib seaborn scipy ipykernel

# Register Jupyter kernel
python -m ipykernel install --user --name=project236003 --display-name="Python (project236003)"
```

### Running the Analysis

```bash
cd submission/
jupyter notebook WeatheringTheDelays_Analysis.ipynb
```

Select the **"Python (project236003)"** kernel and run all cells.

> ⚠️ **Runtime:** The notebook fits **8 Causal Forest models** from scratch. Expect **30–60 minutes** total runtime. All models use `random_state=42` for full reproducibility.

### Reproducing the Dataset (Optional)

The full dataset is already included in `submission/`. To rebuild it from scratch:

```bash
cd data_preparation/

# Step 1: Fetch train data from data.gov.il
python fetch_data.py

# Step 2: Fetch weather data from Open-Meteo
python fetch_weather.py

# Step 3: Join datasets
python join_datasets.py
```

---

## 🧪 Methodology

### Causal Framework

We use the **Conditional Average Treatment Effect (CATE)** framework to estimate heterogeneous causal effects of weather on train punctuality:

| Component | Description |
|-----------|-------------|
| **Treatment (T)** | Binary indicators: high temperature, high precipitation, high wind, bad weather |
| **Outcome (Y)** | Delay percentage or early departure percentage per station-month |
| **Effect Modifiers (X)** | Latitude, longitude, month, year |
| **Confounders (W)** | Station-level and temporal features |
| **Model** | `CausalForestDML` from [EconML](https://github.com/py-why/EconML) (n=100 trees, min_leaf=10, max_depth=10) |

### Treatment Definitions

| Treatment | Threshold | Treatment Rate |
|-----------|-----------|:--------------:|
| High Temperature | > median (21.6°C) | 50.0% |
| High Precipitation | > median of rainy days (17.1 mm) | 47.4% |
| High Wind | > 75th percentile (32.0 km/h) | 24.7% |
| Bad Weather | Weather code ≥ 3 | 76.4% |

### Additional Methods

- **DoWhy** ATE estimation with linear regression for subgroup validation
- **Welch's t-test** and **Mann-Whitney U** for Valley Route hypothesis testing
- **Difference-in-means** analysis across time periods and regions

---

## 📋 Key Assumptions That Don't Hold

| Common Assumption | Reality | Evidence |
|-------------------|---------|----------|
| "Heat causes delays" | ❌ **False overall** | ATE = -0.46 pp (reduces delays) |
| "Rain causes delays everywhere" | ❌ **False** | Beer Sheva: -0.14 pp, Haifa: -0.52 pp |
| "Bad weather affects all regions equally" | ❌ **False** | Haifa: +7.01 pp vs Jerusalem: -0.18 pp |
| "War period disrupted service quality" | ❌ **Partially false** | Delays decreased (4.39% vs 8.27%) |
| "High wind causes delays" | ✅ **Mostly true** | +0.57 pp overall, but Valley: -2.56 pp |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `scikit-learn` | Machine learning utilities |
| `econml` | Causal Forest (CausalForestDML) |
| `dowhy` | Causal inference (ATE estimation) |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualization |
| `scipy` | Statistical tests |

---

## 📄 License

This project was developed as part of the 236003 course at the Technion — Israel Institute of Technology.

---

<p align="center">
  <i>Built with 🐍 Python, 🌲 Causal Forests, and ☀️ Israeli weather data</i>
</p>
