# Causal Forest Analysis - Configuration & Results

## Run Date
2026-02-02 16:24:36

## Data Source
- **File**: `/data/home/tomer.ri/236003Project/train_station_weather_combined.csv`

## Treatment Definition
- **Variable**: `temp_mean`
- **Threshold Method**: `median`
- **Threshold Value**: `21.63709677419355`
- **Treatment = 1**: When `temp_mean` > threshold (high temperature)
- **Treatment = 0**: When `temp_mean` <= threshold (low temperature)

## Outcome Variable
- **Variable**: `delay_pct`
- **Definition**: Percentage of trains that are delayed (delay / (delay + on_time + early_departure) * 100)

## Feature Variables
### X (Features for Heterogeneity Detection)
These features are used to discover which subpopulations have different treatment effects:
- `latitude`
- `longitude`
- `hodesh`
- `precipitation_sum`
- `windspeed_max`
- `weathercode_mode`
- `station_encoded`
- `region_encoded`
- `season_encoded`

### W (Confounders)
Variables that affect both treatment and outcome:
- `latitude`
- `longitude`
- `hodesh`

## Derived Features
- **region**: Created from latitude (South < 31.5, 31.5 <= Center < 32.3, North >= 32.3)
- **season**: Created from month (Winter: 12,1,2; Spring: 3,4,5; Summer: 6,7,8; Autumn: 9,10,11)
- **station_encoded**: Label encoded station names
- **region_encoded**: Label encoded regions
- **season_encoded**: Label encoded seasons

## Model Parameters
- **Model**: CausalForestDML (from EconML)
- **n_estimators**: 100
- **min_samples_leaf**: 10
- **max_depth**: 10
- **cv (cross-validation folds)**: 3
- **random_state**: 42

## Output Files
1. **README.md** - This file (configuration and methodology)
2. **causal_forest_results.csv** - Full dataset with CATE values
3. **summary_statistics.txt** - Statistical summary of results
4. **cate_distribution.png** - Distribution of treatment effects
5. **cate_by_region.png** - Treatment effects by geographic region
6. **cate_by_season.png** - Treatment effects by season
7. **cate_by_year.png** - Treatment effects by year
8. **cate_geographic.png** - Geographic pattern of effects
9. **top_stations.png** - Stations with largest effects
10. **feature_importances.png** - Feature importance for heterogeneity

## Interpretation Guide
- **CATE (Conditional Average Treatment Effect)**: The estimated effect of high temperature on delay percentage for a specific subpopulation
- **Positive CATE**: High temperature INCREASES delays for this subpopulation
- **Negative CATE**: High temperature DECREASES delays for this subpopulation
- **ATE (Average Treatment Effect)**: The overall average effect across all observations

## Reproducibility
To reproduce this analysis:
```python
# Activate conda environment
conda activate project236003

# Run the analysis script
python causal_forest_analysis.py
```

All random seeds are fixed for reproducibility.
