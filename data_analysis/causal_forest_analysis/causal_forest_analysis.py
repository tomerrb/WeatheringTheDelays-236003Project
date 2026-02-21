"""
Causal Forest Analysis for Train Delays using EconML

This script uses Causal Forest from EconML to identify subpopulations
where weather (specifically temperature) has heterogeneous treatment
effects on train delay rates.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# EconML imports
from econml.dml import CausalForestDML
from econml.cate_interpreter import SingleTreeCateInterpreter

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    # Data path
    'data_path': "/data/home/tomer.ri/236003Project/train_station_weather_combined.csv",
    
    # Treatment definition
    'treatment_variable': 'temp_mean',  # Variable used for treatment
    'treatment_threshold_method': 'median',  # 'median', 'percentile', or 'fixed'
    'treatment_threshold_value': None,  # Set if using 'fixed' method
    
    # Outcome variable
    'outcome': 'delay_pct',  # Percentage of late trains
    
    # Features for heterogeneity detection (X)
    'X_features': ['latitude', 'longitude', 'hodesh', 'precipitation_sum', 
                   'windspeed_max', 'weathercode_mode', 'station_encoded',
                   'region_encoded', 'season_encoded'],
    
    # Confounders (W)
    'W_features': ['latitude', 'longitude', 'hodesh'],
    
    # Model parameters
    'n_estimators': 100,
    'min_samples_leaf': 10,
    'max_depth': 10,
    'cv': 3,
    'random_state': 42,
    
    # Output
    'output_dir': None,  # Will be set dynamically
}


def create_output_dir():
    """Create output directory with timestamp."""
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = f"/data/home/tomer.ri/236003Project/causal_forest_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    CONFIG['output_dir'] = output_dir
    return output_dir


def save_config(config, filepath):
    """Save configuration to a README file."""
    readme_content = f"""# Causal Forest Analysis - Configuration & Results

## Run Date
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Data Source
- **File**: `{config['data_path']}`

## Treatment Definition
- **Variable**: `{config['treatment_variable']}`
- **Threshold Method**: `{config['treatment_threshold_method']}`
- **Threshold Value**: `{config.get('computed_threshold', 'Computed at runtime')}`
- **Treatment = 1**: When `{config['treatment_variable']}` > threshold (high temperature)
- **Treatment = 0**: When `{config['treatment_variable']}` <= threshold (low temperature)

## Outcome Variable
- **Variable**: `{config['outcome']}`
- **Definition**: Percentage of trains that are delayed (delay / (delay + on_time + early_departure) * 100)

## Feature Variables
### X (Features for Heterogeneity Detection)
These features are used to discover which subpopulations have different treatment effects:
{chr(10).join([f'- `{f}`' for f in config['X_features']])}

### W (Confounders)
Variables that affect both treatment and outcome:
{chr(10).join([f'- `{f}`' for f in config['W_features']])}

## Derived Features
- **region**: Created from latitude (South < 31.5, 31.5 <= Center < 32.3, North >= 32.3)
- **season**: Created from month (Winter: 12,1,2; Spring: 3,4,5; Summer: 6,7,8; Autumn: 9,10,11)
- **station_encoded**: Label encoded station names
- **region_encoded**: Label encoded regions
- **season_encoded**: Label encoded seasons

## Model Parameters
- **Model**: CausalForestDML (from EconML)
- **n_estimators**: {config['n_estimators']}
- **min_samples_leaf**: {config['min_samples_leaf']}
- **max_depth**: {config['max_depth']}
- **cv (cross-validation folds)**: {config['cv']}
- **random_state**: {config['random_state']}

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
"""
    with open(filepath, 'w') as f:
        f.write(readme_content)


# =============================================================================
# STEP 1: Load and Prepare Data
# =============================================================================

def load_and_prepare_data(filepath):
    """Load data and compute delay percentage per station-month."""
    
    df = pd.read_csv(filepath)
    
    print(f"Loaded data with {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Years: {df['shana'].unique()}")
    print(f"Status types: {df['station_status_nm'].unique()}")
    
    # Pivot to get delay rate per station-month
    pivot_df = df.pivot_table(
        index=['train_station_nm', 'station_name_en', 'shana', 'hodesh', 
               'latitude', 'longitude', 'temp_max_avg', 'temp_min_avg', 
               'temp_mean', 'precipitation_sum', 'rain_sum', 'windspeed_max', 
               'weathercode_mode'],
        columns='station_status_nm',
        values='status_count',
        aggfunc='sum'
    ).reset_index()
    
    # Fill NaN with 0
    pivot_df = pivot_df.fillna(0)
    
    # Calculate total trains and delay percentage
    status_cols = ['delay', 'on_time', 'early_departure']
    available_cols = [col for col in status_cols if col in pivot_df.columns]
    
    pivot_df['total_trains'] = pivot_df[available_cols].sum(axis=1)
    pivot_df['delay_pct'] = pivot_df['delay'] / pivot_df['total_trains'] * 100
    
    print(f"\nAfter aggregation: {len(pivot_df)} rows")
    print(f"Delay percentage range: {pivot_df['delay_pct'].min():.2f}% - {pivot_df['delay_pct'].max():.2f}%")
    print(f"Mean delay percentage: {pivot_df['delay_pct'].mean():.2f}%")
    
    return pivot_df


def create_features(df):
    """Create features for Causal Forest analysis."""
    
    data = df.copy()
    
    # Create region based on latitude
    data['region'] = pd.cut(
        data['latitude'],
        bins=[30, 31.5, 32.3, 34],
        labels=['South', 'Center', 'North']
    )
    
    # Create season from month
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    data['season'] = data['hodesh'].apply(get_season)
    
    # Compute temperature threshold
    if CONFIG['treatment_threshold_method'] == 'median':
        temp_threshold = data[CONFIG['treatment_variable']].median()
    elif CONFIG['treatment_threshold_method'] == 'percentile':
        temp_threshold = data[CONFIG['treatment_variable']].quantile(0.75)
    else:
        temp_threshold = CONFIG['treatment_threshold_value']
    
    CONFIG['computed_threshold'] = temp_threshold
    print(f"\nTemperature threshold ({CONFIG['treatment_threshold_method']}): {temp_threshold:.2f}°C")
    
    data['high_temp'] = (data[CONFIG['treatment_variable']] > temp_threshold).astype(int)
    
    # Create categorical encodings
    le_station = LabelEncoder()
    data['station_encoded'] = le_station.fit_transform(data['station_name_en'])
    
    le_region = LabelEncoder()
    data['region_encoded'] = le_region.fit_transform(data['region'].astype(str))
    
    le_season = LabelEncoder()
    data['season_encoded'] = le_season.fit_transform(data['season'])
    
    return data, le_station, le_region, le_season, temp_threshold


# =============================================================================
# STEP 2: Causal Forest Model
# =============================================================================

def run_causal_forest(data):
    """Run Causal Forest to detect heterogeneous treatment effects."""
    
    T = data['high_temp'].values
    Y = data['delay_pct'].values
    X = data[CONFIG['X_features']].values
    W = data[CONFIG['W_features']].values
    
    print("\n" + "="*60)
    print("CAUSAL FOREST ANALYSIS")
    print("="*60)
    print(f"Treatment: High temperature (> {CONFIG['computed_threshold']:.2f}°C)")
    print(f"Outcome: Delay percentage")
    print(f"Sample size: {len(Y)}")
    print(f"Treatment rate: {T.mean()*100:.1f}%")
    
    cf = CausalForestDML(
        n_estimators=CONFIG['n_estimators'],
        min_samples_leaf=CONFIG['min_samples_leaf'],
        max_depth=CONFIG['max_depth'],
        random_state=CONFIG['random_state'],
        cv=CONFIG['cv']
    )
    
    print("\nFitting Causal Forest...")
    cf.fit(Y, T, X=X, W=W)
    
    cate = cf.effect(X)
    data['cate'] = cate
    
    print("\n" + "-"*60)
    print("CONDITIONAL AVERAGE TREATMENT EFFECTS (CATE)")
    print("-"*60)
    print(f"Average Treatment Effect (ATE): {cate.mean():.4f}")
    print(f"CATE range: [{cate.min():.4f}, {cate.max():.4f}]")
    print(f"CATE std: {cate.std():.4f}")
    
    return cf, data, X


def analyze_subpopulations(data):
    """Analyze which subpopulations have different treatment effects."""
    
    results = {}
    
    print("\n" + "="*60)
    print("SUBPOPULATION ANALYSIS")
    print("="*60)
    
    # By region
    print("\n--- By Region ---")
    region_effects = data.groupby('region').agg({
        'cate': ['mean', 'std', 'count'],
        'delay_pct': 'mean'
    }).round(4)
    region_effects.columns = ['CATE_mean', 'CATE_std', 'count', 'avg_delay_pct']
    print(region_effects)
    results['region'] = region_effects
    
    # By season
    print("\n--- By Season ---")
    season_effects = data.groupby('season').agg({
        'cate': ['mean', 'std', 'count'],
        'delay_pct': 'mean'
    }).round(4)
    season_effects.columns = ['CATE_mean', 'CATE_std', 'count', 'avg_delay_pct']
    print(season_effects)
    results['season'] = season_effects
    
    # By year
    print("\n--- By Year ---")
    year_effects = data.groupby('shana').agg({
        'cate': ['mean', 'std', 'count'],
        'delay_pct': 'mean'
    }).round(4)
    year_effects.columns = ['CATE_mean', 'CATE_std', 'count', 'avg_delay_pct']
    print(year_effects)
    results['year'] = year_effects
    
    # Stations
    station_effects = data.groupby('station_name_en').agg({
        'cate': ['mean', 'std', 'count'],
        'delay_pct': 'mean',
        'region': 'first'
    }).round(4)
    station_effects.columns = ['CATE_mean', 'CATE_std', 'count', 'avg_delay_pct', 'region']
    results['station'] = station_effects
    
    print("\n--- Top 10 Stations Most Positively Affected by High Temp ---")
    print(station_effects.nlargest(10, 'CATE_mean'))
    
    print("\n--- Top 10 Stations Most Negatively Affected by High Temp ---")
    print(station_effects.nsmallest(10, 'CATE_mean'))
    
    # CATE quintiles
    data['cate_quintile'] = pd.qcut(data['cate'], 5, labels=['Q1 (lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (highest)'])
    print("\n--- Distribution of CATE by Quintile ---")
    quintile_analysis = data.groupby('cate_quintile').agg({
        'cate': 'mean',
        'delay_pct': 'mean',
        'temp_mean': 'mean',
        'latitude': 'mean',
        'precipitation_sum': 'mean'
    }).round(3)
    print(quintile_analysis)
    results['quintile'] = quintile_analysis
    
    return results


def get_feature_importances(cf):
    """Extract feature importances from the Causal Forest."""
    if hasattr(cf, 'feature_importances_'):
        importances = cf.feature_importances_
        importance_df = pd.DataFrame({
            'feature': CONFIG['X_features'],
            'importance': importances
        }).sort_values('importance', ascending=False)
        return importance_df
    return None


# =============================================================================
# STEP 3: Create Visualizations
# =============================================================================

def create_visualizations(data, cf, results, output_dir):
    """Create and save all visualizations."""
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. CATE Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data['cate'], bins=50, ax=ax, color='steelblue', edgecolor='white')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='No effect')
    ax.axvline(data['cate'].mean(), color='green', linestyle='--', linewidth=2, label=f'ATE = {data["cate"].mean():.2f}')
    ax.set_xlabel('Conditional Average Treatment Effect (CATE)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Distribution of Treatment Effects\n(High Temperature > {CONFIG["computed_threshold"]:.1f}°C on Delay %)', fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cate_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: cate_distribution.png")
    
    # 2. CATE by Region
    fig, ax = plt.subplots(figsize=(10, 6))
    region_order = ['South', 'Center', 'North']
    region_data = data[data['region'].notna()]
    sns.boxplot(x='region', y='cate', data=region_data, order=region_order, ax=ax, palette='coolwarm')
    ax.axhline(0, color='red', linestyle='--', linewidth=1, label='No effect')
    ax.set_xlabel('Region', fontsize=12)
    ax.set_ylabel('CATE (Treatment Effect)', fontsize=12)
    ax.set_title('Treatment Effect of High Temperature on Delays by Region', fontsize=14)
    
    # Add mean annotations
    for i, region in enumerate(region_order):
        mean_val = region_data[region_data['region'] == region]['cate'].mean()
        ax.annotate(f'μ={mean_val:.2f}', xy=(i, mean_val), xytext=(i+0.15, mean_val+1),
                   fontsize=10, ha='left')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cate_by_region.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: cate_by_region.png")
    
    # 3. CATE by Season
    fig, ax = plt.subplots(figsize=(10, 6))
    season_order = ['Winter', 'Spring', 'Summer', 'Autumn']
    sns.boxplot(x='season', y='cate', data=data, order=season_order, ax=ax, palette='viridis')
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('Season', fontsize=12)
    ax.set_ylabel('CATE (Treatment Effect)', fontsize=12)
    ax.set_title('Treatment Effect of High Temperature on Delays by Season', fontsize=14)
    
    for i, season in enumerate(season_order):
        mean_val = data[data['season'] == season]['cate'].mean()
        ax.annotate(f'μ={mean_val:.2f}', xy=(i, mean_val), xytext=(i+0.15, mean_val+1),
                   fontsize=10, ha='left')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cate_by_season.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: cate_by_season.png")
    
    # 4. CATE by Year
    fig, ax = plt.subplots(figsize=(12, 6))
    year_data = data.groupby('shana')['cate'].agg(['mean', 'std']).reset_index()
    ax.bar(year_data['shana'], year_data['mean'], yerr=year_data['std'], 
           color='steelblue', alpha=0.7, capsize=3)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Mean CATE ± Std', fontsize=12)
    ax.set_title('Treatment Effect of High Temperature on Delays by Year', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cate_by_year.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: cate_by_year.png")
    
    # 5. Geographic Pattern
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(data['longitude'], data['latitude'], 
                        c=data['cate'], cmap='RdBu_r', 
                        alpha=0.6, s=30, vmin=-5, vmax=5)
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Geographic Pattern of Treatment Effects\n(Red = Delays increase with temp, Blue = Delays decrease)', fontsize=14)
    cbar = plt.colorbar(scatter, ax=ax, label='CATE')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cate_geographic.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: cate_geographic.png")
    
    # 6. Top Stations
    station_effects = results['station']
    top_pos = station_effects.nlargest(10, 'CATE_mean')
    top_neg = station_effects.nsmallest(10, 'CATE_mean')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Positive effects
    ax1 = axes[0]
    colors = ['#d73027' if x > 0 else '#4575b4' for x in top_pos['CATE_mean']]
    ax1.barh(top_pos.index, top_pos['CATE_mean'], color=colors)
    ax1.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('CATE (Treatment Effect)', fontsize=12)
    ax1.set_title('Top 10 Stations: Delays INCREASE with High Temp', fontsize=13)
    ax1.invert_yaxis()
    
    # Negative effects
    ax2 = axes[1]
    colors = ['#d73027' if x > 0 else '#4575b4' for x in top_neg['CATE_mean']]
    ax2.barh(top_neg.index, top_neg['CATE_mean'], color=colors)
    ax2.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('CATE (Treatment Effect)', fontsize=12)
    ax2.set_title('Top 10 Stations: Delays DECREASE with High Temp', fontsize=13)
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/top_stations.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: top_stations.png")
    
    # 7. Feature Importances
    importance_df = get_feature_importances(cf)
    if importance_df is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=importance_df, ax=ax, palette='Blues_r')
        ax.set_xlabel('Feature Importance', fontsize=12)
        ax.set_ylabel('Feature', fontsize=12)
        ax.set_title('Feature Importances for Treatment Effect Heterogeneity', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/feature_importances.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: feature_importances.png")
    
    # 8. Combined Summary Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # CATE distribution
    ax1 = axes[0, 0]
    sns.histplot(data['cate'], bins=50, ax=ax1, color='steelblue', edgecolor='white')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No effect')
    ax1.axvline(data['cate'].mean(), color='green', linestyle='--', linewidth=2, label='ATE')
    ax1.set_xlabel('CATE', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Distribution of Treatment Effects', fontsize=12)
    ax1.legend()
    
    # By region
    ax2 = axes[0, 1]
    sns.boxplot(x='region', y='cate', data=region_data, order=region_order, ax=ax2, palette='coolwarm')
    ax2.axhline(0, color='red', linestyle='--', linewidth=1)
    ax2.set_xlabel('Region', fontsize=11)
    ax2.set_ylabel('CATE', fontsize=11)
    ax2.set_title('Effect by Region', fontsize=12)
    
    # By season
    ax3 = axes[1, 0]
    sns.boxplot(x='season', y='cate', data=data, order=season_order, ax=ax3, palette='viridis')
    ax3.axhline(0, color='red', linestyle='--', linewidth=1)
    ax3.set_xlabel('Season', fontsize=11)
    ax3.set_ylabel('CATE', fontsize=11)
    ax3.set_title('Effect by Season', fontsize=12)
    
    # Geographic
    ax4 = axes[1, 1]
    scatter = ax4.scatter(data['latitude'], data['cate'], 
                         c=data['temp_mean'], cmap='RdYlBu_r', 
                         alpha=0.5, s=20)
    ax4.axhline(0, color='red', linestyle='--', linewidth=1)
    ax4.set_xlabel('Latitude', fontsize=11)
    ax4.set_ylabel('CATE', fontsize=11)
    ax4.set_title('Effect by Latitude (color=temp)', fontsize=12)
    plt.colorbar(scatter, ax=ax4, label='Mean Temp (°C)')
    
    plt.suptitle(f'Causal Forest Results Summary\nTreatment: Temp > {CONFIG["computed_threshold"]:.1f}°C | ATE = {data["cate"].mean():.3f}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/summary_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: summary_plot.png")
    
    print(f"\nAll visualizations saved to: {output_dir}/")


def save_summary_statistics(data, results, cf, output_dir):
    """Save summary statistics to a text file."""
    
    summary = f"""
================================================================================
CAUSAL FOREST ANALYSIS - SUMMARY STATISTICS
================================================================================
Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATA SUMMARY
------------
- Total observations: {len(data)}
- Years covered: {data['shana'].min()} - {data['shana'].max()}
- Stations: {data['station_name_en'].nunique()}
- Mean delay percentage: {data['delay_pct'].mean():.2f}%

TREATMENT DEFINITION
--------------------
- Variable: {CONFIG['treatment_variable']}
- Threshold: {CONFIG['computed_threshold']:.2f}°C ({CONFIG['treatment_threshold_method']})
- Treatment rate: {data['high_temp'].mean()*100:.1f}%

AVERAGE TREATMENT EFFECT (ATE)
------------------------------
- ATE: {data['cate'].mean():.4f}
- Interpretation: High temperature (> {CONFIG['computed_threshold']:.1f}°C) {"increases" if data['cate'].mean() > 0 else "decreases"} 
  delay percentage by {abs(data['cate'].mean()):.2f} percentage points on average.

CATE DISTRIBUTION
-----------------
- Mean: {data['cate'].mean():.4f}
- Std: {data['cate'].std():.4f}
- Min: {data['cate'].min():.4f}
- 25%: {data['cate'].quantile(0.25):.4f}
- Median: {data['cate'].median():.4f}
- 75%: {data['cate'].quantile(0.75):.4f}
- Max: {data['cate'].max():.4f}

SUBPOPULATION EFFECTS
---------------------

By Region:
{results['region'].to_string()}

By Season:
{results['season'].to_string()}

By Year:
{results['year'].to_string()}

TOP 10 STATIONS - DELAYS INCREASE WITH HIGH TEMP:
{results['station'].nlargest(10, 'CATE_mean').to_string()}

TOP 10 STATIONS - DELAYS DECREASE WITH HIGH TEMP:
{results['station'].nsmallest(10, 'CATE_mean').to_string()}

FEATURE IMPORTANCES FOR HETEROGENEITY
-------------------------------------
"""
    importance_df = get_feature_importances(cf)
    if importance_df is not None:
        summary += importance_df.to_string(index=False)
    
    summary += f"""

================================================================================
"""
    
    with open(f'{output_dir}/summary_statistics.txt', 'w') as f:
        f.write(summary)
    print(f"Saved: summary_statistics.txt")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    output_dir = create_output_dir()
    print(f"Output directory: {output_dir}")
    
    # Load and prepare data
    df = load_and_prepare_data(CONFIG['data_path'])
    
    # Create features
    data, le_station, le_region, le_season, temp_threshold = create_features(df)
    
    # Run Causal Forest
    cf, data_with_cate, X = run_causal_forest(data)
    
    # Analyze subpopulations
    results = analyze_subpopulations(data_with_cate)
    
    # Save configuration/README
    save_config(CONFIG, f'{output_dir}/README.md')
    print(f"Saved: README.md")
    
    # Save results CSV
    data_with_cate.to_csv(f'{output_dir}/causal_forest_results.csv', index=False)
    print(f"Saved: causal_forest_results.csv")
    
    # Save summary statistics
    save_summary_statistics(data_with_cate, results, cf, output_dir)
    
    # Create visualizations
    create_visualizations(data_with_cate, cf, results, output_dir)
    
    # Summary
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"""
All results saved to: {output_dir}/

Files created:
1. README.md - Configuration and methodology documentation
2. causal_forest_results.csv - Full data with CATE values
3. summary_statistics.txt - Statistical summary
4. cate_distribution.png - CATE distribution plot
5. cate_by_region.png - Effects by region
6. cate_by_season.png - Effects by season
7. cate_by_year.png - Effects by year
8. cate_geographic.png - Geographic pattern
9. top_stations.png - Most affected stations
10. feature_importances.png - Feature importance plot
11. summary_plot.png - Combined summary plot
""")
