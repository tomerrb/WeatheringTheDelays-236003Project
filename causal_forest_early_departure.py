"""
Causal Forest Analysis for Early Departures

This script uses Causal Forest to identify subpopulations where weather
conditions affect the percentage of trains that leave BEFORE scheduled time.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

from econml.dml import CausalForestDML
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_PATH = "/data/home/tomer.ri/236003Project/train_station_weather_combined.csv"

TREATMENTS = {
    'high_temp': {
        'variable': 'temp_mean',
        'threshold_method': 'median',
        'description': 'High Temperature (> median)',
        'hypothesis': 'High temperature affects early departures'
    },
    'high_precipitation': {
        'variable': 'precipitation_sum',
        'threshold_method': 'median_nonzero',
        'description': 'High Precipitation (> median of rainy days)',
        'hypothesis': 'Rain affects early departures'
    },
    'high_wind': {
        'variable': 'windspeed_max',
        'threshold_method': 'percentile_75',
        'description': 'High Wind Speed (> 75th percentile)',
        'hypothesis': 'High wind affects early departures'
    },
    'bad_weather': {
        'variable': 'weathercode_mode',
        'threshold_method': 'categorical',
        'threshold_value': 3,
        'description': 'Bad Weather Conditions (rain/snow codes)',
        'hypothesis': 'Adverse weather affects early departures'
    }
}

X_FEATURES = ['latitude', 'longitude', 'hodesh', 'station_encoded',
              'region_encoded', 'season_encoded']

W_FEATURES = ['latitude', 'longitude', 'hodesh']


# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_and_prepare_data(filepath):
    """Load and prepare data with both delay and early departure percentages."""
    df = pd.read_csv(filepath)
    
    # Pivot to get counts per station-month
    pivot_df = df.pivot_table(
        index=['train_station_nm', 'station_name_en', 'shana', 'hodesh', 
               'latitude', 'longitude', 'temp_max_avg', 'temp_min_avg', 
               'temp_mean', 'precipitation_sum', 'rain_sum', 'windspeed_max', 
               'weathercode_mode'],
        columns='station_status_nm',
        values='status_count',
        aggfunc='sum'
    ).reset_index()
    
    pivot_df = pivot_df.fillna(0)
    
    status_cols = ['delay', 'on_time', 'early_departure']
    available_cols = [col for col in status_cols if col in pivot_df.columns]
    
    pivot_df['total_trains'] = pivot_df[available_cols].sum(axis=1)
    
    # Calculate percentages for all statuses
    pivot_df['delay_pct'] = pivot_df['delay'] / pivot_df['total_trains'] * 100
    pivot_df['early_pct'] = pivot_df['early_departure'] / pivot_df['total_trains'] * 100
    pivot_df['ontime_pct'] = pivot_df['on_time'] / pivot_df['total_trains'] * 100
    
    return pivot_df


def create_features(df):
    """Create derived features."""
    data = df.copy()
    
    # Region from latitude
    data['region'] = pd.cut(
        data['latitude'],
        bins=[30, 31.5, 32.3, 34],
        labels=['South', 'Center', 'North']
    )
    
    # Season from month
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
    
    # Encodings
    le_station = LabelEncoder()
    data['station_encoded'] = le_station.fit_transform(data['station_name_en'])
    
    le_region = LabelEncoder()
    data['region_encoded'] = le_region.fit_transform(data['region'].astype(str))
    
    le_season = LabelEncoder()
    data['season_encoded'] = le_season.fit_transform(data['season'])
    
    return data, le_station


def create_treatment(data, treatment_config):
    """Create binary treatment variable based on config."""
    var = treatment_config['variable']
    method = treatment_config['threshold_method']
    
    if method == 'median':
        threshold = data[var].median()
        treatment = (data[var] > threshold).astype(int)
    elif method == 'median_nonzero':
        nonzero = data[data[var] > 0][var]
        threshold = nonzero.median() if len(nonzero) > 0 else 0
        treatment = (data[var] > threshold).astype(int)
    elif method == 'percentile_75':
        threshold = data[var].quantile(0.75)
        treatment = (data[var] > threshold).astype(int)
    elif method == 'categorical':
        threshold = treatment_config['threshold_value']
        treatment = (data[var] >= threshold).astype(int)
    else:
        threshold = data[var].median()
        treatment = (data[var] > threshold).astype(int)
    
    return treatment, threshold


# =============================================================================
# CAUSAL FOREST ANALYSIS
# =============================================================================

def run_causal_forest(data, treatment_name, treatment_config, outcome_var, outcome_label):
    """Run Causal Forest for a specific treatment and outcome."""
    
    print(f"\n{'='*70}")
    print(f"TREATMENT: {treatment_config['description']}")
    print(f"OUTCOME: {outcome_label}")
    print(f"{'='*70}")
    
    # Create treatment
    treatment, threshold = create_treatment(data, treatment_config)
    data = data.copy()
    data['treatment'] = treatment
    
    # Prepare matrices
    T = treatment.values
    Y = data[outcome_var].values
    X = data[X_FEATURES].values
    W = data[W_FEATURES].values
    
    treatment_rate = T.mean() * 100
    print(f"Threshold: {threshold:.2f}")
    print(f"Treatment rate: {treatment_rate:.1f}%")
    print(f"Mean {outcome_label}: {Y.mean():.2f}%")
    
    # Fit model
    cf = CausalForestDML(
        n_estimators=100,
        min_samples_leaf=10,
        max_depth=10,
        random_state=42,
        cv=3
    )
    cf.fit(Y, T, X=X, W=W)
    
    # Get CATE
    cate = cf.effect(X)
    data['cate'] = cate
    
    ate = cate.mean()
    print(f"\nAverage Treatment Effect (ATE): {ate:.4f}")
    print(f"CATE range: [{cate.min():.4f}, {cate.max():.4f}]")
    
    return {
        'treatment_name': treatment_name,
        'outcome_var': outcome_var,
        'outcome_label': outcome_label,
        'threshold': threshold,
        'treatment_rate': treatment_rate,
        'ate': ate,
        'cate_std': cate.std(),
        'cate_min': cate.min(),
        'cate_max': cate.max(),
        'data': data,
        'model': cf
    }


def analyze_stations(result):
    """Analyze station-level effects."""
    data = result['data']
    ate = result['ate']
    
    station_effects = data.groupby('station_name_en').agg({
        'cate': ['mean', 'std', 'count'],
        result['outcome_var']: 'mean',
        'region': 'first'
    })
    station_effects.columns = ['cate_mean', 'cate_std', 'count', 'outcome_mean', 'region']
    station_effects = station_effects.sort_values('cate_mean', ascending=False)
    
    print(f"\n--- Top 10 Stations: Highest Positive Effect ---")
    print(station_effects.head(10).to_string())
    
    print(f"\n--- Top 10 Stations: Highest Negative Effect ---")
    print(station_effects.tail(10).to_string())
    
    # Stations with high early departure rates
    high_early = data.groupby('station_name_en')[result['outcome_var']].mean().sort_values(ascending=False)
    print(f"\n--- Top 10 Stations by Mean {result['outcome_label']} ---")
    print(high_early.head(10).to_string())
    
    return station_effects


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_visualizations(all_results, output_dir):
    """Create visualizations for early departure analysis."""
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Summary plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # 1. ATE comparison
    ax1 = axes[0, 0]
    treatment_names = [r['treatment_name'] for r in all_results]
    ates = [r['ate'] for r in all_results]
    colors = ['#d73027' if ate > 0 else '#4575b4' for ate in ates]
    
    bars = ax1.barh(treatment_names, ates, color=colors)
    ax1.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Average Treatment Effect on Early Departure %', fontsize=12)
    ax1.set_title('Effect of Weather on Early Departures\n(Red=Increases, Blue=Decreases)', fontsize=13)
    
    for bar, ate in zip(bars, ates):
        ax1.annotate(f'{ate:.2f}', 
                    xy=(ate, bar.get_y() + bar.get_height()/2),
                    xytext=(5 if ate >= 0 else -5, 0),
                    textcoords='offset points',
                    ha='left' if ate >= 0 else 'right',
                    va='center', fontsize=10)
    
    # 2. CATE distributions
    ax2 = axes[0, 1]
    for result in all_results:
        sns.kdeplot(result['data']['cate'], ax=ax2, label=result['treatment_name'], linewidth=2)
    ax2.axvline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('CATE', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Distribution of Treatment Effects on Early Departures', fontsize=13)
    ax2.legend()
    ax2.set_xlim(-10, 10)
    
    # 3. Early departure rate by station (sample)
    ax3 = axes[1, 0]
    sample_data = all_results[0]['data']
    station_early = sample_data.groupby('station_name_en')['early_pct'].mean().sort_values(ascending=False).head(20)
    
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(station_early)))
    ax3.barh(station_early.index, station_early.values, color=colors)
    ax3.set_xlabel('Mean Early Departure %', fontsize=12)
    ax3.set_title('Top 20 Stations by Early Departure Rate', fontsize=13)
    ax3.invert_yaxis()
    
    # 4. Effect by region for high_temp
    ax4 = axes[1, 1]
    high_temp_result = next(r for r in all_results if r['treatment_name'] == 'high_temp')
    region_data = high_temp_result['data'][high_temp_result['data']['region'].notna()]
    
    sns.boxplot(x='region', y='cate', data=region_data, order=['South', 'Center', 'North'], 
                ax=ax4, palette='coolwarm')
    ax4.axhline(0, color='red', linestyle='--', linewidth=1)
    ax4.set_xlabel('Region', fontsize=12)
    ax4.set_ylabel('CATE', fontsize=12)
    ax4.set_title('Effect of High Temperature on Early Departures by Region', fontsize=13)
    
    plt.suptitle('Causal Forest Analysis: Weather Effects on Early Train Departures', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/early_departure_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: early_departure_summary.png")
    
    # Individual treatment plots
    for result in all_results:
        create_individual_plot(result, output_dir)


def create_individual_plot(result, output_dir):
    """Create individual plot for each treatment."""
    data = result['data']
    treatment_name = result['treatment_name']
    ate = result['ate']
    outcome_label = result['outcome_label']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # CATE distribution
    ax1 = axes[0, 0]
    sns.histplot(data['cate'], bins=50, ax=ax1, color='steelblue')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No effect')
    ax1.axvline(ate, color='green', linestyle='--', linewidth=2, label=f'ATE={ate:.2f}')
    ax1.set_xlabel('CATE', fontsize=11)
    ax1.set_title(f'Distribution of Effects on {outcome_label}', fontsize=12)
    ax1.legend()
    
    # By region
    ax2 = axes[0, 1]
    region_data = data[data['region'].notna()]
    sns.boxplot(x='region', y='cate', data=region_data, order=['South', 'Center', 'North'], 
                ax=ax2, palette='coolwarm')
    ax2.axhline(0, color='red', linestyle='--', linewidth=1)
    ax2.axhline(ate, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_title('Effect by Region', fontsize=12)
    
    # By season
    ax3 = axes[1, 0]
    sns.boxplot(x='season', y='cate', data=data, order=['Winter', 'Spring', 'Summer', 'Autumn'], 
                ax=ax3, palette='viridis')
    ax3.axhline(0, color='red', linestyle='--', linewidth=1)
    ax3.axhline(ate, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_title('Effect by Season', fontsize=12)
    
    # Top stations by effect
    ax4 = axes[1, 1]
    station_effects = data.groupby('station_name_en')['cate'].mean()
    top_stations = station_effects.nlargest(10)
    bottom_stations = station_effects.nsmallest(10)
    combined = pd.concat([top_stations, bottom_stations])
    
    colors = ['#d73027' if x > 0 else '#4575b4' for x in combined]
    ax4.barh(combined.index, combined.values, color=colors)
    ax4.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax4.axvline(ate, color='green', linestyle='--', linewidth=1, label=f'ATE={ate:.2f}')
    ax4.set_xlabel('CATE', fontsize=11)
    ax4.set_title('Top/Bottom 10 Stations by Effect', fontsize=12)
    ax4.legend()
    ax4.invert_yaxis()
    
    plt.suptitle(f'{TREATMENTS[treatment_name]["description"]}\nEffect on {outcome_label} | ATE = {ate:.3f}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/early_{treatment_name}_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: early_{treatment_name}_analysis.png")


def save_results(all_results, output_dir):
    """Save all results."""
    
    # Summary
    summary_data = []
    for result in all_results:
        summary_data.append({
            'treatment': result['treatment_name'],
            'outcome': result['outcome_label'],
            'threshold': result['threshold'],
            'treatment_rate': result['treatment_rate'],
            'ate': result['ate'],
            'cate_std': result['cate_std']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(f'{output_dir}/early_departure_treatment_comparison.csv', index=False)
    print(f"Saved: early_departure_treatment_comparison.csv")
    
    # Full data
    for result in all_results:
        result['data'].to_csv(f'{output_dir}/early_{result["treatment_name"]}_results.csv', index=False)
        print(f"Saved: early_{result['treatment_name']}_results.csv")
    
    # Report
    report = f"""
================================================================================
CAUSAL FOREST ANALYSIS - EARLY DEPARTURES
================================================================================
Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This analysis examines which subpopulations experience different effects
of weather conditions on EARLY TRAIN DEPARTURES (trains leaving before schedule).

SUMMARY OF TREATMENTS
=====================
"""
    for result in all_results:
        ate = result['ate']
        config = TREATMENTS[result['treatment_name']]
        
        report += f"""
{'-'*70}
TREATMENT: {config['description']}
{'-'*70}
Threshold: {result['threshold']:.2f}
Treatment Rate: {result['treatment_rate']:.1f}%

RESULT:
- ATE: {ate:.4f}
- Interpretation: Treatment {'increases' if ate > 0 else 'decreases'} early departures 
  by {abs(ate):.2f} percentage points on average.

TOP STATIONS WITH POSITIVE EFFECT (more early departures):
"""
        station_effects = result['data'].groupby('station_name_en')['cate'].mean()
        top_pos = station_effects.nlargest(5)
        for station, cate in top_pos.items():
            report += f"  - {station}: CATE = {cate:.3f}\n"
        
        report += "\nTOP STATIONS WITH NEGATIVE EFFECT (fewer early departures):\n"
        top_neg = station_effects.nsmallest(5)
        for station, cate in top_neg.items():
            report += f"  - {station}: CATE = {cate:.3f}\n"
    
    with open(f'{output_dir}/early_departure_report.txt', 'w') as f:
        f.write(report)
    print(f"Saved: early_departure_report.txt")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = f"/data/home/tomer.ri/236003Project/causal_forest_early_departure_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("\nLoading and preparing data...")
    df = load_and_prepare_data(DATA_PATH)
    data, le_station = create_features(df)
    
    print(f"Data loaded: {len(data)} observations")
    print(f"Mean early departure %: {data['early_pct'].mean():.2f}%")
    print(f"Mean delay %: {data['delay_pct'].mean():.2f}%")
    
    # Run analysis for each treatment
    all_results = []
    for treatment_name, treatment_config in TREATMENTS.items():
        result = run_causal_forest(
            data, treatment_name, treatment_config, 
            outcome_var='early_pct', 
            outcome_label='Early Departure %'
        )
        all_results.append(result)
        
        # Analyze stations
        station_effects = analyze_stations(result)
    
    # Create visualizations
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    create_visualizations(all_results, output_dir)
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    save_results(all_results, output_dir)
    
    # Summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}/")
    
    print("\nSUMMARY - EFFECT ON EARLY DEPARTURES:")
    for result in all_results:
        ate = result['ate']
        config = TREATMENTS[result['treatment_name']]
        print(f"\n{config['description']}:")
        print(f"  ATE = {ate:.3f} ({'increases' if ate > 0 else 'decreases'} early departures)")
