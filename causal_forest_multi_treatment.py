"""
Causal Forest Multi-Treatment Analysis

This script tests multiple treatment variables to find subpopulations
where the effect CONTRADICTS the common/average behavior.

Treatments tested:
1. High Temperature (temp_mean > median)
2. High Precipitation (precipitation_sum > median of non-zero values)
3. High Wind Speed (windspeed_max > median)
4. Bad Weather Code (weathercode_mode >= 3 - rain/snow conditions)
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
        'hypothesis': 'High temperature causes more delays (heat affects infrastructure)'
    },
    'high_precipitation': {
        'variable': 'precipitation_sum',
        'threshold_method': 'median_nonzero',  # median of non-zero values
        'description': 'High Precipitation (> median of rainy days)',
        'hypothesis': 'Rain causes more delays (wet tracks, reduced visibility)'
    },
    'high_wind': {
        'variable': 'windspeed_max',
        'threshold_method': 'percentile_75',
        'description': 'High Wind Speed (> 75th percentile)',
        'hypothesis': 'High wind causes more delays (safety concerns)'
    },
    'bad_weather': {
        'variable': 'weathercode_mode',
        'threshold_method': 'categorical',  # >= 3 is rain/adverse conditions
        'threshold_value': 3,
        'description': 'Bad Weather Conditions (rain/snow codes)',
        'hypothesis': 'Adverse weather causes more delays'
    }
}

X_FEATURES = ['latitude', 'longitude', 'hodesh', 'station_encoded',
              'region_encoded', 'season_encoded']

W_FEATURES = ['latitude', 'longitude', 'hodesh']


# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_and_prepare_data(filepath):
    """Load and prepare data."""
    df = pd.read_csv(filepath)
    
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
    
    pivot_df = pivot_df.fillna(0)
    
    status_cols = ['delay', 'on_time', 'early_departure']
    available_cols = [col for col in status_cols if col in pivot_df.columns]
    
    pivot_df['total_trains'] = pivot_df[available_cols].sum(axis=1)
    pivot_df['delay_pct'] = pivot_df['delay'] / pivot_df['total_trains'] * 100
    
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

def run_causal_forest_for_treatment(data, treatment_name, treatment_config):
    """Run Causal Forest for a specific treatment."""
    
    print(f"\n{'='*70}")
    print(f"TREATMENT: {treatment_config['description']}")
    print(f"Hypothesis: {treatment_config['hypothesis']}")
    print(f"{'='*70}")
    
    # Create treatment
    treatment, threshold = create_treatment(data, treatment_config)
    data = data.copy()
    data['treatment'] = treatment
    
    # Prepare matrices
    T = treatment.values
    Y = data['delay_pct'].values
    X = data[X_FEATURES].values
    W = data[W_FEATURES].values
    
    treatment_rate = T.mean() * 100
    print(f"Threshold: {threshold:.2f}")
    print(f"Treatment rate: {treatment_rate:.1f}%")
    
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
        'threshold': threshold,
        'treatment_rate': treatment_rate,
        'ate': ate,
        'cate_std': cate.std(),
        'cate_min': cate.min(),
        'cate_max': cate.max(),
        'data': data,
        'model': cf
    }


def find_contradicting_subpopulations(result):
    """Find subpopulations where effect contradicts the average."""
    
    data = result['data']
    ate = result['ate']
    treatment_name = result['treatment_name']
    
    contradictions = {
        'by_station': [],
        'by_region': [],
        'by_season': [],
        'by_year': []
    }
    
    # Define what "contradicting" means
    # If ATE < 0 (treatment decreases delays), contradiction = positive CATE
    # If ATE > 0 (treatment increases delays), contradiction = negative CATE
    
    print(f"\n--- Contradicting Subpopulations (opposite to ATE={ate:.3f}) ---")
    
    # By Station
    station_effects = data.groupby('station_name_en').agg({
        'cate': ['mean', 'std', 'count'],
        'region': 'first'
    })
    station_effects.columns = ['cate_mean', 'cate_std', 'count', 'region']
    
    if ate < 0:
        # ATE negative, look for positive effects (contradictions)
        contradicting_stations = station_effects[station_effects['cate_mean'] > 0].copy()
        contradicting_stations['contradiction_strength'] = contradicting_stations['cate_mean']
    else:
        # ATE positive, look for negative effects (contradictions)
        contradicting_stations = station_effects[station_effects['cate_mean'] < 0].copy()
        contradicting_stations['contradiction_strength'] = -contradicting_stations['cate_mean']
    
    contradicting_stations = contradicting_stations.sort_values('contradiction_strength', ascending=False)
    
    if len(contradicting_stations) > 0:
        print(f"\nStations with OPPOSITE effect to average:")
        print(contradicting_stations.head(10).to_string())
        contradictions['by_station'] = contradicting_stations.head(10).reset_index()
    
    # By Region
    region_effects = data.groupby('region')['cate'].mean()
    contradicting_regions = region_effects[(region_effects > 0) if ate < 0 else (region_effects < 0)]
    if len(contradicting_regions) > 0:
        print(f"\nRegions with OPPOSITE effect: {contradicting_regions.to_dict()}")
        contradictions['by_region'] = contradicting_regions
    
    # By Season
    season_effects = data.groupby('season')['cate'].mean()
    contradicting_seasons = season_effects[(season_effects > 0) if ate < 0 else (season_effects < 0)]
    if len(contradicting_seasons) > 0:
        print(f"\nSeasons with OPPOSITE effect: {contradicting_seasons.to_dict()}")
        contradictions['by_season'] = contradicting_seasons
    
    # By Year
    year_effects = data.groupby('shana')['cate'].mean()
    contradicting_years = year_effects[(year_effects > 0) if ate < 0 else (year_effects < 0)]
    if len(contradicting_years) > 0:
        print(f"\nYears with OPPOSITE effect: {contradicting_years.to_dict()}")
        contradictions['by_year'] = contradicting_years
    
    return contradictions


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_summary_visualization(all_results, output_dir):
    """Create summary visualization for all treatments."""
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. ATE Comparison across treatments
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # ATE bar chart
    ax1 = axes[0, 0]
    treatment_names = [r['treatment_name'] for r in all_results]
    ates = [r['ate'] for r in all_results]
    colors = ['#d73027' if ate > 0 else '#4575b4' for ate in ates]
    
    bars = ax1.barh(treatment_names, ates, color=colors)
    ax1.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Average Treatment Effect (ATE)', fontsize=12)
    ax1.set_title('Average Treatment Effect by Treatment Type\n(Red=Increases Delays, Blue=Decreases Delays)', fontsize=13)
    
    # Add value labels
    for bar, ate in zip(bars, ates):
        ax1.annotate(f'{ate:.2f}', 
                    xy=(ate, bar.get_y() + bar.get_height()/2),
                    xytext=(5 if ate >= 0 else -5, 0),
                    textcoords='offset points',
                    ha='left' if ate >= 0 else 'right',
                    va='center', fontsize=10)
    
    # 2. CATE distributions for all treatments
    ax2 = axes[0, 1]
    for i, result in enumerate(all_results):
        data = result['data']
        sns.kdeplot(data['cate'], ax=ax2, label=result['treatment_name'], linewidth=2)
    ax2.axvline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('CATE', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Distribution of Treatment Effects by Treatment Type', fontsize=13)
    ax2.legend()
    ax2.set_xlim(-15, 15)
    
    # 3. Summary table of contradictions
    ax3 = axes[1, 0]
    ax3.axis('off')
    
    table_data = []
    for result in all_results:
        contradictions = find_contradicting_subpopulations_silent(result)
        n_stations = len(contradictions.get('stations', []))
        n_regions = len(contradictions.get('regions', []))
        n_seasons = len(contradictions.get('seasons', []))
        
        table_data.append([
            result['treatment_name'],
            f"{result['ate']:.3f}",
            f"{result['cate_std']:.3f}",
            n_stations,
            n_regions,
            n_seasons
        ])
    
    table = ax3.table(
        cellText=table_data,
        colLabels=['Treatment', 'ATE', 'CATE Std', 'Contradicting\nStations', 'Contradicting\nRegions', 'Contradicting\nSeasons'],
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    ax3.set_title('Summary of Contradicting Subpopulations', fontsize=13, pad=20)
    
    # 4. Strongest contradictions
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Find top contradicting stations across all treatments
    all_contradictions = []
    for result in all_results:
        data = result['data']
        ate = result['ate']
        station_effects = data.groupby('station_name_en')['cate'].mean()
        
        for station, cate in station_effects.items():
            if (ate < 0 and cate > 0) or (ate > 0 and cate < 0):
                all_contradictions.append({
                    'treatment': result['treatment_name'],
                    'station': station,
                    'ate': ate,
                    'cate': cate,
                    'contradiction_strength': abs(cate - ate)
                })
    
    if all_contradictions:
        df_contradictions = pd.DataFrame(all_contradictions).nlargest(10, 'contradiction_strength')
        
        table_data2 = df_contradictions[['treatment', 'station', 'ate', 'cate']].values.tolist()
        table2 = ax4.table(
            cellText=[[row[0], row[1], f"{row[2]:.2f}", f"{row[3]:.2f}"] for row in table_data2],
            colLabels=['Treatment', 'Station', 'ATE', 'Station CATE'],
            loc='center',
            cellLoc='center'
        )
        table2.auto_set_font_size(False)
        table2.set_fontsize(9)
        table2.scale(1.1, 1.6)
        ax4.set_title('Top 10 Strongest Contradictions\n(Station effect opposite to average)', fontsize=13, pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/multi_treatment_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: multi_treatment_summary.png")
    
    # Individual treatment plots
    for result in all_results:
        create_individual_treatment_plot(result, output_dir)


def find_contradicting_subpopulations_silent(result):
    """Silent version for counting contradictions."""
    data = result['data']
    ate = result['ate']
    
    contradictions = {'stations': [], 'regions': [], 'seasons': []}
    
    station_effects = data.groupby('station_name_en')['cate'].mean()
    if ate < 0:
        contradictions['stations'] = station_effects[station_effects > 0].index.tolist()
    else:
        contradictions['stations'] = station_effects[station_effects < 0].index.tolist()
    
    region_effects = data.groupby('region')['cate'].mean()
    if ate < 0:
        contradictions['regions'] = region_effects[region_effects > 0].index.tolist()
    else:
        contradictions['regions'] = region_effects[region_effects < 0].index.tolist()
    
    season_effects = data.groupby('season')['cate'].mean()
    if ate < 0:
        contradictions['seasons'] = season_effects[season_effects > 0].index.tolist()
    else:
        contradictions['seasons'] = season_effects[season_effects < 0].index.tolist()
    
    return contradictions


def create_individual_treatment_plot(result, output_dir):
    """Create individual plot for each treatment."""
    
    data = result['data']
    treatment_name = result['treatment_name']
    ate = result['ate']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # CATE distribution
    ax1 = axes[0, 0]
    sns.histplot(data['cate'], bins=50, ax=ax1, color='steelblue')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No effect')
    ax1.axvline(ate, color='green', linestyle='--', linewidth=2, label=f'ATE={ate:.2f}')
    ax1.set_xlabel('CATE', fontsize=11)
    ax1.set_title('Distribution of Treatment Effects', fontsize=12)
    ax1.legend()
    
    # By region with contradiction highlighting
    ax2 = axes[0, 1]
    region_order = ['South', 'Center', 'North']
    region_data = data[data['region'].notna()]
    
    # Color based on contradiction
    region_means = region_data.groupby('region')['cate'].mean()
    palette = {}
    for r in region_order:
        if r in region_means.index:
            palette[r] = '#d73027' if (ate < 0 and region_means[r] > 0) or (ate > 0 and region_means[r] < 0) else '#4575b4'
        else:
            palette[r] = '#4575b4'
    
    sns.boxplot(x='region', y='cate', data=region_data, order=region_order, ax=ax2, palette=palette)
    ax2.axhline(0, color='red', linestyle='--', linewidth=1)
    ax2.axhline(ate, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_title('Effect by Region (Red=Contradiction)', fontsize=12)
    
    # By season with contradiction highlighting
    ax3 = axes[1, 0]
    season_order = ['Winter', 'Spring', 'Summer', 'Autumn']
    season_means = data.groupby('season')['cate'].mean()
    palette = {}
    for s in season_order:
        if s in season_means.index:
            palette[s] = '#d73027' if (ate < 0 and season_means[s] > 0) or (ate > 0 and season_means[s] < 0) else '#4575b4'
        else:
            palette[s] = '#4575b4'
    
    sns.boxplot(x='season', y='cate', data=data, order=season_order, ax=ax3, palette=palette)
    ax3.axhline(0, color='red', linestyle='--', linewidth=1)
    ax3.axhline(ate, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_title('Effect by Season (Red=Contradiction)', fontsize=12)
    
    # Top contradicting stations
    ax4 = axes[1, 1]
    station_effects = data.groupby('station_name_en')['cate'].mean().reset_index()
    station_effects.columns = ['station', 'cate']
    
    if ate < 0:
        contradicting = station_effects[station_effects['cate'] > 0].nlargest(10, 'cate')
    else:
        contradicting = station_effects[station_effects['cate'] < 0].nsmallest(10, 'cate')
    
    if len(contradicting) > 0:
        colors = ['#d73027'] * len(contradicting)
        ax4.barh(contradicting['station'], contradicting['cate'], color=colors)
        ax4.axvline(0, color='black', linestyle='-', linewidth=0.5)
        ax4.axvline(ate, color='green', linestyle='--', linewidth=1, label=f'ATE={ate:.2f}')
        ax4.set_xlabel('CATE', fontsize=11)
        ax4.set_title('Top Contradicting Stations (Opposite to ATE)', fontsize=12)
        ax4.legend()
        ax4.invert_yaxis()
    else:
        ax4.text(0.5, 0.5, 'No contradicting stations found', ha='center', va='center', fontsize=12)
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
    
    plt.suptitle(f'{TREATMENTS[treatment_name]["description"]}\nATE = {ate:.3f}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{treatment_name}_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {treatment_name}_analysis.png")


def save_results(all_results, output_dir):
    """Save all results to files."""
    
    # Summary CSV
    summary_data = []
    for result in all_results:
        summary_data.append({
            'treatment': result['treatment_name'],
            'description': TREATMENTS[result['treatment_name']]['description'],
            'hypothesis': TREATMENTS[result['treatment_name']]['hypothesis'],
            'threshold': result['threshold'],
            'treatment_rate': result['treatment_rate'],
            'ate': result['ate'],
            'cate_std': result['cate_std'],
            'cate_min': result['cate_min'],
            'cate_max': result['cate_max']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(f'{output_dir}/treatment_comparison.csv', index=False)
    print(f"Saved: treatment_comparison.csv")
    
    # Detailed contradictions report
    report = f"""
================================================================================
MULTI-TREATMENT CAUSAL FOREST ANALYSIS - CONTRADICTING TRENDS REPORT
================================================================================
Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Data: {DATA_PATH}

SUMMARY OF ALL TREATMENTS
=========================

"""
    for result in all_results:
        ate = result['ate']
        treatment_name = result['treatment_name']
        config = TREATMENTS[treatment_name]
        
        report += f"""
{'-'*70}
TREATMENT: {config['description']}
{'-'*70}
Variable: {config['variable']}
Threshold: {result['threshold']:.2f}
Treatment Rate: {result['treatment_rate']:.1f}%
Hypothesis: {config['hypothesis']}

RESULTS:
- ATE: {ate:.4f}
- Interpretation: {'CONFIRMS' if (ate > 0) else 'CONTRADICTS'} hypothesis
  (Treatment {'increases' if ate > 0 else 'decreases'} delays by {abs(ate):.2f} percentage points on average)

CONTRADICTING SUBPOPULATIONS:
"""
        contradictions = find_contradicting_subpopulations_silent(result)
        report += f"- Contradicting Stations: {len(contradictions['stations'])}\n"
        if contradictions['stations'][:5]:
            report += f"  Top 5: {', '.join(contradictions['stations'][:5])}\n"
        report += f"- Contradicting Regions: {contradictions['regions']}\n"
        report += f"- Contradicting Seasons: {contradictions['seasons']}\n"
    
    report += """
================================================================================
KEY INSIGHTS - CONTRADICTING TRENDS
================================================================================

"""
    
    # Find most interesting contradictions
    all_contradictions = []
    for result in all_results:
        data = result['data']
        ate = result['ate']
        station_effects = data.groupby('station_name_en')['cate'].mean()
        
        for station, cate in station_effects.items():
            if (ate < 0 and cate > 0) or (ate > 0 and cate < 0):
                all_contradictions.append({
                    'treatment': result['treatment_name'],
                    'station': station,
                    'ate': ate,
                    'cate': cate,
                    'contradiction_strength': abs(cate - ate)
                })
    
    if all_contradictions:
        df_c = pd.DataFrame(all_contradictions).nlargest(20, 'contradiction_strength')
        report += "TOP 20 STRONGEST CONTRADICTIONS (Station effects opposite to average):\n\n"
        report += df_c.to_string(index=False)
    
    with open(f'{output_dir}/contradicting_trends_report.txt', 'w') as f:
        f.write(report)
    print(f"Saved: contradicting_trends_report.txt")
    
    # Save full data with CATEs for all treatments
    for result in all_results:
        result['data'].to_csv(f'{output_dir}/{result["treatment_name"]}_results.csv', index=False)
        print(f"Saved: {result['treatment_name']}_results.csv")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = f"/data/home/tomer.ri/236003Project/causal_forest_multi_treatment_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("\nLoading and preparing data...")
    df = load_and_prepare_data(DATA_PATH)
    data, le_station = create_features(df)
    print(f"Data loaded: {len(data)} observations")
    
    # Run analysis for each treatment
    all_results = []
    for treatment_name, treatment_config in TREATMENTS.items():
        result = run_causal_forest_for_treatment(data, treatment_name, treatment_config)
        all_results.append(result)
        
        # Find contradictions
        print("\n" + "-"*70)
        contradictions = find_contradicting_subpopulations(result)
    
    # Create visualizations
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    create_summary_visualization(all_results, output_dir)
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    save_results(all_results, output_dir)
    
    # Final summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}/")
    print("\nSUMMARY OF FINDINGS:")
    for result in all_results:
        ate = result['ate']
        config = TREATMENTS[result['treatment_name']]
        contradictions = find_contradicting_subpopulations_silent(result)
        
        status = "✓ CONFIRMS" if (config['hypothesis'].find('more delays') > 0 and ate > 0) or \
                                 (config['hypothesis'].find('more delays') == -1 and ate < 0) else "✗ CONTRADICTS"
        
        print(f"\n{config['description']}:")
        print(f"  ATE = {ate:.3f}")
        print(f"  {len(contradictions['stations'])} stations show OPPOSITE effect")
