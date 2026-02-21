"""
Station Group Analysis - Causal Forest

Focused analysis on specific station groups:
1. Kiryat Haim
2. Valley Route (Haifa to Beit Shean)
3. Tel Aviv stations
4. Haifa stations
5. Beer Sheva stations
6. Airport station
7. Jerusalem station
8. Periphery stations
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
# STATION GROUPS DEFINITION
# =============================================================================

STATION_GROUPS = {
    'Kiryat Haim': {
        'stations': ['Kiryat Haim'],
        'description': 'Single station with extremely high early departure rate (63%)'
    },
    'Valley Route': {
        'stations': ['Haifa Hof HaCarmel', 'Atlit', 'Binyamina', 'Caesarea-Pardes Hanna', 
                    'Hadera West', 'Kfar Baruch', 'Afula', 'Beit Shean', 
                    'Yokneam-Kfar Yehoshua'],
        'description': 'Eastern route from Haifa area to Beit Shean through the valley'
    },
    'Tel Aviv Stations': {
        'stations': ['Tel Aviv Savidor Central', 'Tel Aviv HaShalom', 'Tel Aviv HaHagana',
                    'Tel Aviv University'],
        'description': 'Major Tel Aviv metropolitan stations'
    },
    'Haifa Stations': {
        'stations': ['Haifa Hof HaCarmel', 'Haifa Bat Galim', 'Haifa Center HaShmona',
                    'Lev HaMifratz', 'Kiryat Motzkin', 'Kiryat Haim', 
                    'Hutzot HaMifratz', 'Merkavit HaMifratz'],
        'description': 'Haifa metropolitan area stations'
    },
    'Beer Sheva Stations': {
        'stations': ['Beer Sheva Center', 'Beer Sheva North', 'Lehavim-Rahat', 'Dimona'],
        'description': 'Southern Beer Sheva area stations'
    },
    'Airport Station': {
        'stations': ['Ben Gurion Airport'],
        'description': 'International airport station'
    },
    'Jerusalem Stations': {
        'stations': ['Jerusalem Yitzhak Navon', 'Jerusalem Malha'],
        'description': 'Jerusalem area stations'
    },
    'Periphery Stations': {
        'stations': ['Nahariya', 'Akko', 'Karmiel', 'Ahihud', 'Netivot', 
                    'Ofakim', 'Sderot', 'Ashkelon', 'Kiryat Gat', 'Beit Shemesh'],
        'description': 'Stations in peripheral/remote areas'
    }
}

DATA_PATH = "/data/home/tomer.ri/236003Project/train_station_weather_combined.csv"

# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_and_prepare_data(filepath):
    """Load and prepare data."""
    df = pd.read_csv(filepath)
    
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
    pivot_df['early_pct'] = pivot_df['early_departure'] / pivot_df['total_trains'] * 100
    pivot_df['ontime_pct'] = pivot_df['on_time'] / pivot_df['total_trains'] * 100
    
    # Create derived features
    pivot_df['region'] = pd.cut(
        pivot_df['latitude'],
        bins=[30, 31.5, 32.3, 34],
        labels=['South', 'Center', 'North']
    )
    
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    pivot_df['season'] = pivot_df['hodesh'].apply(get_season)
    
    # Create treatment variables
    pivot_df['high_temp'] = (pivot_df['temp_mean'] > pivot_df['temp_mean'].median()).astype(int)
    nonzero_precip = pivot_df[pivot_df['precipitation_sum'] > 0]['precipitation_sum'].median()
    pivot_df['high_precip'] = (pivot_df['precipitation_sum'] > nonzero_precip).astype(int)
    pivot_df['high_wind'] = (pivot_df['windspeed_max'] > pivot_df['windspeed_max'].quantile(0.75)).astype(int)
    pivot_df['bad_weather'] = (pivot_df['weathercode_mode'] >= 3).astype(int)
    
    return pivot_df


def assign_station_group(data):
    """Assign each station to a group."""
    data = data.copy()
    data['station_group'] = 'Other'
    
    for group_name, group_info in STATION_GROUPS.items():
        mask = data['station_name_en'].isin(group_info['stations'])
        data.loc[mask, 'station_group'] = group_name
    
    return data


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def analyze_station_group(data, group_name, group_stations):
    """Analyze a specific station group."""
    
    group_data = data[data['station_name_en'].isin(group_stations)].copy()
    
    if len(group_data) == 0:
        return None
    
    results = {
        'group_name': group_name,
        'n_stations': len(group_data['station_name_en'].unique()),
        'n_observations': len(group_data),
        'stations': group_data['station_name_en'].unique().tolist()
    }
    
    # Basic statistics
    results['mean_delay_pct'] = group_data['delay_pct'].mean()
    results['std_delay_pct'] = group_data['delay_pct'].std()
    results['mean_early_pct'] = group_data['early_pct'].mean()
    results['std_early_pct'] = group_data['early_pct'].std()
    results['mean_ontime_pct'] = group_data['ontime_pct'].mean()
    
    # Weather correlations
    results['temp_delay_correlation'] = group_data['temp_mean'].corr(group_data['delay_pct'])
    results['temp_early_correlation'] = group_data['temp_mean'].corr(group_data['early_pct'])
    results['precip_delay_correlation'] = group_data['precipitation_sum'].corr(group_data['delay_pct'])
    results['precip_early_correlation'] = group_data['precipitation_sum'].corr(group_data['early_pct'])
    
    # Treatment effects (simple difference in means)
    for treatment in ['high_temp', 'high_precip', 'high_wind', 'bad_weather']:
        treated = group_data[group_data[treatment] == 1]['delay_pct'].mean()
        control = group_data[group_data[treatment] == 0]['delay_pct'].mean()
        results[f'{treatment}_delay_effect'] = treated - control
        
        treated_early = group_data[group_data[treatment] == 1]['early_pct'].mean()
        control_early = group_data[group_data[treatment] == 0]['early_pct'].mean()
        results[f'{treatment}_early_effect'] = treated_early - control_early
    
    # Seasonal breakdown
    seasonal_delay = group_data.groupby('season')['delay_pct'].mean()
    seasonal_early = group_data.groupby('season')['early_pct'].mean()
    results['seasonal_delay'] = seasonal_delay.to_dict()
    results['seasonal_early'] = seasonal_early.to_dict()
    
    # Yearly trends
    yearly_delay = group_data.groupby('shana')['delay_pct'].mean()
    yearly_early = group_data.groupby('shana')['early_pct'].mean()
    results['yearly_delay'] = yearly_delay.to_dict()
    results['yearly_early'] = yearly_early.to_dict()
    
    # Station-level breakdown
    station_stats = group_data.groupby('station_name_en').agg({
        'delay_pct': ['mean', 'std'],
        'early_pct': ['mean', 'std'],
        'total_trains': 'sum'
    })
    station_stats.columns = ['delay_mean', 'delay_std', 'early_mean', 'early_std', 'total_trains']
    results['station_breakdown'] = station_stats.to_dict('index')
    
    return results


def run_causal_forest_for_group(data, group_name, group_stations, outcome_var='delay_pct'):
    """Run Causal Forest analysis for a specific station group."""
    
    group_data = data[data['station_name_en'].isin(group_stations)].copy()
    
    if len(group_data) < 100:  # Need minimum samples for reliable results
        return None
    
    # Encode station
    le = LabelEncoder()
    group_data['station_encoded'] = le.fit_transform(group_data['station_name_en'])
    
    # Prepare data
    Y = group_data[outcome_var].values
    T = group_data['high_temp'].values  # Use high_temp as treatment
    X = group_data[['latitude', 'longitude', 'hodesh', 'station_encoded']].values
    W = group_data[['latitude', 'longitude', 'hodesh']].values
    
    # Fit model (n_estimators must be divisible by subforest_size=4)
    cf = CausalForestDML(
        n_estimators=52,  # Must be divisible by 4
        min_samples_leaf=5,
        max_depth=5,
        random_state=42,
        cv=2
    )
    cf.fit(Y, T, X=X, W=W)
    
    cate = cf.effect(X)
    group_data['cate'] = cate
    
    return {
        'ate': cate.mean(),
        'cate_std': cate.std(),
        'cate_min': cate.min(),
        'cate_max': cate.max(),
        'data': group_data
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_visualizations(all_results, data, output_dir):
    """Create visualizations for station group analysis."""
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Summary comparison of all groups
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # Delay percentage by group
    ax1 = axes[0, 0]
    groups = [r['group_name'] for r in all_results if r is not None]
    delays = [r['mean_delay_pct'] for r in all_results if r is not None]
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(groups)))
    
    bars = ax1.barh(groups, delays, color=colors)
    ax1.set_xlabel('Mean Delay %', fontsize=12)
    ax1.set_title('Delay Rate by Station Group', fontsize=13)
    ax1.axvline(data['delay_pct'].mean(), color='red', linestyle='--', label=f'Overall: {data["delay_pct"].mean():.1f}%')
    ax1.legend()
    
    for bar, val in zip(bars, delays):
        ax1.annotate(f'{val:.1f}%', xy=(val, bar.get_y() + bar.get_height()/2),
                    xytext=(3, 0), textcoords='offset points', va='center', fontsize=10)
    
    # Early departure by group
    ax2 = axes[0, 1]
    early = [r['mean_early_pct'] for r in all_results if r is not None]
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(groups)))
    
    bars = ax2.barh(groups, early, color=colors)
    ax2.set_xlabel('Mean Early Departure %', fontsize=12)
    ax2.set_title('Early Departure Rate by Station Group', fontsize=13)
    ax2.axvline(data['early_pct'].mean(), color='red', linestyle='--', label=f'Overall: {data["early_pct"].mean():.1f}%')
    ax2.legend()
    
    for bar, val in zip(bars, early):
        ax2.annotate(f'{val:.1f}%', xy=(val, bar.get_y() + bar.get_height()/2),
                    xytext=(3, 0), textcoords='offset points', va='center', fontsize=10)
    
    # Temperature effect on delays by group
    ax3 = axes[1, 0]
    temp_effects = [r['high_temp_delay_effect'] for r in all_results if r is not None]
    colors = ['#d73027' if x > 0 else '#4575b4' for x in temp_effects]
    
    bars = ax3.barh(groups, temp_effects, color=colors)
    ax3.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel('Effect of High Temperature on Delay %', fontsize=12)
    ax3.set_title('High Temp Effect on Delays by Group\n(Red=Increases, Blue=Decreases)', fontsize=13)
    
    # Temperature effect on early departures by group
    ax4 = axes[1, 1]
    temp_early_effects = [r['high_temp_early_effect'] for r in all_results if r is not None]
    colors = ['#d73027' if x > 0 else '#4575b4' for x in temp_early_effects]
    
    bars = ax4.barh(groups, temp_early_effects, color=colors)
    ax4.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_xlabel('Effect of High Temperature on Early Departure %', fontsize=12)
    ax4.set_title('High Temp Effect on Early Departures by Group\n(Red=Increases, Blue=Decreases)', fontsize=13)
    
    plt.suptitle('Station Group Analysis Summary', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/station_group_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: station_group_summary.png")
    
    # 2. Individual group plots
    for result in all_results:
        if result is None:
            continue
        create_group_detail_plot(result, data, output_dir)
    
    # 3. Weather effect comparison across groups
    create_weather_effect_comparison(all_results, output_dir)
    
    # 4. Geographic plot
    create_geographic_plot(data, output_dir)


def create_group_detail_plot(result, full_data, output_dir):
    """Create detailed plot for a station group."""
    
    group_name = result['group_name']
    safe_name = group_name.replace(' ', '_').lower()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Station breakdown
    ax1 = axes[0, 0]
    station_data = result['station_breakdown']
    stations = list(station_data.keys())
    delays = [station_data[s]['delay_mean'] for s in stations]
    
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(stations)))
    ax1.barh(stations, delays, color=colors)
    ax1.set_xlabel('Mean Delay %', fontsize=11)
    ax1.set_title('Delay Rate by Station', fontsize=12)
    ax1.axvline(result['mean_delay_pct'], color='red', linestyle='--', label=f'Group mean: {result["mean_delay_pct"]:.1f}%')
    ax1.legend()
    ax1.invert_yaxis()
    
    # Early departure by station
    ax2 = axes[0, 1]
    early = [station_data[s]['early_mean'] for s in stations]
    
    ax2.barh(stations, early, color=colors)
    ax2.set_xlabel('Mean Early Departure %', fontsize=11)
    ax2.set_title('Early Departure Rate by Station', fontsize=12)
    ax2.axvline(result['mean_early_pct'], color='red', linestyle='--', label=f'Group mean: {result["mean_early_pct"]:.1f}%')
    ax2.legend()
    ax2.invert_yaxis()
    
    # Seasonal pattern
    ax3 = axes[1, 0]
    seasons = ['Winter', 'Spring', 'Summer', 'Autumn']
    seasonal_delay = [result['seasonal_delay'].get(s, 0) for s in seasons]
    seasonal_early = [result['seasonal_early'].get(s, 0) for s in seasons]
    
    x = np.arange(len(seasons))
    width = 0.35
    ax3.bar(x - width/2, seasonal_delay, width, label='Delay %', color='#d73027')
    ax3.bar(x + width/2, seasonal_early, width, label='Early %', color='#4575b4')
    ax3.set_xticks(x)
    ax3.set_xticklabels(seasons)
    ax3.set_ylabel('Percentage', fontsize=11)
    ax3.set_title('Seasonal Pattern', fontsize=12)
    ax3.legend()
    
    # Weather effects
    ax4 = axes[1, 1]
    treatments = ['high_temp', 'high_precip', 'high_wind', 'bad_weather']
    labels = ['High Temp', 'High Precip', 'High Wind', 'Bad Weather']
    delay_effects = [result[f'{t}_delay_effect'] for t in treatments]
    early_effects = [result[f'{t}_early_effect'] for t in treatments]
    
    x = np.arange(len(labels))
    ax4.bar(x - width/2, delay_effects, width, label='Effect on Delays', color='#d73027')
    ax4.bar(x + width/2, early_effects, width, label='Effect on Early Dep.', color='#4575b4')
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=15)
    ax4.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_ylabel('Effect (percentage points)', fontsize=11)
    ax4.set_title('Weather Treatment Effects', fontsize=12)
    ax4.legend()
    
    plt.suptitle(f'{group_name}\n{STATION_GROUPS[group_name]["description"]}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{safe_name}_detail.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {safe_name}_detail.png")


def create_weather_effect_comparison(all_results, output_dir):
    """Create weather effect comparison across all groups."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    groups = [r['group_name'] for r in all_results if r is not None]
    
    treatments = [
        ('high_temp', 'High Temperature'),
        ('high_precip', 'High Precipitation'),
        ('high_wind', 'High Wind'),
        ('bad_weather', 'Bad Weather')
    ]
    
    for idx, (treatment, label) in enumerate(treatments):
        ax = axes[idx // 2, idx % 2]
        
        delay_effects = [r[f'{treatment}_delay_effect'] for r in all_results if r is not None]
        early_effects = [r[f'{treatment}_early_effect'] for r in all_results if r is not None]
        
        x = np.arange(len(groups))
        width = 0.35
        
        ax.bar(x - width/2, delay_effects, width, label='Delay Effect', color='#d73027', alpha=0.8)
        ax.bar(x + width/2, early_effects, width, label='Early Dep. Effect', color='#4575b4', alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right', fontsize=9)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('Effect (pp)', fontsize=11)
        ax.set_title(f'{label} Effect by Station Group', fontsize=12)
        ax.legend(loc='best', fontsize=9)
    
    plt.suptitle('Weather Effects Comparison Across Station Groups', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/weather_effects_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: weather_effects_comparison.png")


def create_geographic_plot(data, output_dir):
    """Create geographic plot showing station groups."""
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Color mapping for groups
    group_colors = {
        'Kiryat Haim': '#e41a1c',
        'Valley Route': '#377eb8',
        'Tel Aviv Stations': '#4daf4a',
        'Haifa Stations': '#984ea3',
        'Beer Sheva Stations': '#ff7f00',
        'Airport Station': '#ffff33',
        'Jerusalem Stations': '#a65628',
        'Periphery Stations': '#f781bf',
        'Other': '#999999'
    }
    
    grouped = data.assign(group=data['station_group'])
    
    for group, color in group_colors.items():
        group_data = grouped[grouped['station_group'] == group]
        if len(group_data) > 0:
            ax.scatter(group_data['longitude'], group_data['latitude'],
                      c=color, label=group, alpha=0.7, s=50)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Station Groups Geographic Distribution', fontsize=14)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/station_groups_geographic.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: station_groups_geographic.png")


def save_results(all_results, cf_results, output_dir):
    """Save all results to files."""
    
    # Summary table
    summary_data = []
    for result in all_results:
        if result is None:
            continue
        summary_data.append({
            'group': result['group_name'],
            'n_stations': result['n_stations'],
            'n_observations': result['n_observations'],
            'mean_delay_pct': round(result['mean_delay_pct'], 2),
            'mean_early_pct': round(result['mean_early_pct'], 2),
            'mean_ontime_pct': round(result['mean_ontime_pct'], 2),
            'high_temp_delay_effect': round(result['high_temp_delay_effect'], 3),
            'high_temp_early_effect': round(result['high_temp_early_effect'], 3),
            'high_precip_delay_effect': round(result['high_precip_delay_effect'], 3),
            'high_precip_early_effect': round(result['high_precip_early_effect'], 3),
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(f'{output_dir}/station_group_summary.csv', index=False)
    print(f"Saved: station_group_summary.csv")
    
    # Detailed report
    report = f"""
================================================================================
STATION GROUP ANALYSIS REPORT
================================================================================
Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This analysis examines train delay and early departure patterns for specific
station groups in the Israeli railway network.

STATION GROUPS ANALYZED
=======================
"""
    
    for result in all_results:
        if result is None:
            continue
        
        report += f"""
{'='*70}
{result['group_name'].upper()}
{'='*70}
Description: {STATION_GROUPS[result['group_name']]['description']}
Stations: {', '.join(result['stations'])}

PERFORMANCE METRICS
-------------------
- Mean Delay %: {result['mean_delay_pct']:.2f}%
- Mean Early Departure %: {result['mean_early_pct']:.2f}%
- Mean On-Time %: {result['mean_ontime_pct']:.2f}%

WEATHER CORRELATIONS
--------------------
- Temperature vs Delay: {result['temp_delay_correlation']:.3f}
- Temperature vs Early Departure: {result['temp_early_correlation']:.3f}
- Precipitation vs Delay: {result['precip_delay_correlation']:.3f}
- Precipitation vs Early Departure: {result['precip_early_correlation']:.3f}

WEATHER TREATMENT EFFECTS
-------------------------
Effect on DELAYS:
- High Temperature: {result['high_temp_delay_effect']:.3f} pp
- High Precipitation: {result['high_precip_delay_effect']:.3f} pp
- High Wind: {result['high_wind_delay_effect']:.3f} pp
- Bad Weather: {result['bad_weather_delay_effect']:.3f} pp

Effect on EARLY DEPARTURES:
- High Temperature: {result['high_temp_early_effect']:.3f} pp
- High Precipitation: {result['high_precip_early_effect']:.3f} pp
- High Wind: {result['high_wind_early_effect']:.3f} pp
- Bad Weather: {result['bad_weather_early_effect']:.3f} pp

SEASONAL PATTERNS (Delay %)
---------------------------
"""
        for season, val in result['seasonal_delay'].items():
            report += f"- {season}: {val:.2f}%\n"
        
        report += "\nSTATION BREAKDOWN\n-----------------\n"
        for station, stats in result['station_breakdown'].items():
            report += f"- {station}: Delay={stats['delay_mean']:.1f}%, Early={stats['early_mean']:.1f}%\n"
    
    report += """
================================================================================
KEY INSIGHTS
================================================================================
"""
    
    # Find notable patterns
    sorted_by_delay = sorted([r for r in all_results if r], key=lambda x: x['mean_delay_pct'], reverse=True)
    sorted_by_early = sorted([r for r in all_results if r], key=lambda x: x['mean_early_pct'], reverse=True)
    
    report += f"""
HIGHEST DELAY RATES:
1. {sorted_by_delay[0]['group_name']}: {sorted_by_delay[0]['mean_delay_pct']:.1f}%
2. {sorted_by_delay[1]['group_name']}: {sorted_by_delay[1]['mean_delay_pct']:.1f}%
3. {sorted_by_delay[2]['group_name']}: {sorted_by_delay[2]['mean_delay_pct']:.1f}%

HIGHEST EARLY DEPARTURE RATES:
1. {sorted_by_early[0]['group_name']}: {sorted_by_early[0]['mean_early_pct']:.1f}%
2. {sorted_by_early[1]['group_name']}: {sorted_by_early[1]['mean_early_pct']:.1f}%
3. {sorted_by_early[2]['group_name']}: {sorted_by_early[2]['mean_early_pct']:.1f}%
"""
    
    with open(f'{output_dir}/station_group_report.txt', 'w') as f:
        f.write(report)
    print(f"Saved: station_group_report.txt")
    
    # README
    readme = f"""# Station Group Analysis

## Run Date
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Station Groups Analyzed
{chr(10).join([f"- **{name}**: {info['description']}" for name, info in STATION_GROUPS.items()])}

## Files
- `station_group_summary.csv` - Summary statistics for all groups
- `station_group_report.txt` - Detailed analysis report
- `station_group_summary.png` - Visual comparison of groups
- `weather_effects_comparison.png` - Weather effects across groups
- `station_groups_geographic.png` - Map of station locations
- Individual `*_detail.png` files for each group

## Key Findings
See `station_group_report.txt` for detailed insights.
"""
    
    with open(f'{output_dir}/README.md', 'w') as f:
        f.write(readme)
    print(f"Saved: README.md")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = f"/data/home/tomer.ri/236003Project/station_group_analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("\nLoading and preparing data...")
    data = load_and_prepare_data(DATA_PATH)
    data = assign_station_group(data)
    
    print(f"Data loaded: {len(data)} observations")
    print(f"Unique stations: {data['station_name_en'].nunique()}")
    
    # List all stations
    print("\nAll stations in data:")
    for station in sorted(data['station_name_en'].unique()):
        print(f"  - {station}")
    
    # Analyze each group
    print("\n" + "="*70)
    print("ANALYZING STATION GROUPS")
    print("="*70)
    
    all_results = []
    cf_results = {}
    
    for group_name, group_info in STATION_GROUPS.items():
        print(f"\n--- {group_name} ---")
        print(f"Expected stations: {group_info['stations']}")
        
        # Check which stations exist
        existing = [s for s in group_info['stations'] if s in data['station_name_en'].values]
        missing = [s for s in group_info['stations'] if s not in data['station_name_en'].values]
        
        if missing:
            print(f"Missing stations: {missing}")
        if existing:
            print(f"Found stations: {existing}")
        
        result = analyze_station_group(data, group_name, existing)
        if result:
            all_results.append(result)
            print(f"  Delay: {result['mean_delay_pct']:.1f}%, Early: {result['mean_early_pct']:.1f}%")
            
            # Run Causal Forest if enough data
            cf = run_causal_forest_for_group(data, group_name, existing)
            if cf:
                cf_results[group_name] = cf
                print(f"  Causal Forest ATE (temp→delay): {cf['ate']:.3f}")
    
    # Create visualizations
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    create_visualizations(all_results, data, output_dir)
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    save_results(all_results, cf_results, output_dir)
    
    # Summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}/")
    
    print("\nSUMMARY BY GROUP:")
    print("-" * 70)
    print(f"{'Group':<25} {'Delay %':>10} {'Early %':>10} {'On-Time %':>10}")
    print("-" * 70)
    for r in sorted(all_results, key=lambda x: x['mean_delay_pct'], reverse=True):
        print(f"{r['group_name']:<25} {r['mean_delay_pct']:>10.1f} {r['mean_early_pct']:>10.1f} {r['mean_ontime_pct']:>10.1f}")
