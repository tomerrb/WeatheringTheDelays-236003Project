"""
Comprehensive Station Group & Time Period Analysis

Includes:
- Corrected station group classifications
- All weather treatments (temp, rain, wind, weather code)
- Time period subpopulations (COVID-19, Oct 7 War)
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
# CORRECTED STATION GROUPS
# =============================================================================

STATION_GROUPS = {
    'Kiryat Haim': {
        'stations': ['Kiryat Haim'],
        'description': 'Single station with extremely high early departure rate (63%)'
    },
    'Valley Route': {
        # CORRECTED: Only the actual Valley Route stations (Haifa-Beit Shean line)
        'stations': ['Kfar Baruch', 'Afula', 'Beit Shean', 'Yokneam-Kfar Yehoshua'],
        'description': 'Eastern Valley route from Haifa Junction to Beit Shean'
    },
    'Coastal Route North': {
        # Stations previously misclassified as Valley Route
        'stations': ['Haifa Hof HaCarmel', 'Atlit', 'Binyamina', 'Caesarea-Pardes Hanna', 'Hadera West'],
        'description': 'Coastal route from Haifa south to Netanya area'
    },
    'Tel Aviv Stations': {
        'stations': ['Tel Aviv Savidor Central', 'Tel Aviv HaShalom', 'Tel Aviv HaHagana',
                    'Tel Aviv University'],
        'description': 'Major Tel Aviv metropolitan stations'
    },
    'Haifa Stations': {
        'stations': ['Haifa Hof HaCarmel', 'Haifa Bat Galim', 'Haifa Center HaShmona',
                    'Kiryat Motzkin', 'Kiryat Haim', 
                    'Hutzot HaMifratz', 'Merkavit HaMifratz'],
        'description': 'Haifa metropolitan area stations'
    },
    'Beer Sheva Stations': {
        'stations': ['Beer Sheva Central', 'Beer Sheva North', 'Lehavim-Rahat', 'Dimona'],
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

# =============================================================================
# TIME PERIODS DEFINITION
# =============================================================================

TIME_PERIODS = {
    'Pre-COVID': {
        'start': (2015, 1),
        'end': (2020, 2),
        'description': 'Before COVID-19 pandemic (Jan 2015 - Feb 2020)'
    },
    'COVID-19': {
        'start': (2020, 3),
        'end': (2021, 6),
        'description': 'COVID-19 lockdowns and restrictions (Mar 2020 - Jun 2021)'
    },
    'Post-COVID': {
        'start': (2021, 7),
        'end': (2023, 9),
        'description': 'Return to normal operations (Jul 2021 - Sep 2023)'
    },
    'Oct7 War Period': {
        'start': (2023, 10),
        'end': (2024, 12),  # Ongoing
        'description': 'Oct 7 War period (Oct 2023 - present)'
    }
}

TREATMENTS = {
    'high_temp': {
        'variable': 'temp_mean',
        'threshold_method': 'median',
        'label': 'High Temperature'
    },
    'high_precip': {
        'variable': 'precipitation_sum',
        'threshold_method': 'median_nonzero',
        'label': 'High Precipitation'
    },
    'high_wind': {
        'variable': 'windspeed_max',
        'threshold_method': 'percentile_75',
        'label': 'High Wind'
    },
    'bad_weather': {
        'variable': 'weathercode_mode',
        'threshold_method': 'categorical',
        'threshold_value': 3,
        'label': 'Bad Weather'
    }
}

DATA_PATH = "/data/home/tomer.ri/236003Project/train_station_weather_combined.csv"

# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_and_prepare_data(filepath):
    """Load and prepare data with all derived features."""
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
    
    # Derived features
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
    
    # Treatment variables
    pivot_df['high_temp'] = (pivot_df['temp_mean'] > pivot_df['temp_mean'].median()).astype(int)
    nonzero_precip = pivot_df[pivot_df['precipitation_sum'] > 0]['precipitation_sum'].median()
    pivot_df['high_precip'] = (pivot_df['precipitation_sum'] > nonzero_precip).astype(int)
    pivot_df['high_wind'] = (pivot_df['windspeed_max'] > pivot_df['windspeed_max'].quantile(0.75)).astype(int)
    pivot_df['bad_weather'] = (pivot_df['weathercode_mode'] >= 3).astype(int)
    
    # Time period assignment
    def assign_time_period(row):
        year, month = row['shana'], row['hodesh']
        for period_name, period_info in TIME_PERIODS.items():
            start_year, start_month = period_info['start']
            end_year, end_month = period_info['end']
            
            start_date = start_year * 12 + start_month
            end_date = end_year * 12 + end_month
            current_date = year * 12 + month
            
            if start_date <= current_date <= end_date:
                return period_name
        return 'Other'
    
    pivot_df['time_period'] = pivot_df.apply(assign_time_period, axis=1)
    
    return pivot_df


def assign_station_groups(data):
    """Assign stations to groups."""
    data = data.copy()
    data['station_group'] = 'Other'
    
    for group_name, group_info in STATION_GROUPS.items():
        mask = data['station_name_en'].isin(group_info['stations'])
        data.loc[mask, 'station_group'] = group_name
    
    return data


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def analyze_by_group_and_treatment(data):
    """Analyze all station groups with all treatments."""
    
    results = []
    
    for group_name, group_info in STATION_GROUPS.items():
        group_data = data[data['station_name_en'].isin(group_info['stations'])]
        
        if len(group_data) == 0:
            continue
        
        result = {
            'group_name': group_name,
            'n_observations': len(group_data),
            'n_stations': group_data['station_name_en'].nunique(),
            'mean_delay_pct': group_data['delay_pct'].mean(),
            'mean_early_pct': group_data['early_pct'].mean(),
            'mean_ontime_pct': group_data['ontime_pct'].mean(),
        }
        
        # All treatments
        for treatment_name, treatment_info in TREATMENTS.items():
            treated = group_data[group_data[treatment_name] == 1]['delay_pct'].mean()
            control = group_data[group_data[treatment_name] == 0]['delay_pct'].mean()
            result[f'{treatment_name}_delay_effect'] = treated - control if not np.isnan(treated) and not np.isnan(control) else 0
            
            treated_early = group_data[group_data[treatment_name] == 1]['early_pct'].mean()
            control_early = group_data[group_data[treatment_name] == 0]['early_pct'].mean()
            result[f'{treatment_name}_early_effect'] = treated_early - control_early if not np.isnan(treated_early) and not np.isnan(control_early) else 0
        
        results.append(result)
    
    return pd.DataFrame(results)


def analyze_by_time_period(data):
    """Analyze data by time period."""
    
    results = []
    
    for period_name in TIME_PERIODS.keys():
        period_data = data[data['time_period'] == period_name]
        
        if len(period_data) == 0:
            continue
        
        result = {
            'time_period': period_name,
            'description': TIME_PERIODS[period_name]['description'],
            'n_observations': len(period_data),
            'mean_delay_pct': period_data['delay_pct'].mean(),
            'mean_early_pct': period_data['early_pct'].mean(),
            'mean_ontime_pct': period_data['ontime_pct'].mean(),
        }
        
        # All treatments
        for treatment_name, treatment_info in TREATMENTS.items():
            treated = period_data[period_data[treatment_name] == 1]['delay_pct'].mean()
            control = period_data[period_data[treatment_name] == 0]['delay_pct'].mean()
            result[f'{treatment_name}_delay_effect'] = treated - control if not np.isnan(treated) and not np.isnan(control) else 0
            
            treated_early = period_data[period_data[treatment_name] == 1]['early_pct'].mean()
            control_early = period_data[period_data[treatment_name] == 0]['early_pct'].mean()
            result[f'{treatment_name}_early_effect'] = treated_early - control_early if not np.isnan(treated_early) and not np.isnan(control_early) else 0
        
        results.append(result)
    
    return pd.DataFrame(results)


def analyze_group_by_time_period(data):
    """Analyze each station group across time periods."""
    
    results = []
    
    for group_name, group_info in STATION_GROUPS.items():
        group_data = data[data['station_name_en'].isin(group_info['stations'])]
        
        if len(group_data) == 0:
            continue
        
        for period_name in TIME_PERIODS.keys():
            period_data = group_data[group_data['time_period'] == period_name]
            
            if len(period_data) < 10:
                continue
            
            result = {
                'group_name': group_name,
                'time_period': period_name,
                'n_observations': len(period_data),
                'mean_delay_pct': period_data['delay_pct'].mean(),
                'mean_early_pct': period_data['early_pct'].mean(),
            }
            
            # Treatment effects
            for treatment_name in TREATMENTS.keys():
                treated = period_data[period_data[treatment_name] == 1]['delay_pct'].mean()
                control = period_data[period_data[treatment_name] == 0]['delay_pct'].mean()
                result[f'{treatment_name}_effect'] = treated - control if not np.isnan(treated) and not np.isnan(control) else 0
            
            results.append(result)
    
    return pd.DataFrame(results)


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_visualizations(group_results, time_results, group_time_results, data, output_dir):
    """Create all visualizations."""
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Station Groups Summary (all treatments)
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    
    groups = group_results['group_name'].tolist()
    
    for idx, (treatment, info) in enumerate(TREATMENTS.items()):
        ax = axes[idx // 2, idx % 2]
        
        delay_effects = group_results[f'{treatment}_delay_effect'].tolist()
        early_effects = group_results[f'{treatment}_early_effect'].tolist()
        
        x = np.arange(len(groups))
        width = 0.35
        
        ax.bar(x - width/2, delay_effects, width, label='Delay Effect', color='#d73027', alpha=0.8)
        ax.bar(x + width/2, early_effects, width, label='Early Dep. Effect', color='#4575b4', alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=45, ha='right', fontsize=9)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('Effect (pp)', fontsize=11)
        ax.set_title(f'{info["label"]} Effect by Station Group', fontsize=12)
        ax.legend(loc='best', fontsize=9)
    
    plt.suptitle('All Weather Treatments by Station Group', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/all_treatments_by_group.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: all_treatments_by_group.png")
    
    # 2. Time Period Analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    periods = time_results['time_period'].tolist()
    
    # Delays and early departures by time period
    ax1 = axes[0, 0]
    x = np.arange(len(periods))
    width = 0.35
    ax1.bar(x - width/2, time_results['mean_delay_pct'], width, label='Delay %', color='#d73027')
    ax1.bar(x + width/2, time_results['mean_early_pct'], width, label='Early %', color='#4575b4')
    ax1.set_xticks(x)
    ax1.set_xticklabels(periods, rotation=15)
    ax1.set_ylabel('Percentage', fontsize=11)
    ax1.set_title('Performance by Time Period', fontsize=12)
    ax1.legend()
    
    # Treatment effects across time periods
    ax2 = axes[0, 1]
    for treatment, info in TREATMENTS.items():
        effects = time_results[f'{treatment}_delay_effect'].tolist()
        ax2.plot(periods, effects, marker='o', label=info['label'], linewidth=2)
    ax2.axhline(0, color='black', linestyle='--', linewidth=0.5)
    ax2.set_xlabel('Time Period', fontsize=11)
    ax2.set_ylabel('Effect on Delays (pp)', fontsize=11)
    ax2.set_title('Weather Effects on Delays by Time Period', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.tick_params(axis='x', rotation=15)
    
    # Valley Route specific
    ax3 = axes[1, 0]
    valley_data = data[data['station_name_en'].isin(STATION_GROUPS['Valley Route']['stations'])]
    valley_by_period = valley_data.groupby('time_period').agg({
        'delay_pct': 'mean',
        'early_pct': 'mean'
    }).reindex(['Pre-COVID', 'COVID-19', 'Post-COVID', 'Oct7 War Period'])
    
    if len(valley_by_period) > 0:
        valley_by_period.plot(kind='bar', ax=ax3, color=['#d73027', '#4575b4'])
        ax3.set_xlabel('Time Period', fontsize=11)
        ax3.set_ylabel('Percentage', fontsize=11)
        ax3.set_title('Valley Route Performance by Time Period', fontsize=12)
        ax3.tick_params(axis='x', rotation=15)
        ax3.legend(['Delay %', 'Early %'])
    
    # COVID vs War comparison
    ax4 = axes[1, 1]
    special_periods = time_results[time_results['time_period'].isin(['COVID-19', 'Oct7 War Period'])]
    if len(special_periods) > 0:
        x = np.arange(len(special_periods))
        ax4.bar(x - 0.2, special_periods['mean_delay_pct'], 0.4, label='Delay %', color='#d73027')
        ax4.bar(x + 0.2, special_periods['mean_early_pct'], 0.4, label='Early %', color='#4575b4')
        ax4.set_xticks(x)
        ax4.set_xticklabels(special_periods['time_period'], fontsize=10)
        ax4.set_ylabel('Percentage', fontsize=11)
        ax4.set_title('COVID-19 vs Oct 7 War Period Comparison', fontsize=12)
        ax4.legend()
    
    plt.suptitle('Time Period Analysis', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/time_period_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: time_period_analysis.png")
    
    # 3. Group x Time Period Heatmap
    if len(group_time_results) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Delay heatmap
        pivot_delay = group_time_results.pivot(index='group_name', columns='time_period', values='mean_delay_pct')
        # Reorder columns
        ordered_cols = [c for c in ['Pre-COVID', 'COVID-19', 'Post-COVID', 'Oct7 War Period'] if c in pivot_delay.columns]
        if ordered_cols:
            pivot_delay = pivot_delay[ordered_cols]
        
        sns.heatmap(pivot_delay, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=axes[0])
        axes[0].set_title('Delay % by Group and Time Period', fontsize=12)
        axes[0].set_xlabel('Time Period')
        axes[0].set_ylabel('Station Group')
        
        # Early departure heatmap
        pivot_early = group_time_results.pivot(index='group_name', columns='time_period', values='mean_early_pct')
        if ordered_cols:
            pivot_early = pivot_early[[c for c in ordered_cols if c in pivot_early.columns]]
        
        sns.heatmap(pivot_early, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=axes[1])
        axes[1].set_title('Early Departure % by Group and Time Period', fontsize=12)
        axes[1].set_xlabel('Time Period')
        axes[1].set_ylabel('')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/group_time_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: group_time_heatmap.png")
    
    # 4. Valley Route detailed analysis
    create_valley_route_analysis(data, output_dir)
    
    # 5. Special periods deep dive
    create_special_periods_analysis(data, output_dir)


def create_valley_route_analysis(data, output_dir):
    """Create detailed Valley Route analysis."""
    
    valley_stations = STATION_GROUPS['Valley Route']['stations']
    valley_data = data[data['station_name_en'].isin(valley_stations)]
    
    if len(valley_data) == 0:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Station breakdown
    ax1 = axes[0, 0]
    station_stats = valley_data.groupby('station_name_en').agg({
        'delay_pct': 'mean',
        'early_pct': 'mean'
    }).sort_values('delay_pct', ascending=True)
    
    x = np.arange(len(station_stats))
    width = 0.35
    ax1.barh(x - width/2, station_stats['delay_pct'], width, label='Delay %', color='#d73027')
    ax1.barh(x + width/2, station_stats['early_pct'], width, label='Early %', color='#4575b4')
    ax1.set_yticks(x)
    ax1.set_yticklabels(station_stats.index)
    ax1.set_xlabel('Percentage', fontsize=11)
    ax1.set_title('Valley Route Stations Performance', fontsize=12)
    ax1.legend()
    
    # Weather effects for Valley Route
    ax2 = axes[0, 1]
    effects = []
    for treatment, info in TREATMENTS.items():
        treated = valley_data[valley_data[treatment] == 1]['delay_pct'].mean()
        control = valley_data[valley_data[treatment] == 0]['delay_pct'].mean()
        effect = treated - control if not np.isnan(treated) and not np.isnan(control) else 0
        effects.append((info['label'], effect))
    
    labels, values = zip(*effects)
    colors = ['#d73027' if v > 0 else '#4575b4' for v in values]
    ax2.barh(labels, values, color=colors)
    ax2.axvline(0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Effect on Delays (pp)', fontsize=11)
    ax2.set_title('Weather Effects on Valley Route Delays', fontsize=12)
    
    # Time period breakdown
    ax3 = axes[1, 0]
    period_stats = valley_data.groupby('time_period').agg({
        'delay_pct': 'mean',
        'early_pct': 'mean'
    }).reindex(['Pre-COVID', 'COVID-19', 'Post-COVID', 'Oct7 War Period']).dropna()
    
    if len(period_stats) > 0:
        period_stats.plot(kind='bar', ax=ax3, color=['#d73027', '#4575b4'])
        ax3.set_xlabel('Time Period', fontsize=11)
        ax3.set_ylabel('Percentage', fontsize=11)
        ax3.set_title('Valley Route by Time Period', fontsize=12)
        ax3.tick_params(axis='x', rotation=15)
        ax3.legend(['Delay %', 'Early %'])
    
    # Seasonal pattern
    ax4 = axes[1, 1]
    seasonal = valley_data.groupby('season').agg({
        'delay_pct': 'mean',
        'early_pct': 'mean'
    }).reindex(['Winter', 'Spring', 'Summer', 'Autumn'])
    
    seasonal.plot(kind='bar', ax=ax4, color=['#d73027', '#4575b4'])
    ax4.set_xlabel('Season', fontsize=11)
    ax4.set_ylabel('Percentage', fontsize=11)
    ax4.set_title('Valley Route Seasonal Pattern', fontsize=12)
    ax4.tick_params(axis='x', rotation=0)
    ax4.legend(['Delay %', 'Early %'])
    
    plt.suptitle('Valley Route Detailed Analysis\n(Kfar Baruch, Afula, Beit Shean, Yokneam-Kfar Yehoshua)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/valley_route_detail.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: valley_route_detail.png")


def create_special_periods_analysis(data, output_dir):
    """Create COVID-19 and Oct 7 War period analysis."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # COVID-19 period
    covid_data = data[data['time_period'] == 'COVID-19']
    precovid_data = data[data['time_period'] == 'Pre-COVID']
    
    # Station performance comparison COVID vs Pre-COVID
    ax1 = axes[0, 0]
    
    if len(covid_data) > 0 and len(precovid_data) > 0:
        covid_stations = covid_data.groupby('station_name_en')['delay_pct'].mean()
        precovid_stations = precovid_data.groupby('station_name_en')['delay_pct'].mean()
        
        common = covid_stations.index.intersection(precovid_stations.index)
        if len(common) > 0:
            diff = covid_stations[common] - precovid_stations[common]
            diff_sorted = diff.sort_values()
            
            top_bottom = pd.concat([diff_sorted.head(5), diff_sorted.tail(5)])
            colors = ['#4575b4' if x < 0 else '#d73027' for x in top_bottom]
            ax1.barh(top_bottom.index, top_bottom.values, color=colors)
            ax1.axvline(0, color='black', linestyle='-', linewidth=0.5)
            ax1.set_xlabel('Change in Delay % (COVID - Pre-COVID)', fontsize=11)
            ax1.set_title('Stations Most Changed During COVID-19', fontsize=12)
    
    # Oct 7 War period
    war_data = data[data['time_period'] == 'Oct7 War Period']
    postcovid_data = data[data['time_period'] == 'Post-COVID']
    
    ax2 = axes[0, 1]
    
    if len(war_data) > 0 and len(postcovid_data) > 0:
        war_stations = war_data.groupby('station_name_en')['delay_pct'].mean()
        postcovid_stations = postcovid_data.groupby('station_name_en')['delay_pct'].mean()
        
        common = war_stations.index.intersection(postcovid_stations.index)
        if len(common) > 0:
            diff = war_stations[common] - postcovid_stations[common]
            diff_sorted = diff.sort_values()
            
            top_bottom = pd.concat([diff_sorted.head(5), diff_sorted.tail(5)])
            colors = ['#4575b4' if x < 0 else '#d73027' for x in top_bottom]
            ax2.barh(top_bottom.index, top_bottom.values, color=colors)
            ax2.axvline(0, color='black', linestyle='-', linewidth=0.5)
            ax2.set_xlabel('Change in Delay % (War - Post-COVID)', fontsize=11)
            ax2.set_title('Stations Most Changed During Oct 7 War', fontsize=12)
    
    # Regional comparison across periods
    ax3 = axes[1, 0]
    region_period = data.groupby(['region', 'time_period'])['delay_pct'].mean().unstack()
    ordered_periods = ['Pre-COVID', 'COVID-19', 'Post-COVID', 'Oct7 War Period']
    existing_periods = [p for p in ordered_periods if p in region_period.columns]
    if existing_periods:
        region_period[existing_periods].plot(kind='bar', ax=ax3)
        ax3.set_xlabel('Region', fontsize=11)
        ax3.set_ylabel('Mean Delay %', fontsize=11)
        ax3.set_title('Delay by Region Across Time Periods', fontsize=12)
        ax3.tick_params(axis='x', rotation=0)
        ax3.legend(title='Period', fontsize=8)
    
    # Weather effects comparison: COVID vs War
    ax4 = axes[1, 1]
    
    periods_to_compare = []
    for period_name, period_data_df in [('COVID-19', covid_data), ('Oct7 War Period', war_data)]:
        if len(period_data_df) > 0:
            effects = {}
            for treatment, info in TREATMENTS.items():
                treated = period_data_df[period_data_df[treatment] == 1]['delay_pct'].mean()
                control = period_data_df[period_data_df[treatment] == 0]['delay_pct'].mean()
                effects[info['label']] = treated - control if not np.isnan(treated) and not np.isnan(control) else 0
            effects['period'] = period_name
            periods_to_compare.append(effects)
    
    if len(periods_to_compare) == 2:
        df_compare = pd.DataFrame(periods_to_compare)
        df_compare.set_index('period', inplace=True)
        df_compare.T.plot(kind='bar', ax=ax4, color=['#984ea3', '#ff7f00'])
        ax4.set_xlabel('Weather Treatment', fontsize=11)
        ax4.set_ylabel('Effect on Delays (pp)', fontsize=11)
        ax4.set_title('Weather Effects: COVID-19 vs Oct 7 War', fontsize=12)
        ax4.axhline(0, color='black', linestyle='--', linewidth=0.5)
        ax4.tick_params(axis='x', rotation=15)
    
    plt.suptitle('Special Periods Analysis: COVID-19 and Oct 7 War', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/special_periods_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: special_periods_analysis.png")


def save_results(group_results, time_results, group_time_results, data, output_dir):
    """Save all results."""
    
    group_results.to_csv(f'{output_dir}/station_group_results.csv', index=False)
    print(f"Saved: station_group_results.csv")
    
    time_results.to_csv(f'{output_dir}/time_period_results.csv', index=False)
    print(f"Saved: time_period_results.csv")
    
    group_time_results.to_csv(f'{output_dir}/group_time_results.csv', index=False)
    print(f"Saved: group_time_results.csv")
    
    # Comprehensive report
    report = f"""
================================================================================
COMPREHENSIVE STATION GROUP & TIME PERIOD ANALYSIS
================================================================================
Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

STATION GROUPS (CORRECTED)
==========================
"""
    for name, info in STATION_GROUPS.items():
        report += f"\n{name}: {info['description']}\n"
        report += f"  Stations: {', '.join(info['stations'])}\n"
    
    report += """
TIME PERIODS
============
"""
    for name, info in TIME_PERIODS.items():
        report += f"\n{name}: {info['description']}\n"
    
    report += f"""
STATION GROUP PERFORMANCE
=========================
"""
    for _, row in group_results.iterrows():
        report += f"\n{row['group_name']}:\n"
        report += f"  Delay: {row['mean_delay_pct']:.1f}%, Early: {row['mean_early_pct']:.1f}%, On-Time: {row['mean_ontime_pct']:.1f}%\n"
        report += f"  Weather Effects on Delays:\n"
        for treatment, info in TREATMENTS.items():
            effect = row[f'{treatment}_delay_effect']
            report += f"    {info['label']}: {effect:+.2f} pp\n"
    
    report += f"""
TIME PERIOD PERFORMANCE
=======================
"""
    for _, row in time_results.iterrows():
        report += f"\n{row['time_period']} ({row['description']}):\n"
        report += f"  Observations: {row['n_observations']}\n"
        report += f"  Delay: {row['mean_delay_pct']:.1f}%, Early: {row['mean_early_pct']:.1f}%\n"
        report += f"  Weather Effects on Delays:\n"
        for treatment, info in TREATMENTS.items():
            effect = row[f'{treatment}_delay_effect']
            report += f"    {info['label']}: {effect:+.2f} pp\n"
    
    report += """
================================================================================
KEY FINDINGS
================================================================================
"""
    
    # Find interesting patterns
    covid = time_results[time_results['time_period'] == 'COVID-19']
    war = time_results[time_results['time_period'] == 'Oct7 War Period']
    precovid = time_results[time_results['time_period'] == 'Pre-COVID']
    
    if len(covid) > 0 and len(precovid) > 0:
        covid_change = covid['mean_delay_pct'].values[0] - precovid['mean_delay_pct'].values[0]
        report += f"\nCOVID-19 Impact: Delays changed by {covid_change:+.2f} pp compared to pre-COVID\n"
    
    if len(war) > 0:
        report += f"\nOct 7 War Period: Delay rate {war['mean_delay_pct'].values[0]:.1f}%, Early departure {war['mean_early_pct'].values[0]:.1f}%\n"
    
    # Valley Route
    valley = group_results[group_results['group_name'] == 'Valley Route']
    if len(valley) > 0:
        report += f"\nValley Route (CORRECTED - 4 stations): Delay {valley['mean_delay_pct'].values[0]:.1f}%\n"
        for treatment, info in TREATMENTS.items():
            effect = valley[f'{treatment}_delay_effect'].values[0]
            report += f"  {info['label']} effect: {effect:+.2f} pp\n"
    
    with open(f'{output_dir}/comprehensive_report.txt', 'w') as f:
        f.write(report)
    print(f"Saved: comprehensive_report.txt")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_dir = f"/data/home/tomer.ri/236003Project/comprehensive_analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load data
    print("\nLoading and preparing data...")
    data = load_and_prepare_data(DATA_PATH)
    data = assign_station_groups(data)
    
    print(f"Data loaded: {len(data)} observations")
    print(f"Unique stations: {data['station_name_en'].nunique()}")
    print(f"\nTime period distribution:")
    print(data['time_period'].value_counts())
    
    # Analyze by station group
    print("\n" + "="*70)
    print("ANALYZING STATION GROUPS (ALL TREATMENTS)")
    print("="*70)
    group_results = analyze_by_group_and_treatment(data)
    print(group_results[['group_name', 'mean_delay_pct', 'mean_early_pct']].to_string(index=False))
    
    # Analyze by time period
    print("\n" + "="*70)
    print("ANALYZING TIME PERIODS")
    print("="*70)
    time_results = analyze_by_time_period(data)
    print(time_results[['time_period', 'n_observations', 'mean_delay_pct', 'mean_early_pct']].to_string(index=False))
    
    # Analyze group x time period
    print("\n" + "="*70)
    print("ANALYZING GROUP x TIME PERIOD")
    print("="*70)
    group_time_results = analyze_group_by_time_period(data)
    
    # Create visualizations
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    create_visualizations(group_results, time_results, group_time_results, data, output_dir)
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    save_results(group_results, time_results, group_time_results, data, output_dir)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}/")
