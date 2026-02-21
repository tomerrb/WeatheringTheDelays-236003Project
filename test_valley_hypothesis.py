#!/usr/bin/env python3
"""
Valley Route Hypothesis Subgroup Analysis

Test: Does Valley route have more delays than the rest of the population?
Goal: Find subgroups where hypothesis holds vs. fails.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from scipy.stats import ttest_ind, mannwhitneyu

# Constants
DATA_FILE = 'train_station_weather_combined.csv'
TEMP_MEDIAN = 26.61

VALLEY_ROUTE_STATIONS = [
    'Merkavit HaMifratz',
    'Yokneam-Kfar Yehoshua',
    'Kfar Baruch',
    'Afula',
    'Beit Shean'
]


def load_and_prepare_data():
    """Load and prepare data for analysis."""
    df = pd.read_csv(DATA_FILE)
    
    # Group by station, year, month to calculate delay rate
    grouped = df.groupby(['train_station_nm', 'station_name_en', 'shana', 'hodesh'])
    
    observations = []
    for (station_heb, station_en, year, month), group in grouped:
        total_trains = group['status_count'].sum()
        delay_count = group[group['station_status_nm'] == 'delay']['status_count'].sum()
        delay_rate = delay_count / total_trains if total_trains > 0 else 0
        
        weather_row = group.iloc[0]
        observations.append({
            'station_en': station_en,
            'year': year,
            'month': month,
            'total_trains': total_trains,
            'delay_count': delay_count,
            'delay_rate': delay_rate,
            'temp_max_avg': weather_row['temp_max_avg'],
            'precipitation_sum': weather_row['precipitation_sum'],
            'windspeed_max': weather_row['windspeed_max'],
            'is_valley': station_en in VALLEY_ROUTE_STATIONS
        })
    
    obs_df = pd.DataFrame(observations)
    obs_df['high_temp'] = (obs_df['temp_max_avg'] > TEMP_MEDIAN).astype(int)
    obs_df = obs_df.dropna()
    
    # Add season
    obs_df['season'] = obs_df['month'].apply(lambda m: 
        'Winter' if m in [12, 1, 2] else
        'Spring' if m in [3, 4, 5] else
        'Summer' if m in [6, 7, 8] else 'Fall'
    )
    
    return obs_df


def test_subgroup(valley_df, other_df, min_samples=10):
    """Test hypothesis in a subgroup. Returns dict with results."""
    if len(valley_df) < min_samples or len(other_df) < min_samples:
        return None
    
    valley_rate = valley_df['delay_rate'].mean()
    other_rate = other_df['delay_rate'].mean()
    diff = valley_rate - other_rate
    
    # Mann-Whitney U test (non-parametric, one-tailed)
    stat, p_value = mannwhitneyu(
        valley_df['delay_rate'], 
        other_df['delay_rate'], 
        alternative='greater'
    )
    
    return {
        'valley_n': len(valley_df),
        'other_n': len(other_df),
        'valley_rate': valley_rate * 100,
        'other_rate': other_rate * 100,
        'diff': diff * 100,
        'p_value': p_value,
        'holds': p_value < 0.05 and diff > 0
    }


def analyze_subgroups(df):
    """Analyze Valley hypothesis across all subgroups."""
    results = []
    
    valley_all = df[df['is_valley']]
    other_all = df[~df['is_valley']]
    
    # Overall
    res = test_subgroup(valley_all, other_all)
    if res:
        results.append({'Subgroup': 'OVERALL', **res})
    
    # By Year
    for year in sorted(df['year'].unique()):
        valley = df[(df['is_valley']) & (df['year'] == year)]
        other = df[(~df['is_valley']) & (df['year'] == year)]
        res = test_subgroup(valley, other)
        if res:
            results.append({'Subgroup': f'Year {year}', **res})
    
    # By Season
    for season in ['Winter', 'Spring', 'Summer', 'Fall']:
        valley = df[(df['is_valley']) & (df['season'] == season)]
        other = df[(~df['is_valley']) & (df['season'] == season)]
        res = test_subgroup(valley, other)
        if res:
            results.append({'Subgroup': f'Season: {season}', **res})
    
    # By Temperature
    for temp_label, temp_val in [('High Temp (>26.6°C)', 1), ('Low Temp (≤26.6°C)', 0)]:
        valley = df[(df['is_valley']) & (df['high_temp'] == temp_val)]
        other = df[(~df['is_valley']) & (df['high_temp'] == temp_val)]
        res = test_subgroup(valley, other)
        if res:
            results.append({'Subgroup': temp_label, **res})
    
    # By Precipitation (high = above median)
    precip_median = df['precipitation_sum'].median()
    for precip_label, condition in [('Rainy Days', df['precipitation_sum'] > precip_median), 
                                     ('Dry Days', df['precipitation_sum'] <= precip_median)]:
        valley = df[(df['is_valley']) & condition]
        other = df[(~df['is_valley']) & condition]
        res = test_subgroup(valley, other)
        if res:
            results.append({'Subgroup': precip_label, **res})
    
    # War Period vs Pre-War
    war_condition = ((df['year'] == 2023) & (df['month'] >= 10)) | (df['year'] >= 2024)
    for period_label, condition in [('War Period (Oct 2023+)', war_condition), 
                                     ('Pre-War', ~war_condition)]:
        valley = df[(df['is_valley']) & condition]
        other = df[(~df['is_valley']) & condition]
        res = test_subgroup(valley, other)
        if res:
            results.append({'Subgroup': period_label, **res})
    
    return pd.DataFrame(results)


def main():
    print("Loading data...")
    df = load_and_prepare_data()
    
    print(f"Total observations: {len(df)}")
    print(f"Valley route: {df['is_valley'].sum()} obs")
    print(f"Other stations: {(~df['is_valley']).sum()} obs")
    
    print("\nAnalyzing subgroups...")
    results_df = analyze_subgroups(df)
    
    # Format and display results
    print("\n" + "=" * 100)
    print("VALLEY ROUTE HYPOTHESIS: Does Valley have MORE delays than population?")
    print("=" * 100)
    print(f"\n{'Subgroup':<25} {'Valley%':>10} {'Other%':>10} {'Diff':>10} {'p-value':>10} {'Result':>10}")
    print("-" * 100)
    
    for _, row in results_df.iterrows():
        result = "✓ HOLDS" if row['holds'] else "✗ FAILS"
        print(f"{row['Subgroup']:<25} {row['valley_rate']:>9.2f}% {row['other_rate']:>9.2f}% "
              f"{row['diff']:>+9.2f}% {row['p_value']:>10.4f} {result:>10}")
    
    print("-" * 100)
    
    # Summary
    holds_count = results_df['holds'].sum()
    total = len(results_df)
    print(f"\n✓ Hypothesis HOLDS in {holds_count}/{total} subgroups")
    print(f"✗ Hypothesis FAILS in {total - holds_count}/{total} subgroups")
    
    # Key findings
    print("\n" + "=" * 100)
    print("KEY FINDINGS")
    print("=" * 100)
    
    # Strongest hold
    holds_df = results_df[results_df['holds']]
    if len(holds_df) > 0:
        strongest = holds_df.loc[holds_df['diff'].idxmax()]
        print(f"\n🔥 STRONGEST HOLD: {strongest['Subgroup']}")
        print(f"   Valley: {strongest['valley_rate']:.2f}% vs Other: {strongest['other_rate']:.2f}% (Diff: {strongest['diff']:+.2f}%)")
    
    # Strongest fail
    fails_df = results_df[~results_df['holds']]
    if len(fails_df) > 0:
        strongest_fail = fails_df.loc[fails_df['diff'].idxmin()]
        print(f"\n❄️ STRONGEST FAIL: {strongest_fail['Subgroup']}")
        print(f"   Valley: {strongest_fail['valley_rate']:.2f}% vs Other: {strongest_fail['other_rate']:.2f}% (Diff: {strongest_fail['diff']:+.2f}%)")


if __name__ == '__main__':
    main()
