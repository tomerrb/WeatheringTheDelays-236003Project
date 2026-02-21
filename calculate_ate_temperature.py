#!/usr/bin/env python3
"""
Script to calculate ATE (Average Treatment Effect) using DoWhy.
Treatment: Temperature (max avg) > 26.61 (median)
Outcome: Train delay rate

Compares two approaches:
  1. Unweighted: Each station-month observation treated equally
  2. Weighted: Observations weighted by total train count
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from dowhy import CausalModel
import statsmodels.api as sm

# Constants
TEMP_MEDIAN = 26.61
DATA_FILE = 'train_station_weather_combined.csv'


def load_and_prepare_data():
    """Load and preprocess the train station weather data."""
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
            'rain_sum': weather_row['rain_sum'],
            'windspeed_max': weather_row['windspeed_max'],
            'weathercode_mode': weather_row['weathercode_mode']
        })
    
    obs_df = pd.DataFrame(observations)
    obs_df['high_temp'] = (obs_df['temp_max_avg'] > TEMP_MEDIAN).astype(int)
    
    # Remove rows with missing values
    obs_df = obs_df.dropna()
    
    return obs_df


def approach1_unweighted(df):
    """Approach 1: Unweighted - each station-month treated equally."""
    print("\n" + "=" * 60)
    print("APPROACH 1: Unweighted (equal weight per station-month)")
    print("=" * 60)
    
    model = CausalModel(
        data=df,
        treatment='high_temp',
        outcome='delay_rate',
        common_causes=['weathercode_mode', 'windspeed_max', 'rain_sum', 'precipitation_sum']
    )
    
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    
    # Linear Regression
    estimate_lr = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression"
    )
    print(f"Linear Regression ATE: {estimate_lr.value:.6f}")
    
    # Propensity Score Weighting
    estimate_ipw = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.propensity_score_weighting"
    )
    print(f"Propensity Score Weighting ATE: {estimate_ipw.value:.6f}")
    
    return estimate_lr.value, estimate_ipw.value


def dowhy_ate(df, label=""):
    """Calculate ATE using DoWhy linear regression estimator."""
    if label:
        print(f"\n--- {label} ---")
    
    model = CausalModel(
        data=df,
        treatment='high_temp',
        outcome='delay_rate',
        common_causes=['weathercode_mode', 'windspeed_max', 'rain_sum', 'precipitation_sum']
    )
    
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    
    # Use linear regression estimator
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression"
    )
    
    ate = estimate.value
    
    # Get confidence intervals via refutation (bootstrap)
    # For now, we'll use a simple approach without CI
    print(f"DoWhy LR ATE: {ate:.6f} ({ate*100:.2f}%)")
    
    return ate


# Valley Route Stations
VALLEY_ROUTE_STATIONS = [
    'Merkavit HaMifratz',
    'Yokneam-Kfar Yehoshua',
    'Kfar Baruch',
    'Afula',
    'Beit Shean'
]


def subgroup_analysis(df):
    """Compare ATE between Valley route and total population using DoWhy."""
    print("\n" + "=" * 60)
    print("SUBGROUP ANALYSIS: Valley Route vs Total Population")
    print("=" * 60)
    print(f"\nValley Route Stations: {', '.join(VALLEY_ROUTE_STATIONS)}")
    
    valley_df = df[df['station_en'].isin(VALLEY_ROUTE_STATIONS)]
    
    print(f"\n--- Data Summary ---")
    print(f"Total population: {len(df)} obs, {df['total_trains'].sum():,.0f} trains")
    print(f"Valley route: {len(valley_df)} obs, {valley_df['total_trains'].sum():,.0f} trains")
    
    if len(valley_df) < 10:
        print(f"\nWARNING: Only {len(valley_df)} observations!")
        return None, None
    
    # Delay rates
    valley_high = valley_df[valley_df['high_temp'] == 1]
    valley_low = valley_df[valley_df['high_temp'] == 0]
    if len(valley_high) > 0 and len(valley_low) > 0:
        print(f"\nValley route - High temp: {valley_high['delay_rate'].mean()*100:.2f}%, Low temp: {valley_low['delay_rate'].mean()*100:.2f}%")
    
    # Calculate ATE using DoWhy
    ate_total = dowhy_ate(df, "Total Population")
    ate_valley = dowhy_ate(valley_df, "Valley Route")
    
    print(f"\nDifference (Valley - Total): {(ate_valley - ate_total)*100:.4f}%")
    return ate_total, ate_valley


def covid_lockdown_analysis(df):
    """Compare ATE during War 2023 (October-November 2023) using DoWhy."""
    print("\n" + "=" * 60)
    print("SUBGROUP ANALYSIS: War 2023 (October-November 2023)")
    print("=" * 60)
    
    war_df = df[(df['year'] == 2023) & (df['month'].isin([10, 11]))]
    
    print(f"\n--- Data Summary ---")
    print(f"Total population: {len(df)} obs, {df['total_trains'].sum():,.0f} trains")
    print(f"War period: {len(war_df)} obs, {war_df['total_trains'].sum():,.0f} trains")
    
    if len(war_df) < 10:
        print(f"\nWARNING: Only {len(war_df)} observations!")
        return None, None
    
    war_high = war_df[war_df['high_temp'] == 1]
    war_low = war_df[war_df['high_temp'] == 0]
    
    if len(war_high) == 0 or len(war_low) == 0:
        print(f"\nWARNING: Missing treatment or control group!")
        print(f"High temp: {len(war_high)}, Low temp: {len(war_low)}")
        return None, None
    
    print(f"\nWar period - High temp: {war_high['delay_rate'].mean()*100:.2f}%, Low temp: {war_low['delay_rate'].mean()*100:.2f}%")
    
    ate_total = dowhy_ate(df, "Total Population")
    ate_war = dowhy_ate(war_df, "War 2023")
    
    print(f"\nDifference (War - Total): {(ate_war - ate_total)*100:.4f}%")
    return ate_total, ate_war


def seasonal_analysis(df):
    """Compare ATE between Summer and Winter months using DoWhy."""
    print("\n" + "=" * 60)
    print("SUBGROUP ANALYSIS: Seasonal Comparison")
    print("=" * 60)
    
    summer_df = df[df['month'].isin([6, 7, 8])]
    winter_df = df[df['month'].isin([12, 1, 2])]
    
    print(f"\n--- Data Summary ---")
    print(f"Summer (Jun-Aug): {len(summer_df)} obs, {summer_df['total_trains'].sum():,.0f} trains")
    print(f"Winter (Dec-Feb): {len(winter_df)} obs, {winter_df['total_trains'].sum():,.0f} trains")
    
    summer_high = summer_df[summer_df['high_temp'] == 1]
    summer_low = summer_df[summer_df['high_temp'] == 0]
    winter_high = winter_df[winter_df['high_temp'] == 1]
    winter_low = winter_df[winter_df['high_temp'] == 0]
    
    print(f"\nSummer: high_temp={len(summer_high)}, low_temp={len(summer_low)}")
    print(f"Winter: high_temp={len(winter_high)}, low_temp={len(winter_low)}")
    
    ate_summer = None
    ate_winter = None
    
    if len(summer_high) > 5 and len(summer_low) > 5:
        ate_summer = dowhy_ate(summer_df, "Summer (Jun-Aug)")
    else:
        print("\nSummer: Not enough variation in treatment")
    
    if len(winter_high) > 5 and len(winter_low) > 5:
        ate_winter = dowhy_ate(winter_df, "Winter (Dec-Feb)")
    else:
        print("\nWinter: Not enough variation in treatment")
    
    if ate_summer and ate_winter:
        print(f"\nDifference (Summer - Winter): {(ate_summer - ate_winter)*100:.4f}%")


def beersheva_analysis(df):
    """Compare ATE for Beer-Sheva stations using DoWhy."""
    print("\n" + "=" * 60)
    print("SUBGROUP ANALYSIS: Beer-Sheva Region (Negev)")
    print("=" * 60)
    
    beersheva_stations = ['Beer Sheva Central', 'Beer Sheva North', 'Lehavim-Rahat', 'Dimona']
    print(f"\nBeer-Sheva stations: {', '.join(beersheva_stations)}")
    
    beersheva_df = df[df['station_en'].isin(beersheva_stations)]
    
    print(f"\n--- Data Summary ---")
    print(f"Total population: {len(df)} obs, {df['total_trains'].sum():,.0f} trains")
    print(f"Beer-Sheva: {len(beersheva_df)} obs, {beersheva_df['total_trains'].sum():,.0f} trains")
    
    if len(beersheva_df) < 10:
        print(f"\nWARNING: Only {len(beersheva_df)} observations!")
        return None, None
    
    bs_high = beersheva_df[beersheva_df['high_temp'] == 1]
    bs_low = beersheva_df[beersheva_df['high_temp'] == 0]
    
    if len(bs_high) > 0 and len(bs_low) > 0:
        print(f"\nBeer-Sheva - High temp: {bs_high['delay_rate'].mean()*100:.2f}%, Low temp: {bs_low['delay_rate'].mean()*100:.2f}%")
    
    if len(bs_high) < 5 or len(bs_low) < 5:
        print("\nWARNING: Not enough variation in treatment!")
        return None, None
    
    ate_total = dowhy_ate(df, "Total Population")
    ate_bs = dowhy_ate(beersheva_df, "Beer-Sheva Region")
    
    print(f"\nDifference (Beer-Sheva - Total): {(ate_bs - ate_total)*100:.4f}%")
    return ate_total, ate_bs


def extended_war_analysis(df):
    """Compare ATE during extended war period using DoWhy."""
    print("\n" + "=" * 60)
    print("SUBGROUP ANALYSIS: Extended War Period (Oct 2023 - Dec 2024)")
    print("=" * 60)
    
    war_df = df[((df['year'] == 2023) & (df['month'] >= 10)) | (df['year'] == 2024)]
    
    print(f"\n--- Data Summary ---")
    print(f"Total population: {len(df)} obs, {df['total_trains'].sum():,.0f} trains")
    print(f"War period: {len(war_df)} obs, {war_df['total_trains'].sum():,.0f} trains")
    
    if len(war_df) < 10:
        print(f"\nWARNING: Only {len(war_df)} observations!")
        return None, None
    
    war_high = war_df[war_df['high_temp'] == 1]
    war_low = war_df[war_df['high_temp'] == 0]
    
    if len(war_high) > 0 and len(war_low) > 0:
        print(f"\nWar period - High temp: {war_high['delay_rate'].mean()*100:.2f}%, Low temp: {war_low['delay_rate'].mean()*100:.2f}%")
    
    if len(war_high) < 5 or len(war_low) < 5:
        print("\nWARNING: Not enough variation in treatment!")
        return None, None
    
    ate_total = dowhy_ate(df, "Total Population")
    ate_war = dowhy_ate(war_df, "Extended War Period")
    
    print(f"\nDifference (War - Total): {(ate_war - ate_total)*100:.4f}%")
    return ate_total, ate_war


def main():
    print("Loading and preparing data...")
    df = load_and_prepare_data()
    
    # Summary stats
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    print(f"Station-month observations: {len(df)}")
    print(f"Total train events: {df['total_trains'].sum():,.0f}")
    print(f"High temp (T=1): {df['high_temp'].sum()} obs ({df['high_temp'].mean()*100:.1f}%)")
    
    high_temp = df[df['high_temp'] == 1]
    low_temp = df[df['high_temp'] == 0]
    print(f"\nDelay rate (high temp): {high_temp['delay_rate'].mean()*100:.2f}%")
    print(f"Delay rate (low temp): {low_temp['delay_rate'].mean()*100:.2f}%")
    print(f"Naive difference: {(high_temp['delay_rate'].mean() - low_temp['delay_rate'].mean())*100:.4f}%")
    
    # Run both approaches on full data
    ate1_lr, ate1_ipw = approach1_unweighted(df)
    
    # Comparison summary
    print("\n" + "=" * 60)
    print("FULL POPULATION ATE SUMMARY (DoWhy)")
    print("=" * 60)
    print(f"{'Method':<40} {'ATE':<15} {'ATE %':<10}")
    print("-" * 60)
    print(f"{'DoWhy Linear Regression':<40} {ate1_lr:<15.6f} {ate1_lr*100:.4f}%")
    print(f"{'DoWhy Propensity Score Weighting':<40} {ate1_ipw:<15.6f} {ate1_ipw*100:.4f}%")
    print("=" * 60)
    
    # Subgroup analyses
    subgroup_analysis(df)           # Valley Route
    beersheva_analysis(df)          # Beer-Sheva Region
    seasonal_analysis(df)           # Summer vs Winter
    extended_war_analysis(df)       # Extended War Period
    
    print("\n" + "=" * 60)
    print("Confounders: weathercode_mode, windspeed_max, rain_sum, precipitation_sum")
    print("Interpretation: ATE represents the change in delay rate")
    print("when temperature is above median (26.61°C) vs below.")


if __name__ == '__main__':
    main()


