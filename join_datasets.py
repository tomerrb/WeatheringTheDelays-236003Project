#!/usr/bin/env python3
"""
Join train station data with weather data.

This script merges the train station delay data with weather data
based on station coordinates and date (year/month).
"""

import pandas as pd
import os
from station_coordinates import STATION_COORDS, STATION_NAMES_EN, is_excluded_station

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DATA_FILE = os.path.join(SCRIPT_DIR, "train_station_data.csv")
WEATHER_DATA_FILE = os.path.join(SCRIPT_DIR, "weather_data.csv")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "train_station_weather_combined.csv")


def main():
    print("=" * 60)
    print("Joining Train Station Data with Weather Data")
    print("=" * 60)
    
    # Load data
    train_df = pd.read_csv(TRAIN_DATA_FILE)
    weather_df = pd.read_csv(WEATHER_DATA_FILE)
    
    print(f"Train data: {len(train_df)} rows")
    print(f"Weather data: {len(weather_df)} rows")
    
    # Filter out excluded stations
    train_df = train_df[~train_df["train_station_nm"].apply(is_excluded_station)]
    print(f"Train data after filtering: {len(train_df)} rows")
    
    # Add English station names
    train_df["station_name_en"] = train_df["train_station_nm"].apply(
        lambda x: STATION_NAMES_EN.get(x, x)
    )
    
    # Add coordinates to train data
    train_df["latitude"] = train_df["train_station_nm"].apply(
        lambda x: STATION_COORDS.get(x, (None, None))[0]
    )
    train_df["longitude"] = train_df["train_station_nm"].apply(
        lambda x: STATION_COORDS.get(x, (None, None))[1]
    )
    
    # Round coordinates for matching (weather data may have slight precision differences)
    train_df["lat_round"] = train_df["latitude"].round(4)
    train_df["lon_round"] = train_df["longitude"].round(4)
    weather_df["lat_round"] = weather_df["latitude"].round(4)
    weather_df["lon_round"] = weather_df["longitude"].round(4)
    
    # Merge on rounded coordinates + year + month
    combined_df = train_df.merge(
        weather_df,
        on=["lat_round", "lon_round", "shana", "hodesh"],
        how="left",
        suffixes=("", "_weather")
    )
    
    # Clean up - drop temporary and duplicate columns
    columns_to_drop = ["lat_round", "lon_round", "latitude_weather", "longitude_weather"]
    combined_df = combined_df.drop(columns=[c for c in columns_to_drop if c in combined_df.columns])
    
    # Reorder columns for clarity
    column_order = [
        "train_station_nm", "station_name_en", "shana", "hodesh", 
        "station_status_nm", "status_count",
        "latitude", "longitude",
        "temp_max_avg", "temp_min_avg", "temp_mean",
        "precipitation_sum", "rain_sum", "windspeed_max", "weathercode_mode"
    ]
    combined_df = combined_df[[c for c in column_order if c in combined_df.columns]]
    
    # Check for missing weather data
    missing_weather = combined_df["temp_mean"].isna().sum()
    print(f"\nRows with missing weather data: {missing_weather} ({100*missing_weather/len(combined_df):.1f}%)")
    
    # Save to CSV
    combined_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved combined dataset to: {OUTPUT_FILE}")
    print(f"Final shape: {combined_df.shape}")
    print(f"Columns: {list(combined_df.columns)}")
    
    print("\nSample data:")
    print(combined_df.head(10))
    
    print("\nWeather data summary:")
    print(combined_df[["temp_mean", "precipitation_sum", "windspeed_max"]].describe())


if __name__ == "__main__":
    main()
