#!/usr/bin/env python3
"""
Fetch historical weather data from Open-Meteo API.

This script fetches weather data for each unique (location, year, month) combination
from the train station dataset and saves it to weather_data.csv.

Features:
- Progress output every 10 calls
- Incremental saving every 100 calls (resume-friendly)
- Reduced delay for faster completion
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime
from calendar import monthrange
from station_coordinates import STATION_COORDS, is_excluded_station


# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CHECKPOINT_FILE = os.path.join(SCRIPT_DIR, "weather_data_checkpoint.csv")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "weather_data.csv")
INPUT_FILE = os.path.join(SCRIPT_DIR, "train_station_data.csv")


def get_monthly_weather(lat: float, lon: float, year: int, month: int) -> dict:
    """
    Fetch weather data for a specific location and month from Open-Meteo.
    """
    _, last_day = monthrange(year, month)
    start_date = f"{year}-{month:02d}-01"
    end_date = f"{year}-{month:02d}-{last_day:02d}"
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min", 
            "temperature_2m_mean",
            "precipitation_sum",
            "rain_sum",
            "windspeed_10m_max",
            "weathercode"
        ],
        "timezone": "Asia/Jerusalem"
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        daily = data.get("daily", {})
        
        def safe_mean(values):
            valid = [v for v in values if v is not None]
            return sum(valid) / len(valid) if valid else None
        
        def safe_sum(values):
            valid = [v for v in values if v is not None]
            return sum(valid) if valid else None
        
        def safe_max(values):
            valid = [v for v in values if v is not None]
            return max(valid) if valid else None
        
        def mode_weathercode(values):
            valid = [v for v in values if v is not None]
            if not valid:
                return None
            from collections import Counter
            return Counter(valid).most_common(1)[0][0]
        
        return {
            "temp_max_avg": safe_mean(daily.get("temperature_2m_max", [])),
            "temp_min_avg": safe_mean(daily.get("temperature_2m_min", [])),
            "temp_mean": safe_mean(daily.get("temperature_2m_mean", [])),
            "precipitation_sum": safe_sum(daily.get("precipitation_sum", [])),
            "rain_sum": safe_sum(daily.get("rain_sum", [])),
            "windspeed_max": safe_max(daily.get("windspeed_10m_max", [])),
            "weathercode_mode": mode_weathercode(daily.get("weathercode", []))
        }
        
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {lat},{lon} {year}-{month}: {e}")
        return None


def load_checkpoint():
    """Load previously fetched data if checkpoint exists."""
    if os.path.exists(CHECKPOINT_FILE):
        df = pd.read_csv(CHECKPOINT_FILE)
        # Create set of already fetched combinations
        fetched = set()
        for _, row in df.iterrows():
            fetched.add((row["latitude"], row["longitude"], row["shana"], row["hodesh"]))
        return df.to_dict("records"), fetched
    return [], set()


def save_checkpoint(records):
    """Save current progress to checkpoint file."""
    df = pd.DataFrame(records)
    df.to_csv(CHECKPOINT_FILE, index=False)


def main():
    print("=" * 60)
    print("Fetching Historical Weather Data from Open-Meteo")
    print("=" * 60)
    
    # Load train station data
    df = pd.read_csv(INPUT_FILE)
    df_filtered = df[~df["train_station_nm"].apply(is_excluded_station)]
    
    unique_combos = df_filtered[["train_station_nm", "shana", "hodesh"]].drop_duplicates()
    
    # Build location-month mapping
    location_months = {}
    for _, row in unique_combos.iterrows():
        station = row["train_station_nm"]
        coords = STATION_COORDS.get(station)
        if coords:
            key = (coords[0], coords[1], row["shana"], row["hodesh"])
            if key not in location_months:
                location_months[key] = station
    
    print(f"Total combinations to fetch: {len(location_months)}")
    
    # Load checkpoint if exists
    weather_records, already_fetched = load_checkpoint()
    if already_fetched:
        print(f"Resuming from checkpoint: {len(already_fetched)} already fetched")
    
    # Filter out already fetched
    to_fetch = [(k, v) for k, v in location_months.items() if k not in already_fetched]
    print(f"Remaining to fetch: {len(to_fetch)}")
    
    if not to_fetch:
        print("All data already fetched!")
    else:
        start_time = time.time()
        
        for i, ((lat, lon, year, month), station) in enumerate(to_fetch, 1):
            # Progress output every 10 calls
            if i % 10 == 0 or i == 1:
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (len(to_fetch) - i) / rate if rate > 0 else 0
                print(f"[{i}/{len(to_fetch)}] {100*i/len(to_fetch):.1f}% | "
                      f"Rate: {rate:.1f}/s | ETA: {remaining/60:.1f}min")
            
            weather = get_monthly_weather(lat, lon, year, month)
            
            if weather:
                record = {
                    "latitude": lat,
                    "longitude": lon,
                    "shana": year,
                    "hodesh": month,
                    **weather
                }
                weather_records.append(record)
            
            # Save checkpoint every 100 calls
            if i % 100 == 0:
                save_checkpoint(weather_records)
                print(f"  [Checkpoint saved: {len(weather_records)} records]")
            
            # Small delay to be polite to API (reduced from 0.1)
            time.sleep(0.05)
    
    # Final save
    print(f"\nFetched {len(weather_records)} total records")
    weather_df = pd.DataFrame(weather_records)
    weather_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")
    
    # Clean up checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print("Checkpoint file removed")
    
    print(f"\nColumns: {list(weather_df.columns)}")
    print("\nSample data:")
    print(weather_df.head())


if __name__ == "__main__":
    main()
