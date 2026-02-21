#!/usr/bin/env python3
"""
Script to calculate median values for temperature, rain, and windspeed columns
from train_station_weather_combined.csv
"""

import csv
import codecs
from statistics import median


def load_column_values(filepath, column_name):
    """Load numeric values from a specific column in the CSV."""
    values = []
    with codecs.open(filepath, 'r', 'utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                value = float(row[column_name])
                values.append(value)
            except (ValueError, KeyError):
                continue
    return values


def main():
    filepath = 'train_station_weather_combined.csv'
    
    # Define columns to calculate medians for
    columns = {
        'Temperature (max avg)': 'temp_max_avg',
        'Temperature (min avg)': 'temp_min_avg',
        'Temperature (mean)': 'temp_mean',
        'Rain (sum)': 'rain_sum',
        'Precipitation (sum)': 'precipitation_sum',
        'Windspeed (max)': 'windspeed_max'
    }
    
    print("=" * 50)
    print("Median Values for Weather Data")
    print("=" * 50)
    
    for label, column in columns.items():
        values = load_column_values(filepath, column)
        if values:
            med = median(values)
            print(f"{label}: {med:.2f}")
        else:
            print(f"{label}: No data found")
    
    print("=" * 50)


if __name__ == '__main__':
    main()
