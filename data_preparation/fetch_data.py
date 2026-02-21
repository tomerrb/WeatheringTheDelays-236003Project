#!/usr/bin/env python3
"""
Script to fetch data from the Israeli government data API and save it to CSV.

This script fetches train station data from the data.gov.il API and handles
pagination to retrieve all records.
"""

import requests
import pandas as pd
import time


def fetch_all_data(base_url: str, resource_id: str) -> pd.DataFrame:
    """
    Fetch all data from the API with pagination support.
    
    Args:
        base_url: The base API URL
        resource_id: The resource ID to fetch
    
    Returns:
        A pandas DataFrame containing all records
    """
    all_records = []
    offset = 0
    limit = 32000  # API default limit
    
    while True:
        url = f"{base_url}?resource_id={resource_id}&limit={limit}&offset={offset}"
        print(f"Fetching records from offset {offset}...")
        
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            data = response.json()
            
            if not data.get("success"):
                print(f"API returned unsuccessful response: {data}")
                break
            
            result = data.get("result", {})
            records = result.get("records", [])
            
            if not records:
                print("No more records found.")
                break
            
            all_records.extend(records)
            print(f"  Fetched {len(records)} records. Total so far: {len(all_records)}")
            
            # Check if there are more records to fetch
            total = result.get("total")
            if total is not None and len(all_records) >= total:
                print(f"Fetched all {total} records.")
                break
            
            # If we got fewer records than the limit, we've reached the end
            if len(records) < limit:
                print("Reached the end of available records.")
                break
            
            offset += limit
            time.sleep(0.5)  # Be polite to the API
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data: {e}")
            break
    
    if all_records:
        df = pd.DataFrame(all_records)
        # Remove the internal _id column if it exists
        if "_id" in df.columns:
            df = df.drop(columns=["_id"])
        return df
    
    return pd.DataFrame()


def main():
    """Main function to fetch data and save to CSV."""
    base_url = "https://data.gov.il/api/3/action/datastore_search"
    resource_id = "1ebbbb91-1d44-4f41-a85c-4a93a35e32d6"
    output_file = "train_station_data.csv"
    
    print("=" * 60)
    print("Fetching train station data from data.gov.il API")
    print("=" * 60)
    
    df = fetch_all_data(base_url, resource_id)
    
    if df.empty:
        print("No data was fetched. Exiting.")
        return
    
    # Save to CSV
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"\nData saved to: {output_file}")
    print(f"Total records: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())


if __name__ == "__main__":
    main()
