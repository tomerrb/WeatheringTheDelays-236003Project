# %% [markdown]
# # Weathering The Delays: Causal Analysis of Weather Effects on Israeli Railway Delays
#
# **Course:** 236003 — Causal Inference
#
# This notebook reproduces all key experiments and figures from the project conclusions report.
# It applies **Causal Forest** (via `econml`) and **DoWhy** to investigate how weather conditions
# affect on-time performance across the Israeli railway network.
#
# **Structure:**
# 1. Setup & Data Preparation
# 2. Causal Forest: Multi-Treatment Analysis on Delays
# 3. Causal Forest: Multi-Treatment Analysis on Early Departures
# 4. DoWhy ATE Analysis
# 5. Time Period Analysis (COVID-19 & Oct 7 War)
# 6. Location-Based Analysis
# 7. Valley Route Hypothesis Testing
# 8. Key Findings (Headlines 1–12 with supporting graphs)
# 9. Conclusions

# %% [markdown]
# ## 0. Environment Setup

# %%
# Install required packages (uncomment and run if needed)
# !pip install pandas numpy scikit-learn econml dowhy matplotlib seaborn scipy

# %%
import pandas as pd
import numpy as np
import warnings
import os
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from scipy import stats

warnings.filterwarnings('ignore')

from econml.dml import CausalForestDML
import matplotlib
matplotlib.rcParams['figure.max_open_warning'] = 50
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('deep')

print("All imports loaded successfully.")

# %% [markdown]
# ---
# ## 1. Data Loading & Preparation
#
# The dataset contains monthly station-level train counts (delayed, on-time, early departure)
# joined with weather observations (temperature, precipitation, wind, weather code).

# %%
# === CONSTANTS ===

# Station group definitions
STATION_GROUPS = {
    'Kiryat Haim': {
        'stations': ['Kiryat Haim'],
        'description': 'Single station with extremely high early departure rate'
    },
    'Valley Route': {
        'stations': ['Kfar Baruch', 'Afula', 'Beit Shean', 'Yokneam-Kfar Yehoshua'],
        'description': 'Eastern Valley route from Haifa Junction to Beit Shean'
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

# Location classification lists
COASTAL_STATIONS = [
    'Tel Aviv Savidor Central', 'Tel Aviv HaShalom', 'Tel Aviv HaHagana', 'Tel Aviv University',
    'Herzliya', 'Netanya', 'Netanya Sapir', 'Hadera West', 'Caesarea-Pardes Hanna',
    'Binyamina', 'Atlit', 'Haifa Hof HaCarmel', 'Haifa Bat Galim', 'Haifa Center HaShmona',
    'Kiryat Motzkin', 'Kiryat Haim', 'Akko', 'Nahariya', 'Ashdod Ad Halom', 'Ashkelon'
]
PERIPHERAL_STATIONS = [
    'Nahariya', 'Akko', 'Karmiel', 'Ahihud', 'Netivot', 'Ofakim', 'Sderot',
    'Beit Shean', 'Afula', 'Kfar Baruch', 'Yokneam-Kfar Yehoshua', 'Dimona', 'Beit Shemesh'
]
TEL_AVIV_AREA = [
    'Tel Aviv Savidor Central', 'Tel Aviv HaShalom', 'Tel Aviv HaHagana', 'Tel Aviv University',
    'Bnei Brak', 'Petah Tikva Kiryat Arie', 'Petah Tikva Sgula', 'Rosh HaAyin North',
    'Holon Junction', 'Holon Wolfson', 'Bat Yam Komemiyut', 'Bat Yam Yoseftal',
    'Rishon LeZion Moshe Dayan', 'Herzliya', 'Raanana South', 'Raanana West',
    'Hod HaSharon Sokolov', 'Kfar Saba Nordau'
]
HAIFA_AREA = [
    'Haifa Hof HaCarmel', 'Haifa Bat Galim', 'Haifa Center HaShmona',
    'Kiryat Motzkin', 'Kiryat Haim', 'Hutzot HaMifratz', 'Merkavit HaMifratz'
]
VALLEY_ROUTE = ['Kfar Baruch', 'Afula', 'Beit Shean', 'Yokneam-Kfar Yehoshua']
JERUSALEM_AREA = ['Jerusalem Yitzhak Navon', 'Jerusalem Malha']
BEER_SHEVA_AREA = ['Beer Sheva Central', 'Beer Sheva North', 'Lehavim-Rahat', 'Dimona']

# Time periods
TIME_PERIODS = {
    'Pre-COVID':      {'start': (2015, 1), 'end': (2020, 2)},
    'COVID-19':       {'start': (2020, 3), 'end': (2021, 6)},
    'Post-COVID':     {'start': (2021, 7), 'end': (2023, 9)},
    'Oct7 War Period': {'start': (2023, 10), 'end': (2024, 12)},
}

# Causal Forest hyper-parameters (shared)
CF_PARAMS = dict(n_estimators=100, min_samples_leaf=10, max_depth=10, random_state=42, cv=3)

# Feature sets for Causal Forest
X_FEATURES = ['latitude', 'longitude', 'hodesh', 'station_encoded', 'region_encoded', 'season_encoded']
W_FEATURES = ['latitude', 'longitude', 'hodesh']

# %%
def load_and_prepare_data(filepath):
    """Load raw data, pivot to station-month, compute percentages and derived features."""
    df = pd.read_csv(filepath)
    print(f"Raw rows: {len(df):,}")

    pivot_df = df.pivot_table(
        index=['train_station_nm', 'station_name_en', 'shana', 'hodesh',
               'latitude', 'longitude', 'temp_max_avg', 'temp_min_avg',
               'temp_mean', 'precipitation_sum', 'rain_sum', 'windspeed_max',
               'weathercode_mode'],
        columns='station_status_nm',
        values='status_count',
        aggfunc='sum'
    ).reset_index().fillna(0)

    for col in ['delay', 'on_time', 'early_departure']:
        if col not in pivot_df.columns:
            pivot_df[col] = 0

    pivot_df['total_trains'] = pivot_df[['delay', 'on_time', 'early_departure']].sum(axis=1)
    pivot_df['delay_pct']   = pivot_df['delay'] / pivot_df['total_trains'] * 100
    pivot_df['early_pct']   = pivot_df['early_departure'] / pivot_df['total_trains'] * 100
    pivot_df['ontime_pct']  = pivot_df['on_time'] / pivot_df['total_trains'] * 100

    # Region (latitude-based)
    pivot_df['region'] = pd.cut(pivot_df['latitude'], bins=[30, 31.5, 32.3, 34],
                                labels=['South', 'Center', 'North'])

    # Season
    season_map = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                  3: 'Spring', 4: 'Spring', 5: 'Spring',
                  6: 'Summer', 7: 'Summer', 8: 'Summer',
                  9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}
    pivot_df['season'] = pivot_df['hodesh'].map(season_map)

    # Treatments
    pivot_df['high_temp']  = (pivot_df['temp_mean'] > pivot_df['temp_mean'].median()).astype(int)
    nonzero_precip = pivot_df.loc[pivot_df['precipitation_sum'] > 0, 'precipitation_sum'].median()
    pivot_df['high_precip'] = (pivot_df['precipitation_sum'] > nonzero_precip).astype(int)
    pivot_df['high_wind']  = (pivot_df['windspeed_max'] > pivot_df['windspeed_max'].quantile(0.75)).astype(int)
    pivot_df['bad_weather'] = (pivot_df['weathercode_mode'] >= 3).astype(int)

    # Encodings for CF
    le_station = LabelEncoder()
    pivot_df['station_encoded'] = le_station.fit_transform(pivot_df['station_name_en'])
    le_region  = LabelEncoder()
    pivot_df['region_encoded']  = le_region.fit_transform(pivot_df['region'].astype(str))
    le_season  = LabelEncoder()
    pivot_df['season_encoded']  = le_season.fit_transform(pivot_df['season'])

    # Time period
    def assign_period(row):
        ym = row['shana'] * 12 + row['hodesh']
        for name, p in TIME_PERIODS.items():
            if p['start'][0]*12 + p['start'][1] <= ym <= p['end'][0]*12 + p['end'][1]:
                return name
        return 'Other'
    pivot_df['time_period'] = pivot_df.apply(assign_period, axis=1)

    # Location flags
    pivot_df['is_coastal']     = pivot_df['station_name_en'].isin(COASTAL_STATIONS).astype(int)
    pivot_df['is_peripheral']  = pivot_df['station_name_en'].isin(PERIPHERAL_STATIONS).astype(int)
    pivot_df['is_tel_aviv']    = pivot_df['station_name_en'].isin(TEL_AVIV_AREA).astype(int)
    pivot_df['is_haifa']       = pivot_df['station_name_en'].isin(HAIFA_AREA).astype(int)
    pivot_df['is_valley']      = pivot_df['station_name_en'].isin(VALLEY_ROUTE).astype(int)
    pivot_df['is_jerusalem']   = pivot_df['station_name_en'].isin(JERUSALEM_AREA).astype(int)
    pivot_df['is_beer_sheva']  = pivot_df['station_name_en'].isin(BEER_SHEVA_AREA).astype(int)
    pivot_df['is_north']       = (pivot_df['latitude'] > 32.3).astype(int)
    pivot_df['is_south']       = (pivot_df['latitude'] < 31.5).astype(int)

    # Station group assignment
    pivot_df['station_group'] = 'Other'
    for gname, ginfo in STATION_GROUPS.items():
        mask = pivot_df['station_name_en'].isin(ginfo['stations'])
        pivot_df.loc[mask, 'station_group'] = gname

    print(f"Prepared dataset: {len(pivot_df):,} station-month observations, "
          f"{pivot_df['station_name_en'].nunique()} stations")
    return pivot_df

# %%
# Load the dataset (adjust path if necessary)
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath('__file__')), 'train_station_weather_combined.csv')
if not os.path.exists(DATA_PATH):
    DATA_PATH = '../full_dataset/train_station_weather_combined.csv'
if not os.path.exists(DATA_PATH):
    DATA_PATH = 'train_station_weather_combined.csv'

data = load_and_prepare_data(DATA_PATH)

# Quick overview
print(f"\nYears: {sorted(data['shana'].unique())}")
print(f"Temperature threshold (median): {data['temp_mean'].median():.2f}°C")
print(f"Overall delay %: {data['delay_pct'].mean():.2f}%")
print(f"Overall early departure %: {data['early_pct'].mean():.2f}%")
print(f"Overall on-time %: {data['ontime_pct'].mean():.2f}%")

# %% [markdown]
# ---
# ## 2. Causal Forest — Multi-Treatment Analysis on **Delays**
#
# We fit a separate `CausalForestDML` for each weather treatment and measure
# the heterogeneous Conditional Average Treatment Effect (CATE) on delay percentage.

# %%
TREATMENTS = {
    'high_temp':  'High Temperature (above median)',
    'high_precip': 'High Precipitation (above non-zero median)',
    'high_wind':  'High Wind (above 75th percentile)',
    'bad_weather': 'Bad Weather (weather code ≥ 3)',
}

def run_cf_for_treatment(data, treatment_col, outcome_col='delay_pct'):
    """Run CausalForestDML for one treatment-outcome pair and return results dict."""
    T = data[treatment_col].values
    Y = data[outcome_col].values
    X = data[X_FEATURES].values
    W = data[W_FEATURES].values

    cf = CausalForestDML(**CF_PARAMS)
    cf.fit(Y, T, X=X, W=W)
    cate = cf.effect(X)

    data_copy = data.copy()
    data_copy['cate'] = cate

    # Per-station mean CATE
    station_cate = data_copy.groupby('station_name_en')['cate'].mean()

    ate = cate.mean()
    n_contra = (station_cate * np.sign(ate) < 0).sum()

    print(f"  ATE = {ate:+.4f} | CATE range [{cate.min():.4f}, {cate.max():.4f}] | "
          f"Contradicting stations: {n_contra}/{len(station_cate)}")

    return {
        'model': cf, 'cate': cate, 'ate': ate,
        'cate_std': cate.std(), 'data': data_copy,
        'station_cate': station_cate,
        'n_contradicting': n_contra
    }


# Run all treatments on delay_pct
delay_results = {}
for t_col, t_desc in TREATMENTS.items():
    print(f"\n▶ {t_desc}")
    delay_results[t_col] = run_cf_for_treatment(data, t_col, 'delay_pct')

print("\n✅ All Causal Forest models for DELAYS have been fitted.")

# %% [markdown]
# ---
# ## 3. Causal Forest — Multi-Treatment Analysis on **Early Departures**
#
# Same methodology, but the outcome is now `early_pct`.

# %%
early_results = {}
for t_col, t_desc in TREATMENTS.items():
    print(f"\n▶ {t_desc}")
    early_results[t_col] = run_cf_for_treatment(data, t_col, 'early_pct')

print("\n✅ All Causal Forest models for EARLY DEPARTURES have been fitted.")

# %% [markdown]
# ---
# ## 4. DoWhy ATE Analysis
#
# We use DoWhy's linear regression estimator to calculate the Average Treatment Effect
# of high temperature on delay percentage, including subgroup analyses.

# %%
try:
    import dowhy
    from dowhy import CausalModel

    def dowhy_ate(df, treatment_col='high_temp', outcome_col='delay_pct',
                  confounders=None, label='Overall'):
        """Estimate ATE using DoWhy with linear regression."""
        if confounders is None:
            confounders = ['latitude', 'longitude', 'hodesh',
                           'precipitation_sum', 'windspeed_max', 'weathercode_mode']

        confounder_str = '\n'.join([f'W{i}' for i in range(len(confounders))])

        model = CausalModel(
            data=df,
            treatment=treatment_col,
            outcome=outcome_col,
            common_causes=confounders
        )
        identified = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            identified,
            method_name="backdoor.linear_regression"
        )
        ate_val = estimate.value
        print(f"  DoWhy ATE ({label}): {ate_val:+.4f}")
        return ate_val

    print("=== DoWhy ATE: High Temperature → Delays ===")
    dowhy_overall = dowhy_ate(data, label='All Stations')

    # Subgroups
    valley_data = data[data['is_valley'] == 1]
    if len(valley_data) > 50:
        dowhy_valley = dowhy_ate(valley_data, label='Valley Route')

    beer_sheva_data = data[data['is_beer_sheva'] == 1]
    if len(beer_sheva_data) > 50:
        dowhy_beer_sheva = dowhy_ate(beer_sheva_data, label='Beer Sheva')

    summer_data = data[data['season'] == 'Summer']
    winter_data = data[data['season'] == 'Winter']
    dowhy_summer = dowhy_ate(summer_data, label='Summer')
    dowhy_winter = dowhy_ate(winter_data, label='Winter')

    print("\n✅ DoWhy ATE analysis complete.")

except ImportError:
    print("⚠️ DoWhy not installed. Skipping DoWhy ATE analysis.")
    dowhy_overall = None

# %% [markdown]
# ---
# ## 5. Time Period Analysis
#
# We compare delay and early-departure rates across four time periods:
# Pre-COVID, COVID-19, Post-COVID, and the Oct 7 War period.

# %%
print("=" * 70)
print("TIME PERIOD ANALYSIS")
print("=" * 70)

period_order = ['Pre-COVID', 'COVID-19', 'Post-COVID', 'Oct7 War Period']
time_stats = []

for period in period_order:
    pdata = data[data['time_period'] == period]
    if len(pdata) == 0:
        continue
    row = {
        'Period': period,
        'Observations': len(pdata),
        'Delay %': pdata['delay_pct'].mean(),
        'Early %': pdata['early_pct'].mean(),
        'On-Time %': pdata['ontime_pct'].mean(),
    }
    # Weather treatment effects in each period
    for t_col in TREATMENTS:
        treated = pdata[pdata[t_col] == 1]['delay_pct'].mean()
        control = pdata[pdata[t_col] == 0]['delay_pct'].mean()
        row[f'{t_col}_effect'] = treated - control if not (np.isnan(treated) or np.isnan(control)) else 0
    time_stats.append(row)

time_df = pd.DataFrame(time_stats)
print(time_df[['Period', 'Observations', 'Delay %', 'Early %', 'On-Time %']].to_string(index=False))

# Most improved stations during COVID
precovid = data[data['time_period'] == 'Pre-COVID']
covid = data[data['time_period'] == 'COVID-19']
if len(covid) > 0 and len(precovid) > 0:
    covid_st = covid.groupby('station_name_en')['delay_pct'].mean()
    precovid_st = precovid.groupby('station_name_en')['delay_pct'].mean()
    common = covid_st.index.intersection(precovid_st.index)
    covid_diff = (covid_st[common] - precovid_st[common]).sort_values()
    print("\nTop 5 most improved stations during COVID-19:")
    print(covid_diff.head().to_string())

# %% [markdown]
# ---
# ## 6. Location-Based Analysis
#
# How does **location** alone affect delays? And how do weather effects vary by location?

# %%
print("=" * 70)
print("LOCATION-BASED ANALYSIS")
print("=" * 70)

location_vars = [
    ('is_north',      'Northern Region'),
    ('is_south',      'Southern Region'),
    ('is_coastal',    'Coastal Stations'),
    ('is_peripheral', 'Peripheral Stations'),
    ('is_tel_aviv',   'Tel Aviv Area'),
    ('is_haifa',      'Haifa Area'),
    ('is_valley',     'Valley Route'),
    ('is_jerusalem',  'Jerusalem Area'),
    ('is_beer_sheva', 'Beer Sheva Area'),
]

loc_results = []
for var, desc in location_vars:
    treated = data[data[var] == 1]
    control = data[data[var] == 0]
    if len(treated) < 10:
        continue
    loc_results.append({
        'Location': desc,
        'Delay %': treated['delay_pct'].mean(),
        'vs Rest': treated['delay_pct'].mean() - control['delay_pct'].mean(),
        'Early %': treated['early_pct'].mean(),
        'Early vs Rest': treated['early_pct'].mean() - control['early_pct'].mean(),
    })

loc_df = pd.DataFrame(loc_results).sort_values('Delay %')
print(loc_df.to_string(index=False))

# Weather effects by location
weather_by_loc = []
for var, desc in location_vars:
    loc_data = data[data[var] == 1]
    if len(loc_data) < 50:
        continue
    for t_col, t_desc in TREATMENTS.items():
        tr = loc_data[loc_data[t_col] == 1]['delay_pct'].mean()
        co = loc_data[loc_data[t_col] == 0]['delay_pct'].mean()
        eff = tr - co if not (np.isnan(tr) or np.isnan(co)) else 0
        weather_by_loc.append({'Location': desc, 'Treatment': t_col, 'Effect': eff})

weather_loc_df = pd.DataFrame(weather_by_loc)

# %% [markdown]
# ---
# ## 7. Valley Route Hypothesis Testing
#
# Statistical tests: Is the Valley Route delay rate significantly higher than the rest?

# %%
print("=" * 70)
print("VALLEY ROUTE HYPOTHESIS TESTING")
print("=" * 70)

valley_delays = data[data['is_valley'] == 1]['delay_pct']
other_delays  = data[data['is_valley'] == 0]['delay_pct']

# Welch's t-test
t_stat, p_val = stats.ttest_ind(valley_delays, other_delays, equal_var=False)
print(f"\nWelch's t-test: t={t_stat:.4f}, p={p_val:.6f}")
print(f"  Valley mean: {valley_delays.mean():.2f}%, Others: {other_delays.mean():.2f}%")

# Mann-Whitney U
u_stat, u_pval = stats.mannwhitneyu(valley_delays, other_delays, alternative='greater')
print(f"Mann-Whitney U (one-sided): U={u_stat:.0f}, p={u_pval:.6f}")

# Effect size (Cohen's d)
pooled_std = np.sqrt((valley_delays.std()**2 + other_delays.std()**2) / 2)
cohens_d = (valley_delays.mean() - other_delays.mean()) / pooled_std
print(f"Cohen's d = {cohens_d:.4f}")

# %% [markdown]
# ---
# ## 8. Station Group Summary Statistics
#
# Simple difference-in-means analysis for each station group.

# %%
print("=" * 70)
print("STATION GROUP SUMMARY")
print("=" * 70)

group_stats = []
for gname, ginfo in STATION_GROUPS.items():
    gdata = data[data['station_name_en'].isin(ginfo['stations'])]
    if len(gdata) == 0:
        continue
    row = {
        'Group': gname,
        'Stations': gdata['station_name_en'].nunique(),
        'Obs': len(gdata),
        'Delay %': gdata['delay_pct'].mean(),
        'Early %': gdata['early_pct'].mean(),
        'On-Time %': gdata['ontime_pct'].mean(),
    }
    for t_col in TREATMENTS:
        tr = gdata[gdata[t_col] == 1]['delay_pct'].mean()
        co = gdata[gdata[t_col] == 0]['delay_pct'].mean()
        row[f'{t_col}_delay'] = tr - co if not (np.isnan(tr) or np.isnan(co)) else 0
        tr_e = gdata[gdata[t_col] == 1]['early_pct'].mean()
        co_e = gdata[gdata[t_col] == 0]['early_pct'].mean()
        row[f'{t_col}_early'] = tr_e - co_e if not (np.isnan(tr_e) or np.isnan(co_e)) else 0
    group_stats.append(row)

group_df = pd.DataFrame(group_stats)
print(group_df[['Group', 'Stations', 'Obs', 'Delay %', 'Early %', 'On-Time %']].to_string(index=False))

# %% [markdown]
# ---
# # KEY FINDINGS — Headline-by-Headline
#
# Below we reproduce the key statistics and graphs for each headline from the conclusions report.

# %% [markdown]
# ---
# ### Headline 1: "Heat Doesn't Derail Trains — But It Changes Who Gets Delayed"
#
# The overall ATE of high temperature on delays is **negative** (slight decrease),
# yet ~36% of stations show the **opposite** effect.

# %%
ht = delay_results['high_temp']
print(f"Overall ATE (High Temp → Delays): {ht['ate']:+.4f} pp")
print(f"CATE range: [{ht['cate'].min():.4f}, {ht['cate'].max():.4f}]")
print(f"CATE std:   {ht['cate_std']:.4f}")
print(f"Contradicting stations: {ht['n_contradicting']}/{len(ht['station_cate'])}")

# Interesting stations
print("\nTop 5 stations where HIGH TEMP INCREASES delays:")
print(ht['station_cate'].sort_values(ascending=False).head().to_string())
print("\nTop 5 stations where HIGH TEMP DECREASES delays:")
print(ht['station_cate'].sort_values().head().to_string())

# %%
# --- GRAPH: Headline 1 — CATE Distribution + Top/Bottom Stations ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# CATE distribution
ax = axes[0]
ax.hist(ht['cate'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
ax.axvline(0, color='black', linestyle='-', linewidth=1)
ax.axvline(ht['ate'], color='red', linestyle='--', linewidth=2, label=f"ATE = {ht['ate']:+.2f}")
ax.set_xlabel('CATE (pp)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Distribution of Conditional Average Treatment Effects\n(High Temperature → Delays)', fontsize=13)
ax.legend(fontsize=11)

# Top / Bottom stations
ax = axes[1]
top5 = ht['station_cate'].sort_values(ascending=False).head(5)
bot5 = ht['station_cate'].sort_values().head(5)
combined = pd.concat([top5, bot5]).sort_values()
colors = ['#d73027' if v > 0 else '#4575b4' for v in combined]
ax.barh(combined.index, combined.values, color=colors)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Mean CATE (pp)', fontsize=12)
ax.set_title('Top 5 Most & Least Affected Stations\n(High Temperature → Delays)', fontsize=13)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 2: "The Valley Route — Most Weather-Vulnerable Line"
#
# The Valley Route shows the **largest positive** temperature effect on delays among all groups,
# and is sensitive to most weather treatments.

# %%
valley_row = group_df[group_df['Group'] == 'Valley Route'].iloc[0]
overall_delay = data['delay_pct'].mean()

print(f"Valley Route delay: {valley_row['Delay %']:.1f}% (overall: {overall_delay:.1f}%)")
print(f"\nValley Route weather treatment effects on DELAYS (diff-in-means):")
for t_col, t_desc in TREATMENTS.items():
    overall_eff = delay_results[t_col]['ate']
    valley_eff = valley_row[f'{t_col}_delay']
    print(f"  {t_desc}: Valley = {valley_eff:+.2f} pp | Overall ATE = {overall_eff:+.2f} pp")

# Valley station CATEs from CF
valley_station_cate = ht['station_cate'].reindex(VALLEY_ROUTE).dropna()
print(f"\nCF CATE for Valley stations (High Temp):")
print(valley_station_cate.to_string())

# %%
# --- GRAPH: Headline 2 — Valley Route treatment effects comparison ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Treatment effects: Valley vs Overall
ax = axes[0]
labels = list(TREATMENTS.values())
valley_effs = [valley_row[f'{t}_delay'] for t in TREATMENTS]
overall_effs = [delay_results[t]['ate'] for t in TREATMENTS]

x = np.arange(len(labels))
w = 0.35
ax.bar(x - w/2, valley_effs, w, label='Valley Route', color='#d73027', alpha=0.85)
ax.bar(x + w/2, overall_effs, w, label='Overall ATE (CF)', color='steelblue', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([l.split('(')[0].strip() for l in labels], fontsize=10)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylabel('Effect on Delay % (pp)', fontsize=12)
ax.set_title('Weather Effects on Delays:\nValley Route vs Overall', fontsize=13)
ax.legend()

# Valley station breakdown
ax = axes[1]
valley_data_sub = data[data['is_valley'] == 1]
station_delays = valley_data_sub.groupby('station_name_en')['delay_pct'].mean().sort_values()
colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(station_delays)))
ax.barh(station_delays.index, station_delays.values, color=colors)
ax.axvline(overall_delay, color='red', linestyle='--', label=f'Overall: {overall_delay:.1f}%')
ax.set_xlabel('Mean Delay %', fontsize=12)
ax.set_title('Valley Route Station Delays', fontsize=13)
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headlines 3 & 4: "COVID-19 Was the Best Thing for Train Punctuality" & "October 7 War — Similar Pattern"
#
# Both crisis periods show **reduced delay rates** and **increased early departures**,
# likely due to reduced passenger volumes.

# %%
print("Time Period Performance:")
print(time_df[['Period', 'Delay %', 'Early %', 'On-Time %']].to_string(index=False))

if len(time_df) >= 4:
    covid_row = time_df[time_df['Period'] == 'COVID-19'].iloc[0]
    precovid_row = time_df[time_df['Period'] == 'Pre-COVID'].iloc[0]
    war_row = time_df[time_df['Period'] == 'Oct7 War Period'].iloc[0]
    postcovid_row = time_df[time_df['Period'] == 'Post-COVID'].iloc[0]

    print(f"\nCOVID vs Pre-COVID:  Δ Delay = {covid_row['Delay %'] - precovid_row['Delay %']:+.2f} pp")
    print(f"War vs Post-COVID:   Δ Delay = {war_row['Delay %'] - postcovid_row['Delay %']:+.2f} pp")
    print(f"COVID vs War:        COVID Delay = {covid_row['Delay %']:.1f}%, War = {war_row['Delay %']:.1f}%")

# %%
# --- GRAPH: Headlines 3 & 4 — Time period comparison ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart: Delay + Early by period
ax = axes[0]
x = np.arange(len(time_df))
w = 0.3
ax.bar(x - w/2, time_df['Delay %'], w, label='Delay %', color='#d73027', alpha=0.85)
ax.bar(x + w/2, time_df['Early %'], w, label='Early Dep. %', color='#4575b4', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(time_df['Period'], fontsize=10, rotation=10)
ax.set_ylabel('Percentage', fontsize=12)
ax.set_title('Delay & Early Departure Rates by Time Period', fontsize=13)
ax.legend()

# If COVID data available — show stations most improved
ax = axes[1]
if 'covid_diff' in dir() and len(covid_diff) > 0:
    top_bottom = pd.concat([covid_diff.head(5), covid_diff.tail(5)])
    colors = ['#4575b4' if v < 0 else '#d73027' for v in top_bottom]
    ax.barh(top_bottom.index, top_bottom.values, color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Change in Delay % (COVID − Pre-COVID)', fontsize=11)
    ax.set_title('Stations Most Changed During COVID-19', fontsize=13)
else:
    ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 5: "Kiryat Haim — 63% of Trains Leave Early"
#
# A clear operational anomaly: Kiryat Haim's early departure rate is ~63%,
# dwarfing the national average of ~6%.

# %%
kh_data = data[data['station_name_en'] == 'Kiryat Haim']
overall_early = data['early_pct'].mean()

print(f"Kiryat Haim early departure %: {kh_data['early_pct'].mean():.1f}%")
print(f"National average early dep. %:  {overall_early:.1f}%")
print(f"Kiryat Haim delay %:           {kh_data['delay_pct'].mean():.1f}%")
print(f"Kiryat Haim on-time %:         {kh_data['ontime_pct'].mean():.1f}%")

# Station-level early departure ranking
station_early = data.groupby('station_name_en')['early_pct'].mean().sort_values(ascending=False)
print(f"\nTop 10 stations by early departure rate:")
print(station_early.head(10).to_string())

# %%
# --- GRAPH: Headline 5 — Kiryat Haim early departure comparison ---
fig, ax = plt.subplots(figsize=(12, 6))
top15 = station_early.head(15)
colors = ['#d73027' if s == 'Kiryat Haim' else '#4575b4' for s in top15.index]
bars = ax.barh(top15.index[::-1], top15.values[::-1], color=colors[::-1])
ax.axvline(overall_early, color='green', linestyle='--', linewidth=2, label=f'National Avg: {overall_early:.1f}%')
ax.set_xlabel('Mean Early Departure %', fontsize=12)
ax.set_title('Top 15 Stations by Early Departure Rate', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 6: "Rain Causes Delays — But Only in Some Areas"
#
# The overall precipitation ATE is near zero, but specific station groups see notable effects.

# %%
hp = delay_results['high_precip']
print(f"Overall ATE (High Precip → Delays): {hp['ate']:+.4f} pp")

# Group-level precipitation effects
print(f"\nPrecipitation effect by station group (diff-in-means):")
for _, row in group_df.iterrows():
    g = row['Group']
    eff = row['high_precip_delay']
    marker = "⬆" if eff > 1 else ("⬇" if eff < -1 else " ")
    print(f"  {marker} {g:25s}: {eff:+.2f} pp")

# %%
# --- GRAPH: Headline 6 — Precipitation effect by station group ---
fig, ax = plt.subplots(figsize=(10, 6))
sorted_groups = group_df.sort_values('high_precip_delay')
colors = ['#d73027' if v > 0 else '#4575b4' for v in sorted_groups['high_precip_delay']]
ax.barh(sorted_groups['Group'], sorted_groups['high_precip_delay'], color=colors)
ax.axvline(0, color='black', linewidth=0.5)
ax.axvline(hp['ate'], color='green', linestyle='--', linewidth=2, label=f"Overall ATE: {hp['ate']:+.2f}")
ax.set_xlabel('Effect of High Precipitation on Delay % (pp)', fontsize=12)
ax.set_title('Precipitation Effect on Delays by Station Group', fontsize=14)
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 7: "Jerusalem — Most Reliable Station in the Network"
#
# Jerusalem stations have the **lowest delay rate** and show minimal weather sensitivity.

# %%
jer_row = group_df[group_df['Group'] == 'Jerusalem Stations'].iloc[0]
print(f"Jerusalem delay %:  {jer_row['Delay %']:.1f}%  (National: {overall_delay:.1f}%)")
print(f"Jerusalem on-time %: {jer_row['On-Time %']:.1f}%")
print(f"\nJerusalem weather effects on delays:")
for t_col, t_desc in TREATMENTS.items():
    print(f"  {t_desc}: {jer_row[f'{t_col}_delay']:+.2f} pp")

# %% [markdown]
# ---
# ### Headline 8: "Haifa's Bad Weather Problem"
#
# The Haifa area shows the **strongest bad-weather effect** on delays of any station group.

# %%
haifa_row = group_df[group_df['Group'] == 'Haifa Stations'].iloc[0]
print(f"Haifa delay %: {haifa_row['Delay %']:.1f}%  (National: {overall_delay:.1f}%)")
print(f"\nHaifa weather effects on delays:")
for t_col, t_desc in TREATMENTS.items():
    print(f"  {t_desc}: {haifa_row[f'{t_col}_delay']:+.2f} pp")

print(f"\nComparison — bad_weather effect:")
for _, row in group_df.iterrows():
    print(f"  {row['Group']:25s}: {row['bad_weather_delay']:+.2f} pp")

# %%
# --- GRAPH: Headlines 7 & 8 — Jerusalem vs Haifa weather effects ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, (gname, ax) in enumerate(zip(['Jerusalem Stations', 'Haifa Stations'], axes)):
    grow = group_df[group_df['Group'] == gname].iloc[0]
    labels_short = ['Temp', 'Precip', 'Wind', 'Bad Wx']
    vals = [grow[f'{t}_delay'] for t in TREATMENTS]
    colors = ['#d73027' if v > 0 else '#4575b4' for v in vals]
    ax.bar(labels_short, vals, color=colors, alpha=0.85)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('Effect on Delay % (pp)', fontsize=12)
    ax.set_title(f'{gname}\n(Mean Delay: {grow["Delay %"]:.1f}%)', fontsize=13)

plt.suptitle('Weather Effects on Delays: Jerusalem vs Haifa', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 9: "Location Matters More Than Weather"
#
# Geographic location effects on delay rates are often **larger** than any single
# weather treatment effect.

# %%
print("Location effects on delays (sorted):")
print(loc_df[['Location', 'Delay %', 'vs Rest']].to_string(index=False))

max_loc_eff = loc_df['vs Rest'].abs().max()
max_weather_ate = max(abs(delay_results[t]['ate']) for t in TREATMENTS)
print(f"\nLargest location effect:  {max_loc_eff:.2f} pp")
print(f"Largest weather ATE:     {max_weather_ate:.2f} pp")
print(f"→ Location / Weather ratio: {max_loc_eff / max_weather_ate:.1f}x")

# %%
# --- GRAPH: Headline 9 — Location effects on delays ---
fig, ax = plt.subplots(figsize=(10, 6))
sorted_loc = loc_df.sort_values('vs Rest')
colors = ['#d73027' if v > 0 else '#4575b4' for v in sorted_loc['vs Rest']]
ax.barh(sorted_loc['Location'], sorted_loc['vs Rest'], color=colors)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Delay Difference vs Rest of Network (pp)', fontsize=12)
ax.set_title('Location Effects on Delay Rates', fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 10: "Valley Route — Rain Decreases Delays (Contradiction)"
#
# While rain generally increases delays, the Valley Route shows the **opposite** effect.

# %%
valley_precip = group_df[group_df['Group'] == 'Valley Route'].iloc[0]['high_precip_delay']
overall_precip = delay_results['high_precip']['ate']
print(f"Valley Route precip effect: {valley_precip:+.2f} pp")
print(f"Overall ATE (Precip):       {overall_precip:+.2f} pp")

print(f"\nAll 4 Valley Route weather effects:")
vr = group_df[group_df['Group'] == 'Valley Route'].iloc[0]
for t_col, t_desc in TREATMENTS.items():
    v_eff = vr[f'{t_col}_delay']
    o_eff = delay_results[t_col]['ate']
    contra = "⚠ CONTRADICTS" if (v_eff * o_eff < 0 and abs(v_eff) > 0.5) else ""
    print(f"  {t_desc:35s}: Valley {v_eff:+.2f} | Overall {o_eff:+.2f}  {contra}")

# %% [markdown]
# ---
# ### Headline 11: "Haifa Area — 13.9pp More Early Departures Than Average"
#
# The Haifa area has a dramatically higher early departure rate than the rest of the network.

# %%
haifa_early_row = loc_df[loc_df['Location'] == 'Haifa Area']
if len(haifa_early_row) > 0:
    print(f"Haifa Area early dep. rate: {haifa_early_row.iloc[0]['Early %']:.1f}%")
    print(f"Haifa early diff vs rest:   {haifa_early_row.iloc[0]['Early vs Rest']:+.1f} pp")

# CF-based CATE for early departures — Haifa stations
haifa_station_cate = early_results['high_temp']['station_cate']
haifa_cates = haifa_station_cate.reindex(HAIFA_AREA).dropna()
print(f"\nCF CATE (High Temp → Early Dep.) for Haifa stations:")
print(haifa_cates.to_string())

# %%
# --- GRAPH: Headline 11 — Early departure by location ---
fig, ax = plt.subplots(figsize=(10, 6))
sorted_loc_e = loc_df.sort_values('Early %')
colors = ['#d73027' if s == 'Haifa Area' else '#4575b4' for s in sorted_loc_e['Location']]
ax.barh(sorted_loc_e['Location'], sorted_loc_e['Early %'], color=colors)
ax.axvline(data['early_pct'].mean(), color='green', linestyle='--', linewidth=2,
           label=f"National Avg: {data['early_pct'].mean():.1f}%")
ax.set_xlabel('Mean Early Departure %', fontsize=12)
ax.set_title('Early Departure Rates by Location', fontsize=14)
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ### Headline 12: "Peripheral Stations Show Opposite Weather Effects"
#
# Peripheral and remote stations often contradict overall weather trends.

# %%
periph_row = group_df[group_df['Group'] == 'Periphery Stations'].iloc[0]
print(f"Periphery delay %: {periph_row['Delay %']:.1f}% (National: {overall_delay:.1f}%)")
print(f"\nPeriphery weather effects vs Overall ATE:")
for t_col, t_desc in TREATMENTS.items():
    p_eff = periph_row[f'{t_col}_delay']
    o_eff = delay_results[t_col]['ate']
    contra = "⚠ CONTRADICTS" if (p_eff * o_eff < 0 and abs(p_eff) > 0.5) else ""
    print(f"  {t_desc:35s}: Periph {p_eff:+.2f} | Overall {o_eff:+.2f}  {contra}")

# Per-station CF CATE for peripheral stations
periph_cate = ht['station_cate'].reindex(PERIPHERAL_STATIONS + VALLEY_ROUTE).dropna().sort_values()
print(f"\nCF CATE (High Temp → Delays) for peripheral & Valley stations:")
print(periph_cate.to_string())

# %%
# --- GRAPH: Headline 12 — Weather effects heatmap by station group ---
fig, ax = plt.subplots(figsize=(12, 7))

heatmap_data = group_df.set_index('Group')[[f'{t}_delay' for t in TREATMENTS]]
heatmap_data.columns = [TREATMENTS[t].split('(')[0].strip() for t in TREATMENTS]

sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdBu_r', center=0, ax=ax,
            cbar_kws={'label': 'Effect on Delay % (pp)'}, linewidths=0.5)
ax.set_title('Weather Effects on Delays by Station Group\n(Positive = Weather Increases Delays)', fontsize=14)
ax.set_xlabel('Weather Treatment', fontsize=12)
ax.set_ylabel('Station Group', fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Summary: ATE Comparison Across All Treatments
#
# A final summary comparing the overall ATE for each weather treatment on both
# delays and early departures.

# %%
# --- GRAPH: Summary ATE bar chart ---
fig, ax = plt.subplots(figsize=(10, 6))

labels = [TREATMENTS[t].split('(')[0].strip() for t in TREATMENTS]
delay_ates = [delay_results[t]['ate'] for t in TREATMENTS]
early_ates  = [early_results[t]['ate'] for t in TREATMENTS]

x = np.arange(len(labels))
w = 0.35
ax.bar(x - w/2, delay_ates, w, label='Effect on Delays', color='#d73027', alpha=0.85)
ax.bar(x + w/2, early_ates, w, label='Effect on Early Dep.', color='#4575b4', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylabel('Average Treatment Effect (pp)', fontsize=12)
ax.set_title('Causal Forest ATE: All Weather Treatments', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()

# Summary table
summary = pd.DataFrame({
    'Treatment': labels,
    'ATE on Delays': [f"{v:+.4f}" for v in delay_ates],
    'ATE on Early Dep.': [f"{v:+.4f}" for v in early_ates],
    'Contradicting (Delays)': [delay_results[t]['n_contradicting'] for t in TREATMENTS],
})
print(summary.to_string(index=False))

# %% [markdown]
# ---
# ## Conclusions
#
# 1. **Weather effects are heterogeneous** — the overall ATE hides substantial variation across stations.
# 2. **Location matters more than weather** — geographic and operational factors dominate weather effects.
# 3. **The Valley Route is the most weather-vulnerable** line in the network.
# 4. **Kiryat Haim** has an operational anomaly (63% early departures) unrelated to weather.
# 5. **Jerusalem** is the most weather-resilient station, while **Haifa** is most sensitive to bad weather.
# 6. **Crisis periods (COVID-19, Oct 7 War)** improved punctuality, likely via reduced volumes.
# 7. **Peripheral stations** often show opposite weather effects compared to the overall trend.
#
# These findings demonstrate that simplistic "weather → delays" causal claims are misleading.
# Heterogeneous treatment effects analysis (via Causal Forest) reveals the true complexity
# of the Israeli railway system's response to weather conditions.
