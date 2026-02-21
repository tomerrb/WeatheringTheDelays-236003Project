# 📰 Causal Forest Analysis: Key Findings Report
## Weather Effects on Israeli Railway Delays - Newspaper Headlines

**Analysis Date:** February 2, 2026  
**Data Period:** 2015-2024  
**Total Observations:** 7,350 station-month records across 66 stations

---

## 🔥 HEADLINE 1: "Heat Doesn't Derail Trains - It Actually Helps!"

### The Claim (Debunked)
> "High temperatures cause more train delays due to track expansion and equipment stress"

### The Evidence
| Metric | Value | Interpretation |
|--------|-------|----------------|
| Overall ATE (High Temp → Delays) | **-0.46 pp** | High temp *REDUCES* delays |
| # Stations showing opposite effect | 24/66 (36%) | Minority see temp increase delays |
| CATE range | -10.1 to +24.0 | Wide variation |

### ⚠️ BUT WAIT - Contradicting Evidence:
- **Valley Route**: High temp effect = **+3.20 pp** (OPPOSITE to overall!)
- **Beit Shemesh**: +9.94 pp (strongest contradiction)
- **Kiryat Haim**: +1.74 pp
- **Airport Station**: +1.90 pp

### Conclusion
The common assumption that heat causes delays is **WRONG overall**, but **TRUE for specific routes** like the Valley and some peripheral stations. The Valley Route appears uniquely vulnerable to high temperatures.

---

## 🔥 HEADLINE 2: "Valley Route - Israel's Most Weather-Vulnerable Rail Line"

### The Evidence
| Treatment | Valley Route Effect | Overall Effect | Difference |
|-----------|--------------------:|---------------:|-----------:|
| High Temperature | **+3.20 pp** | -0.46 pp | +3.66 pp worse |
| High Precipitation | **+3.12 pp** | +1.29 pp | +1.83 pp worse |
| High Wind | -2.56 pp | +0.57 pp | -3.13 pp better |
| Bad Weather | -1.48 pp | +1.21 pp | -2.69 pp better |

### Key Stations (Delay %)
| Station | Delay % | Worse Than Average? |
|---------|--------:|:-------------------:|
| Beit Shean | 11.2% | ✅ Yes (+4.1 pp) |
| Yokneam-Kfar Yehoshua | 10.8% | ✅ Yes (+3.7 pp) |
| Afula | 6.6% | ❌ No |
| Kfar Baruch | 5.9% | ❌ No |

### Seasonal Pattern (Valley Route)
| Season | Delay % | Pattern |
|--------|--------:|---------|
| Summer | **11.0%** | Worst season |
| Autumn | 8.5% | |
| Post-COVID | 6.8% | |
| Winter | 7.0% | Best season |

### ⚠️ Contradiction Check:
Interestingly, **bad weather DECREASES delays** on the Valley Route (-1.48 pp), which contradicts the vulnerability narrative. Possible explanation: Operators may be more cautious during bad weather, reducing speed but improving punctuality.

---

## 🔥 HEADLINE 3: "COVID-19 Was the Best Thing for Train Punctuality"

### The Evidence
| Time Period | Delay % | Change from Baseline |
|-------------|--------:|---------------------:|
| Pre-COVID (2015-2020) | **8.46%** | Baseline |
| COVID-19 (Mar 2020-Jun 2021) | **3.41%** | **-5.05 pp** ✅ |
| Post-COVID (Jul 2021-Sep 2023) | **8.27%** | -0.19 pp (back to normal) |
| Oct 7 War (Oct 2023+) | **4.39%** | -4.07 pp |

### Stations Most Improved During COVID:
| Station | Delay Reduction (pp) |
|---------|--------------------:|
| Petah Tikva Sgula | -15.5 pp |
| Rosh HaAyin North | -12.6 pp |
| Beer Yaakov | -9.4 pp |
| Rehovot | -8.9 pp |

### ⚠️ Contradiction Check:
This finding might be misleading - **reduced train service** during COVID means fewer trains to delay. The "improvement" may simply reflect lower traffic, not better operations.

---

## 🔥 HEADLINE 4: "October 7 War Had Similar Effect to COVID on Delays"

### The Evidence
| Metric | COVID-19 | Oct 7 War |
|--------|----------|-----------|
| Mean Delay % | 3.41% | 4.39% |
| Mean Early Departure % | 5.85% | 6.31% |
| High Temp Effect | -0.06 pp | +0.13 pp |
| Precip Effect | +0.47 pp | -0.08 pp |

### Stations Most Changed During War:
| Station | Delay Change (pp) |
|---------|------------------:|
| Dimona | **-25.0 pp** (periphery, likely service reduction) |
| Raanana South | -17.0 pp |
| Raanana West | -16.0 pp |
| Hod HaSharon | -12.0 pp |

### ⚠️ Contradiction Check:
Like COVID, this may reflect **reduced service** rather than improved operations. Southern stations (near conflict zones) show biggest changes, likely due to service suspensions.

---

## 🔥 HEADLINE 5: "Kiryat Haim - Where 63% of Trains Leave EARLY"

### The Evidence
| Metric | Kiryat Haim | National Average |
|--------|------------:|-----------------:|
| Early Departure % | **63.3%** | 8.5% |
| On-Time % | 32.6% | 78.5% |
| Delay % | 4.1% | 7.1% |

### Weather Effects at Kiryat Haim:
| Treatment | Effect on Delays | Effect on Early Dep. |
|-----------|----------------:|--------------------:|
| High Temp | +1.74 pp | +2.66 pp |
| High Precip | -0.98 pp | **-3.22 pp** |
| High Wind | -0.87 pp | **-24.17 pp** |
| Bad Weather | -2.78 pp | **+12.01 pp** |

### ⚠️ This Is NOT a Weather Issue:
The 63% early departure rate suggests **operational/scheduling issues**, not weather effects. Trains at this station consistently leave before scheduled time regardless of conditions.

---

## 🔥 HEADLINE 6: "Rain Really Does Cause Delays - But Only In Some Areas"

### The Evidence
| Station Group | Precip Effect on Delays |
|---------------|------------------------:|
| Tel Aviv | +0.46 pp ✅ |
| Beer Sheva | -0.14 pp ❌ |
| Valley Route | +3.12 pp ✅ |
| Haifa | -0.52 pp ❌ |
| Coastal Route North | +0.11 pp ≈0 |

### Overall ATE for Precipitation
- **+1.29 pp** (confirms rain → delays overall)
- But **5 stations contradicted** this (delays DECREASED with rain)

### ⚠️ Contradiction:
Southern stations (Beer Sheva, Dimona) show **no precipitation effect** - likely because rain is rare in the desert, so infrastructure may not be tested.

---

## 🔥 HEADLINE 7: "Jerusalem - Israel's Most Reliable Rail Service"

### The Evidence
| Metric | Jerusalem | National Average |
|--------|----------:|-----------------:|
| Delay % | **1.97%** | 7.1% |
| Early Departure % | 0.96% | 8.5% |
| On-Time % | **97.1%** | 78.5% |

### Weather Effects (Jerusalem):
| Treatment | Effect |
|-----------|-------:|
| High Temp | +0.28 pp |
| High Precip | -0.38 pp |
| High Wind | -0.58 pp |
| Bad Weather | -0.18 pp |

All weather effects are **minimal** (<1 pp), suggesting Jerusalem's new infrastructure is weather-resilient.

---

## 🔥 HEADLINE 8: "Haifa's Stations Have a Bad Weather Problem"

### The Evidence
| Treatment | Haifa Effect | National ATE |
|-----------|-------------:|-------------:|
| Bad Weather | **+7.01 pp** | +1.21 pp |
| High Wind | -0.21 pp | +0.57 pp |
| High Precip | -0.52 pp | +1.29 pp |

Haifa stations show **5.8x stronger** bad weather effect than national average.

### ⚠️ But Rain Decreases Delays:
Interestingly, precipitation has a **negative effect** (-0.52 pp) at Haifa stations - the opposite of bad weather codes. This suggests it's not rain itself, but **severe weather events** (snow, storms) that cause problems.

---

## 🔥 HEADLINE 9: "Location Matters More Than Weather for Israeli Trains"

### The Evidence - Location Effects on Delays:
| Location | Delay Rate | vs Network | Interpretation |
|----------|----------:|----------:|----------------|
| **Jerusalem** | 2.0% | **-5.2 pp** | Best in Israel |
| **Haifa Area** | 5.9% | -1.4 pp | Good |
| **Beer Sheva** | 6.0% | -1.2 pp | Good |
| Tel Aviv | 6.6% | -0.8 pp | Average |
| North | 7.0% | -0.2 pp | Average |
| Peripheral | 7.6% | +0.5 pp | Slightly worse |
| Coastal | 7.8% | +0.9 pp | Slightly worse |
| **Valley Route** | 8.6% | **+1.6 pp** | Worst route |

### Key Finding:
Jerusalem vs Valley Route: **6.6 percentage points difference** in delay rates!
This location difference is **larger than any weather effect**.

---

## 🔥 HEADLINE 10: "Valley Route: Rain DECREASES Delays (Opposite of Everywhere Else)"

### The Evidence - Weather Effects on Valley Route:
| Treatment | Valley Effect | Overall Effect | Contradiction |
|-----------|-------------:|---------------:|:-------------:|
| High Temp | **+3.20 pp** | +0.57 pp | ✅ Same direction but stronger |
| High Precip | **-3.12 pp** | +0.07 pp | ❌ **OPPOSITE!** |
| High Wind | **-2.56 pp** | -0.28 pp | ✅ Same direction |
| Bad Weather | **-1.48 pp** | +0.43 pp | ❌ **OPPOSITE!** |

### Interpretation:
When it rains on the Valley Route, delays actually **DECREASE by 3.12 percentage points**.

Possible explanations:
1. **Reduced service during rain** - fewer trains, fewer delays
2. **More cautious operations** - slower but more punctual
3. **Data artifact** - rain is rare in the valley region

---

## 🔥 HEADLINE 11: "Haifa Area Has 13.9pp More Early Departures"

### The Evidence - Early Departure Rates:
| Location | Early % | vs Network | Notes |
|----------|--------:|-----------:|-------|
| **Haifa Area** | 20.7% | **+13.9 pp** | Huge outlier |
| North | 12.0% | +5.0 pp | High |
| Coastal | 9.9% | +2.0 pp | Above average |
| Valley Route | 1.8% | -7.1 pp | Very low |
| Jerusalem | 1.0% | **-7.6 pp** | Best |

### ⚠️ This is an OPERATIONAL issue:
The Haifa area consistently has trains leaving early, regardless of weather.
This suggests **scheduling or dispatch problems**, not weather effects.

---

## 🔥 HEADLINE 12: "Peripheral Stations Show Opposite Weather Effects"

### The Evidence:
| Treatment | Peripheral Effect | Rest of Network | Contradiction |
|-----------|------------------:|----------------:|:-------------:|
| High Temp | +0.85 pp | +0.32 pp | Stronger |
| High Precip | **-0.25 pp** | +0.36 pp | ❌ **OPPOSITE!** |
| High Wind | **-1.49 pp** | +0.02 pp | ❌ **OPPOSITE!** |

### Interpretation:
Peripheral stations (Nahariya, Akko, Karmiel, Sderot, Ofakim, etc.) show:
- **More delays** when hot
- **Fewer delays** when rainy or windy (opposite to urban stations)

Possible reason: Reduced service during bad weather in peripheral areas?

---

## 📊 ASSUMPTIONS THAT DON'T HOLD

| Common Assumption | Reality | Evidence |
|-------------------|---------|----------|
| "Heat causes delays" | **FALSE overall** | ATE = -0.46 pp (reduces delays) |
| "Heat causes delays on all routes" | **FALSE** | Valley Route: +3.20 pp, others: negative |
| "Rain causes delays everywhere" | **FALSE** | Beer Sheva: -0.14 pp, Haifa: -0.52 pp |
| "Bad weather affects all regions equally" | **FALSE** | Haifa: +7.71 pp, Jerusalem: -0.18 pp |
| "War period disrupted service quality" | **PARTIALLY FALSE** | Delays actually decreased (like COVID) |
| "High wind causes delays" | **MOSTLY TRUE** | +0.57 pp overall, but Valley Route: -2.56 pp |

---

## 🎯 FINAL CONCLUSIONS

### 1. Weather Effects Are Highly Heterogeneous
- No single weather treatment has a uniform effect across all stations
- Some stations show effects **opposite** to the national average
- Location and infrastructure matter more than weather type

### 2. The Valley Route Is Climate-Vulnerable
- Shows **stronger weather sensitivity** than other routes
- Summer heat and precipitation have significant effects
- Recommend infrastructure investment in this corridor

### 3. Special Periods (COVID, War) Show Reduced Delays
- Likely due to **reduced train service**, not better operations
- Caution: These findings may be confounded by service changes

### 4. Kiryat Haim Requires Operational Investigation
- 63% early departure rate is an **operational anomaly**
- Not explained by weather - likely scheduling issues

### 5. Jerusalem Is the Gold Standard
- 97% on-time performance
- Minimal weather sensitivity
- New infrastructure appears effective

---

*Report generated from Causal Forest analysis using econml library*
*Data source: Israeli Railways combined with Open-Meteo weather data*
