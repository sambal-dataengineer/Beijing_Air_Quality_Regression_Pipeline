# Findings: Aotizhongxin station, data analysis for the PM2.5 MLP project

**Dataset:** UCI Beijing Multi-Site Air Quality (id 501), one station (Aotizhongxin), hourly, Mar 2013 to Feb 2017.
**Goal of this stage:** understand the _pattern_ of missingness before choosing how to fill it, then clean, split, build features and set baselines.
**Last updated:** end of conversation 4. Data analysis is complete (sections 1 to 22); MLP and experiments come next (section 26).
**Rule for this file:** write conclusions from the printed output (use f-strings), one conclusion per table. Anything marked "my arithmetic", "inference", "hypothesis" or "estimate" is not a printout.

## Contents

| Part                        | Sections                                                                                                                          |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| A. Understanding the data   | 1 EDA recap, 2 time axis, 3 weather, 4 pollutants, 5 wind direction, 6 gap lengths, 7 outage timing, 8 PM2.5 gaps and fill limits |
| B. Split and validity       | 9 split plan, 10 correction log (conv. 2), 11 decisions (conv. 2), 12 validity checks, 13 test-period gaps                        |
| C. Cleaning                 | 14 implementation and `clean_station`, 15 corrections (conv. 3), 16 decisions (conv. 3)                                           |
| D. Modelling data (conv. 4) | 17 splits verified, 18 features and target, 19 EDA, 20 usable rows, 21 NaN inputs, 22 scaler and baselines                        |
| E. Review and plan          | 23 notebook review, 24 corrections (conv. 4), 25 decisions (conv. 4), 26 status and open tasks                                    |

---

## 1. EDA recap

Shape: (35064, 18). Duplicate rows: 0. Duplicates in `No`: 0.

### 1.1 Column types and non-null counts

| #   | Column  | Non-null | Dtype   | Missing |
| --- | ------- | -------- | ------- | ------- |
| 0   | No      | 35064    | int64   | 0       |
| 1   | year    | 35064    | int64   | 0       |
| 2   | month   | 35064    | int64   | 0       |
| 3   | day     | 35064    | int64   | 0       |
| 4   | hour    | 35064    | int64   | 0       |
| 5   | PM2.5   | 34139    | float64 | 925     |
| 6   | PM10    | 34346    | float64 | 718     |
| 7   | SO2     | 34129    | float64 | 935     |
| 8   | NO2     | 34041    | float64 | 1023    |
| 9   | CO      | 33288    | float64 | 1776    |
| 10  | O3      | 33345    | float64 | 1719    |
| 11  | TEMP    | 35044    | float64 | 20      |
| 12  | PRES    | 35044    | float64 | 20      |
| 13  | DEWP    | 35044    | float64 | 20      |
| 14  | RAIN    | 35044    | float64 | 20      |
| 15  | wd      | 34983    | object  | 81      |
| 16  | WSPM    | 35050    | float64 | 14      |
| 17  | station | 35064    | object  | 0       |

dtypes: float64 (11), int64 (5), object (2). Memory: 4.8+ MB.

Missing as % of 35,064 rows (my arithmetic): CO 5.1, O3 4.9, NO2 2.9, SO2 2.7, PM2.5 2.6, PM10 2.0, wd 0.2, weather columns 0.06.

### 1.2 Numeric summary (describe)

| Column | Mean      | Std       | Min    | 25%    | 50%    | 75%    | Max   |
| ------ | --------- | --------- | ------ | ------ | ------ | ------ | ----- |
| PM2.5  | 82.7736   | 82.1357   | 3      | 22     | 58     | 114    | 898   |
| PM10   | 110.0604  | 95.2231   | 2      | 38     | 87     | 155    | 984   |
| SO2    | 17.3759   | 22.8230   | 0.2856 | 3      | 9      | 21     | 341   |
| NO2    | 59.3058   | 37.1162   | 2      | 30     | 53     | 82     | 290   |
| CO     | 1262.9451 | 1221.4361 | 100    | 500    | 900    | 1500   | 10000 |
| O3     | 56.3534   | 57.9166   | 0.2142 | 8      | 42     | 82     | 423   |
| TEMP   | 13.5846   | 11.3991   | -16.8  | 3.1    | 14.5   | 23.3   | 40.5  |
| PRES   | 1011.8469 | 10.4040   | 985.9  | 1003.3 | 1011.4 | 1020.1 | 1042  |
| DEWP   | 3.1231    | 13.6889   | -35.3  | -8.1   | 3.8    | 15.6   | 28.5  |
| RAIN   | 0.0674    | 0.9101    | 0      | 0      | 0      | 0      | 72.5  |
| WSPM   | 1.7085    | 1.2041    | 0      | 0.9    | 1.4    | 2.2    | 11.2  |

The per-column min, max and average printout gives the same values as this table. `No`, `year`, `month`, `day`, `hour`: year runs 2013 to 2017, month 1 to 12, day 1 to 31, hour 0 to 23.

### 1.3 Categorical summary

- `station`: 1 unique value (Aotizhongxin), constant.
- `wd`: 16 unique values, top is NE.

| wd  | Count | wd  | Count |
| --- | ----- | --- | ----- |
| NE  | 5140  | NW  | 1860  |
| ENE | 3950  | ESE | 1717  |
| SW  | 3359  | NNW | 1589  |
| E   | 2608  | SE  | 1341  |
| NNE | 2445  | S   | 1304  |
| WSW | 2212  | W   | 1171  |
| SSW | 2098  | WNW | 1101  |
| N   | 2066  | SSE | 1022  |

### 1.4 Early observations (from the EDA, to test later)

- PM2.5 is right-skewed: mean 82.8 vs median 58. Consider a log-transformed target.
- CO has min exactly 100 and max exactly 10000: possible sensor floor or cap.
- SO2 min (0.2856) and O3 min (0.2142) are non-integers while most values are whole numbers: possible unit conversion or calibration artefact.
- RAIN max is 72.5 mm in one hour, while 75% of values are 0. Check whether that is real.
- PM2.5 max of 898 is probably a genuine haze event. Do not clip it blindly.
- `No` is just a row index and `station` is constant, so both carry no information.

---

## 2. Is the time axis continuous?

"No duplicates" only proves nothing repeats. Continuity also needs no skipped hours, so three checks were run.

Created a single `datetime` column from `year`, `month`, `day`, `hour`.

```python
df['datetime'].duplicated().sum()

df = df.sort_values('datetime').reset_index(drop=True)
print("Is monotonic increasing:", df['datetime'].is_monotonic_increasing)

expected_range = pd.date_range(start=df['datetime'].min(), end=df['datetime'].max(), freq='h')
print(f"Expected length: {len(expected_range)}")
print(f"Actual row count: {len(df)}")
missing_timestamps = expected_range.difference(df['datetime'])
print(f"Skipped timestamps count: {len(missing_timestamps)}")
print(missing_timestamps)

print(df['datetime'].diff().value_counts())
```

Output:

```
np.int64(0)
Is monotonic increasing: True
Expected length: 35064
Actual row count: 35064
Skipped timestamps count: 0
DatetimeIndex([], dtype='datetime64[ns]', freq='h')
0 days 01:00:00    35063
```

**Conclusion:** the time axis is continuous: 35,064 hourly rows over 4 years, sorted, no duplicates, no skips. The diff count is 35,063 because the first row has no previous row.
**Why it matters:** gap lengths counted in rows only equal gap lengths in hours if the index is continuous.

Dropped columns: `No`, `year`, `month`, `day`, `hour`, `station`. Sin/cos time features will be built from `datetime`.

---

## 3. Weather columns (TEMP, PRES, DEWP, RAIN, WSPM)

```python
weather_cols_4 = ['TEMP', 'PRES', 'DEWP', 'RAIN']   # called `cols` in the notebook
all_aligned = (df[weather_cols_4].isna().nunique(axis=1) == 1).all()
print(all_aligned)
```

Output: `True`

**Conclusion:** TEMP, PRES, DEWP and RAIN are missing in exactly the same 20 rows. All 14 WSPM gaps sit inside those rows. None of the six pollutants is missing in those rows.

Rows where TEMP is empty (TEMP, PRES, DEWP, RAIN are NaN in all of them):

| Row         | datetime                  | WSPM | wd  |
| ----------- | ------------------------- | ---- | --- |
| 16748       | 2015-01-27 20:00          | NaN  | NaN |
| 17263       | 2015-02-18 07:00          | NaN  | NaN |
| 31047       | 2016-09-14 15:00          | 3.1  | SW  |
| 31315-31319 | 2016-09-25 19:00 to 23:00 | NaN  | NaN |
| 31320       | 2016-09-26 00:00          | 2.4  | NE  |
| 33872       | 2017-01-10 08:00          | 2.6  | NW  |
| 33882       | 2017-01-10 18:00          | 2.0  | SW  |
| 34083-34087 | 2017-01-19 03:00 to 07:00 | NaN  | NaN |
| 34088       | 2017-01-19 08:00          | 1.1  | NW  |
| 34285-34286 | 2017-01-27 13:00 to 14:00 | NaN  | NaN |
| 34287       | 2017-01-27 15:00          | 5.4  | SW  |

The 20 hours form **8 runs**: 1, 1, 1, 6, 1, 1, 6, 3 hours (sum 20). Longest run is 6 hours.

Notes:

- **WSPM and `wd` differ from the other weather columns:** TEMP, PRES, DEWP and RAIN have 20 missing rows, but WSPM and `wd` are missing in only 14 of them. Six rows (31047, 31320, 33872, 33882, 34088, 34287) have TEMP, PRES, DEWP and RAIN missing but WSPM present.
- **Where they fall in the split** (my arithmetic from the dates, with train = Mar 2013 to Feb 2015, validation = Mar 2015 to Feb 2016, test = Mar 2016 to Feb 2017): 2 rows are in training (Jan and Feb 2015), 0 in validation, and 18 in test (Sep 2016 and Jan 2017).
- **Observation to check:** in 7 of these 20 rows PM2.5 equals PM10 exactly (for example 168/168, 182/182). Count how often `PM2.5 == PM10` across the whole dataset.

---

## 4. Pollutant columns (PM2.5, PM10, SO2, NO2, CO, O3)

### 4.1 Rows where all six are missing

Found **637 rows** where all six pollutants are empty. These were removed into a second dataframe (`df1`) only to study the partial gaps. The main `df` is unchanged.

```python
pollutant_cols = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']   # called `cols` in the notebook
df1 = df.dropna(subset=pollutant_cols, how='all').copy()

null_summary = df1[pollutant_cols].isna().sum(axis=1).value_counts().sort_index()
print(null_summary)
```

Output:

| Missing values in the row | Rows   |
| ------------------------- | ------ |
| 0                         | 31,896 |
| 1                         | 2,042  |
| 2                         | 344    |
| 3                         | 47     |
| 4                         | 87     |
| 5                         | 11     |

Check: 31,896 + 2,042 + 344 + 47 + 87 + 11 = 34,427 = 35,064 − 637. Rows with 2 to 5 missing = 489.

**Conclusion:** most rows (31,896) are complete. 2,042 rows miss exactly one pollutant, and 489 rows miss two to five.

### 4.2 Which combinations go missing together

```python
patterns = df1[pollutant_cols].isna().value_counts()
multi_null_patterns = patterns[patterns.index.map(sum) >= 2]
print(multi_null_patterns)
```

Top patterns (decoded by me from the pandas display, where repeated values are blanked; verify against your notebook):

| Pollutants missing together   | Rows |
| ----------------------------- | ---- |
| CO + O3                       | 203  |
| SO2 + NO2 + CO + O3           | 84   |
| PM2.5 + PM10                  | 50   |
| SO2 + CO                      | 33   |
| SO2 + NO2 + CO                | 20   |
| NO2 + CO                      | 18   |
| SO2 + NO2                     | 12   |
| PM2.5 + PM10 + SO2 + NO2 + CO | 9    |
| NO2 + O3                      | 7    |
| PM2.5 + O3                    | 6    |
| PM2.5 + CO                    | 6    |

The other 19 patterns each cover 5 rows or fewer, 41 rows in total (203 + ... adds up to 489 overall).

**Conclusion:** the most common joint failures are CO with O3 (203 rows), the four-gas group SO2/NO2/CO/O3 (84) and the particulate pair PM2.5/PM10 (50).

### 4.3 Pairwise overlap

```python
null_mask = df1[pollutant_cols].isna().astype(int)
pairwise_null_counts = null_mask.T.dot(null_mask)
print(pairwise_null_counts)
```

Output:

```
       PM2.5  PM10  SO2  NO2    CO    O3
PM2.5    288    72   16   23    24    15
PM10      72    81   12   16    14     3
SO2       16    12  298  132   153    98
NO2       23    16  132  386   138   101
CO        24    14  153  138  1139   300
O3        15     3   98  101   300  1082
```

Diagonals equal the original missing counts minus 637 (PM2.5: 925 − 637 = 288, CO: 1776 − 637 = 1139).

**Conclusion:** the strongest overlap is CO and O3 (300 shared rows), then SO2 with CO (153) and NO2 with CO (138).
**Interpretation:** only about 26% of CO's missing rows overlap with O3's (300 of 1,139, my arithmetic), so most gaps are independent. "Failing in sensor groups" is a hypothesis, not a proven finding.

---

## 5. Where is `wd` missing?

The pollutant analysis could not see `wd`, so its 81 gaps were tested separately. The hypothesis was that some `wd` gaps sit in rows where the pollutants are present.

```python
all_pollutants_missing = df[pollutant_cols].isna().all(axis=1)   # True only if ALL six are missing
weather_missing = df[weather_cols].isna().all(axis=1)            # weather_cols = TEMP, PRES, DEWP, RAIN (4 columns) -> 20 rows
wd_missing = df['wd'].isna()

wd_in_all_pollutants = (wd_missing & all_pollutants_missing).sum()
wd_in_weather = (wd_missing & weather_missing).sum()
wd_in_neither = (wd_missing & ~all_pollutants_missing & ~weather_missing).sum()

print(f"Total wd missing:                       {wd_missing.sum()}")
print(f"In all_pollutants_missing (637):        {wd_in_all_pollutants}")
print(f"In weather_missing:                     {wd_in_weather}")
print(f"In neither:                             {wd_in_neither}")
```

Output:

```
Total wd missing:                81
In all_pollutants_missing (637): 0
In weather_missing:              14
In neither:                      67
```

**Conclusion:** 0 + 14 + 67 = 81. The wind-direction sensor kept working during the pollutant outages. 14 gaps coincide with the weather gaps, and 67 are isolated, so `wd` needs its own treatment.
**Mask definition (corrected in conversation 4):** `weather_cols` in the notebook holds four columns (TEMP, PRES, DEWP, RAIN), so `weather_missing` has 20 rows, the same 20 as the alignment check in section 3. The 14 printed above is the overlap of `wd` missing with those 20 rows. The 0 + 14 + 67 = 81 split is unchanged. (The earlier text said five columns and 14 rows; that was wrong.)

---

## 6. Measuring gap lengths per column

A "run" is a stretch of consecutive missing hours, so one gap is one run.

```python
def summarize_runs(s, is_mask=False):
    m = s if is_mask else s.isna()              # True = missing
    run_id = m.ne(m.shift()).cumsum()           # label each stretch of identical values
    missing_runs = m[m].groupby(run_id).size()  # length of each missing run
    return pd.Series({
        'total_missing': int(m.sum()),
        'num_runs': len(missing_runs),
        'longest_run_hrs': int(missing_runs.max()) if len(missing_runs) > 0 else 0,
        'runs_gt_3h': int((missing_runs > 3).sum()),
        'runs_gt_24h': int((missing_runs > 24).sum()),
    })

targets = [
    ('all_pollutants_missing', all_pollutants_missing, True),
    ('PM2.5', df['PM2.5'], False), ('PM10', df['PM10'], False),
    ('SO2', df['SO2'], False), ('NO2', df['NO2'], False),
    ('CO', df['CO'], False), ('O3', df['O3'], False),
    ('TEMP', df['TEMP'], False), ('PRES', df['PRES'], False),
    ('DEWP', df['DEWP'], False), ('RAIN', df['RAIN'], False),
    ('wd', df['wd'], False), ('WSPM', df['WSPM'], False),
]
summary_table = pd.DataFrame(
    {name: summarize_runs(series, is_mask) for name, series, is_mask in targets}
).T
print(summary_table)
```

**How it works:** `m.shift()` moves the series down one row. `.ne()` is True where the value changed, which marks the start of a run. `.cumsum()` gives every row in a run the same label. Keeping only the True rows (`m[m]`) and counting per label gives each gap's length.
Tiny example: `m = [F,T,T,F,T,F,F,T,T,T]` gives run ids `[1,2,2,3,4,5,5,6,6,6]` and gap lengths 2, 1, 3.

Output:

| Column                 | total_missing | num_runs | longest_run_hrs | runs_gt_3h | runs_gt_24h |
| ---------------------- | ------------- | -------- | --------------- | ---------- | ----------- |
| all_pollutants_missing | 637           | 120      | 343             | 13         | 3           |
| PM2.5                  | 925           | 209      | 343             | 23         | 4           |
| PM10                   | 718           | 162      | 343             | 16         | 3           |
| SO2                    | 935           | 209      | 343             | 22         | 5           |
| NO2                    | 1023          | 328      | 343             | 23         | 4           |
| CO                     | 1776          | 378      | 343             | 60         | 9           |
| O3                     | 1719          | 632      | 343             | 57         | 9           |
| TEMP                   | 20            | 8        | 6               | 2          | 0           |
| PRES                   | 20            | 8        | 6               | 2          | 0           |
| DEWP                   | 20            | 8        | 6               | 2          | 0           |
| RAIN                   | 20            | 8        | 6               | 2          | 0           |
| wd                     | 81            | 63       | 5               | 4          | 0           |
| WSPM                   | 14            | 5        | 5               | 2          | 0           |

**How to read it** (average gap = total ÷ runs, my arithmetic):

- O3 averages about 2.7 h per gap (many tiny gaps), PM2.5 about 4.4 h, CO about 4.7 h, `wd` about 1.3 h (almost all single hours).
- Every pollutant has a longest run of exactly 343 h, equal to `all_pollutants_missing`. This points to one shared outage.
- Weather columns and `wd` have only short gaps (longest 6 h), and none longer than 24 h.
- PM2.5 has 4 runs over 24 h while `all_pollutants_missing` has 3, so at least one long PM2.5 gap is not a shared outage (identified in section 8).
- CO and O3 are the messiest inputs (9 runs over 24 h each, 57 to 60 runs over 3 h).
- The mean gap length is pulled up by the 343 h run. **TODO:** add a median gap length to `summarize_runs`.

---

## 7. When do the 637 all-pollutant hours happen?

```python
outages_by_ym = (
    df.loc[all_pollutants_missing, 'datetime']
      .dt.to_period('M').value_counts().sort_index()
)
print("All-pollutant missing hours by Year-Month:")
print(outages_by_ym)
print(f"\nTotal months affected: {len(outages_by_ym)}")
```

Output (hours per month):

| Year | Month: hours                                                                              |
| ---- | ----------------------------------------------------------------------------------------- |
| 2014 | Jan: 6, Feb: 16, Apr: 64, May: 5, Jul: 1, Aug: 1, Oct: 7, Nov: 4, **Dec: 352**            |
| 2015 | Jan: 3, Feb: 3, Mar: 11, Apr: 6, May: 1, Jun: 10, Jul: 5, Aug: 9, Sep: 8, Nov: 11, Dec: 6 |
| 2016 | Jan: 8, Feb: 1, Mar: 11, Apr: 7, May: 3, Jun: 4, Jul: 29, Aug: 6, Sep: 21, Oct: 2, Dec: 1 |
| 2017 | Jan: 1, Feb: 14                                                                           |

Total months affected: 33. Yearly totals (my arithmetic): 2014 = 456, 2015 = 73, 2016 = 93, 2017 = 15. Sum = 637.

**Conclusions:**

- One outage dominates. The 343 h run (2014-12-17 10:00 to 2014-12-31 16:00, about 14 days) is 343 of 637 hours, about 54%: just over half, not "most".
- **Wording for the report:** the data shows a _continuous outage of unknown cause_. "Power outage" is a guess. If speculating, write "possibly a power or equipment failure".
- The other 294 hours are scattered shorter gaps over about 32 months (352 − 343 = 9 more hours fall in Dec 2014).
- There are no all-pollutant outages in 2013. The first is in Jan 2014.
- **Inference (to confirm):** April 2014 has 64 all-pollutant hours and July 2016 has 29. These probably contain the 64 h and 25 h PM2.5 runs in section 8, which would make them shared outages. (July 2016 confirmed in section 13.2; April 2014 not checked.)

---

## 8. PM2.5 (the target): long gaps and fill limits

### 8.1 PM2.5 runs longer than 24 hours

```python
pm25_missing = df['PM2.5'].isna()
run_id = pm25_missing.ne(pm25_missing.shift()).cumsum()
pm25_runs = (
    df.loc[pm25_missing].groupby(run_id)['datetime']
      .agg(start_time='min', end_time='max', duration_hrs='count')
)
long_runs = pm25_runs[pm25_runs['duration_hrs'] > 24]
print("PM2.5 missing runs over 24 hours:")
print(long_runs.to_string(index=False))
```

Output:

```
start_time           end_time             duration_hrs
2014-04-26 17:00:00  2014-04-29 08:00:00            64
2014-12-17 10:00:00  2014-12-31 16:00:00           343
2016-04-09 14:00:00  2016-04-10 17:00:00            28
2016-07-25 17:00:00  2016-07-26 17:00:00            25
```

Check: 64 + 343 + 28 + 25 = 460.

**Conclusions:**

- The 343 h run is the December 2014 outage and is 37% of all PM2.5 missing hours (343 / 925).
- **Inference (not confirmed):** the 28 h run in April 2016 looks PM2.5-specific, because April 2016 has only 7 all-pollutant missing hours. The other three long runs line up with the three `all_pollutants_missing` runs over 24 h. **Resolved:** April 2016 is PM2.5-only (section 13.1); July 2016 (25 h) is a multi-pollutant outage (section 13.2).

### 8.2 How many missing hours would each fill limit recover?

```python
total_pm25_missing = pm25_runs['duration_hrs'].sum()
for limit in [3, 6, 12, 24]:
    hours_in_runs = pm25_runs.loc[pm25_runs['duration_hrs'] <= limit, 'duration_hrs'].sum()
    pct = (hours_in_runs / total_pm25_missing) * 100
    print(f"Runs <= {limit:2d} hours: {hours_in_runs:4d} missing hours ({pct:.1f}% of all PM2.5 missing)")
```

Output:

```
Runs <=  3 hours:  269 missing hours (29.1% of all PM2.5 missing)
Runs <=  6 hours:  315 missing hours (34.1% of all PM2.5 missing)
Runs <= 12 hours:  330 missing hours (35.7% of all PM2.5 missing)
Runs <= 24 hours:  465 missing hours (50.3% of all PM2.5 missing)
```

Check: 465 + 460 = 925.

| Limit | Hours covered | Gain over previous limit | Still missing (925 − covered) | % of 35,064 rows |
| ----- | ------------- | ------------------------ | ----------------------------- | ---------------- |
| 3 h   | 269           | 269                      | 656                           | 1.9%             |
| 6 h   | 315           | 46                       | 610                           | 1.7%             |
| 12 h  | 330           | 15                       | 595                           | 1.7%             |
| 24 h  | 465           | 135                      | 460                           | 1.3%             |

**Conclusion:** going from 3 h to 12 h barely helps. The 24 h limit recovers 135 more hours, but those are 13 to 24 h gaps, and a straight line across a day-night cycle is a guess, not a measurement. A short limit is cheap and honest.
**Caveat:** this counts only rows with a missing target. Each unfilled hour also breaks the lag-1, lag-3 and lag-24 features of later rows, so the real loss is a little higher. Count it after building the lags.

---

## 9. Train / validation / test split

- Train: Mar 2013 to Feb 2015. Validation: Mar 2015 to Feb 2016. Test: Mar 2016 to Feb 2017.
- **Reason:** the data ends in Feb 2017, so a calendar-year split would make the test set two winter months only. Mar-Feb periods each cover a full seasonal cycle.
- Expected rows (my arithmetic, to verify): 17,520 / 8,784 / 8,760 (validation includes the 29 Feb 2016 leap day). Total 35,064.
- The April 2014 and December 2014 outages both fall in training. The 28 h and 25 h PM2.5 gaps (and a 20 h gap in March 2016) fall in the test period, so those rows are excluded as targets.
- **Resolved in conversation 4 (section 17):** printed 17,520 / 8,784 / 8,760, total 35,064.

---

## 10. Correction log

Errors found and fixed, so the report does not repeat them.

| Where                          | Original wrote | Printout shows               |
| ------------------------------ | -------------- | ---------------------------- |
| Rows with 0 nulls              | 31,096         | **31,896**                   |
| Rows with 1 null               | 2,643          | **2,042**                    |
| Rows with 2 to 5 nulls         | 369            | **489** (344 + 47 + 87 + 11) |
| CO + O3 missing together       | 163            | **203**                      |
| SO2 + NO2 + CO + O3 together   | 64             | **84**                       |
| NO2 and O3 shared missing rows | 181            | **101**                      |

Other corrections:

- **"No duplicates, so continuous"** was half a proof. Continuity needed the `date_range`, `.difference()` and `diff()` checks (section 2).
- **"Power outage"** is a guess. Write "outage of unknown cause" (section 7).
- **"Most of the 637 rows"** should be "just over half" (54%).
- **`cols` was reused** for two different lists. Use `pollutant_cols` (6) and `weather_cols_4` or `weather_cols` (5) in reusable functions.
- **`ffill(limit=3)` is wrong for "fill gaps of 3 h or fewer".** In pandas it fills the first 3 hours of _every_ gap, including the 343 h outage. To fill only short gaps, compute each gap's length with the `run_id` trick and fill only runs of length 3 or less.
- **Interpolation within a split still leaks.** It uses the value after the gap, so a feature at hour t would know about t+1. Forward-fill only looks backwards, so it is safer for features.
- **Weather-gap rows by split:** 2 in training, 0 in validation, 18 in test (section 3), not "some in validation and test".

---

## 11. Decisions made

1. **Validity checks first.** Impossible values become NaN before any filling.
2. **Weather columns:** forward-fill, limit 6 (the longest gap is 6 h, so all 20 rows are covered). RAIN is filled with 0 for these rows, because it is mostly 0 and forward-filling could copy rain into dry hours. Do this before building lags.
3. **Pollutants:** fill only gaps of 3 hours or fewer, using gap-length logic and not plain `ffill(limit=3)`.
4. **Do not fill** the 343 h December 2014 outage or any other long gap.
5. **Drop** the 637 all-pollutant rows and any PM2.5 still missing, as target rows. Keep the hourly index intact until the lags are built.
6. **PM2.5 flag column:** 0 = real value, 1 = filled. Evaluate validation and test only on flag = 0. Compute the 637-row mask and the flag _before_ filling. For other pollutants a flag is optional (at most one combined `any_input_filled` column).
7. **Rule:** build lags on the full continuous hourly index, then drop rows. Dropping first would make `shift(24)` point at the wrong hour.
8. **Rejected:** filling the 637 rows (or the weather rows) with seasonal "typical" values.
   - For PM2.5 it creates fake labels, flattens real haze swings and contaminates lag features.
   - For weather, real neighbouring values are better evidence than a seasonal average.
   - If ever used, compute climatology from the training period only.
   - Possible later experiment: dropped vs climatology-filled, compared on real PM2.5 only.
9. **`wd`:** undecided. Options: forward-fill with limit 5, or convert to an angle (16 compass points × 22.5°) and encode as sin/cos. Never linearly interpolate the angle (350° and 10° average to 180°, not 0°).

---

---

## 12. Validity checks (conversation 3)

Goal: find impossible or suspicious values before any filling. Percentages are of all 35,064 rows unless stated. Outputs for 12.1 to 12.3 were read from notebook screenshots.

### 12.1 CO at its limits

```python
co_100 = (df['CO'] == 100).sum()
co_10000 = (df['CO'] == 10000).sum()
```

Output:

```
CO == 100:   220 rows (0.66%)    # % of non-missing CO
CO == 10000: 5 rows (0.02%)
```

**Conclusion:** 220 rows sit at the lower limit and 5 at the upper limit. A reading at 100 means "at most 100" (censored), not an impossible value, so it is kept. The 10,000 rows are handled in 12.7.

### 12.2 RAIN = 72.5 mm

Printed the 6 rows before and after the single row with RAIN = 72.5 (index 3927, 2013-08-11 15:00).

| datetime         | RAIN | TEMP | DEWP | PRES   | WSPM |
| ---------------- | ---- | ---- | ---- | ------ | ---- |
| 2013-08-11 14:00 | 3.6  | 28.5 | 27.4 | 997.4  | 4.3  |
| 2013-08-11 15:00 | 72.5 | 23.5 | 23.0 | 1000.4 | 3.9  |
| 2013-08-11 16:00 | 6.8  | 23.6 | 23.1 | 998.9  | 0.4  |

**Conclusion:** it is one isolated value inside a storm. Rain is 3.6 mm before and 6.8 mm after, TEMP falls 5 degrees between 14:00 and 15:00, and DEWP is within 0.5 of TEMP at 15:00. Keep it. It will dominate scaling, so `log1p(RAIN)` is a later experiment.

### 12.3 DEWP > TEMP

Output: `Total rows where DEWP > TEMP: 0`

**Conclusion:** no violations, nothing to change.

### 12.4 SO2 and O3: non-integers and floor values

| Column | Non-integer rows | % of non-missing | Smallest unique values                     | Non-integers in 2013 |
| ------ | ---------------- | ---------------- | ------------------------------------------ | -------------------- |
| SO2    | 417 / 34,129     | 1.22%            | 0.2856, 0.5712, 0.8568, 1.0, 1.1424, 1.428 | 405 of 417           |
| O3     | 908 / 33,345     | 2.72%            | 0.2142, 0.4284, 0.6426, 0.8568, 1.0, 1.071 | 897 of 908           |

The smallest SO2 values are multiples of 0.2856 and the smallest O3 values are multiples of 0.2142.
**Inference (not checked):** a unit conversion (ppb to µg/m³, about 2.86 for SO2 and 2.14 for O3, factors from memory) applied to readings with 0.1 resolution.
Non-integers appear in 14 months (SO2) and 15 months (O3), almost all in 2013, with a few in 2014 and 2015.

Floor values:

| Value   | Rows  | % of non-missing |
| ------- | ----- | ---------------- |
| SO2 = 2 | 6,706 | 19.6%            |
| O3 = 1  | 1,520 | 4.6%             |
| O3 = 2  | 4,224 | 12.7%            |

**Conclusion:** keep all of them. The decimals are valid values on a different grid. The piled-up floor values look like a detection limit, the same idea as CO = 100 (inference).

### 12.5 PM2.5 > PM10

Distribution of the excess (PM2.5 minus PM10): 1,183 rows (3.37% of all rows).

| count | mean    | std     | min | 25% | 50% | 75% | max |
| ----- | ------- | ------- | --- | --- | --- | --- | --- |
| 1,183 | 22.4155 | 32.5935 | 1   | 6.5 | 16  | 29  | 587 |

```python
exc = df[df['PM2.5'] > df['PM10']].copy()
exc['excess'] = exc['PM2.5'] - exc['PM10']
print(exc['excess'].quantile([0.5, 0.75, 0.9, 0.95, 0.99]))
for t in [10, 25, 50, 100]:
    n_t = (exc['excess'] > t).sum()
    print(f"excess > {t}: {n_t} rows ({n_t / len(df) * 100:.2f}% of all rows)")
```

Output:

```
0.50     16.0
0.75     29.0
0.90     45.0
0.95     62.9
0.99    121.0
excess > 10: 726 rows (2.07% of all rows)
excess > 25: 358 rows (1.02% of all rows)
excess > 50: 93 rows (0.27% of all rows)
excess > 100: 15 rows (0.04% of all rows)
```

**Conclusion:** the quantiles rise smoothly with no natural break, so a cutoff has to be justified from the neighbouring hours, not from the distribution.

**Which column is wrong?** Printed 3 hours either side of the 5 largest excesses (rows 1835, 1836, 7383, 1559, 1521). In all 5, PM2.5 jumps for 1 to 2 hours and returns (for example 197, 665, 665, NaN, 32 on 2013-05-16 while PM10 stays at 78 to 141). PM10 stays smooth, so PM2.5 is the suspect.

Then printed a random sample of 5 rows with excess 50 to 100 (`random_state=0`: rows 4606, 3129, 3581, 8462, 4161). Here PM2.5 is smooth (for example 156, 161, 149, 134, 71, 57, 52 on 2013-07-09) and PM10 is the erratic column (112 to 24 on 2013-07-28).

**Conclusion:** large excesses mean PM2.5 is bad, and moderate excesses (50 to 100) mean PM10 is bad. The provisional threshold of 50 was raised to 100. The sample is only 5 rows per band, so this is evidence, not proof.

By year:

| Year | Rows with PM2.5 > PM10 | Of those, excess > 50 |
| ---- | ---------------------- | --------------------- |
| 2013 | 763                    | 69                    |
| 2014 | 398                    | 24                    |
| 2015 | 7                      | 0                     |
| 2016 | 3                      | 0                     |
| 2017 | 12                     | 0                     |

Check: 763 + 398 + 7 + 3 + 12 = 1,183 and 69 + 24 = 93.
**Conclusion:** the problem is concentrated in 2013 to 2014. From 2015 on there are only 22 rows and none over 50.

**The 15 rows with excess > 100** (2013-05-03 to 2014-01-07, all in training). Printed 2 hours either side of each.

- Real PM2.5 spikes (10 rows): 1521, 1522, 1528, 1529, 1559, 1835, 1836, 7383, 7384, 7504. PM2.5 jumps while PM10 stays smooth (for example 61, 195, 186, 58 against PM10 at 73 to 80 on 2013-05-03).
- Not spikes (5 rows): 2878, 2930, 2948, 3128, 5573. PM2.5 is smooth and PM10 collapses (for example PM10 237 to 13 on 2013-10-19) or both fall together (row 2878).

```python
X = 100
n_nan_pm = int(((df['PM2.5'] - df['PM10']) > X).sum())
print(f"Conclusion: {n_nan_pm} PM2.5 values set to NaN ({n_nan_pm / len(df) * 100:.2f}% of all rows).")
```

Output: `Conclusion: 15 PM2.5 values set to NaN (0.04% of all rows).`

**Conclusion:** the rule is PM2.5 set to NaN where PM2.5 minus PM10 > 100. It removes about 10 true spikes and about 5 plausible values. This is accepted: leaving 665-sized fake targets in training would be worse, a smarter rule would be over-engineering for 15 rows, and none of the 15 is in validation or test.

### 12.6 PM2.5 == PM10 over time

Denominator here is rows where both values exist (not all rows).

| Year | Equal rows | Rows with both | % equal |
| ---- | ---------- | -------------- | ------- |
| 2013 | 250        | 7,328          | 3.41    |
| 2014 | 2,796      | 8,255          | 33.87   |
| 2015 | 2,511      | 8,541          | 29.40   |
| 2016 | 3,237      | 8,606          | 37.61   |
| 2017 | 505        | 1,400          | 36.07   |

Total equal rows: 9,299 (26.5% of all rows, 27.2% of rows with both, my arithmetic). Most common equal values are low: 14 (157 rows), 10 (155), 13 (147), 9 and 8 (137 each).

Monthly share, key points:

| Period               | % equal                                                                  |
| -------------------- | ------------------------------------------------------------------------ |
| Mar 2013 to Apr 2014 | 0.3% to 7.7% every month (Jun 2013 highest at 7.7%)                      |
| May 2014             | 20.6%                                                                    |
| Jun 2014             | 94.7%                                                                    |
| Jul 2014             | 100.0%                                                                   |
| Aug 2014             | 65.0%                                                                    |
| Sep to Dec 2014      | 31.2%, 49.1%, 12.6%, 7.0%                                                |
| Jan 2015 to Feb 2017 | 6.2% to 80.7% (summer peaks, for example 73.4% Jul 2016, 80.7% Aug 2016) |

**Conclusion:** there is a step change around May 2014. Jun 2013 and Jul 2013 were only 7.7% and 7.3%, so it is not just a summer effect. The cause is unknown. Hypothesis: PM10 is copied from PM2.5, or the processing changed. After the step there is a seasonal pattern with higher shares in summer.
**Why it matters:** the first 14 months of training data behave differently from the rest, and all of validation and test sit in the later regime. Keep the rows and report the shift. Dropping the early months would cost over 1,400 rows for no clear gain.
**Answers the observation in section 3:** 7 of the 20 weather-gap rows have PM2.5 == PM10 (35%). Those rows fall in 2015 to 2017, where the yearly share is 29.4% to 37.6%, so this looks like the base rate and not a special link (my reading).

### 12.7 CO = 10,000 (5 rows)

```python
co_idx = df.index[df['CO'] == 10000]
print(df.loc[co_idx, 'datetime'].dt.year.value_counts().sort_index())
```

Output: 2015 = 3 rows, 2016 = 2 rows.

| Row   | datetime         | Neighbouring CO                    | PM2.5 around it  |
| ----- | ---------------- | ---------------------------------- | ---------------- |
| 24126 | 2015-12-01 06:00 | NaN, 9,100, 9,500                  | about 430 to 450 |
| 24705 | 2015-12-25 09:00 | NaN on both sides                  | about 390 to 630 |
| 24817 | 2015-12-30 01:00 | 8,000 to 9,600 before, 9,500 after | about 470 to 540 |
| 33382 | 2016-12-20 22:00 | 8,100 to 9,200 before              | about 370 to 400 |
| 33383 | 2016-12-20 23:00 | 10,000 before, 9,700 after         | about 370 to 400 |

**Conclusion:** four of the five sit inside runs of CO between 8,000 and 9,700 during heavy haze, so they are real saturated readings. Row 24705 has NaN neighbours and cannot be verified from CO, but PM2.5 is high, so it is probably real. Keep all 5.
**Rejected:** setting them to the average of their neighbours. It uses the next hour (leakage, the same reason interpolation was rejected), the values are probably real, two of the rows are adjacent, and Dec 2015 (validation) and Dec 2016 (test) would be altered.

### 12.8 Decision table

| Check                       | Count                 | % of all rows        | Decision                          |
| --------------------------- | --------------------- | -------------------- | --------------------------------- |
| DEWP > TEMP                 | 0                     | 0.00                 | keep                              |
| RAIN = 72.5                 | 1                     | 0.00                 | keep (fits a storm)               |
| SO2 non-integer             | 417                   | 1.19                 | keep (unit grid, inference)       |
| O3 non-integer              | 908                   | 2.59                 | keep (unit grid, inference)       |
| SO2 = 2 / O3 = 1 / O3 = 2   | 6,706 / 1,520 / 4,224 | 19.12 / 4.33 / 12.05 | keep (detection limit, inference) |
| CO = 100                    | 220                   | 0.63                 | keep (censored)                   |
| CO = 10,000                 | 5                     | 0.01                 | keep (real saturation, 12.7)      |
| PM2.5 > PM10, excess > 100  | 15                    | 0.04                 | PM2.5 set to NaN                  |
| PM2.5 > PM10, excess <= 100 | 1,168                 | 3.33                 | keep                              |
| PM2.5 == PM10               | 9,299                 | 26.52                | keep, report the May 2014 step    |

Check: 15 + 1,168 = 1,183. Percentages are my arithmetic.
**Conclusion:** the only values changed by the validity checks are the 15 PM2.5 values, 0.04% of rows.

---

## 13. PM2.5 gaps in the test period (April and July 2016)

### 13.1 April 2016 28 h gap (conversation 3)

Resolves the TODO in section 8.1.

```python
all_missing = df[pollutant_cols].isna().all(axis=1)
pm_missing = df['PM2.5'].isna()
grp = (pm_missing != pm_missing.shift()).cumsum()
run_len = pm_missing.groupby(grp).transform('size')
apr = (df['datetime'] >= '2016-04-01') & (df['datetime'] < '2016-05-01')
long_apr = apr & pm_missing & (run_len >= 24)
```

Output:

```
PM2.5 missing in runs of 24h+ in Apr 2016: 28 rows
  of those, all pollutants missing: 0
  of those, other pollutants present: 28
```

Window: 2016-04-09 14:00 to 2016-04-10 17:00. SO2, NO2, CO and O3 are present in all 28 hours. PM10 is present in 26 of 28 (missing at 04-10 10:00 and 11:00) and ranges from 128 to 627.
**Conclusion:** the inference in section 8.1 is confirmed: this gap is PM2.5-only, not a station outage. It falls in the test period, so those rows are excluded as targets.
**Hypothesis (not checked):** PM10 of 400 to 600 at the start of the gap suggests a dust episode.

### 13.2 Scan of all PM2.5 gaps of 20 h or more in the test period (conversation 4)

Run on `df_clean`. Closes the "Jul 2016 not checked" item.

| Gap                             | Hours | Other pollutants           | Verdict                                        |
| ------------------------------- | ----- | -------------------------- | ---------------------------------------------- |
| 2016-03-09 15:00 to 03-10 10:00 | 20    | all present (PM10 28-270)  | PM2.5-only (new finding, not in earlier notes) |
| 2016-04-09 14:00 to 04-10 17:00 | 28    | all present (PM10 128-627) | PM2.5-only                                     |
| 2016-07-25 17:00 to 07-26 17:00 | 25    | all five 100% missing      | **multi-pollutant outage**                     |

**Conclusion:** the July gap is a station-wide outage, so its 25 rows belong to the 637 all-pollutant-missing group (and the run is longer than 3 h, so the fill rule could not touch it). March and April are PM2.5-only; the cause of both is unknown. All three are excluded from test evaluation automatically because PM2.5 is NaN there.
**Scope limit:** only gaps of 20 h or more were classified. Shorter test-period gaps were not.

---

## 14. Cleaning implementation

`df` was cleaned in place in the notebook. Do not rerun the fill blocks on this `df`. Restart from a fresh copy of the raw data and run in this order: validity rule, snapshots, fills, flag, wd encoding. The order matters because the 637-row mask and the PM2.5 flag must be computed before any filling. The reusable version is `clean_station` (14.6).

### 14.1 The fill function (first version, notebook In [105])

```python
def fill_short_gaps(frame, cols, max_gap):
    """Forward-fill only gaps of max_gap hours or fewer. Longer gaps stay fully missing."""
    out = frame.copy()
    for c in cols:
        s = out[c]
        isna = s.isna()
        grp = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(grp).transform('size')
        short = isna & (run_len <= max_gap)
        out[c] = s.where(~short, s.ffill())
    return out

weather_no_rain = [c for c in weather_cols if c != 'RAIN']
df = fill_short_gaps(df, pollutant_cols, max_gap=3)
df = fill_short_gaps(df, weather_no_rain, max_gap=6)
df = fill_short_gaps(df, ['wd'], max_gap=5)
df['RAIN'] = df['RAIN'].fillna(0)
```

How it works: the run length of every gap is measured first, and only gaps of `max_gap` or fewer are filled. This avoids the `ffill(limit=3)` problem from section 10. It only looks backwards, so there is no leakage. A gap at the very start of the data has no earlier value and stays NaN.
**Note:** `weather_cols` in the notebook is the 4-column list (TEMP, PRES, DEWP, RAIN), so this first version never filled WSPM (see 14.6).

### 14.2 PM2.5 flag

```python
df['PM25_filled'] = (pm_missing_pre & df['PM2.5'].notna()).astype(int)
```

Output: `PM2.5 flag = 1 (filled): 284`, `PM2.5 still missing: 656`.
`pm_missing_pre` was taken after the validity rule and before filling, so the 15 rule rows count as filled if they were filled.

### 14.3 Missing counts before and after (first version, without WSPM)

| Column | Before | After | Filled |
| ------ | ------ | ----- | ------ |
| PM2.5  | 940    | 656   | 284    |
| PM10   | 718    | 517   | 201    |
| SO2    | 935    | 680   | 255    |
| NO2    | 1,023  | 650   | 373    |
| CO     | 1,776  | 1,364 | 412    |
| O3     | 1,719  | 1,042 | 677    |
| TEMP   | 20     | 0     | 20     |
| PRES   | 20     | 0     | 20     |
| DEWP   | 20     | 0     | 20     |
| RAIN   | 20     | 0     | 20     |
| wd     | 81     | 0     | 81     |

Output: `Conclusion: 2,363 cells filled; 4,909 cells still missing.`
Check: the Filled column sums to 2,363 and the After column to 4,909. PM2.5 before = 940 = 925 + 15 (the validity-rule output was later printed: 925 before, 940 after, rule set 15 values).
**Update (section 14.6):** with WSPM filled, the corrected totals are **2,377 cells filled** and **4,909 still missing**.

### 14.4 Drop report (rows not dropped yet)

```
Drop reason 1, all pollutants missing: 637
Drop reason 2, PM2.5 still missing:    151
Rows to drop: 788 of 35,064 (2.25%)
Of the all-missing rows, how many were filled by the 3h rule: 144
```

**Conclusion:** 637 + 151 = 788 rows (2.25%) will be dropped.
**Conflict in the plan:** 144 of the 637 all-pollutant-missing rows had at least one pollutant filled by the 3 h rule. Decision: still drop all 637, because filling every pollutant at once leaves no real data in those hours and would train the model on copied values.
**Verified in conversation 4:** about 152 flag = 1 rows survive the drop (printed: 152).

### 14.5 Wind direction (wd)

Resolves decision 9 in section 11. Missing `wd` was forward-filled (limit 5, all 81 filled), then each of the 16 compass points was mapped to degrees (22.5 per step) and encoded as `wd_sin` and `wd_cos`.

```python
deg = {d: i * 22.5 for i, d in enumerate(dirs)}   # dirs = the 16 compass points, N to NNW
ang = np.deg2rad(df['wd'].map(deg))
df['wd_sin'] = np.sin(ang)
df['wd_cos'] = np.cos(ang)
```

Output: `Unmapped wd values: none`, `wd_sin/wd_cos missing: 0 (equals wd missing: True)`.
**Conclusion:** all 16 values map to an angle and `wd_sin`/`wd_cos` have 0 missing. Sin/cos is used so that N (0 degrees) and NNW (337.5 degrees) are close, as in section 11.

### 14.6 `clean_station(raw)` (conversation 4, notebook In [112] and In [114])

Wraps the whole pipeline for reuse on the other 11 stations. Returns `(cleaned_df, log, report)`. It does **not** drop rows, because lags must be built first.

Setup constants and the helper it needs (these were defined in a notebook cell that was not saved, see section 23):

```python
POLLUTANTS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']
WEATHER_FF = ['TEMP', 'PRES', 'DEWP', 'WSPM']      # forward-fill, gaps <= 6 h
DROP_COLS  = ['No', 'year', 'month', 'day', 'hour', 'station']
COMPASS = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
WD_DEG = {d: i * 22.5 for i, d in enumerate(COMPASS)}

def fill_short_gaps(s, max_gap):          # NOTE: different signature from 14.1
    """Forward-fill only NaN runs of length <= max_gap that have a valid value before them."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform('sum')
    ffilled = s.ffill()
    mask = isna & (run_len <= max_gap) & ffilled.notna()
    out = s.copy()
    out[mask] = ffilled[mask]
    return out, int(mask.sum())
```

```python
def clean_station(raw):
    """Returns (cleaned_df, log_df, report_dict). Does NOT drop rows (lags come first)."""
    df = raw.copy()
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    df = df.sort_values('datetime').set_index('datetime')
    assert df.index.is_unique
    assert (df.index.to_series().diff().dropna() == pd.Timedelta('1h')).all()
    shape_before = df.shape

    # validity rule first, so "before" counts match your original summary
    bad = (df['PM2.5'] - df['PM10']) > 100
    n_rule = int(bad.sum())
    df.loc[bad, 'PM2.5'] = np.nan

    num_cols = POLLUTANTS + WEATHER_FF + ['RAIN']
    missing_before = df[num_cols + ['wd']].isna().sum()
    pm_missing_pre = df['PM2.5'].isna()
    all_missing = df[POLLUTANTS].isna().all(axis=1)      # pre-fill, post-rule

    filled = {}
    for c in POLLUTANTS:
        df[c], filled[c] = fill_short_gaps(df[c], 3)
    for c in WEATHER_FF:
        df[c], filled[c] = fill_short_gaps(df[c], 6)
    df['RAIN'] = df['RAIN'].fillna(0)
    filled['RAIN'] = int(missing_before['RAIN'])

    wd_deg = df['wd'].map(WD_DEG)
    wd_deg, filled['wd'] = fill_short_gaps(wd_deg, 5)
    df['wd_sin'] = np.sin(np.deg2rad(wd_deg))
    df['wd_cos'] = np.cos(np.deg2rad(wd_deg))

    df['PM25_filled'] = (pm_missing_pre & df['PM2.5'].notna()).astype(int)

    missing_after = df[num_cols].isna().sum()
    missing_after['wd'] = df['wd_sin'].isna().sum()
    log = pd.DataFrame({'before': missing_before, 'after': missing_after,
                        'filled': pd.Series(filled)})

    r2 = df['PM2.5'].isna() & ~all_missing
    report = {
        'rule_rows': n_rule,
        'drop_all_missing': int(all_missing.sum()),
        'drop_pm25_missing': int(r2.sum()),
        'rows_to_drop': int((all_missing | r2).sum()),
        'allmissing_but_filled': int((all_missing & df[POLLUTANTS].notna().any(axis=1)).sum()),
        'flag1_surviving': int(df.loc[~(all_missing | r2), 'PM25_filled'].sum()),
        'shape': (shape_before, df.shape)}
    return df.drop(columns=DROP_COLS + ['wd']), log, report
```

Check run (`df_clean, log, rep = clean_station(dff)`):

| Check                              | Expected  | Got   | Match                          |
| ---------------------------------- | --------- | ----- | ------------------------------ |
| cells_filled                       | 2,363     | 2,377 | no (explained: +14 WSPM cells) |
| cells_missing                      | 4,909     | 4,909 | yes                            |
| rule_rows                          | 15        | 15    | yes                            |
| drop_all_missing                   | 637       | 637   | yes                            |
| drop_pm25_missing                  | 151       | 151   | yes                            |
| rows_to_drop                       | 788       | 788   | yes                            |
| allmissing_but_filled              | 144       | 144   | yes                            |
| PM25_filled = 1 surviving the drop | about 152 | 152   | yes                            |

**WSPM:** in the working copy `df`, WSPM still had 14 missing; in `df_clean` it has 0. So the original pipeline never filled WSPM, and `clean_station` is the more complete version. It is kept. Forward-fill, gaps of 6 h or fewer, 14 cells.

---

## 15. Correction log (conversation 3)

| Where                           | First idea or wording                    | Printout or reasoning shows                                                              |
| ------------------------------- | ---------------------------------------- | ---------------------------------------------------------------------------------------- |
| PM2.5 > PM10 threshold          | excess > 50 (93 rows)                    | 50 to 100 band has smooth PM2.5, so excess > 100 (15 rows)                               |
| CO = 10,000                     | set to the average of the neighbours     | keep (leakage, probably real, adjacent rows)                                             |
| The 15 rows over 100            | all treated as spikes                    | 10 spikes, 5 plausible values                                                            |
| PM2.5 == PM10 share             | 26.5%                                    | 26.5% is of all rows, 27.2% of rows with both (my arithmetic)                            |
| `weather_cols` in the fill step | assumed to hold 5 columns including WSPM | the before/after table had no WSPM row; it holds 4 columns (confirmed in conversation 4) |

Other corrections:

- **3 h fill versus dropping the 637 rows overlap.** 144 of the 637 were partly filled (14.4). The plan is unchanged (drop all 637), but the overlap must be reported.
- **WSPM was never filled** in the first pipeline. Confirmed (14.6).
- The section 8.1 inference (April 2016 gap is PM2.5-only) is confirmed (13.1).
- The "7 of 20 rows have PM2.5 == PM10" observation in section 3 is explained by the base rate (12.6).

---

## 16. Decisions made (conversation 3)

Continues the numbering of section 11.

10. **PM2.5 validity rule:** set PM2.5 to NaN where PM2.5 minus PM10 > 100 (15 rows, 0.04%, all in training). For excess 50 to 100, PM10 is the suspect column, so those rows are kept.
11. **Kept as they are:** DEWP and TEMP, RAIN = 72.5, SO2 and O3 non-integers and floor values, CO = 100, CO = 10,000, all PM2.5 == PM10 rows.
12. **Report the regime change** around May 2014 (PM2.5 == PM10 and PM2.5 > PM10 behaviour). Cause unknown.
13. **Order of operations:** validity rule, then the 637-row mask and `pm_missing_pre`, then fills, then flag, then wd encoding, then lags, then dropping.
14. **wd decided** (resolves decision 9): forward-fill limit 5, then compass degrees and sin/cos.
15. **Still drop all 637 rows,** including the 144 that were partly filled.
16. **Evaluation:** validation and test only on `PM25_filled == 0`. The April 2016 28 h gap, the March 2016 20 h gap and the July 2016 25 h outage fall in the test period.

---

## 17. Time splits verified (conversation 4, Task 2)

Run on `df_clean` (full hourly index, nothing dropped). Half-open boundaries: `>= start` and `< next start`.

| Split | Expected | Got    | First            | Last             | Match |
| ----- | -------- | ------ | ---------------- | ---------------- | ----- |
| train | 17,520   | 17,520 | 2013-03-01 00:00 | 2015-02-28 23:00 | yes   |
| val   | 8,784    | 8,784  | 2015-03-01 00:00 | 2016-02-29 23:00 | yes   |
| test  | 8,760    | 8,760  | 2016-03-01 00:00 | 2017-02-28 23:00 | yes   |

Total 35,064 of 35,064; every row assigned exactly once. Resolves the TODO in section 9.

---

## 18. Features and target (conversation 4, Task 4)

Built on the full continuous hourly index, before any row is dropped (notebook In [118]).

- **Row convention:** the row at time t holds everything known at t. The target is PM2.5 at t+1.
- **Time features:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos` from the datetime index.
- **Lags:** PM2.5 lag 1, 3 and 24 h (shift by rows = shift by hours, because the index is continuous). The current PM2.5 at t is also an input.
- **Target columns:** `target` (PM2.5 at t+1), `target_filled` (the `PM25_filled` flag of the target hour, shifted by -1), `target_log` (`log1p(target)`, for a later experiment).
- Shape (35,064, 14) to (35,064, 24); rows unchanged.

| New column                               | NaN count | Explanation                            |
| ---------------------------------------- | --------- | -------------------------------------- |
| hour_sin, hour_cos, month_sin, month_cos | 0         | built from the index                   |
| PM2.5_lag1                               | 657       | 656 missing PM2.5 + 1 row at the start |
| PM2.5_lag3                               | 659       | 656 + 3                                |
| PM2.5_lag24                              | 680       | 656 + 24                               |
| target                                   | 657       | 656 + the last row                     |
| target_filled                            | 1         | the last row                           |

**Verification:** spot check of 500 random hours against the timestamps themselves: lag1 True, lag24 True, target True.
**Leakage note:** nothing in this step is fitted on data. The leakage risk starts at the scaler.

---

## 19. Targeted EDA before modelling (conversation 4)

Scope: only questions that change a modelling decision. Any decision uses the train period only. Statistics are on real PM2.5 values (flag = 0, not missing). Notebook In [119].

### 19.1 Distribution by split

| Split | n      | Mean | Median | p90   | Std  |
| ----- | ------ | ---- | ------ | ----- | ---- |
| train | 16,975 | 86.8 | 66.0   | 191.0 | 78.9 |
| val   | 8,568  | 76.8 | 48.0   | 179.0 | 85.5 |
| test  | 8,581  | 80.4 | 54.0   | 190.0 | 83.9 |

Highest mean is train (86.8), lowest is val (76.8), ratio 1.13x. Mean/median is 1.32 (train), 1.60 (val), 1.49 (test) (my arithmetic).
**Conclusion:** typical hours are cleaner in val and test, but the bad episodes are about as bad (p90 almost unchanged). The mean is not a steady fall (test is higher than val). Report MAE, RMSE and R² in µg/m³; skip MAPE because near-zero values make it explode.

### 19.2 Autocorrelation (train)

| Lag | 1 h   | 3 h   | 24 h  | 48 h  |
| --- | ----- | ----- | ----- | ----- |
| ACF | 0.966 | 0.873 | 0.354 | 0.081 |

Smooth decay, no visible daily bump. **Decision:** keep lags 1, 3 and 24, add no lag 48, test lag 24 by ablation.

### 19.3 Correlation with the target (train, real targets)

| Feature     | r      | Feature   | r      |
| ----------- | ------ | --------- | ------ |
| PM2.5       | 0.966  | DEWP      | 0.156  |
| PM2.5_lag1  | 0.920  | wd_sin    | 0.120  |
| PM10        | 0.840  | month_cos | 0.100  |
| PM2.5_lag3  | 0.829  | hour_cos  | 0.074  |
| CO          | 0.758  | month_sin | 0.026  |
| NO2         | 0.667  | hour_sin  | -0.015 |
| SO2         | 0.517  | RAIN      | -0.016 |
| PM2.5_lag24 | 0.337  | PRES      | -0.027 |
| wd_cos      | -0.077 | TEMP      | -0.080 |
| O3          | -0.140 | WSPM      | -0.255 |

**Conclusion:** strongest input PM2.5 (0.966, equal to the lag-1 autocorrelation, as it must be, since it is the same pair of hours); weakest hour_sin (-0.015). WSPM (-0.255) is the strongest weather feature. A weak linear correlation does not make a feature useless, so keep everything for now and decide by ablation.
**Hypothesis (not tested):** PM10's 0.84 may be inflated by the May to Jul 2014 regime where PM2.5 == PM10. Test with a "without PM10" ablation.

### 19.4 Plots (by eye, from the figure)

- Raw PM2.5 is strongly right-skewed; `log1p(PM2.5)` is closer to symmetric. Skewness was not printed. **TODO:** print `real['PM2.5'].skew()` and `np.log1p(real['PM2.5']).skew()` in one f-string.
- Gaps at low values in the log1p histogram are probably a binning artefact if PM2.5 is stored in whole numbers. **Not verified:** check `(real['PM2.5'] % 1 == 0).mean()`.
- Mean PM2.5 by month swings about 2x (August about 56, December about 111); by hour about 1.2x (minimum late afternoon, maximum around midnight to 2 am).
- Figure x-labels read "datetime" because of the index name. Set them to "hour" and "month" in the report figures.

**Baseline estimate made before running:** with rho = 0.966, persistence should reach R² about 2*rho - 1 = 0.93 and RMSE about sigma * sqrt(2 \* (1 - rho)), roughly 21 µg/m³. Replaced by the real numbers in section 22.

---

## 20. Which rows are usable (conversation 4, Task 5a)

A row is used only if PM2.5 at t, lags 1, 3 and 24, and the target are all present, and both t and t+1 lie in the same split. Reasons are exclusive, first match wins. Notebook In [120].

Alignment check first: A = 637, B = 151, A filled by the 3 h rule = 144, all matching the earlier drop report.

| Reason (first match wins)       | train  | val   | test  |
| ------------------------------- | ------ | ----- | ----- |
| start: first 24 rows (no lag24) | 24     | 0     | 0     |
| end: last row (no target hour)  | 0      | 0     | 1     |
| boundary: target in next split  | 1      | 1     | 0     |
| A: all pollutants missing at t  | 462    | 76    | 99    |
| B: PM2.5 missing at t           | 13     | 90    | 48    |
| C: target (t+1) missing         | 8      | 11    | 4     |
| D: lag1/lag3/lag24 missing      | 100    | 114   | 86    |
| E: target is an imputed value   | 89     | 75    | 72    |
| **usable**                      | 16,823 | 8,417 | 8,450 |
| **total rows**                  | 17,520 | 8,784 | 8,760 |

Usable share: train 96.0%, val 95.8%, test 96.5%. Total usable 33,690 of 35,064; **rows lost 1,374**.

Checks (my arithmetic, all consistent with the printout):

- A = 462 + 76 + 99 = 637. B = 13 + 90 + 48 = 151.
- Test B = 48 = the 20 h (March) + 28 h (April) PM2.5-only gaps from section 13.2, so those are the only B rows in test.
- 1,374 - 788 (the old drop report) = 586 further rows: D 300, E 236, C 23, start 24, boundary 2, end 1.
- Per split: train 17,520 - 16,823 = 697, val 367, test 310, each equal to the sum of its reasons.

**Conclusions:** D (lag missing) is the biggest new loss, not C (a missing target with a present input is only the hour before a gap). Rule E (my addition) costs 236 rows (0.7%). The 2 boundary rows are dropped because their targets belong to the next split. Lags at the first row of val and test reach back into the previous period, which is fine because they are past inputs; only targets must stay inside their split.

---

## 21. NaN left in the other pollutant inputs (conversation 4, Task 5b)

Among the 33,690 usable rows (notebook In [121]):

| Missing cells | train | val | test | % of train | % of val | % of test |
| ------------- | ----- | --- | ---- | ---------- | -------- | --------- |
| PM10          | 0     | 0   | 0    | 0.00       | 0.00     | 0.00      |
| SO2           | 142   | 4   | 2    | 0.84       | 0.05     | 0.02      |
| NO2           | 86    | 17  | 4    | 0.51       | 0.20     | 0.05      |
| CO            | 753   | 57  | 16   | 4.48       | 0.68     | 0.19      |
| O3            | 535   | 0   | 4    | 3.18       | 0.00     | 0.05      |

Most missing column: CO (826 cells). Usable rows with at least one missing pollutant input: 1,320 of 33,690 (3.9%).

**Decision:** fill SO2, NO2, CO, O3 with the **train-only median** plus a `<col>_missing` flag; no row dropping (dropping would cut mostly train rows). `PM10_missing` is constant (0 NaN) and is removed as a constant column in section 22.

**Model frame:** `model_df`, shape (33,690, 29). NaN left in features and target: 0. Imputed targets left: 0.

| Split | Rows   | First t          | Last t           | Target mean | Target median |
| ----- | ------ | ---------------- | ---------------- | ----------- | ------------- |
| train | 16,823 | 2013-03-02 00:00 | 2015-02-28 22:00 | 86.6        | 66.0          |
| val   | 8,417  | 2015-03-01 00:00 | 2016-02-29 22:00 | 77.2        | 48.0          |
| test  | 8,450  | 2016-03-01 00:00 | 2017-02-28 22:00 | 80.8        | 54.0          |

---

## 22. Scaler and baselines (conversation 4, Task 6)

Notebook In [122]. Saved `model_df_aotizhongxin.csv` (the cell writes it; check that it exists next to the notebook).

### 22.1 Constant column and train-only scaler

- `PM10_missing` is constant in train and is dropped: **24 features kept** (29 columns minus `target`, `target_log`, `PM25_filled`, `split` minus `PM10_missing`).
- `StandardScaler` fitted on the **train rows only** (16,823, matches). Scaled columns: PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM, PM2.5_lag1, PM2.5_lag3, PM2.5_lag24. Sin/cos columns and 0/1 flags are not scaled. A separate `y_scaler` is fitted on train targets (not used yet).
- Train mean 0 and std 1 on all 14 columns (checked).
- Val and test means are not 0, which is the expected sign that the scaler never saw those rows. Examples: PM2.5 -0.121 (val), -0.074 (test); SO2 -0.401 / -0.451; O3 0.334 / 0.285; PRES 0.309 / 0.234; WSPM 0.407 / 0.251.

### 22.2 Baseline results (real targets only)

"Hard hours" = target >= train p90 (190 µg/m³): val 766 rows, test 864 rows.

| Split | Model             | MAE    | RMSE   | R²    | MAE_hard | RMSE_hard |
| ----- | ----------------- | ------ | ------ | ----- | -------- | --------- |
| val   | persistence       | 10.038 | 21.554 | 0.937 | 24.157   | 46.029    |
| val   | linear regression | 10.138 | 20.458 | 0.943 | 23.462   | 43.181    |
| test  | persistence       | 10.430 | 19.270 | 0.948 | 21.339   | 34.171    |
| test  | linear regression | 10.516 | 18.243 | 0.953 | 21.914   | 33.746    |

Linear regression versus persistence (my arithmetic from the table):

| Split | RMSE  | MAE   | RMSE_hard | MAE_hard |
| ----- | ----- | ----- | --------- | -------- |
| val   | -5.1% | +1.0% | -6.2%     | -2.9%    |
| test  | -5.3% | +0.8% | -1.2%     | +2.7%    |

**Conclusion:** linear regression has the lower RMSE and higher R² on both splits (test RMSE -5.3%), but persistence has the **lower MAE** on both splits (and on test hard hours). So "linear beats persistence" is true for squared error only. A model trained on squared error pulls down the big errors and pays for it with slightly larger typical errors. The printed conclusion line in the code reported RMSE only; it should print the winner per metric.
**Bar for the MLP (test):** RMSE 18.243, MAE 10.430 (persistence is the MAE baseline to beat), R² 0.953.
**Interpretation:** with rho = 0.966 there is little room above persistence; a small win is a valid result to discuss. The MLP is trained with squared error, so expect the same RMSE-versus-MAE trade-off unless the loss is changed (Huber or L1, an experiment).

---

## 23. Cleaning code: state and fixes

- Setup cell holds POLLUTANTS, WEATHER_FF, DROP_COLS (No, year, month, day, hour, station), COMPASS, WD_DEG and `fill_short_gaps(s, max_gap)` which returns `(series, n_cells_filled)`. Runs longer than max_gap stay fully NaN. It must run BEFORE `clean_station`.
- First version of `fill_short_gaps` (chat 1) returned only a Series; `clean_station` unpacks two values. Fixed in chat 4.
- The older development function `fill_short_gaps(frame, cols, max_gap)` (development cell, In [118]) has the same name. It only works because it runs before the setup cell. Rename it `fill_short_gaps_frame` in any re-run that mixes orders.
- `dff` is the raw frame: read once, only copied afterwards. No double fill.
- Development cells In [116]-[121] and [125] (validity rule, counts, fills, flag, summary, wd sin/cos, WSPM comparison) are KEPT as the experiment record. They are superseded by `clean_station`.
- Cells filled: **2,377** = 2,363 (earlier summary, which excluded WSPM) + 14 WSPM cells. Still missing 4,909. Validity rule: 15 rows. The check cell in the practice notebook still has `expected cells_filled = 2363`, so that one row prints False. Known and explained; the correct value is 2,377.
- Rows lost 1,374 of 35,064 = **788** (A 637 + B 151: PM2.5 unavailable at t) + **586** (start 24 + end 1 + boundary 2 = 27; C target missing 23; D lags missing 300; E imputed target 236). Attribution is first-listed-reason-wins, so the split of the 586 depends on rule order. By split: train loses 697, val 367, test 310.
- Report wording: the all-real PM2.5 train mean is 86.8 (EDA) vs 86.6 on usable target rows. They are different populations.
- A Restart & Run All has NOT been verified in a saved file: both uploads in chats 6-7 were byte-identical with counters starting at 66. The re-run is planned for the next chat.
- Update (conversation 6): the Restart & Run All is now verified (ML*Assignment\_\_4*.ipynb: execution counters 1-84 sequential, no errors). See section 36.

## 24. Environment

Python 3.13.9 (Anaconda), TensorFlow 2.21.0. TensorFlow was missing; fixed with `%pip install tensorflow` (not `!pip`) then a kernel restart. Backup route: Google Colab (TensorFlow preinstalled).

## 25. Baselines (real targets only; hard hours = target >= 190 = train p90; val 766 rows, test 864 rows)

| Split | Model             | MAE    | RMSE   | R2    | MAE_hard | RMSE_hard |
| ----- | ----------------- | ------ | ------ | ----- | -------- | --------- |
| val   | persistence       | 10.038 | 21.554 | 0.937 | 24.157   | 46.029    |
| val   | linear regression | 10.138 | 20.458 | 0.943 | 23.462   | 43.181    |
| test  | persistence       | 10.430 | 19.270 | 0.948 | 21.339   | 34.171    |
| test  | linear regression | 10.516 | 18.243 | 0.953 | 21.914   | 33.746    |

Winners: persistence wins MAE (both splits) and test MAE_hard; linear wins RMSE, R2, val MAE_hard, RMSE_hard. "Linear beats persistence" is true only for squared-error metrics.

## 26. First MLP (24-64-32-1, relu, Adam 1e-3, batch 256, MSE on scaled absolute target, early stopping patience 10)

3,713 parameters. Seed 42: 43 epochs, best epoch 33, val loss 0.0712 (train 0.0465).

3-seed result (seeds 42, 43, 44; epochs 43/30/33):

| Split | MAE            | RMSE           | R2            | MAE_hard       | RMSE_hard      |
| ----- | -------------- | -------------- | ------------- | -------------- | -------------- |
| val   | 11.174 ± 0.153 | 20.950 ± 0.098 | 0.940 ± 0.001 | 28.234 ± 0.886 | 48.159 ± 0.850 |
| test  | 11.297 ± 0.208 | 18.965 ± 0.217 | 0.949 ± 0.001 | 26.226 ± 0.903 | 38.660 ± 0.901 |

It wins none of the 10 metric lines. It is below persistence on RMSE in all 6 runs (3 seeds x val/test) but above linear. Seed 42 reproduces exactly (single seed: test MAE 11.415, RMSE 19.010). Spreads: about 0.15-0.2 for MAE/RMSE, about 0.9 for hard-hour metrics (only 766/864 hard rows).

## 27. Variants (3 seeds, mean ± std; code: run_mlp2(change=, loss=))

| Split | Model             | Epochs | MAE               | RMSE               | R2    | MAE_hard           | RMSE_hard      |
| ----- | ----------------- | ------ | ----------------- | ------------------ | ----- | ------------------ | -------------- |
| val   | abs, MSE          | 35     | 11.174 ± 0.153    | 20.950 ± 0.098     | 0.940 | 28.234 ± 0.886     | 48.159 ± 0.850 |
| test  | abs, MSE          | 35     | 11.297 ± 0.208    | 18.965 ± 0.217     | 0.949 | 26.226 ± 0.903     | 38.660 ± 0.901 |
| val   | change, MSE       | 22     | 9.992 ± 0.148     | 19.913 ± 0.185     | 0.946 | 25.488 ± 1.325     | 44.495 ± 0.975 |
| test  | change, MSE       | 22     | 10.387 ± 0.180    | 18.032 ± 0.169     | 0.954 | 24.074 ± 1.228     | 35.831 ± 0.833 |
| val   | abs, Huber        | 40     | 10.763 ± 0.276    | 20.424 ± 0.346     | 0.943 | 27.206 ± 1.832     | 46.509 ± 1.691 |
| test  | abs, Huber        | 40     | 11.023 ± 0.280    | 18.679 ± 0.361     | 0.951 | 25.453 ± 1.697     | 37.782 ± 1.775 |
| val   | **change, Huber** | 19     | **9.605 ± 0.043** | 20.031 ± 0.055     | 0.945 | **23.379 ± 0.378** | 43.690 ± 0.222 |
| test  | **change, Huber** | 19     | **9.969 ± 0.053** | **17.837 ± 0.099** | 0.955 | 21.326 ± 0.332     | 33.635 ± 0.243 |

- "change" = predict PM2.5(t+1) - PM2.5(t), scaled, then add PM2.5(t) back. A zero output equals persistence.
- Huber delta = 1.0 in scaled units (untested).
- Chosen on validation: **change + Huber** (best MAE and MAE_hard; RMSE 0.12 behind change+MSE on val).
- Effect of the change target alone (MSE): test MAE -8.1%, RMSE -4.9%. This is the largest engineered decision in the project.
- A linear model on the change target gives the same predictions as on the absolute target (least squares identity), so the sklearn baseline is not disadvantaged.

## 28. Matched linear control (Keras, hidden=(), change + Huber)

| lr                               | epochs per seed | Split | MAE            | RMSE           | MAE_hard       | RMSE_hard      |
| -------------------------------- | --------------- | ----- | -------------- | -------------- | -------------- | -------------- |
| 1e-2 (converged)                 | 16/188/35       | val   | 9.711 ± 0.065  | 20.534 ± 0.028 | 22.718 ± 0.157 | 43.313 ± 0.135 |
| 1e-2                             |                 | test  | 10.075 ± 0.059 | 18.167 ± 0.019 | 20.644 ± 0.148 | 33.016 ± 0.060 |
| 1e-3 (NOT converged: 64/300/300) |                 | val   | 9.673 ± 0.034  | 20.535 ± 0.029 | 22.423 ± 0.075 | 43.148 ± 0.092 |
| 1e-3                             |                 | test  | 10.055 ± 0.028 | 18.169 ± 0.027 | 20.286 ± 0.127 | 32.816 ± 0.052 |

Use the lr 1e-2 control. The earlier lr 1e-3 control with a 100-epoch cap (epochs 64/100/100) was unconverged and its comparisons in chat 15 were withdrawn.

MLP 64-32 (lr 1e-2) vs the converged control: val MAE -2.3% REAL, RMSE -3.2% REAL; test MAE -1.3% tie, RMSE -2.2% REAL; hard-hour metrics +0.4..+2.6% all ties. The control's direction on hard hours is lower in every line but not established.

## 29. Required experiments (change + Huber base; BASE = dict(change=True, loss='huber', lr=1e-2, epochs=300), hidden (64,32), relu; 3 seeds)

**Learning rate** (MLP 64-32; epochs = epochs run):

| lr       | epochs | val MAE       | val RMSE       | val MAE_hard   | val RMSE_hard  | test MAE      | test RMSE      |
| -------- | ------ | ------------- | -------------- | -------------- | -------------- | ------------- | -------------- |
| **1e-2** | 15     | 9.488 ± 0.052 | 19.880 ± 0.017 | 23.219 ± 0.601 | 43.485 ± 0.365 | 9.944 ± 0.084 | 17.769 ± 0.087 |
| 1e-3     | 19     | 9.605 ± 0.043 | 20.031 ± 0.055 | 23.379 ± 0.378 | 43.690 ± 0.222 | 9.969 ± 0.053 | 17.837 ± 0.099 |
| 1e-4     | 107    | 9.607 ± 0.058 | 19.922 ± 0.086 | 23.366 ± 0.321 | 43.472 ± 0.193 | 9.976 ± 0.040 | 17.762 ± 0.065 |

Only 1e-2 vs 1e-3 on val MAE exceeds noise (gap 0.117 vs threshold 0.104). Everything else ties. Base lr = 1e-2.

**Layers / neurons** (val unless stated):

| Hidden        | Params | Epochs | val MAE       | val RMSE       | val MAE_hard   | val RMSE_hard  | test MAE       | test RMSE      |
| ------------- | ------ | ------ | ------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| (32)          | 833    | 19     | 9.644 ± 0.103 | 20.002 ± 0.089 | 23.286 ± 0.869 | 43.356 ± 0.642 | 10.051 ± 0.104 | 17.823 ± 0.102 |
| **(64, 32)**  | 3,713  | 15     | 9.488 ± 0.052 | 19.880 ± 0.017 | 23.219 ± 0.601 | 43.485 ± 0.365 | 9.944 ± 0.084  | 17.769 ± 0.087 |
| (128, 64)     | 11,521 | 14     | 9.517 ± 0.050 | 19.996 ± 0.103 | 23.446 ± 0.290 | 43.701 ± 0.057 | 9.932 ± 0.039  | 17.826 ± 0.063 |
| (128, 64, 32) | 13,569 | 16     | 9.501 ± 0.042 | 20.062 ± 0.207 | 23.065 ± 0.478 | 43.468 ± 0.320 | 9.968 ± 0.060  | 17.950 ± 0.266 |

All five validation metrics are ties between architectures. Capacity is not the bottleneck in this range. Kept (64, 32).

**Activation** (64-32):

| Activation | Epochs | val MAE       | val RMSE       | val MAE_hard   | val RMSE_hard  | test MAE       | test RMSE      |
| ---------- | ------ | ------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| **relu**   | 15     | 9.488 ± 0.052 | 19.880 ± 0.017 | 23.219 ± 0.601 | 43.485 ± 0.365 | 9.944 ± 0.084  | 17.769 ± 0.087 |
| tanh       | 15     | 9.674 ± 0.028 | 20.284 ± 0.018 | 23.618 ± 0.144 | 44.369 ± 0.214 | 10.156 ± 0.023 | 17.941 ± 0.062 |
| elu        | 22     | 9.607 ± 0.181 | 19.988 ± 0.081 | 23.573 ± 0.440 | 44.014 ± 0.137 | 9.969 ± 0.056  | 17.715 ± 0.121 |

relu vs elu: ties. tanh worse than relu on val MAE and RMSE (my 2-std check); hard hours all ties. Choice: relu.

**Epochs** (one 100-epoch run per seed, NO early stopping, lr 1e-2, change + Huber, 3 seeds; run_curve; saved epochs_experiment.png and epoch_curves.csv; about 67 s per seed):

| Epoch | val MAE | val RMSE | test MAE | test RMSE | test MAE_hard |
| ----- | ------- | -------- | -------- | --------- | ------------- |
| 5     | 9.528   | 19.899   | 9.980    | 17.803    | 21.708        |
| 15    | 10.031  | 20.641   | 10.611   | 19.457    | 24.835        |
| 30    | 10.263  | 20.780   | 10.726   | 19.427    | 24.529        |
| 60    | 10.940  | 21.746   | 11.208   | 20.481    | 25.998        |
| 100   | 11.137  | 21.797   | 11.411   | 20.484    | 25.571        |

Val loss lowest at epoch 5 (0.2277), 0.2856 at epoch 100 (+25.4%); train loss 0.1671 at epoch 100 and still falling. Val MAE +16.9% from epoch 5 to 100. This is overfitting; early stopping is essential. At epoch 100 the MLP is worse than persistence (test MAE 11.411 vs 10.430) and linear (test RMSE 20.484 vs 18.243).

IMPORTANT: the "epochs" column in the early-stopped tables is the number of epochs RUN, which is best epoch + 10 (patience). The best epoch is about 5. The final model's best epochs were 5, 3, 6, 5, 9. Report both numbers. Untested hypothesis: because everything stops near epoch 5, early stopping may be what ties the architectures together.

## 30. Feature engineering: ladder and ablations (same base, 3 seeds)

Ladder (feature groups added in order; L5 reused from the earlier run). MLP:

| Rung                   | Features | val MAE       | val RMSE       | val MAE_hard | val RMSE_hard | test MAE       | test RMSE      |
| ---------------------- | -------- | ------------- | -------------- | ------------ | ------------- | -------------- | -------------- |
| L1 raw                 | 11       | 9.918 ± 0.133 | 20.733 ± 0.183 | 25.147       | 45.900        | 10.449 ± 0.244 | 18.864 ± 0.380 |
| L2 +3 lags             | 14       | 9.621 ± 0.068 | 20.270 ± 0.197 | 24.230       | 44.803        | 9.996 ± 0.158  | 17.979 ± 0.253 |
| L3 +hour/month sin/cos | 18       | 9.507 ± 0.039 | 19.935 ± 0.097 | 23.452       | 43.801        | 9.870 ± 0.036  | 17.699 ± 0.082 |
| L4 +wind dir sin/cos   | 20       | 9.483 ± 0.030 | 19.848 ± 0.030 | 23.243       | 43.495        | 9.859 ± 0.094  | 17.683 ± 0.067 |
| L5 +4 missing flags    | 24       | 9.488 ± 0.052 | 19.880 ± 0.017 | 23.219       | 43.485        | 9.944 ± 0.084  | 17.769 ± 0.087 |

Keras linear control (same rungs):

| Rung | val MAE       | val RMSE       | val MAE_hard | val RMSE_hard | test MAE       | test RMSE      |
| ---- | ------------- | -------------- | ------------ | ------------- | -------------- | -------------- |
| L1   | 9.946 ± 0.022 | 21.148 ± 0.024 | 24.074       | 45.326        | 10.356 ± 0.033 | 18.965 ± 0.008 |
| L2   | 9.660 ± 0.031 | 20.622 ± 0.016 | 22.935       | 43.561        | 10.050 ± 0.017 | 18.249 ± 0.001 |
| L3   | 9.725 ± 0.063 | 20.535 ± 0.032 | 22.608       | 43.280        | 10.080 ± 0.046 | 18.176 ± 0.028 |
| L4   | 9.718 ± 0.061 | 20.543 ± 0.037 | 22.707       | 43.332        | 10.084 ± 0.054 | 18.185 ± 0.034 |
| L5   | 9.711 ± 0.065 | 20.534 ± 0.028 | 22.718       | 43.313        | 10.075 ± 0.059 | 18.167 ± 0.019 |

Verdicts (validation, rung vs previous): lags (L2) are the only clear step for both models (MLP MAE -3.0%, RMSE -2.2%; linear MAE -2.9%, RMSE -2.5%, MAE_hard -4.7%, RMSE_hard -3.9%). MLP rungs L3-L5 are ties on all four metrics (L3 vs L1 is REAL on MAE). Linear L3 RMSE is REAL but only -0.4%. L1 to L5 for the MLP: val MAE -4.3%, RMSE -4.1%, MAE_hard -7.7%, RMSE_hard -5.3%; test MAE -4.8%, RMSE -5.8%. For linear: val MAE -2.4%, RMSE -2.9%.

MLP vs linear control, val MAE gap by rung: -0.3%, -0.4%, -2.2%, -2.4%, -2.3% (ties at L1-L2, REAL at L3-L5). Hypothesis (untested): hour/month features give the MLP patterns a linear model cannot use. Missing flags are nearly always zero on usable rows (only 3.9% have a missing pollutant), so no detectable effect.

Timing note: rung L3 took 6,206 s vs 94-152 s for the others; cause unknown (results look normal). Files: feature_ladder.csv, feature_ladder.png.
Update (conversation 6): in the Restart & Run All re-run, rung L3 printed 316 s (In [78]). The 6,206 s slowdown did not recur; cause still unknown, results unaffected.

Ablations (MLP, drop one group from the 24; val, vs all 24): without PM10 MAE +0.6%, RMSE +0.6%; without lag24 +0.2%, +0.3%; without month +0.2%, -0.2%. All 12 validation lines are ties (largest: month on MAE_hard +1.5%). Each of these three features can be removed individually without detectable loss. The lag GROUP as a whole is what matters. Explanations (PM10 correlated with PM2.5, lag24 overlapping hour features, month overlapping temperature/pressure) are guesses.

Not covered by any with/without table: the cleaning rules (validity rule, gap filling, median fill).

## 31. Final model (5 seeds 42-46; change target, Huber, lr 1e-2, 24 features, 64-32 relu, early stopping patience 10)

Best epochs 5/3/6/5/9. Seed 42 reproduces the earlier run exactly (self-check True).

| Split | MAE           | RMSE           | R2            | MAE_hard       | RMSE_hard      |
| ----- | ------------- | -------------- | ------------- | -------------- | -------------- |
| val   | 9.473 ± 0.063 | 19.852 ± 0.087 | 0.946 ± 0.000 | 23.535 ± 0.627 | 43.771 ± 0.469 |
| test  | 9.968 ± 0.073 | 17.809 ± 0.112 | 0.955 ± 0.001 | 21.569 ± 0.643 | 34.237 ± 0.896 |

Computed verdicts vs the best baseline (2-std rule):

| Metric    | val                                             | test                               |
| --------- | ----------------------------------------------- | ---------------------------------- |
| MAE       | -5.6% vs persistence, MLP better                | -4.4% vs persistence, MLP better   |
| RMSE      | -3.0% vs linear, MLP better                     | -2.4% vs linear, MLP better        |
| R2        | +0.3% vs linear, better (marginal, 0.002-0.003) | +0.2% vs linear, better (marginal) |
| MAE_hard  | +0.3% vs linear, tie                            | +1.1% vs persistence, tie          |
| RMSE_hard | +1.4% vs linear, tie                            | +1.5% vs linear, tie               |

The first MLP won none of 10 lines; the final model clearly wins MAE and RMSE and ties hard hours. Steps that made the difference: change target, Huber loss, early stopping, lags.

Honesty: test numbers were seen throughout the experiments. Every choice (target, loss, lr, architecture, activation, features) was made on validation only. State this in the report.

## 32. AQI categories and confusion matrix

- Scale: China HJ 633-2012, PM2.5 breakpoints (ug/m3): Excellent 0-35, Good 35-75, Light 75-115, Moderate 115-150, Heavy 150-250, Severe >250. Verified in the official standard table (cnemc.cn PDF of HJ 633-2012) and cross-checked against two secondary tables (bi2air.github.io AQI guide; iqair.com comparison chart). A reading of exactly 35 is Excellent. Default chosen because the data are from Beijing (the user did not specify a scale; only the EDGES line changes for another scale).
- HJ 633-2026 replaced HJ 633-2012 from 2026-03-01 with changed PM2.5/PM10 limits and a changed real-time calculation (mee.gov.cn notice, t20260225_1144441). New numbers not seen. Data are 2013-2017, so the 2012 version is used and the revision is mentioned.
- The breakpoints are 24-hour averages; applying them to single hours is an approximation (state in report). The official real-time method is not confirmed.
- Categories are made by binning the regression predictions (clipped at 0). No separate classifier.
  Class counts (usable rows): val 3465/1944/1167/667/759/415; test 3166/2042/1287/635/893/427 (Excellent..Severe); test sums to 8,450.

| Split | Model                   | Accuracy          | Macro-F1 | Off by 2+ categories |
| ----- | ----------------------- | ----------------- | -------- | -------------------- |
| test  | MLP final (5-seed mean) | 0.834 (std 0.002) | 0.805    | 0.009                |
| test  | linear regression       | 0.832             | 0.808    | 0.011                |
| test  | persistence             | 0.831             | 0.802    | 0.013                |
| val   | MLP final               | 0.835 (std 0.003) | 0.806    | 0.009                |
| val   | linear regression       | 0.832             | 0.804    | 0.010                |
| val   | persistence             | 0.831             | 0.800    | 0.011                |

Category accuracy and macro-F1: ties among the three. Off-by-2+ has no std, so no claim. Categories are wide and an hour rarely changes category, so persistence already gets about 83% right; the MLP's gain shows in the concentration error, not the category.

Confusion matrix (seed 42 chosen in advance, test; rows actual, columns predicted; order Excellent, Good, Light, Moderate, Heavy, Severe):

```
[[2907  241   14    2    2    0]
 [ 146 1701  180   11    4    0]
 [   4  239  949   80   13    2]
 [   1    8  178  387   60    1]
 [   3    2    9  120  727   32]
 [   1    0    0    2   41  383]]
```

7,054 of 8,450 correct (83.5%). 1,396 wrong, of which 79 are two or more categories off (about 94% of errors are adjacent). Recall: Excellent 92%, Good 83%, Light 74%, Moderate 61%, Heavy 81%, Severe 90%. For the polluted classes the prediction is lower than the actual more often than higher (Light 243 below the diagonal vs 95 above; Moderate 187 vs 61; Heavy 134 vs 32; Severe 44 vs 0). Hypothesis (untested): the model lags behind sharp rises. Moderate is a narrow band (35 ug/m3 wide). Saved: confusion_matrix_test.png.

## 33. Code and files reference

Functions: metrics(y, p); run_mlp(label, hidden, activation, lr, epochs, batch, patience, seed, use_cols); run_mlp2(..., change, loss); run_seeds(label, seeds, \*\*kw) returns a runs table; summarize(all_runs); spread(all_runs); pick_val(runs, title); ladder_report(runs, title); EpochMetrics callback + run_curve(seed); fit_predict(seed) returns (preds, best_epoch); to_cat(x); cls_row / reg_row. Variables: BASE, thr (190), metr = [MAE, RMSE, R2, MAE_hard, RMSE_hard], FINAL_SEEDS, fin, rungs, RAW/LAGS/TIME/WD/FLAGS.

Files saved: model_df_aotizhongxin.csv, loss_curve_mlp1.png, epochs_experiment.png, epoch_curves.csv, feature_ladder.csv, feature_ladder.png, confusion_matrix_test.png.
Planned: experiment_results/all_experiments.csv (one cell appended at the end of the practice notebook), final_mlp.keras, final_artifacts.joblib, dashboard_data/.
Update (conversation 6): all planned files now exist (practice In [83], clean notebook). Full list with locations: section 38.

## 34. Mistakes and caveats (so they are not repeated)

- Chat 4: my `fill_short_gaps` returned the wrong type (series only).
- Chat 7: I called the development cells "duplicates" and proposed deleting them; the user correctly kept them as the experiment record.
- Chat 15-16: the Keras linear control at lr 1e-3 was unconverged (hit the epoch cap); its conclusions were withdrawn.
- Chat 18: a printed comparison line contained a hard-coded 9.488 (should read from the results dict). Also, my "small gap expected" remark about fixed-epoch vs early-stopped runs was wrong (the gap was 0.54).
- Standard deviations come from 3 seeds (5 for the final model): treat tie/REAL as a rough rule.
- Huber delta (1.0) and weight initialisation were never tuned. No regularisation (dropout, L2) was tried.
- The "epochs" column in early-stopped tables means epochs run, not the best epoch.
- Not yet verified: a clean Restart & Run All with saved counters starting at 1.
- Update (conversation 6): verified, see section 36.

## 35. Plan from here (agreed in chat 26)

1. Practice notebook stays as the experiment record. Append one export cell at the end (all_experiments.csv, baselines, category table), Restart & Run All, save, and upload it in the next chat. Expect the cells_filled check row to print False (2363 vs 2377).
2. Clean notebook (winners only, one sequence): setup and clean_station, checks, features, splits and drop table, median fill + flags, scalers, baselines, final model (5 seeds), evaluation and verdicts, confusion matrix, save model + artifacts, demo function, export dashboard data. Runs on Colab (data file path set at the top).
3. Saved model and a working demo from the clean notebook (final_mlp.keras, final_artifacts.joblib, predict_next_hour).
4. Dashboard from the exported data (route to confirm: HTML page vs Power BI). For report and PPT.
5. Report (10 marks, max 50 pages), PPT (5 marks), viva questions, GitHub/Colab link. Small items: skewness and whole-number checks, median gap length, wording for the Mar/Apr/Jul 2016 gaps and the May 2014 PM2.5 == PM10 shift.
   Report map (assignment item -> evidence): problem and objectives (project section); dataset and source (UCI id 501, Aotizhongxin); preprocessing (sections 1-22, 23); architecture diagram (24-64-32-1, 3,713 params); training and validation results (31, loss curves); metrics (25, 31); graphs: train vs val loss (loss_curve_mlp1.png, epochs_experiment.png), accuracy vs epochs (MAE vs epochs; category accuracy per epoch optional), confusion matrix (confusion_matrix_test.png); experiments: learning rate, neurons/layers, epochs, activation (29); feature engineering (30); discussion (27-28, 31, 34); conclusion and future work (regularisation, 12 stations, Power BI); GitHub/Colab link (pending).

## 36. Re-run verification of the practice notebook (conversation 6)

File: ML*Assignment\_\_4*.ipynb. Execution counters 1-84 sequential (85th cell empty and unexecuted), no error outputs. The only False in the check cells is the known cells_filled row (2363 vs 2377, In [59]). The other "False" strings in the outputs are data (In [28] boolean table) or good news (In [75] "any hit the 300 cap: False").

Numbers compared between notebook outputs, findings sections 20-35 and the handover note, all identical: splits 17,520 / 8,784 / 8,760; usable rows 33,690 (train 16,823, val 8,417, test 8,450); rows lost 1,374 = 788 + 586; hard hours 766 val / 864 test; baselines; final model (best epochs 5/3/6/5/9; test MAE 9.968 ± 0.073, RMSE 17.809 ± 0.112, MAE_hard 21.569 ± 0.643, RMSE_hard 34.237 ± 0.896); category accuracy 0.834 / 0.832 / 0.831; experiment file 62 rows, 8 groups, spot check 9.944 ± 0.084.

Cell numbers in this re-run (sections 14-22 refer to the older numbering In [105]-[125]): setup In [57], clean_station In [58], cleaning check In [59], split check In [61], test-period gap scan In [62], features In [63], targeted EDA In [64], drop-reason table In [65], median fill + flags In [66], scalers + baselines In [67], row-loss summary In [68], first MLP In [70], epochs experiment In [77], ladder In [78]-[80], final model + category scores In [81], computed verdicts In [82], experiment export In [83].

Differences found and what to do about them:

- Timing: see the update under section 30 (L3 316 s).
- In [81] prints per-metric "winner" lines for category scores without tie logic (e.g. test macro-F1 "winner: linear regression 0.808"). The tie verdict is only in In [82]. In the clean notebook only the computed verdict is printed.
- In [82] prints "MLP better" for the R2 gap of +0.3%. Report wording: marginally better.
- Sections 1-19 (EDA text) and cells In [1]-[56] were not compared line by line in conversation 6, only spot-checked.

## 37. Clean notebook (conversation 6)

File: ML_Assignment.ipynb (25 code cells, counters 1-24 sequential, last cell empty, no errors). Last cell prints ALL CHECKS TRUE: True. There are **27** checks, all True (an earlier message in conversation 6 said 26; the printed list has 27).

Structure (copied cells are the practice cells, unchanged except where stated):

- Setup (new): imports, DATA_PATH at the top, CHECKS dictionary. Load raw dff (new).
- Constants + fill_short_gaps, clean_station, cleaning check: copied from practice In [57]-[59]. Two edits: the comment "CHECK against findings 14.6" removed; expected cells_filled changed from 2363 to 2377 (check now prints True).
- Split check, test gap scan, features, targeted EDA plots, drop-reason table, median fill + flags, scalers + baselines, row-loss summary: copied from practice In [61]-[68] without edits. `target_log` was kept so that model_df stays at 29 columns, as in section 21.
- Export of the cleaned data (new cell 12b): cleaned_data/.
- New cells: checks for the copied cells; final model (5 seeds, change target, Huber, lr 1e-2, 24-64-32-1 relu, early stopping patience 10); regression results with computed verdicts; category scores with computed verdicts; loss curve + confusion matrix; save model and artifacts with reload check; demo function predict_next_hour with a batch-equivalence check; export of dashboard_data/; load of experiment_results; all checks.

Results (identical to section 31 and 32 to 3 decimals; the "final metrics = findings 31" check prints True):

- Best epochs 5/3/6/5/9; 3,713 parameters.
- Verdicts: MAE, RMSE and R2 MLP better (R2 marginal); MAE_hard and RMSE_hard ties.
- Category accuracy: MLP 0.834 (std 0.002), linear 0.832, persistence 0.831 = TIE (val 0.835 vs 0.832, also TIE). Macro-F1 test 0.805 vs linear 0.808 = TIE; val 0.806 vs 0.804 = TIE.
- Confusion matrix (seed 42, test): 7,054 correct, 1,396 wrong, 79 two or more categories off (94.3% of errors are one category off); same matrix as section 32.
- Saved model reloads and reproduces the seed 42 test predictions (True). The demo function reproduced the batch predictions on 220 rows (200 random + the 20 rows with a missing gas value), tolerance 0.01 (True). Example output: for hour 2017-02-28 17:00, predicted PM2.5 11.79, category Excellent, persistence 12.0.
- Export check: cleaned_features_all_rows.csv is 35,064 x 26; model_table_unscaled.csv is 33,690 x 29, no NaN; scaled files 16,823 / 8,417 / 8,450 rows with 24 features + target.
- Machine note: the 3-decimal match was on the same machine as the practice run. Colab has not been tested yet; TensorFlow can differ in the last digits.

## 38. Files saved by the two notebooks (conversation 6)

All paths are relative to the notebook's working folder (both notebooks ran in the same folder). 28 distinct files.

| Location            | File                          | Made by                          | Cell                            |
| ------------------- | ----------------------------- | -------------------------------- | ------------------------------- |
| root                | model_df_aotizhongxin.csv     | practice, clean (overwritten)    | practice In [67], clean In [12] |
| root                | loss_curve_mlp1.png           | practice                         | In [70]                         |
| root                | epoch_curves.csv              | practice                         | In [77]                         |
| root                | epochs_experiment.png         | practice                         | In [77]                         |
| root                | feature_ladder.csv            | practice                         | In [80]                         |
| root                | feature_ladder.png            | practice                         | In [80]                         |
| root                | confusion_matrix_test.png     | practice, clean (overwritten)    | practice In [81], clean In [19] |
| root                | loss_curve_final.png          | clean                            | In [19]                         |
| root                | final_mlp.keras (seed 42)     | clean                            | In [20]                         |
| root                | final_artifacts.joblib        | clean                            | In [20]                         |
| experiment_results/ | all_experiments.csv (62 rows) | practice                         | In [83]                         |
| experiment_results/ | baselines.csv                 | practice                         | In [83]                         |
| experiment_results/ | category_scores.csv           | practice                         | In [83]                         |
| cleaned_data/       | cleaned_features_all_rows.csv | clean                            | In [14]                         |
| cleaned_data/       | model_table_unscaled.csv      | clean                            | In [14]                         |
| cleaned_data/       | model_ready_scaled_train.csv  | clean                            | In [14]                         |
| cleaned_data/       | model_ready_scaled_val.csv    | clean                            | In [14]                         |
| cleaned_data/       | model_ready_scaled_test.csv   | clean                            | In [14]                         |
| dashboard_data/     | test_predictions.csv          | clean                            | In [22]                         |
| dashboard_data/     | monthly_mae_test.csv          | clean                            | In [22]                         |
| dashboard_data/     | metrics_final.csv             | clean                            | In [22]                         |
| dashboard_data/     | category_scores_final.csv     | clean                            | In [22]                         |
| dashboard_data/     | confusion_matrix_test.csv     | clean                            | In [22]                         |
| dashboard_data/     | row_funnel.csv                | clean                            | In [22]                         |
| dashboard_data/     | loss_curve_final.csv          | clean                            | In [22]                         |
| dashboard_data/     | all_experiments.csv           | copy of experiment_results/ file | In [22]                         |
| dashboard_data/     | epoch_curves.csv              | copy of the root file            | In [22]                         |
| dashboard_data/     | feature_ladder.csv            | copy of the root file            | In [22]                         |

What the dashboard_data files hold: test_predictions.csv = one row per test hour (time t, target time, actual, persistence, linear, MLP seed 42, MLP mean of 5, and an AQI category for each); monthly_mae_test.csv = MAE per month and model (Mar = 1 ... Feb = 12); metrics_final.csv = val/test regression metrics (baselines, MLP mean, MLP std); category_scores_final.csv = accuracy, macro-F1, off-by-2+; confusion_matrix_test.csv = 6x6 matrix with category names; row_funnel.csv = drop-reason table; loss_curve_final.csv = train/val loss per epoch (seed 42).

Folder check (two screenshots of the working folder, conversation 6): all expected folders and files are present (cleaned_data 5, dashboard_data 10, experiment results folder 3, root files, plus the raw PRSA csv, findings.md, the data dictionary). Problems seen:

- The csv files appear with the extension .xls (and the Excel icon), not .csv. The notebooks read and write .csv. To verify: check whether the files are plain text (real csv with the wrong extension) or real Excel files, and rename them back to .csv if they are text. Excel re-saving can change dates and number formats.
- The folder is named experiments_results (with an s); the code uses experiment_results.
- ~$Beijing_AirQuality_Data_Dictionary.xlsx is Excel's temporary lock file (the data dictionary is open in Excel); it is not a project file.
- The notebooks themselves are not visible in the screenshots (list cut off).

## 39. Corrections and caveats (conversation 6)

- findings_1.md uploaded in conversation 6 was byte-identical to findings.md (same hash); it contained no updates. This file (sections 36-40) is the update.
- An earlier suggestion to remove the unused `target_log` column was withdrawn: it would change model_df from 29 to 28 columns and the printouts would no longer match section 21.
- The clean notebook has 27 checks, not 26 as stated once in chat 3-6.
- The report must say: test numbers were seen throughout; all choices were made on validation (section 31). Huber delta and initialisation were never tuned; no dropout or L2 was tried (section 34).
- Files with the same name from both notebooks (model_df_aotizhongxin.csv, confusion_matrix_test.png): the clean run overwrites the practice versions if both ran in one folder. Content should be identical (same data, seed 42, same confusion matrix).
- The final model on disk is seed 42 only; the 5-seed mean is what the tables report.
- Experiment tables in dashboard_data/ are copies. The originals are in experiment_results/ and the root.

## 40. Plan from here (conversation 6)

Done: practice notebook re-run verified (36); clean notebook built and all 27 checks True (37); saved model and artifacts, demo function and dashboard data exist (38). The findings file is updated (this section).

Left (in order):

1. Tidy the folder: fix the .xls vs .csv extension question, the experiments_results folder name, remove the ~$ lock file from the project folder, and confirm the two notebooks are in the folder.
2. Dashboard from dashboard_data/ (route to confirm: HTML page vs Power BI). Pages: Overview, Data and preprocessing, Experiments, Forecast explorer. Static snapshot of Mar 2016 - Feb 2017, no "live" or "API" labels. Goes in the report and the PPT.
3. Report (10 marks, max 50 pages): outline mapped to cells and files (map at the end of section 35, update with the section 36-38 cell numbers), architecture diagram, GitHub/Colab link.
4. PPT (5 marks) and viva questions (why an MLP: the matched linear control, section 28).
5. Small items: skewness and whole-number checks, median gap length, wording for the Mar/Apr/Jul 2016 gaps and the May 2014 PM2.5 == PM10 shift.
6. Test the clean notebook once on Colab (data path at the top); check whether the 3-decimal check still prints True there.
7. Optional: category accuracy vs epochs, dropout/L2, a with/without table for the cleaning rules, a Streamlit demo file.
