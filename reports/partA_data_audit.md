# Part A — Data foundation and statistical audit

## Cleaning log
| Stage | Rows | Missing cells (distance, prep, load, weather) |
|---|---:|---:|
| Raw | 12400 | 1245 |
| 1. Exact duplicates | 12000 | 1200 |
| 2. String standardisation | 12000 | 1440 |
| 3. Type correction | 12000 | 1440 |
| 4. Impossible values | 11960 | 1437 |
| Training IQR outlier flags | 124 / 9568 | fences INR -589.00–2059.00 |
| Test IQR outlier flags | 30 / 2392 | train-only fences |
| Imputation | 9568 train / 2392 test | 0 / 0 |

Cleaned rows: **11960**. Split: 9568 train, 2392 test. Train-only medians: `{'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}`.

## Merge and NumPy equivalence
Maximum city-percentage difference: 0; matrix maximum absolute difference: 1.42e-14.

## City-weather summary
| city      | weather    |   mean_eta |   orders |   cancel_rate |
|:----------|:-----------|-----------:|---------:|--------------:|
| Bengaluru | clear      |    51.683  |     1332 |     0.0593093 |
| Bengaluru | heavy_rain |    65.6164 |      140 |     0.164286  |
| Bengaluru | rain       |    57.9879 |      420 |     0.052381  |
| Delhi     | clear      |    51.3877 |     1304 |     0.0521472 |
| Delhi     | heavy_rain |    64.7141 |      149 |     0.134228  |
| Delhi     | rain       |    57.2132 |      409 |     0.0464548 |
| Hyderabad | clear      |    51.418  |     1249 |     0.0568455 |
| Hyderabad | heavy_rain |    65.8387 |      119 |     0.117647  |
| Hyderabad | rain       |    56.6504 |      365 |     0.0630137 |
| Mumbai    | clear      |    51.4955 |     1502 |     0.0732357 |
| Mumbai    | heavy_rain |    64.6113 |      186 |     0.134409  |
| Mumbai    | rain       |    58.1499 |      431 |     0.0742459 |
| Pune      | clear      |    51.6214 |     1372 |     0.0510204 |
| Pune      | heavy_rain |    67.6938 |      162 |     0.160494  |
| Pune      | rain       |    57.2152 |      428 |     0.0560748 |

## Percentage above 60 minutes by city
| city      |   percent |
|:----------|----------:|
| Bengaluru |   30.2854 |
| Delhi     |   30.7197 |
| Hyderabad |   29.1979 |
| Mumbai    |   30.1085 |
| Pune      |   30.0204 |

## EDA
| Feature | Raw skew | Log1p skew |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

Top absolute numeric correlations with ETA:
| Feature | Absolute correlation |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

## Hypothesis tests
Shapiro clear p=2.1747e-09; rain p=9.2317e-06; selected Mann–Whitney U.
Weather comparison statistic=89128.5000, p=3.996e-15; H0 equal distributions/means, H1 differ; alpha=.05; evidence of difference.
City comparison statistic=2.9936, p=0.5589; H0 all city distributions equal, H1 at least one differs; alpha=.05; insufficient evidence of city variation.
Payment mode × cancellation observed:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies:

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |
Chi-square=182.2249, p=2.9172e-39; H0 independent, H1 associated; alpha=.05; association detected. Association is not causation because confounding and selection may explain it.
95% CI for mean ETA: [53.625, 54.208] minutes (x̄ ± 1.96s/√n). In repeated samples, 95% of intervals constructed this way would contain the population mean.
Type I error: conclude weather groups differ when they do not; Type II error: miss a real difference.

## Data quality register
| Dimension | Defect and affected rows | Cleaning step |
|---|---|---|
| Accuracy | 25 zero-item rows and 15 negative-distance rows | Step 4 |
| Completeness | Missing numeric cells plus 240 weather text-NA values | Steps 2 and train-only imputation |
| Consistency | Two timestamp formats, city variants and INR strings | Steps 2–3 |
| Timeliness | Timestamp window checked; see assertions and source counts | Validation |