# Stage 3 candidate comparison

Validation selected candidate D. The probability comparison covers 29,074 reference matches. The settlement replay is a separate exercise with fewer fixtures and different price inputs.

## Candidate results

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 | 0.241750 | 0.676567 |
| League | 0.523870 | 0.241369 | 0.675781 |
| Market | 0.556389 | 0.238898 | 0.670563 |
| Candidate A | 0.556372 | 0.239117 | 0.671012 |
| Candidate B | 0.555282 | 0.239134 | 0.671067 |
| Candidate C | 0.553489 | 0.239303 | 0.671426 |
| Candidate D | 0.555221 | 0.239040 | 0.670866 |

## Historical half-time prices

The selection step chose candidate D before the replay. The other candidates are exploratory. The quotes cover only a subset of the probability comparison.

The archive supplied 723 eligible events out of 798 half-time records. Each accepted event has one exact fixture and one Pinnacle snapshot for both markets. The snapshot precedes kickoff by at most seven days. The name map uses explicit league aliases.

| Reason outside the replay | Events |
| --- | --- |
| reserved_after_test_period | 52 |
| stale_quote | 11 |
| unmatched_fixture | 6 |
| ft_metadata_mismatch | 5 |
| invalid_ht_price | 1 |

| League | Eligible events |
| --- | --- |
| D1 | 120 |
| E0 | 199 |
| F1 | 103 |
| I1 | 162 |
| SP1 | 139 |

| Kickoff month (UTC) | Eligible events |
| --- | --- |
| 2023-09 | 108 |
| 2023-10 | 21 |
| 2024-01 | 8 |
| 2024-02 | 2 |
| 2025-11 | 34 |
| 2025-12 | 170 |
| 2026-01 | 223 |
| 2026-02 | 157 |

The forecast uses Pinnacle full-time prices at the snapshot. Settlement uses the Pinnacle half-time draw price. A rule stakes one hypothetical unit when the forecast times that price exceeds one. A win earns the decimal price minus one unit. A loss costs one unit. The stress check reduces the net payout on wins by 2% and keeps the same bets.

The main calculation assumes acceptance at the recorded price without fees. The archive cannot establish execution, limits or liquidity. The prices cover selected months and leagues. The sample cannot establish future returns.

Brackets show paired 95% percentile intervals. Each replicate resamples UTC kickoff dates with replacement. Drawdown is the largest decline from a previous peak in cumulative units at day end, with an initial balance of zero. The grouped bootstrap preserves fixtures within each day. It cannot capture dependence across days.

| Rule | Bets / units staked | Wins | Net units | Return (%) | Drawdown (units) | Stress net units | Valid returns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Market | 199 | 83 | -0.970 [-33.342, 29.922] | -0.487 [-16.735, 15.327] | 11.560 [6.320, 41.191] | -3.271 [-35.292, 27.397] | 2000 |
| A | 186 | 74 | 0.230 [-29.451, 31.376] | 0.124 [-15.938, 16.268] | 15.450 [6.619, 34.497] | -2.015 [-31.363, 28.727] | 2000 |
| B | 222 | 85 | -9.070 [-46.450, 28.453] | -4.086 [-20.938, 13.101] | 23.710 [9.090, 52.203] | -11.629 [-48.856, 25.586] | 2000 |
| C | 297 | 117 | -0.700 [-38.227, 42.448] | -0.236 [-12.401, 14.289] | 20.410 [8.440, 44.824] | -4.286 [-41.633, 38.449] | 2000 |
| D | 235 | 93 | -5.140 [-43.141, 33.408] | -2.187 [-18.016, 14.276] | 17.910 [8.250, 49.221] | -7.877 [-45.432, 29.817] | 2000 |

The comparison subtracts the calibrated market rule from each candidate. A return difference requires a nonzero stake for both rules. Positive differences favor the candidate.

| Rule | Net difference (units) | Return difference (percentage points) | Return comparison | Valid pairs |
| --- | --- | --- | --- | --- |
| A | 1.200 [-25.893, 27.751] | 0.611 [-14.100, 13.808] | no difference shown | 2000 |
| B | -8.100 [-37.380, 20.959] | -3.598 [-17.632, 9.823] | no difference shown | 2000 |
| C | 0.270 [-36.990, 35.000] | 0.252 [-14.090, 14.539] | no difference shown | 2000 |
| D | -4.170 [-37.463, 26.983] | -1.700 [-16.505, 12.510] | no difference shown | 2000 |

## Reproduction

Run the first two commands only in a fresh experiment directory. The last command uses the saved replay. The replay preserves the original Stage 2 results and match order.

```sh
source .venv/bin/activate && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.experiments select
source .venv/bin/activate && python -m src.experiments replay
source .venv/bin/activate && python -m src.experiments report
```

## Data and model selection

The cleanup keeps the original source files. It rejects incomplete half-time scores, proxy records, ambiguous fixtures, invalid prices and inconsistent labels before candidate fits. The clean tables and rejection logs are under models/experiments/stage3/.

| Candidate period | First | Last | Source rows | Kept | Excluded by reason |
| --- | --- | --- | --- | --- | --- |
| train | 1995-07-19 | 2018-08-18 | 140093 | 134737 | 4434 invalid_half_time_score, 922 ambiguous_cross_league |
| validation | 2018-08-19 | 2022-04-29 | 31740 | 29047 | 2693 invalid_half_time_score |

The candidates use separate calendar dates for train, validation and test. The probability baselines retain the original Stage 2 rows and shared dates. For the price replay, the market curve uses the clean validation period only.

The test history includes 189 rows with absent proxy flags. The replay checked these fixtures against 22 local 2025/26 CSV files. Each check requires a unique date, league and team pair, equal half-time scores across sources and all three identical Bet365 prices. The raw check repairs a character encoding mismatch for identity only. The original reference identifiers stay intact.

| Excluded from test history | Rows |
| --- | --- |
| invalid_half_time_score | 3231 |

A uses logistic recalibration. B adds a league adjustment. C uses splines for draw odds and favorite strength. D estimates a scoreless half and a draw conditional on a goal separately. Team statistics exclude the forecast date and all later dates. For quotes, the snapshot sets that cutoff.

The smallest validation Brier score selects each setting and the primary candidate. Ties favor the first setting and then the simplest candidate. No return enters selection. The historical period was already visible in Stage 2. This is not an independent forward test.

| Candidate | Settings | Validation Brier | Selected |
| --- | --- | --- | --- |
| A | {"C": 0.1} | 0.241635948 |  |
| A | {"C": 1.0} | 0.241634459 |  |
| A | {"C": 10.0} | 0.241634318 | yes |
| B | {"C": 0.1} | 0.241634823 |  |
| B | {"C": 1.0} | 0.241633443 |  |
| B | {"C": 10.0} | 0.241633304 | yes |
| C | {"C": 0.1, "n_knots": 3} | 0.241794555 |  |
| C | {"C": 1.0, "n_knots": 3} | 0.241751915 | yes |
| C | {"C": 1.0, "n_knots": 5} | 0.241753409 |  |
| D | {"C": 0.1} | 0.241595724 | yes |
| D | {"C": 1.0} | 0.241598218 |  |

## Probability methods

Each group uses 2,000 paired match samples with seed 42. The price replay uses the same count and seed with whole dates. Each group has the same rows for all forecasts. Higher AUC and lower Brier score and log loss are better. The probability inputs use the stored Bet365 prices. Their exact quote times are unverified.

The baseline forecasts are the train rate, train rate by league and market curve from validation. The main difference subtracts the best observed baseline per group and metric. The sensitivity check selects the best baseline within each sample. An interval that includes zero gives “no difference shown”. Intervals have no adjustment for multiple comparisons. Empty bins and single-class AUC have no estimate.

The separate group after validation excludes the last validation date. The other groups use the original test rows. All intervals are conditional on fixed forecasts.

## Full period

29,074 matches. 11,831 half-time draws (40.69%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241750 [0.240934, 0.242556] | 0.676567 [0.674924, 0.678190] |
| League | 0.523870 [0.517130, 0.530798] | 0.241369 [0.240494, 0.242202] | 0.675781 [0.674017, 0.677470] |
| Market | 0.556389 [0.549915, 0.562950] | 0.238898 [0.237827, 0.239925] | 0.670563 [0.668402, 0.672662] |
| Candidate A | 0.556372 [0.549711, 0.562883] | 0.239117 [0.238097, 0.240105] | 0.671012 [0.668911, 0.673018] |
| Candidate B | 0.555282 [0.549178, 0.562040] | 0.239134 [0.238104, 0.240126] | 0.671067 [0.668945, 0.673073] |
| Candidate C | 0.553489 [0.547240, 0.560203] | 0.239303 [0.238290, 0.240240] | 0.671426 [0.669357, 0.673358] |
| Candidate D | 0.555221 [0.548908, 0.561951] | 0.239040 [0.238017, 0.240021] | 0.670866 [0.668774, 0.672873] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000017 | [-0.000710, 0.000627] | no difference shown | [-0.000710, 0.000627] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.001107 | [-0.004178, 0.002097] | no difference shown | [-0.004178, 0.002097] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.002900 | [-0.006729, 0.000891] | no difference shown | [-0.006729, 0.000891] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.001167 | [-0.004575, 0.002457] | no difference shown | [-0.004575, 0.002457] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000219 | [0.000074, 0.000365] | worse | [0.000074, 0.000365] | worse | 2000 |
| Candidate B | Brier | Market | 0.000236 | [0.000043, 0.000437] | worse | [0.000043, 0.000437] | worse | 2000 |
| Candidate C | Brier | Market | 0.000404 | [0.000185, 0.000625] | worse | [0.000185, 0.000625] | worse | 2000 |
| Candidate D | Brier | Market | 0.000142 | [-0.000065, 0.000357] | no difference shown | [-0.000065, 0.000357] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000449 | [0.000150, 0.000760] | worse | [0.000150, 0.000760] | worse | 2000 |
| Candidate B | Log loss | Market | 0.000504 | [0.000104, 0.000918] | worse | [0.000104, 0.000918] | worse | 2000 |
| Candidate C | Log loss | Market | 0.000863 | [0.000409, 0.001330] | worse | [0.000409, 0.001330] | worse | 2000 |
| Candidate D | Log loss | Market | 0.000303 | [-0.000120, 0.000753] | no difference shown | [-0.000120, 0.000753] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 29074 | 0.427239 | [0.427239, 0.427239] | 0.406927 | [0.401320, 0.412465] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 2499 | 0.386149 | [0.386048, 0.386255] | 0.386955 | [0.366845, 0.404500] | 2000 |
| League | [0.4, 0.5) | 26575 | 0.430530 | [0.430308, 0.430754] | 0.408805 | [0.402987, 0.414587] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1737 |
| Market | [0.1, 0.2) | 6 | 0.117647 | [0.117647, 0.117647] | 0.166667 | [0.000000, 0.500000] | 1997 |
| Market | [0.2, 0.3) | 518 | 0.255240 | [0.253007, 0.257362] | 0.239382 | [0.203996, 0.275596] | 2000 |
| Market | [0.3, 0.4) | 8507 | 0.372521 | [0.372025, 0.372979] | 0.357235 | [0.347445, 0.367217] | 2000 |
| Market | [0.4, 0.5) | 19801 | 0.433310 | [0.432967, 0.433650] | 0.431039 | [0.424444, 0.438086] | 2000 |
| Market | [0.5, 0.6) | 230 | 0.517088 | [0.516070, 0.518155] | 0.547826 | [0.483087, 0.610247] | 2000 |
| Market | [0.6, 0.7) | 10 | 0.600000 | [0.600000, 0.600000] | 0.600000 | [0.250000, 0.909280] | 2000 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 5 | 0.183787 | [0.175768, 0.189440] | 0.200000 | [0.000000, 0.600000] | 1989 |
| Candidate A | [0.2, 0.3) | 701 | 0.269478 | [0.267752, 0.271184] | 0.248217 | [0.217458, 0.279662] | 2000 |
| Candidate A | [0.3, 0.4) | 5915 | 0.369050 | [0.368372, 0.369741] | 0.351479 | [0.339617, 0.363479] | 2000 |
| Candidate A | [0.4, 0.5) | 22444 | 0.432156 | [0.431948, 0.432357] | 0.426484 | [0.419905, 0.432724] | 2000 |
| Candidate A | [0.5, 0.6) | 9 | 0.525612 | [0.506026, 0.548402] | 0.555556 | [0.222222, 0.900000] | 2000 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 5 | 0.190717 | [0.186580, 0.194825] | 0.200000 | [0.000000, 0.600000] | 1989 |
| Candidate B | [0.2, 0.3) | 550 | 0.271883 | [0.270019, 0.273805] | 0.249091 | [0.214761, 0.285476] | 2000 |
| Candidate B | [0.3, 0.4) | 6900 | 0.372038 | [0.371426, 0.372633] | 0.352029 | [0.340576, 0.363416] | 2000 |
| Candidate B | [0.4, 0.5) | 21583 | 0.434008 | [0.433733, 0.434307] | 0.428254 | [0.421670, 0.434813] | 2000 |
| Candidate B | [0.5, 0.6) | 36 | 0.512932 | [0.507428, 0.519928] | 0.583333 | [0.413793, 0.750000] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 548 | 0.277768 | [0.276441, 0.279129] | 0.255474 | [0.220615, 0.291813] | 2000 |
| Candidate C | [0.3, 0.4) | 5731 | 0.370853 | [0.370144, 0.371568] | 0.347234 | [0.335052, 0.359165] | 2000 |
| Candidate C | [0.4, 0.5) | 22747 | 0.434192 | [0.433913, 0.434471] | 0.425287 | [0.418712, 0.431677] | 2000 |
| Candidate C | [0.5, 0.6) | 48 | 0.510879 | [0.506732, 0.516119] | 0.562500 | [0.422222, 0.705882] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 4 | 0.192723 | [0.187954, 0.197490] | 0.250000 | [0.000000, 1.000000] | 1962 |
| Candidate D | [0.2, 0.3) | 603 | 0.270819 | [0.268973, 0.272656] | 0.245439 | [0.212118, 0.280903] | 2000 |
| Candidate D | [0.3, 0.4) | 6908 | 0.372163 | [0.371546, 0.372790] | 0.352635 | [0.341434, 0.363956] | 2000 |
| Candidate D | [0.4, 0.5) | 21461 | 0.434611 | [0.434309, 0.434897] | 0.428312 | [0.421609, 0.434925] | 2000 |
| Candidate D | [0.5, 0.6) | 98 | 0.507803 | [0.505606, 0.510575] | 0.551020 | [0.454545, 0.651376] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## After validation

29,001 matches. 11,801 half-time draws (40.69%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241749 [0.240915, 0.242602] | 0.676564 [0.674886, 0.678283] |
| League | 0.524033 [0.516992, 0.530799] | 0.241363 [0.240498, 0.242253] | 0.675769 [0.674017, 0.677572] |
| Market | 0.556412 [0.549331, 0.563267] | 0.238893 [0.237788, 0.239940] | 0.670553 [0.668277, 0.672731] |
| Candidate A | 0.556395 [0.549308, 0.563255] | 0.239113 [0.238075, 0.240126] | 0.671003 [0.668865, 0.673114] |
| Candidate B | 0.555367 [0.548625, 0.562284] | 0.239127 [0.238064, 0.240131] | 0.671052 [0.668889, 0.673100] |
| Candidate C | 0.553601 [0.546915, 0.560429] | 0.239294 [0.238279, 0.240278] | 0.671409 [0.669332, 0.673421] |
| Candidate D | 0.555309 [0.548655, 0.562203] | 0.239033 [0.237990, 0.240035] | 0.670851 [0.668718, 0.672916] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000017 | [-0.000701, 0.000647] | no difference shown | [-0.000701, 0.000647] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.001045 | [-0.004342, 0.002218] | no difference shown | [-0.004342, 0.002218] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.002811 | [-0.006507, 0.000971] | no difference shown | [-0.006507, 0.000971] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.001102 | [-0.004751, 0.002581] | no difference shown | [-0.004751, 0.002581] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000220 | [0.000065, 0.000369] | worse | [0.000065, 0.000369] | worse | 2000 |
| Candidate B | Brier | Market | 0.000233 | [0.000034, 0.000436] | worse | [0.000034, 0.000436] | worse | 2000 |
| Candidate C | Brier | Market | 0.000401 | [0.000168, 0.000627] | worse | [0.000168, 0.000627] | worse | 2000 |
| Candidate D | Brier | Market | 0.000140 | [-0.000078, 0.000360] | no difference shown | [-0.000078, 0.000360] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000450 | [0.000129, 0.000765] | worse | [0.000129, 0.000765] | worse | 2000 |
| Candidate B | Log loss | Market | 0.000499 | [0.000081, 0.000913] | worse | [0.000081, 0.000913] | worse | 2000 |
| Candidate C | Log loss | Market | 0.000856 | [0.000368, 0.001338] | worse | [0.000368, 0.001338] | worse | 2000 |
| Candidate D | Log loss | Market | 0.000298 | [-0.000157, 0.000768] | no difference shown | [-0.000157, 0.000768] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 29001 | 0.427239 | [0.427239, 0.427239] | 0.406917 | [0.401192, 0.412780] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 2493 | 0.386150 | [0.386045, 0.386256] | 0.386683 | [0.367033, 0.406891] | 2000 |
| League | [0.4, 0.5) | 26508 | 0.430526 | [0.430302, 0.430747] | 0.408820 | [0.403037, 0.414924] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1716 |
| Market | [0.1, 0.2) | 6 | 0.117647 | [0.117647, 0.117647] | 0.166667 | [0.000000, 0.558730] | 1993 |
| Market | [0.2, 0.3) | 517 | 0.255209 | [0.252970, 0.257389] | 0.239845 | [0.203285, 0.275522] | 2000 |
| Market | [0.3, 0.4) | 8489 | 0.372511 | [0.372041, 0.372998] | 0.357286 | [0.347226, 0.367587] | 2000 |
| Market | [0.4, 0.5) | 19747 | 0.433311 | [0.432975, 0.433674] | 0.431002 | [0.424126, 0.438408] | 2000 |
| Market | [0.5, 0.6) | 230 | 0.517088 | [0.516154, 0.518145] | 0.547826 | [0.483993, 0.610884] | 2000 |
| Market | [0.6, 0.7) | 10 | 0.600000 | [0.600000, 0.600000] | 0.600000 | [0.285714, 0.900000] | 2000 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 5 | 0.183787 | [0.175768, 0.189440] | 0.200000 | [0.000000, 0.666667] | 1985 |
| Candidate A | [0.2, 0.3) | 700 | 0.269478 | [0.267615, 0.271234] | 0.248571 | [0.216020, 0.281985] | 2000 |
| Candidate A | [0.3, 0.4) | 5902 | 0.369033 | [0.368354, 0.369739] | 0.351406 | [0.339454, 0.363180] | 2000 |
| Candidate A | [0.4, 0.5) | 22385 | 0.432155 | [0.431941, 0.432366] | 0.426491 | [0.419925, 0.433259] | 2000 |
| Candidate A | [0.5, 0.6) | 9 | 0.525612 | [0.505851, 0.549856] | 0.555556 | [0.222222, 0.888889] | 2000 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 5 | 0.190717 | [0.186580, 0.195269] | 0.200000 | [0.000000, 0.666667] | 1985 |
| Candidate B | [0.2, 0.3) | 549 | 0.271864 | [0.269906, 0.273777] | 0.249545 | [0.212727, 0.285728] | 2000 |
| Candidate B | [0.3, 0.4) | 6887 | 0.372035 | [0.371421, 0.372617] | 0.351967 | [0.340633, 0.363342] | 2000 |
| Candidate B | [0.4, 0.5) | 21524 | 0.434012 | [0.433726, 0.434288] | 0.428266 | [0.421821, 0.435062] | 2000 |
| Candidate B | [0.5, 0.6) | 36 | 0.512932 | [0.507379, 0.519761] | 0.583333 | [0.411765, 0.740771] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 547 | 0.277761 | [0.276480, 0.279036] | 0.255941 | [0.219819, 0.292308] | 2000 |
| Candidate C | [0.3, 0.4) | 5718 | 0.370835 | [0.370110, 0.371543] | 0.347149 | [0.334683, 0.359420] | 2000 |
| Candidate C | [0.4, 0.5) | 22688 | 0.434191 | [0.433903, 0.434465] | 0.425291 | [0.419131, 0.432090] | 2000 |
| Candidate C | [0.5, 0.6) | 48 | 0.510879 | [0.506776, 0.516020] | 0.562500 | [0.414613, 0.705908] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 4 | 0.192723 | [0.187954, 0.197490] | 0.250000 | [0.000000, 1.000000] | 1962 |
| Candidate D | [0.2, 0.3) | 602 | 0.270815 | [0.268924, 0.272604] | 0.245847 | [0.211564, 0.280743] | 2000 |
| Candidate D | [0.3, 0.4) | 6895 | 0.372152 | [0.371564, 0.372746] | 0.352574 | [0.341563, 0.363741] | 2000 |
| Candidate D | [0.4, 0.5) | 21402 | 0.434613 | [0.434296, 0.434914] | 0.428324 | [0.421895, 0.435182] | 2000 |
| Candidate D | [0.5, 0.6) | 98 | 0.507803 | [0.505619, 0.510603] | 0.551020 | [0.452355, 0.653518] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2122

551 matches. 215 half-time draws (39.02%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239316 [0.233506, 0.245390] | 0.671664 [0.659960, 0.683900] |
| League | 0.526557 [0.475291, 0.577276] | 0.239111 [0.233525, 0.245131] | 0.671221 [0.659938, 0.683391] |
| Market | 0.607143 [0.557468, 0.655402] | 0.233335 [0.225292, 0.241702] | 0.659317 [0.642608, 0.676581] |
| Candidate A | 0.606312 [0.557090, 0.655267] | 0.234126 [0.226395, 0.242061] | 0.660914 [0.644907, 0.677148] |
| Candidate B | 0.596235 [0.545739, 0.646032] | 0.234157 [0.226837, 0.241650] | 0.660986 [0.645833, 0.676389] |
| Candidate C | 0.595162 [0.545952, 0.645428] | 0.234589 [0.227494, 0.241744] | 0.661881 [0.647421, 0.676566] |
| Candidate D | 0.585977 [0.535199, 0.636326] | 0.234407 [0.227063, 0.241902] | 0.661425 [0.646576, 0.676792] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000831 | [-0.006267, 0.004731] | no difference shown | [-0.006446, 0.004657] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.010908 | [-0.036076, 0.012828] | no difference shown | [-0.036076, 0.012425] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.011981 | [-0.041232, 0.016240] | no difference shown | [-0.041232, 0.015432] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.021166 | [-0.050344, 0.006547] | no difference shown | [-0.050344, 0.005868] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000791 | [-0.000279, 0.001774] | no difference shown | [-0.000279, 0.001786] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000822 | [-0.000871, 0.002446] | no difference shown | [-0.000857, 0.002446] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.001254 | [-0.000793, 0.003123] | no difference shown | [-0.000793, 0.003123] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.001072 | [-0.000811, 0.002837] | no difference shown | [-0.000776, 0.002837] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.001597 | [-0.000652, 0.003681] | no difference shown | [-0.000652, 0.003707] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001668 | [-0.001807, 0.005038] | no difference shown | [-0.001807, 0.005038] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.002564 | [-0.001688, 0.006398] | no difference shown | [-0.001683, 0.006398] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.002108 | [-0.001788, 0.005804] | no difference shown | [-0.001746, 0.005804] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 551 | 0.427239 | [0.427239, 0.427239] | 0.390200 | [0.350272, 0.431942] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 38 | 0.388320 | [0.387918, 0.388671] | 0.263158 | [0.125000, 0.405427] | 2000 |
| League | [0.4, 0.5) | 513 | 0.433860 | [0.432289, 0.435586] | 0.399610 | [0.357977, 0.442752] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 19 | 0.268437 | [0.260882, 0.272585] | 0.368421 | [0.153750, 0.600000] | 2000 |
| Market | [0.3, 0.4) | 200 | 0.371257 | [0.368227, 0.374271] | 0.305000 | [0.242424, 0.371731] | 2000 |
| Market | [0.4, 0.5) | 329 | 0.429848 | [0.427630, 0.432353] | 0.437690 | [0.383684, 0.491019] | 2000 |
| Market | [0.5, 0.6) | 3 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1900 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 25 | 0.275308 | [0.267809, 0.281896] | 0.360000 | [0.173913, 0.555667] | 2000 |
| Candidate A | [0.3, 0.4) | 147 | 0.369549 | [0.365334, 0.373578] | 0.285714 | [0.210875, 0.359483] | 2000 |
| Candidate A | [0.4, 0.5) | 379 | 0.429812 | [0.428292, 0.431388] | 0.432718 | [0.383192, 0.481776] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 20 | 0.279513 | [0.271606, 0.286125] | 0.350000 | [0.142857, 0.571429] | 2000 |
| Candidate B | [0.3, 0.4) | 133 | 0.368241 | [0.363849, 0.372380] | 0.248120 | [0.173228, 0.325581] | 2000 |
| Candidate B | [0.4, 0.5) | 396 | 0.433599 | [0.431616, 0.435748] | 0.439394 | [0.390855, 0.487374] | 2000 |
| Candidate B | [0.5, 0.6) | 2 | 0.508736 | [0.503690, 0.513782] | 0.500000 | [0.000000, 1.000000] | 1721 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 18 | 0.281095 | [0.274981, 0.286967] | 0.388889 | [0.166667, 0.636364] | 2000 |
| Candidate C | [0.3, 0.4) | 115 | 0.367354 | [0.362007, 0.372289] | 0.252174 | [0.169636, 0.333333] | 2000 |
| Candidate C | [0.4, 0.5) | 416 | 0.434998 | [0.433102, 0.437051] | 0.427885 | [0.380838, 0.474821] | 2000 |
| Candidate C | [0.5, 0.6) | 2 | 0.508449 | [0.501346, 0.515551] | 0.500000 | [0.000000, 1.000000] | 1721 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 18 | 0.275805 | [0.268069, 0.283485] | 0.277778 | [0.071429, 0.500000] | 2000 |
| Candidate D | [0.3, 0.4) | 132 | 0.366757 | [0.362462, 0.371145] | 0.280303 | [0.203386, 0.361711] | 2000 |
| Candidate D | [0.4, 0.5) | 399 | 0.434965 | [0.433030, 0.437128] | 0.428571 | [0.379646, 0.477273] | 2000 |
| Candidate D | [0.5, 0.6) | 2 | 0.513732 | [0.502510, 0.524955] | 1.000000 | [1.000000, 1.000000] | 1736 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2223

7,798 matches. 3,210 half-time draws (41.16%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242436 [0.240831, 0.244041] | 0.677950 [0.674716, 0.681183] |
| League | 0.529050 [0.516309, 0.542319] | 0.241902 [0.240232, 0.243639] | 0.676859 [0.673492, 0.680372] |
| Market | 0.553882 [0.541366, 0.566454] | 0.239497 [0.237463, 0.241508] | 0.671725 [0.667538, 0.675849] |
| Candidate A | 0.553884 [0.541444, 0.566649] | 0.239647 [0.237712, 0.241570] | 0.672004 [0.668042, 0.675941] |
| Candidate B | 0.556330 [0.543463, 0.568986] | 0.239584 [0.237640, 0.241522] | 0.671923 [0.667982, 0.675862] |
| Candidate C | 0.555037 [0.542169, 0.567486] | 0.239637 [0.237747, 0.241551] | 0.672035 [0.668175, 0.675973] |
| Candidate D | 0.554408 [0.542506, 0.567171] | 0.239562 [0.237626, 0.241477] | 0.671860 [0.667887, 0.675805] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.000002 | [-0.001202, 0.001160] | no difference shown | [-0.001205, 0.001160] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.002448 | [-0.003906, 0.008669] | no difference shown | [-0.003906, 0.008669] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.001155 | [-0.006062, 0.008755] | no difference shown | [-0.006062, 0.008755] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.000525 | [-0.006428, 0.007451] | no difference shown | [-0.006428, 0.007436] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000150 | [-0.000125, 0.000422] | no difference shown | [-0.000125, 0.000422] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000087 | [-0.000295, 0.000455] | no difference shown | [-0.000295, 0.000455] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000140 | [-0.000293, 0.000558] | no difference shown | [-0.000293, 0.000558] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000065 | [-0.000362, 0.000458] | no difference shown | [-0.000362, 0.000458] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000279 | [-0.000295, 0.000846] | no difference shown | [-0.000295, 0.000846] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000199 | [-0.000605, 0.000961] | no difference shown | [-0.000605, 0.000961] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000311 | [-0.000593, 0.001187] | no difference shown | [-0.000593, 0.001187] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000135 | [-0.000743, 0.000966] | no difference shown | [-0.000743, 0.000966] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7798 | 0.427239 | [0.427239, 0.427239] | 0.411644 | [0.400612, 0.422672] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385901, 0.386296] | 0.414414 | [0.376642, 0.452682] | 2000 |
| League | [0.4, 0.5) | 7132 | 0.430896 | [0.430449, 0.431317] | 0.411385 | [0.399885, 0.423196] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1262 |
| Market | [0.2, 0.3) | 129 | 0.253326 | [0.248757, 0.257796] | 0.178295 | [0.113043, 0.247865] | 2000 |
| Market | [0.3, 0.4) | 2010 | 0.371706 | [0.370779, 0.372649] | 0.367662 | [0.345961, 0.389723] | 2000 |
| Market | [0.4, 0.5) | 5595 | 0.435658 | [0.435042, 0.436286] | 0.431814 | [0.418576, 0.444646] | 2000 |
| Market | [0.5, 0.6) | 60 | 0.515528 | [0.514091, 0.517205] | 0.500000 | [0.372873, 0.620797] | 2000 |
| Market | [0.6, 0.7) | 3 | 0.600000 | [0.600000, 0.600000] | 0.666667 | [0.000000, 1.000000] | 1898 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 175 | 0.268434 | [0.264825, 0.272023] | 0.194286 | [0.137135, 0.254441] | 2000 |
| Candidate A | [0.3, 0.4) | 1423 | 0.368393 | [0.367021, 0.369818] | 0.361209 | [0.336857, 0.386203] | 2000 |
| Candidate A | [0.4, 0.5) | 6197 | 0.433936 | [0.433551, 0.434343] | 0.429240 | [0.416895, 0.441314] | 2000 |
| Candidate A | [0.5, 0.6) | 3 | 0.541832 | [0.502883, 0.586615] | 0.666667 | [0.000000, 1.000000] | 1898 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 137 | 0.270022 | [0.266264, 0.273624] | 0.189781 | [0.122133, 0.255319] | 2000 |
| Candidate B | [0.3, 0.4) | 1669 | 0.371669 | [0.370533, 0.372871] | 0.366687 | [0.342278, 0.390392] | 2000 |
| Candidate B | [0.4, 0.5) | 5985 | 0.435607 | [0.435076, 0.436130] | 0.428739 | [0.415689, 0.441615] | 2000 |
| Candidate B | [0.5, 0.6) | 7 | 0.527804 | [0.506230, 0.557652] | 0.857143 | [0.500000, 1.000000] | 1995 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 149 | 0.277937 | [0.275568, 0.280234] | 0.201342 | [0.139236, 0.267982] | 2000 |
| Candidate C | [0.3, 0.4) | 1397 | 0.370420 | [0.369051, 0.371833] | 0.352899 | [0.328022, 0.378694] | 2000 |
| Candidate C | [0.4, 0.5) | 6237 | 0.435750 | [0.435225, 0.436255] | 0.429052 | [0.416345, 0.441537] | 2000 |
| Candidate C | [0.5, 0.6) | 15 | 0.514082 | [0.503763, 0.528542] | 0.733333 | [0.470490, 0.933333] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 158 | 0.269797 | [0.266331, 0.273333] | 0.202532 | [0.143658, 0.264901] | 2000 |
| Candidate D | [0.3, 0.4) | 1676 | 0.371859 | [0.370788, 0.373015] | 0.359785 | [0.336267, 0.383142] | 2000 |
| Candidate D | [0.4, 0.5) | 5930 | 0.435773 | [0.435195, 0.436323] | 0.430860 | [0.418399, 0.443537] | 2000 |
| Candidate D | [0.5, 0.6) | 34 | 0.508857 | [0.503874, 0.515912] | 0.588235 | [0.424981, 0.756114] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2324

7,797 matches. 3,151 half-time draws (40.41%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241343 [0.239775, 0.242836] | 0.675747 [0.672589, 0.678755] |
| League | 0.520117 [0.506456, 0.533027] | 0.240961 [0.239280, 0.242510] | 0.674958 [0.671554, 0.678085] |
| Market | 0.554565 [0.541084, 0.568174] | 0.238605 [0.236474, 0.240617] | 0.670032 [0.665627, 0.674201] |
| Candidate A | 0.553955 [0.540499, 0.567430] | 0.238873 [0.236809, 0.240775] | 0.670570 [0.666362, 0.674484] |
| Candidate B | 0.552476 [0.538859, 0.565663] | 0.238916 [0.236888, 0.240865] | 0.670681 [0.666486, 0.674683] |
| Candidate C | 0.550877 [0.537380, 0.563769] | 0.239053 [0.237117, 0.240921] | 0.670968 [0.666975, 0.674781] |
| Candidate D | 0.553829 [0.540133, 0.567184] | 0.238792 [0.236727, 0.240719] | 0.670436 [0.666159, 0.674406] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000611 | [-0.001902, 0.000646] | no difference shown | [-0.001902, 0.000646] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.002090 | [-0.007922, 0.003621] | no difference shown | [-0.007922, 0.003621] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.003688 | [-0.010700, 0.003238] | no difference shown | [-0.010700, 0.003238] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.000737 | [-0.007267, 0.005916] | no difference shown | [-0.007267, 0.005916] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000269 | [-0.000018, 0.000540] | no difference shown | [-0.000018, 0.000540] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000311 | [-0.000051, 0.000693] | no difference shown | [-0.000051, 0.000693] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000448 | [0.000019, 0.000905] | worse | [0.000019, 0.000905] | worse | 2000 |
| Candidate D | Brier | Market | 0.000187 | [-0.000216, 0.000583] | no difference shown | [-0.000216, 0.000583] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000537 | [-0.000061, 0.001122] | no difference shown | [-0.000061, 0.001122] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000649 | [-0.000110, 0.001446] | no difference shown | [-0.000110, 0.001446] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000936 | [0.000006, 0.001879] | worse | [0.000006, 0.001879] | worse | 2000 |
| Candidate D | Log loss | Market | 0.000404 | [-0.000446, 0.001240] | no difference shown | [-0.000446, 0.001240] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7797 | 0.427239 | [0.427239, 0.427239] | 0.404130 | [0.393356, 0.414390] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385898, 0.386309] | 0.381381 | [0.345291, 0.417146] | 2000 |
| League | [0.4, 0.5) | 7131 | 0.430594 | [0.430166, 0.431024] | 0.406254 | [0.395349, 0.417122] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1265 |
| Market | [0.1, 0.2) | 4 | 0.117647 | [0.117647, 0.117647] | 0.250000 | [0.000000, 1.000000] | 1957 |
| Market | [0.2, 0.3) | 147 | 0.254569 | [0.250083, 0.258558] | 0.292517 | [0.222973, 0.366018] | 2000 |
| Market | [0.3, 0.4) | 2469 | 0.371871 | [0.371011, 0.372742] | 0.357230 | [0.338413, 0.375660] | 2000 |
| Market | [0.4, 0.5) | 5118 | 0.431865 | [0.431222, 0.432524] | 0.427902 | [0.414159, 0.441009] | 2000 |
| Market | [0.5, 0.6) | 53 | 0.517032 | [0.514930, 0.519343] | 0.622642 | [0.489362, 0.756098] | 2000 |
| Market | [0.6, 0.7) | 5 | 0.600000 | [0.600000, 0.600000] | 0.400000 | [0.000000, 1.000000] | 1992 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 4 | 0.185789 | [0.175759, 0.189920] | 0.250000 | [0.000000, 1.000000] | 1954 |
| Candidate A | [0.2, 0.3) | 211 | 0.269310 | [0.265911, 0.272647] | 0.284360 | [0.227047, 0.345976] | 2000 |
| Candidate A | [0.3, 0.4) | 1771 | 0.369218 | [0.367976, 0.370416] | 0.355167 | [0.333139, 0.377688] | 2000 |
| Candidate A | [0.4, 0.5) | 5807 | 0.431156 | [0.430755, 0.431550] | 0.423627 | [0.411034, 0.435894] | 2000 |
| Candidate A | [0.5, 0.6) | 4 | 0.523929 | [0.500157, 0.569999] | 0.250000 | [0.000000, 1.000000] | 1972 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 4 | 0.191749 | [0.186572, 0.196257] | 0.250000 | [0.000000, 1.000000] | 1954 |
| Candidate B | [0.2, 0.3) | 165 | 0.270333 | [0.266770, 0.274010] | 0.303030 | [0.235294, 0.374233] | 2000 |
| Candidate B | [0.3, 0.4) | 1992 | 0.370537 | [0.369406, 0.371669] | 0.350402 | [0.329255, 0.371400] | 2000 |
| Candidate B | [0.4, 0.5) | 5629 | 0.433455 | [0.432896, 0.434017] | 0.426186 | [0.413293, 0.439138] | 2000 |
| Candidate B | [0.5, 0.6) | 7 | 0.519094 | [0.505514, 0.539210] | 0.428571 | [0.000000, 0.833333] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 172 | 0.276559 | [0.273939, 0.279172] | 0.296512 | [0.230366, 0.365623] | 2000 |
| Candidate C | [0.3, 0.4) | 1636 | 0.369381 | [0.368049, 0.370630] | 0.349633 | [0.326708, 0.372733] | 2000 |
| Candidate C | [0.4, 0.5) | 5981 | 0.433554 | [0.433009, 0.434079] | 0.422170 | [0.409862, 0.434339] | 2000 |
| Candidate C | [0.5, 0.6) | 8 | 0.518821 | [0.507777, 0.534444] | 0.375000 | [0.000000, 0.750000] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 3 | 0.194313 | [0.189489, 0.197490] | 0.333333 | [0.000000, 1.000000] | 1897 |
| Candidate D | [0.2, 0.3) | 181 | 0.271278 | [0.267906, 0.274724] | 0.298343 | [0.233515, 0.366284] | 2000 |
| Candidate D | [0.3, 0.4) | 2010 | 0.371716 | [0.370611, 0.372781] | 0.352239 | [0.331681, 0.373703] | 2000 |
| Candidate D | [0.4, 0.5) | 5582 | 0.434229 | [0.433636, 0.434819] | 0.425654 | [0.412678, 0.438534] | 2000 |
| Candidate D | [0.5, 0.6) | 21 | 0.508934 | [0.504602, 0.515581] | 0.571429 | [0.357143, 0.789474] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2425

7,678 matches. 3,129 half-time draws (40.75%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241837 [0.240208, 0.243411] | 0.676743 [0.673460, 0.679912] |
| League | 0.517197 [0.504066, 0.530460] | 0.241767 [0.240052, 0.243410] | 0.676591 [0.673125, 0.679903] |
| Market | 0.556085 [0.543257, 0.568761] | 0.239040 [0.237003, 0.241142] | 0.670778 [0.666589, 0.675114] |
| Candidate A | 0.556374 [0.543445, 0.569234] | 0.239134 [0.237189, 0.241156] | 0.671009 [0.667043, 0.675147] |
| Candidate B | 0.552065 [0.539131, 0.564595] | 0.239358 [0.237361, 0.241376] | 0.671479 [0.667389, 0.675667] |
| Candidate C | 0.548893 [0.536003, 0.561339] | 0.239647 [0.237727, 0.241575] | 0.672100 [0.668188, 0.676096] |
| Candidate D | 0.551409 [0.538571, 0.564001] | 0.239293 [0.237305, 0.241285] | 0.671334 [0.667238, 0.675406] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.000289 | [-0.001122, 0.001624] | no difference shown | [-0.001122, 0.001624] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.004020 | [-0.010238, 0.002171] | no difference shown | [-0.010238, 0.002171] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.007192 | [-0.014558, 0.000111] | no difference shown | [-0.014558, 0.000111] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.004676 | [-0.011572, 0.002401] | no difference shown | [-0.011572, 0.002401] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000094 | [-0.000190, 0.000386] | no difference shown | [-0.000190, 0.000386] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000318 | [-0.000063, 0.000717] | no difference shown | [-0.000063, 0.000717] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000606 | [0.000156, 0.001052] | worse | [0.000156, 0.001052] | worse | 2000 |
| Candidate D | Brier | Market | 0.000253 | [-0.000178, 0.000688] | no difference shown | [-0.000178, 0.000688] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000231 | [-0.000363, 0.000858] | no difference shown | [-0.000363, 0.000858] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000702 | [-0.000110, 0.001546] | no difference shown | [-0.000110, 0.001546] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001322 | [0.000377, 0.002255] | worse | [0.000377, 0.002255] | worse | 2000 |
| Candidate D | Log loss | Market | 0.000556 | [-0.000344, 0.001465] | no difference shown | [-0.000344, 0.001465] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7678 | 0.427239 | [0.427239, 0.427239] | 0.407528 | [0.396327, 0.418338] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385897, 0.386317] | 0.402402 | [0.365187, 0.440681] | 2000 |
| League | [0.4, 0.5) | 7012 | 0.430236 | [0.429806, 0.430677] | 0.408015 | [0.396424, 0.419002] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 143 | 0.256640 | [0.252336, 0.260698] | 0.188811 | [0.127812, 0.256579] | 2000 |
| Market | [0.3, 0.4) | 2279 | 0.372569 | [0.371668, 0.373499] | 0.355858 | [0.336608, 0.375439] | 2000 |
| Market | [0.4, 0.5) | 5179 | 0.433203 | [0.432553, 0.433844] | 0.435026 | [0.421366, 0.448175] | 2000 |
| Market | [0.5, 0.6) | 75 | 0.519319 | [0.517165, 0.521421] | 0.493333 | [0.387500, 0.607608] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1272 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 1 | 0.175776 | [0.175776, 0.175776] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Candidate A | [0.2, 0.3) | 191 | 0.270678 | [0.267576, 0.273687] | 0.219895 | [0.163260, 0.279073] | 2000 |
| Candidate A | [0.3, 0.4) | 1555 | 0.368717 | [0.367385, 0.370035] | 0.344051 | [0.321324, 0.368167] | 2000 |
| Candidate A | [0.4, 0.5) | 5930 | 0.432151 | [0.431713, 0.432580] | 0.430185 | [0.416651, 0.442221] | 2000 |
| Candidate A | [0.5, 0.6) | 1 | 0.506016 | [0.506016, 0.506016] | 1.000000 | [1.000000, 1.000000] | 1272 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 1 | 0.186588 | [0.186588, 0.186588] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Candidate B | [0.2, 0.3) | 150 | 0.273693 | [0.270287, 0.276835] | 0.206667 | [0.145447, 0.272727] | 2000 |
| Candidate B | [0.3, 0.4) | 1867 | 0.373121 | [0.371955, 0.374223] | 0.353508 | [0.331386, 0.376152] | 2000 |
| Candidate B | [0.4, 0.5) | 5641 | 0.433694 | [0.433102, 0.434227] | 0.430243 | [0.416784, 0.442870] | 2000 |
| Candidate B | [0.5, 0.6) | 19 | 0.506064 | [0.504282, 0.508350] | 0.578947 | [0.357143, 0.800000] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 141 | 0.278689 | [0.276154, 0.281134] | 0.212766 | [0.146892, 0.280586] | 2000 |
| Candidate C | [0.3, 0.4) | 1523 | 0.371566 | [0.370244, 0.372888] | 0.351280 | [0.326666, 0.374527] | 2000 |
| Candidate C | [0.4, 0.5) | 5995 | 0.433709 | [0.433132, 0.434243] | 0.426022 | [0.412884, 0.437889] | 2000 |
| Candidate C | [0.5, 0.6) | 19 | 0.506102 | [0.503648, 0.509166] | 0.526316 | [0.300000, 0.750000] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 1 | 0.187954 | [0.187954, 0.187954] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Candidate D | [0.2, 0.3) | 150 | 0.270207 | [0.266547, 0.273531] | 0.193333 | [0.134748, 0.257679] | 2000 |
| Candidate D | [0.3, 0.4) | 1851 | 0.372299 | [0.371220, 0.373410] | 0.352782 | [0.330572, 0.374459] | 2000 |
| Candidate D | [0.4, 0.5) | 5641 | 0.434359 | [0.433754, 0.434935] | 0.430597 | [0.417296, 0.443263] | 2000 |
| Candidate D | [0.5, 0.6) | 35 | 0.506633 | [0.504917, 0.508560] | 0.514286 | [0.344801, 0.676494] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2526

5,250 matches. 2,126 half-time draws (40.50%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241463 [0.239577, 0.243403] | 0.675988 [0.672190, 0.679897] |
| League | 0.532156 [0.516005, 0.547352] | 0.240839 [0.238790, 0.242925] | 0.674695 [0.670559, 0.678917] |
| Market | 0.556310 [0.540651, 0.571867] | 0.238822 [0.236370, 0.241296] | 0.670493 [0.665444, 0.675629] |
| Candidate A | 0.556954 [0.541101, 0.572570] | 0.239190 [0.236790, 0.241611] | 0.671260 [0.666421, 0.676269] |
| Candidate B | 0.557586 [0.540661, 0.573807] | 0.238985 [0.236574, 0.241434] | 0.670823 [0.665920, 0.675837] |
| Candidate C | 0.556926 [0.540391, 0.573386] | 0.239170 [0.236863, 0.241544] | 0.671218 [0.666491, 0.676015] |
| Candidate D | 0.560339 [0.543634, 0.576055] | 0.238750 [0.236375, 0.241189] | 0.670336 [0.665534, 0.675361] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.000644 | [-0.001168, 0.002498] | no difference shown | [-0.001242, 0.002485] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.001275 | [-0.006528, 0.009123] | no difference shown | [-0.006528, 0.008969] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.000616 | [-0.008557, 0.009774] | no difference shown | [-0.008557, 0.009587] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.004029 | [-0.004814, 0.012636] | no difference shown | [-0.004848, 0.012407] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000369 | [0.000050, 0.000714] | worse | [0.000050, 0.000714] | worse | 2000 |
| Candidate B | Brier | Market | 0.000163 | [-0.000302, 0.000631] | no difference shown | [-0.000302, 0.000631] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000348 | [-0.000171, 0.000857] | no difference shown | [-0.000171, 0.000857] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000071 | [-0.000580, 0.000457] | no difference shown | [-0.000580, 0.000457] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000766 | [0.000092, 0.001488] | worse | [0.000092, 0.001488] | worse | 2000 |
| Candidate B | Log loss | Market | 0.000329 | [-0.000652, 0.001302] | no difference shown | [-0.000652, 0.001302] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000725 | [-0.000365, 0.001807] | no difference shown | [-0.000365, 0.001807] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000158 | [-0.001225, 0.000940] | no difference shown | [-0.001225, 0.000940] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 5250 | 0.427239 | [0.427239, 0.427239] | 0.404952 | [0.391995, 0.418286] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 463 | 0.386157 | [0.385920, 0.386404] | 0.343413 | [0.301052, 0.388028] | 2000 |
| League | [0.4, 0.5) | 4787 | 0.429966 | [0.429435, 0.430493] | 0.410905 | [0.396978, 0.424609] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1230 |
| Market | [0.2, 0.3) | 80 | 0.253920 | [0.248347, 0.259509] | 0.300000 | [0.204806, 0.404762] | 2000 |
| Market | [0.3, 0.4) | 1549 | 0.374709 | [0.373658, 0.375734] | 0.352485 | [0.328248, 0.376569] | 2000 |
| Market | [0.4, 0.5) | 3580 | 0.432180 | [0.431421, 0.432938] | 0.427933 | [0.413130, 0.443617] | 2000 |
| Market | [0.5, 0.6) | 39 | 0.515537 | [0.513855, 0.517543] | 0.589744 | [0.435870, 0.750000] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1289 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 99 | 0.267891 | [0.263024, 0.272459] | 0.292929 | [0.208780, 0.388917] | 2000 |
| Candidate A | [0.3, 0.4) | 1019 | 0.370112 | [0.368485, 0.371700] | 0.352306 | [0.323092, 0.382962] | 2000 |
| Candidate A | [0.4, 0.5) | 4131 | 0.431112 | [0.430622, 0.431605] | 0.420479 | [0.405715, 0.435331] | 2000 |
| Candidate A | [0.5, 0.6) | 1 | 0.503281 | [0.503281, 0.503281] | 1.000000 | [1.000000, 1.000000] | 1289 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 78 | 0.272993 | [0.267903, 0.278029] | 0.294872 | [0.197799, 0.397059] | 2000 |
| Candidate B | [0.3, 0.4) | 1239 | 0.373725 | [0.372413, 0.374982] | 0.343826 | [0.318251, 0.370584] | 2000 |
| Candidate B | [0.4, 0.5) | 3932 | 0.432855 | [0.432232, 0.433524] | 0.426501 | [0.411419, 0.441760] | 2000 |
| Candidate B | [0.5, 0.6) | 1 | 0.504573 | [0.504573, 0.504573] | 0.000000 | [0.000000, 0.000000] | 1238 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 68 | 0.277665 | [0.274080, 0.281277] | 0.323529 | [0.216195, 0.435506] | 2000 |
| Candidate C | [0.3, 0.4) | 1060 | 0.373052 | [0.371461, 0.374580] | 0.340566 | [0.312436, 0.369839] | 2000 |
| Candidate C | [0.4, 0.5) | 4118 | 0.433380 | [0.432756, 0.434003] | 0.422778 | [0.407480, 0.437036] | 2000 |
| Candidate C | [0.5, 0.6) | 4 | 0.506888 | [0.502557, 0.512383] | 0.500000 | [0.000000, 1.000000] | 1964 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 96 | 0.271659 | [0.267191, 0.276021] | 0.291667 | [0.206879, 0.385542] | 2000 |
| Candidate D | [0.3, 0.4) | 1239 | 0.373669 | [0.372349, 0.374956] | 0.351090 | [0.325442, 0.377272] | 2000 |
| Candidate D | [0.4, 0.5) | 3909 | 0.433722 | [0.433105, 0.434436] | 0.424917 | [0.409477, 0.440499] | 2000 |
| Candidate D | [0.5, 0.6) | 6 | 0.502726 | [0.501672, 0.503969] | 0.333333 | [0.000000, 0.833333] | 1998 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League B1

1,135 matches. 436 half-time draws (38.41%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238434 [0.234203, 0.242665] | 0.669888 [0.661366, 0.678411] |
| League | 0.500000 [0.500000, 0.500000] | 0.238005 [0.233465, 0.242544] | 0.669009 [0.659854, 0.678164] |
| Market | 0.558532 [0.521912, 0.592072] | 0.234988 [0.229143, 0.240987] | 0.662753 [0.650861, 0.675002] |
| Candidate A | 0.558097 [0.521466, 0.592731] | 0.235342 [0.229845, 0.240900] | 0.663450 [0.652253, 0.674940] |
| Candidate B | 0.558101 [0.521473, 0.592728] | 0.235502 [0.230113, 0.240889] | 0.663789 [0.652864, 0.674754] |
| Candidate C | 0.554657 [0.518746, 0.589263] | 0.235934 [0.230811, 0.241055] | 0.664688 [0.654254, 0.675146] |
| Candidate D | 0.538558 [0.503247, 0.572922] | 0.235993 [0.230472, 0.241574] | 0.664800 [0.653542, 0.676174] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000435 | [-0.005788, 0.005132] | no difference shown | [-0.005824, 0.005132] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000431 | [-0.005773, 0.005132] | no difference shown | [-0.005813, 0.005132] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.003875 | [-0.012468, 0.004650] | no difference shown | [-0.012468, 0.004650] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.019974 | [-0.037273, -0.001831] | worse | [-0.037273, -0.001831] | worse | 2000 |
| Candidate A | Brier | Market | 0.000354 | [-0.000305, 0.000958] | no difference shown | [-0.000295, 0.000963] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000514 | [-0.000187, 0.001163] | no difference shown | [-0.000179, 0.001163] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000946 | [-0.000061, 0.001886] | no difference shown | [-0.000043, 0.001886] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.001005 | [0.000095, 0.001870] | worse | [0.000095, 0.001870] | worse | 2000 |
| Candidate A | Log loss | Market | 0.000697 | [-0.000671, 0.001967] | no difference shown | [-0.000663, 0.001973] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001036 | [-0.000446, 0.002400] | no difference shown | [-0.000433, 0.002400] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001935 | [-0.000157, 0.003885] | no difference shown | [-0.000141, 0.003885] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.002046 | [0.000135, 0.003870] | worse | [0.000152, 0.003870] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1135 | 0.427239 | [0.427239, 0.427239] | 0.384141 | [0.355066, 0.413216] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1135 | 0.421929 | [0.421929, 0.421929] | 0.384141 | [0.355066, 0.413216] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 8 | 0.263419 | [0.240602, 0.280821] | 0.375000 | [0.000000, 0.750000] | 1996 |
| Market | [0.3, 0.4) | 461 | 0.374675 | [0.372931, 0.376468] | 0.351410 | [0.309041, 0.395977] | 2000 |
| Market | [0.4, 0.5) | 666 | 0.421010 | [0.419923, 0.422043] | 0.406907 | [0.369880, 0.444130] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 10 | 0.274240 | [0.260003, 0.286506] | 0.300000 | [0.000000, 0.625000] | 2000 |
| Candidate A | [0.3, 0.4) | 326 | 0.371581 | [0.369089, 0.374222] | 0.343558 | [0.291404, 0.400015] | 2000 |
| Candidate A | [0.4, 0.5) | 799 | 0.424603 | [0.423760, 0.425401] | 0.401752 | [0.367372, 0.434566] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 5 | 0.272304 | [0.259020, 0.286533] | 0.400000 | [0.000000, 1.000000] | 1986 |
| Candidate B | [0.3, 0.4) | 315 | 0.374241 | [0.371828, 0.376804] | 0.342857 | [0.290964, 0.400652] | 2000 |
| Candidate B | [0.4, 0.5) | 815 | 0.423811 | [0.423058, 0.424548] | 0.400000 | [0.366449, 0.432874] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 5 | 0.279546 | [0.269627, 0.289857] | 0.400000 | [0.000000, 1.000000] | 1986 |
| Candidate C | [0.3, 0.4) | 203 | 0.368425 | [0.365110, 0.371581] | 0.300493 | [0.237374, 0.364468] | 2000 |
| Candidate C | [0.4, 0.5) | 927 | 0.424459 | [0.423739, 0.425199] | 0.402373 | [0.370881, 0.434268] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 11 | 0.284513 | [0.274871, 0.292970] | 0.272727 | [0.000000, 0.571429] | 2000 |
| Candidate D | [0.3, 0.4) | 332 | 0.372441 | [0.370098, 0.374762] | 0.346386 | [0.295851, 0.397477] | 2000 |
| Candidate D | [0.4, 0.5) | 792 | 0.423683 | [0.422731, 0.424632] | 0.401515 | [0.366572, 0.436552] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League D1

1,146 matches. 411 half-time draws (35.86%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.234723 [0.231041, 0.238663] | 0.662413 [0.654995, 0.670348] |
| League | 0.500000 [0.500000, 0.500000] | 0.232380 [0.227686, 0.237402] | 0.657596 [0.648098, 0.667758] |
| Market | 0.562534 [0.527559, 0.596716] | 0.228256 [0.221926, 0.234684] | 0.648559 [0.635103, 0.661986] |
| Candidate A | 0.559389 [0.524213, 0.594123] | 0.228647 [0.222596, 0.234760] | 0.649514 [0.636880, 0.662214] |
| Candidate B | 0.559384 [0.524228, 0.594121] | 0.228128 [0.221653, 0.234772] | 0.648426 [0.634883, 0.662287] |
| Candidate C | 0.561858 [0.525319, 0.596229] | 0.228521 [0.222400, 0.234896] | 0.649316 [0.636847, 0.662309] |
| Candidate D | 0.569979 [0.535207, 0.603858] | 0.227782 [0.221413, 0.234362] | 0.647709 [0.634384, 0.661321] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.003145 | [-0.007067, 0.000853] | no difference shown | [-0.007067, 0.000853] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.003150 | [-0.007094, 0.000828] | no difference shown | [-0.007094, 0.000828] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.000675 | [-0.008006, 0.006761] | no difference shown | [-0.008006, 0.006761] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.007445 | [-0.002989, 0.018423] | no difference shown | [-0.002989, 0.018423] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000391 | [-0.000282, 0.001038] | no difference shown | [-0.000282, 0.001045] | no difference shown | 2000 |
| Candidate B | Brier | Market | -0.000128 | [-0.000763, 0.000455] | no difference shown | [-0.000763, 0.000455] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000265 | [-0.000559, 0.000982] | no difference shown | [-0.000549, 0.000982] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000474 | [-0.001257, 0.000246] | no difference shown | [-0.001257, 0.000248] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000955 | [-0.000551, 0.002499] | no difference shown | [-0.000551, 0.002508] | no difference shown | 2000 |
| Candidate B | Log loss | Market | -0.000133 | [-0.001604, 0.001241] | no difference shown | [-0.001604, 0.001244] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000757 | [-0.001217, 0.002503] | no difference shown | [-0.001212, 0.002503] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000850 | [-0.002668, 0.000789] | no difference shown | [-0.002668, 0.000800] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1146 | 0.427239 | [0.427239, 0.427239] | 0.358639 | [0.333333, 0.385711] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1146 | 0.407252 | [0.407252, 0.407252] | 0.358639 | [0.333333, 0.385711] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 54 | 0.245369 | [0.238468, 0.252700] | 0.240741 | [0.133302, 0.361702] | 2000 |
| Market | [0.3, 0.4) | 575 | 0.369129 | [0.367256, 0.370942] | 0.323478 | [0.287410, 0.364651] | 2000 |
| Market | [0.4, 0.5) | 514 | 0.419915 | [0.418818, 0.421171] | 0.410506 | [0.368816, 0.451057] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.510629 | [0.510629, 0.510629] | 1.000000 | [1.000000, 1.000000] | 1301 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 2 | 0.175768 | [0.175759, 0.175776] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Candidate A | [0.2, 0.3) | 72 | 0.264023 | [0.258102, 0.270172] | 0.236111 | [0.140330, 0.339314] | 2000 |
| Candidate A | [0.3, 0.4) | 426 | 0.367093 | [0.364434, 0.369642] | 0.333333 | [0.289716, 0.378380] | 2000 |
| Candidate A | [0.4, 0.5) | 646 | 0.422938 | [0.422028, 0.423881] | 0.390093 | [0.353750, 0.427191] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 2 | 0.186580 | [0.186572, 0.186588] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Candidate B | [0.2, 0.3) | 72 | 0.267560 | [0.262195, 0.273136] | 0.236111 | [0.140330, 0.339314] | 2000 |
| Candidate B | [0.3, 0.4) | 584 | 0.369644 | [0.367427, 0.371761] | 0.333904 | [0.297835, 0.374139] | 2000 |
| Candidate B | [0.4, 0.5) | 488 | 0.413565 | [0.412825, 0.414366] | 0.407787 | [0.363636, 0.449915] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 68 | 0.273911 | [0.269896, 0.278115] | 0.294118 | [0.186661, 0.408451] | 2000 |
| Candidate C | [0.3, 0.4) | 485 | 0.371411 | [0.368883, 0.373747] | 0.319588 | [0.279730, 0.362693] | 2000 |
| Candidate C | [0.4, 0.5) | 593 | 0.413306 | [0.412607, 0.414037] | 0.397976 | [0.358970, 0.436428] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 2 | 0.188722 | [0.187954, 0.189489] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Candidate D | [0.2, 0.3) | 71 | 0.263856 | [0.258160, 0.269679] | 0.197183 | [0.108426, 0.294118] | 2000 |
| Candidate D | [0.3, 0.4) | 558 | 0.367174 | [0.364901, 0.369276] | 0.331541 | [0.295245, 0.372855] | 2000 |
| Candidate D | [0.4, 0.5) | 515 | 0.414978 | [0.414110, 0.415840] | 0.411650 | [0.370288, 0.451877] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League D2

1,147 matches. 449 half-time draws (39.15%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239499 [0.235312, 0.243939] | 0.672032 [0.663599, 0.680977] |
| League | 0.500000 [0.500000, 0.500000] | 0.239747 [0.235751, 0.243985] | 0.672539 [0.664495, 0.681071] |
| Market | 0.521804 [0.489645, 0.555173] | 0.237722 [0.232294, 0.243759] | 0.668354 [0.657296, 0.680665] |
| Candidate A | 0.530890 [0.498750, 0.564252] | 0.237885 [0.232959, 0.243370] | 0.668697 [0.658679, 0.679757] |
| Candidate B | 0.530920 [0.498781, 0.564296] | 0.238019 [0.233204, 0.243356] | 0.668977 [0.659203, 0.679758] |
| Candidate C | 0.528822 [0.496141, 0.561550] | 0.238333 [0.233738, 0.243274] | 0.669630 [0.660319, 0.679595] |
| Candidate D | 0.532192 [0.498712, 0.566451] | 0.237811 [0.232654, 0.243376] | 0.668537 [0.658085, 0.679782] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.009086 | [0.002820, 0.015649] | better | [-0.001524, 0.015506] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.009116 | [0.002844, 0.015656] | better | [-0.001495, 0.015511] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.007018 | [-0.004361, 0.018027] | no difference shown | [-0.007115, 0.017527] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.010388 | [-0.006560, 0.027904] | no difference shown | [-0.008288, 0.026813] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000163 | [-0.000468, 0.000734] | no difference shown | [-0.000432, 0.000735] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000297 | [-0.000443, 0.000987] | no difference shown | [-0.000379, 0.000987] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000611 | [-0.000433, 0.001563] | no difference shown | [-0.000338, 0.001563] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000088 | [-0.000551, 0.000754] | no difference shown | [-0.000535, 0.000757] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000342 | [-0.000958, 0.001534] | no difference shown | [-0.000895, 0.001540] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000622 | [-0.000910, 0.002078] | no difference shown | [-0.000790, 0.002078] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001275 | [-0.000892, 0.003264] | no difference shown | [-0.000712, 0.003264] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000182 | [-0.001156, 0.001578] | no difference shown | [-0.001109, 0.001582] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1147 | 0.427239 | [0.427239, 0.427239] | 0.391456 | [0.362685, 0.421970] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1147 | 0.430556 | [0.430556, 0.430556] | 0.391456 | [0.362685, 0.421970] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 2 | 0.271137 | [0.271137, 0.271137] | 0.500000 | [0.000000, 1.000000] | 1715 |
| Market | [0.3, 0.4) | 413 | 0.383070 | [0.381484, 0.384629] | 0.372881 | [0.326237, 0.420802] | 2000 |
| Market | [0.4, 0.5) | 732 | 0.417238 | [0.416385, 0.418123] | 0.401639 | [0.365483, 0.438801] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 2 | 0.277502 | [0.272582, 0.282423] | 0.500000 | [0.000000, 1.000000] | 1715 |
| Candidate A | [0.3, 0.4) | 234 | 0.382728 | [0.380307, 0.385083] | 0.341880 | [0.280484, 0.403165] | 2000 |
| Candidate A | [0.4, 0.5) | 911 | 0.421299 | [0.420608, 0.422015] | 0.403952 | [0.371143, 0.437235] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 2 | 0.292096 | [0.287551, 0.296641] | 0.500000 | [0.000000, 1.000000] | 1715 |
| Candidate B | [0.3, 0.4) | 164 | 0.381854 | [0.379087, 0.384411] | 0.341463 | [0.270111, 0.411402] | 2000 |
| Candidate B | [0.4, 0.5) | 981 | 0.421020 | [0.420385, 0.421714] | 0.399592 | [0.368898, 0.432628] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 1 | 0.299612 | [0.299612, 0.299612] | 1.000000 | [1.000000, 1.000000] | 1217 |
| Candidate C | [0.3, 0.4) | 84 | 0.378834 | [0.374243, 0.383151] | 0.273810 | [0.177778, 0.372369] | 2000 |
| Candidate C | [0.4, 0.5) | 1062 | 0.422865 | [0.422268, 0.423528] | 0.400188 | [0.369747, 0.431501] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 295 | 0.384066 | [0.382135, 0.385939] | 0.369492 | [0.314283, 0.424463] | 2000 |
| Candidate D | [0.4, 0.5) | 852 | 0.419399 | [0.418638, 0.420156] | 0.399061 | [0.366665, 0.433876] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E0

1,453 matches. 547 half-time draws (37.65%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.237317 [0.233711, 0.241022] | 0.667637 [0.660375, 0.675102] |
| League | 0.500000 [0.500000, 0.500000] | 0.236521 [0.232491, 0.240662] | 0.666006 [0.657875, 0.674364] |
| Market | 0.557766 [0.527054, 0.587291] | 0.232737 [0.226781, 0.238511] | 0.657874 [0.645563, 0.669801] |
| Candidate A | 0.556518 [0.525582, 0.586705] | 0.232876 [0.226978, 0.238463] | 0.658165 [0.646124, 0.669755] |
| Candidate B | 0.556508 [0.525577, 0.586698] | 0.232953 [0.227229, 0.238425] | 0.658358 [0.646609, 0.669601] |
| Candidate C | 0.554347 [0.523360, 0.583675] | 0.233468 [0.228001, 0.238655] | 0.659464 [0.648225, 0.670155] |
| Candidate D | 0.556709 [0.526040, 0.586694] | 0.232620 [0.226841, 0.238054] | 0.657635 [0.645720, 0.668783] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.001248 | [-0.004474, 0.002028] | no difference shown | [-0.004474, 0.002028] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.001258 | [-0.004485, 0.002020] | no difference shown | [-0.004485, 0.002020] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.003419 | [-0.008841, 0.002173] | no difference shown | [-0.008841, 0.002173] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.001057 | [-0.011998, 0.009581] | no difference shown | [-0.011998, 0.009581] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000138 | [-0.000433, 0.000729] | no difference shown | [-0.000433, 0.000729] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000216 | [-0.000364, 0.000831] | no difference shown | [-0.000360, 0.000831] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000731 | [-0.000129, 0.001640] | no difference shown | [-0.000128, 0.001640] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000117 | [-0.000880, 0.000700] | no difference shown | [-0.000876, 0.000700] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000291 | [-0.000961, 0.001581] | no difference shown | [-0.000961, 0.001581] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000484 | [-0.000760, 0.001813] | no difference shown | [-0.000755, 0.001813] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001590 | [-0.000276, 0.003550] | no difference shown | [-0.000274, 0.003550] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000238 | [-0.001882, 0.001493] | no difference shown | [-0.001882, 0.001493] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1453 | 0.427239 | [0.427239, 0.427239] | 0.376462 | [0.351686, 0.401927] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1453 | 0.418677 | [0.418677, 0.418677] | 0.376462 | [0.351686, 0.401927] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 56 | 0.252575 | [0.245012, 0.259533] | 0.267857 | [0.155172, 0.387113] | 2000 |
| Market | [0.3, 0.4) | 726 | 0.367698 | [0.366035, 0.369341] | 0.347107 | [0.312496, 0.380890] | 2000 |
| Market | [0.4, 0.5) | 671 | 0.424286 | [0.422971, 0.425659] | 0.417288 | [0.379569, 0.454681] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 78 | 0.267018 | [0.260782, 0.272796] | 0.243590 | [0.150685, 0.342114] | 2000 |
| Candidate A | [0.3, 0.4) | 561 | 0.366451 | [0.364166, 0.368576] | 0.342246 | [0.304570, 0.380076] | 2000 |
| Candidate A | [0.4, 0.5) | 814 | 0.425343 | [0.424414, 0.426237] | 0.412776 | [0.379060, 0.446121] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 56 | 0.270659 | [0.264528, 0.276443] | 0.267857 | [0.155172, 0.387113] | 2000 |
| Candidate B | [0.3, 0.4) | 548 | 0.366266 | [0.363973, 0.368447] | 0.335766 | [0.296427, 0.374089] | 2000 |
| Candidate B | [0.4, 0.5) | 849 | 0.422739 | [0.421865, 0.423615] | 0.409894 | [0.375732, 0.442509] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 59 | 0.281928 | [0.278195, 0.285491] | 0.237288 | [0.133241, 0.350000] | 2000 |
| Candidate C | [0.3, 0.4) | 392 | 0.362630 | [0.359820, 0.365272] | 0.352041 | [0.303189, 0.400480] | 2000 |
| Candidate C | [0.4, 0.5) | 1002 | 0.423605 | [0.422819, 0.424384] | 0.394212 | [0.363809, 0.425061] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 58 | 0.272401 | [0.266964, 0.277516] | 0.275862 | [0.163265, 0.400000] | 2000 |
| Candidate D | [0.3, 0.4) | 585 | 0.366054 | [0.364022, 0.368140] | 0.347009 | [0.308344, 0.384486] | 2000 |
| Candidate D | [0.4, 0.5) | 810 | 0.424697 | [0.423676, 0.425721] | 0.404938 | [0.371143, 0.439325] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E1

2,074 matches. 880 half-time draws (42.43%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.244278 [0.241261, 0.247295] | 0.681660 [0.675583, 0.687737] |
| League | 0.500000 [0.500000, 0.500000] | 0.244273 [0.241208, 0.247338] | 0.681649 [0.675474, 0.687823] |
| Market | 0.536571 [0.511179, 0.561723] | 0.242938 [0.239625, 0.246377] | 0.678853 [0.672116, 0.685878] |
| Candidate A | 0.535786 [0.510580, 0.560591] | 0.242893 [0.239742, 0.246185] | 0.678744 [0.672382, 0.685427] |
| Candidate B | 0.535784 [0.510604, 0.560594] | 0.242984 [0.239649, 0.246401] | 0.678939 [0.672235, 0.685885] |
| Candidate C | 0.532585 [0.508059, 0.558274] | 0.243068 [0.239789, 0.246480] | 0.679105 [0.672466, 0.685984] |
| Candidate D | 0.527740 [0.502546, 0.553956] | 0.243258 [0.239865, 0.246636] | 0.679512 [0.672665, 0.686351] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000785 | [-0.003794, 0.002112] | no difference shown | [-0.003794, 0.002112] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000788 | [-0.003806, 0.002103] | no difference shown | [-0.003806, 0.002103] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.003986 | [-0.010687, 0.002503] | no difference shown | [-0.010687, 0.002503] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.008831 | [-0.018502, 0.000821] | no difference shown | [-0.018502, 0.000821] | no difference shown | 2000 |
| Candidate A | Brier | Market | -0.000046 | [-0.000521, 0.000425] | no difference shown | [-0.000504, 0.000426] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000046 | [-0.000484, 0.000563] | no difference shown | [-0.000450, 0.000563] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000130 | [-0.000478, 0.000736] | no difference shown | [-0.000433, 0.000736] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000320 | [-0.000306, 0.000938] | no difference shown | [-0.000256, 0.000938] | no difference shown | 2000 |
| Candidate A | Log loss | Market | -0.000109 | [-0.001084, 0.000855] | no difference shown | [-0.001051, 0.000858] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000087 | [-0.000999, 0.001138] | no difference shown | [-0.000948, 0.001142] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000252 | [-0.000994, 0.001477] | no difference shown | [-0.000917, 0.001477] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000659 | [-0.000616, 0.001919] | no difference shown | [-0.000532, 0.001919] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2074 | 0.427239 | [0.427239, 0.427239] | 0.424301 | [0.403568, 0.445034] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2074 | 0.426091 | [0.426091, 0.426091] | 0.424301 | [0.403568, 0.445034] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 6 | 0.263826 | [0.249205, 0.271137] | 0.166667 | [0.000000, 0.500000] | 1993 |
| Market | [0.3, 0.4) | 419 | 0.377457 | [0.375597, 0.379244] | 0.374702 | [0.328764, 0.418321] | 2000 |
| Market | [0.4, 0.5) | 1648 | 0.433280 | [0.432251, 0.434304] | 0.437500 | [0.414206, 0.461026] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1267 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 7 | 0.273980 | [0.262422, 0.282943] | 0.142857 | [0.000000, 0.500000] | 1999 |
| Candidate A | [0.3, 0.4) | 285 | 0.376086 | [0.373332, 0.378812] | 0.354386 | [0.299001, 0.409099] | 2000 |
| Candidate A | [0.4, 0.5) | 1782 | 0.433241 | [0.432588, 0.433900] | 0.436588 | [0.414443, 0.459566] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 6 | 0.281766 | [0.271537, 0.289105] | 0.166667 | [0.000000, 0.500000] | 1993 |
| Candidate B | [0.3, 0.4) | 302 | 0.377862 | [0.375376, 0.380239] | 0.357616 | [0.301637, 0.411765] | 2000 |
| Candidate B | [0.4, 0.5) | 1766 | 0.428341 | [0.427763, 0.428896] | 0.436580 | [0.414275, 0.459719] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 7 | 0.286321 | [0.281049, 0.291950] | 0.142857 | [0.000000, 0.500000] | 1999 |
| Candidate C | [0.3, 0.4) | 208 | 0.373001 | [0.369510, 0.376439] | 0.350962 | [0.286458, 0.418848] | 2000 |
| Candidate C | [0.4, 0.5) | 1859 | 0.427699 | [0.427145, 0.428222] | 0.433566 | [0.411635, 0.455539] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 3 | 0.289483 | [0.279843, 0.295203] | 0.333333 | [0.000000, 1.000000] | 1915 |
| Candidate D | [0.3, 0.4) | 301 | 0.379868 | [0.377564, 0.381995] | 0.365449 | [0.310216, 0.419674] | 2000 |
| Candidate D | [0.4, 0.5) | 1770 | 0.426764 | [0.426155, 0.427332] | 0.434463 | [0.411889, 0.457499] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E2

2,049 matches. 823 half-time draws (40.17%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.240983 [0.238001, 0.244252] | 0.675023 [0.669015, 0.681607] |
| League | 0.500000 [0.500000, 0.500000] | 0.240508 [0.237025, 0.244325] | 0.674048 [0.667014, 0.681757] |
| Market | 0.538178 [0.513258, 0.563353] | 0.239596 [0.236047, 0.243506] | 0.672144 [0.664951, 0.680051] |
| Candidate A | 0.537833 [0.512328, 0.563610] | 0.239713 [0.236412, 0.243242] | 0.672362 [0.665671, 0.679441] |
| Candidate B | 0.537831 [0.512324, 0.563625] | 0.239412 [0.235646, 0.243538] | 0.671739 [0.664098, 0.680076] |
| Candidate C | 0.539746 [0.513907, 0.566084] | 0.239425 [0.235727, 0.243439] | 0.671759 [0.664295, 0.679905] |
| Candidate D | 0.541308 [0.515597, 0.567005] | 0.239329 [0.235591, 0.243469] | 0.671577 [0.663998, 0.679984] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000345 | [-0.003545, 0.002880] | no difference shown | [-0.003558, 0.002880] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000347 | [-0.003548, 0.002878] | no difference shown | [-0.003556, 0.002878] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.001568 | [-0.005573, 0.008950] | no difference shown | [-0.005586, 0.008950] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.003130 | [-0.009812, 0.015542] | no difference shown | [-0.009812, 0.015542] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000117 | [-0.000345, 0.000552] | no difference shown | [-0.000315, 0.000578] | no difference shown | 2000 |
| Candidate B | Brier | Market | -0.000184 | [-0.000717, 0.000372] | no difference shown | [-0.000672, 0.000380] | no difference shown | 2000 |
| Candidate C | Brier | Market | -0.000171 | [-0.000750, 0.000407] | no difference shown | [-0.000685, 0.000409] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000267 | [-0.000855, 0.000382] | no difference shown | [-0.000821, 0.000389] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000218 | [-0.000740, 0.001117] | no difference shown | [-0.000684, 0.001177] | no difference shown | 2000 |
| Candidate B | Log loss | Market | -0.000406 | [-0.001495, 0.000729] | no difference shown | [-0.001404, 0.000752] | no difference shown | 2000 |
| Candidate C | Log loss | Market | -0.000385 | [-0.001578, 0.000802] | no difference shown | [-0.001448, 0.000807] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000568 | [-0.001778, 0.000755] | no difference shown | [-0.001708, 0.000776] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2049 | 0.427239 | [0.427239, 0.427239] | 0.401659 | [0.381162, 0.424122] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2049 | 0.415033 | [0.415033, 0.415033] | 0.401659 | [0.381162, 0.424122] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 488 | 0.380235 | [0.378619, 0.381861] | 0.360656 | [0.319907, 0.404616] | 2000 |
| Market | [0.4, 0.5) | 1560 | 0.427318 | [0.426457, 0.428154] | 0.414103 | [0.391051, 0.440204] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1263 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 2 | 0.292441 | [0.292244, 0.292637] | 0.000000 | [0.000000, 0.000000] | 1716 |
| Candidate A | [0.3, 0.4) | 313 | 0.380982 | [0.378814, 0.383266] | 0.354633 | [0.302404, 0.410095] | 2000 |
| Candidate A | [0.4, 0.5) | 1734 | 0.429407 | [0.428825, 0.429977] | 0.410611 | [0.388377, 0.434945] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 2 | 0.293177 | [0.293001, 0.293353] | 0.000000 | [0.000000, 0.000000] | 1716 |
| Candidate B | [0.3, 0.4) | 532 | 0.381972 | [0.380355, 0.383532] | 0.359023 | [0.319766, 0.400773] | 2000 |
| Candidate B | [0.4, 0.5) | 1515 | 0.417741 | [0.417289, 0.418193] | 0.417162 | [0.394456, 0.443118] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 7 | 0.293311 | [0.289732, 0.296836] | 0.000000 | [0.000000, 0.000000] | 1999 |
| Candidate C | [0.3, 0.4) | 368 | 0.381330 | [0.379331, 0.383313] | 0.364130 | [0.314593, 0.413891] | 2000 |
| Candidate C | [0.4, 0.5) | 1674 | 0.416783 | [0.416332, 0.417220] | 0.411589 | [0.388555, 0.436422] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 1 | 0.299588 | [0.299588, 0.299588] | 0.000000 | [0.000000, 0.000000] | 1244 |
| Candidate D | [0.3, 0.4) | 602 | 0.382024 | [0.380632, 0.383490] | 0.363787 | [0.326263, 0.403420] | 2000 |
| Candidate D | [0.4, 0.5) | 1446 | 0.419038 | [0.418453, 0.419598] | 0.417704 | [0.393531, 0.443975] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E3

2,071 matches. 855 half-time draws (41.28%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242611 [0.239590, 0.245634] | 0.678302 [0.672216, 0.684391] |
| League | 0.500000 [0.500000, 0.500000] | 0.242585 [0.239524, 0.245647] | 0.678247 [0.672081, 0.684418] |
| Market | 0.515026 [0.488110, 0.540710] | 0.242380 [0.239035, 0.245886] | 0.677805 [0.671038, 0.684916] |
| Candidate A | 0.516813 [0.490263, 0.542051] | 0.242252 [0.239172, 0.245399] | 0.677539 [0.671315, 0.683916] |
| Candidate B | 0.516820 [0.490277, 0.542085] | 0.242150 [0.238902, 0.245441] | 0.677336 [0.670774, 0.683952] |
| Candidate C | 0.517946 [0.492541, 0.542442] | 0.242114 [0.238912, 0.245347] | 0.677263 [0.670775, 0.683803] |
| Candidate D | 0.513979 [0.489664, 0.539529] | 0.242204 [0.238923, 0.245549] | 0.677446 [0.670821, 0.684191] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.001787 | [-0.001415, 0.004897] | no difference shown | [-0.009737, 0.004733] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.001794 | [-0.001403, 0.004920] | no difference shown | [-0.009723, 0.004732] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.002920 | [-0.004396, 0.010244] | no difference shown | [-0.008107, 0.009684] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.001047 | [-0.013885, 0.012304] | no difference shown | [-0.015675, 0.011747] | no difference shown | 2000 |
| Candidate A | Brier | Market | -0.000128 | [-0.000614, 0.000335] | no difference shown | [-0.000397, 0.000559] | no difference shown | 2000 |
| Candidate B | Brier | Market | -0.000230 | [-0.000725, 0.000259] | no difference shown | [-0.000455, 0.000419] | no difference shown | 2000 |
| Candidate C | Brier | Market | -0.000266 | [-0.000868, 0.000315] | no difference shown | [-0.000533, 0.000369] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000177 | [-0.000799, 0.000439] | no difference shown | [-0.000537, 0.000537] | no difference shown | 2000 |
| Candidate A | Log loss | Market | -0.000265 | [-0.001255, 0.000690] | no difference shown | [-0.000817, 0.001132] | no difference shown | 2000 |
| Candidate B | Log loss | Market | -0.000469 | [-0.001482, 0.000533] | no difference shown | [-0.000940, 0.000858] | no difference shown | 2000 |
| Candidate C | Log loss | Market | -0.000541 | [-0.001774, 0.000653] | no difference shown | [-0.001102, 0.000746] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000359 | [-0.001626, 0.000897] | no difference shown | [-0.001096, 0.001097] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2071 | 0.427239 | [0.427239, 0.427239] | 0.412844 | [0.392081, 0.433619] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2071 | 0.426287 | [0.426287, 0.426287] | 0.412844 | [0.392081, 0.433619] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 1 | 0.271137 | [0.271137, 0.271137] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Market | [0.3, 0.4) | 361 | 0.382943 | [0.381249, 0.384523] | 0.385042 | [0.335225, 0.438830] | 2000 |
| Market | [0.4, 0.5) | 1707 | 0.430664 | [0.429714, 0.431680] | 0.418864 | [0.395321, 0.442815] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1266 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 0.000000 | [0.000000, 0.000000] | 1253 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 1 | 0.271765 | [0.271765, 0.271765] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Candidate A | [0.3, 0.4) | 218 | 0.382580 | [0.380211, 0.384866] | 0.385321 | [0.321240, 0.452074] | 2000 |
| Candidate A | [0.4, 0.5) | 1851 | 0.431393 | [0.430793, 0.432064] | 0.416532 | [0.394120, 0.439591] | 2000 |
| Candidate A | [0.5, 0.6) | 1 | 0.506206 | [0.506206, 0.506206] | 0.000000 | [0.000000, 0.000000] | 1253 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 1 | 0.282741 | [0.282741, 0.282741] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Candidate B | [0.3, 0.4) | 228 | 0.383703 | [0.381641, 0.385700] | 0.385965 | [0.322870, 0.451339] | 2000 |
| Candidate B | [0.4, 0.5) | 1842 | 0.426848 | [0.426306, 0.427424] | 0.416395 | [0.393906, 0.439651] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 1 | 0.279416 | [0.279416, 0.279416] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Candidate C | [0.3, 0.4) | 141 | 0.380400 | [0.377187, 0.383293] | 0.361702 | [0.280302, 0.442860] | 2000 |
| Candidate C | [0.4, 0.5) | 1929 | 0.426542 | [0.426036, 0.427048] | 0.416796 | [0.394873, 0.439127] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 246 | 0.384959 | [0.383083, 0.386627] | 0.378049 | [0.317797, 0.439024] | 2000 |
| Candidate D | [0.4, 0.5) | 1825 | 0.425355 | [0.424775, 0.425979] | 0.417534 | [0.395096, 0.440440] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League EC

2,083 matches. 799 half-time draws (38.36%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238353 [0.235349, 0.241287] | 0.669724 [0.663673, 0.675634] |
| League | 0.500000 [0.500000, 0.500000] | 0.237794 [0.234502, 0.241008] | 0.668579 [0.661940, 0.675064] |
| Market | 0.547201 [0.523327, 0.572495] | 0.235236 [0.231259, 0.239070] | 0.663189 [0.655066, 0.670993] |
| Candidate A | 0.548764 [0.523948, 0.574652] | 0.235757 [0.232037, 0.239284] | 0.664282 [0.656691, 0.671437] |
| Candidate B | 0.548752 [0.523938, 0.574631] | 0.235825 [0.232135, 0.239350] | 0.664439 [0.656894, 0.671617] |
| Candidate C | 0.544332 [0.519713, 0.570147] | 0.236059 [0.232376, 0.239518] | 0.664940 [0.657462, 0.671953] |
| Candidate D | 0.540579 [0.514907, 0.566948] | 0.236165 [0.232522, 0.239556] | 0.665154 [0.657763, 0.672035] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.001563 | [-0.003080, 0.006307] | no difference shown | [-0.003080, 0.006307] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.001550 | [-0.003094, 0.006307] | no difference shown | [-0.003094, 0.006307] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.002869 | [-0.010874, 0.005474] | no difference shown | [-0.010874, 0.005474] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.006622 | [-0.019125, 0.005830] | no difference shown | [-0.019125, 0.005830] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000521 | [0.000100, 0.000974] | worse | [0.000100, 0.000974] | worse | 2000 |
| Candidate B | Brier | Market | 0.000589 | [0.000186, 0.001046] | worse | [0.000186, 0.001046] | worse | 2000 |
| Candidate C | Brier | Market | 0.000823 | [0.000309, 0.001404] | worse | [0.000309, 0.001404] | worse | 2000 |
| Candidate D | Brier | Market | 0.000929 | [0.000335, 0.001528] | worse | [0.000335, 0.001528] | worse | 2000 |
| Candidate A | Log loss | Market | 0.001093 | [0.000212, 0.002041] | worse | [0.000212, 0.002041] | worse | 2000 |
| Candidate B | Log loss | Market | 0.001250 | [0.000411, 0.002202] | worse | [0.000411, 0.002202] | worse | 2000 |
| Candidate C | Log loss | Market | 0.001751 | [0.000673, 0.002959] | worse | [0.000673, 0.002959] | worse | 2000 |
| Candidate D | Log loss | Market | 0.001965 | [0.000739, 0.003209] | worse | [0.000739, 0.003209] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2083 | 0.427239 | [0.427239, 0.427239] | 0.383581 | [0.362938, 0.403745] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2083 | 0.420282 | [0.420282, 0.420282] | 0.383581 | [0.362938, 0.403745] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 7 | 0.256096 | [0.233102, 0.271150] | 0.142857 | [0.000000, 0.500000] | 1998 |
| Market | [0.3, 0.4) | 639 | 0.378525 | [0.377044, 0.380000] | 0.336463 | [0.299539, 0.370717] | 2000 |
| Market | [0.4, 0.5) | 1437 | 0.420911 | [0.420147, 0.421696] | 0.405706 | [0.381944, 0.431360] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 13 | 0.279608 | [0.263750, 0.293064] | 0.307692 | [0.066667, 0.583456] | 2000 |
| Candidate A | [0.3, 0.4) | 384 | 0.375053 | [0.372725, 0.377275] | 0.312500 | [0.266491, 0.358787] | 2000 |
| Candidate A | [0.4, 0.5) | 1686 | 0.424321 | [0.423767, 0.424931] | 0.400356 | [0.377615, 0.422715] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 5 | 0.267969 | [0.244707, 0.286239] | 0.200000 | [0.000000, 0.666667] | 1983 |
| Candidate B | [0.3, 0.4) | 384 | 0.376569 | [0.374272, 0.378850] | 0.307292 | [0.260864, 0.352941] | 2000 |
| Candidate B | [0.4, 0.5) | 1694 | 0.422619 | [0.422111, 0.423161] | 0.401417 | [0.378884, 0.423771] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 7 | 0.280220 | [0.268487, 0.289031] | 0.285714 | [0.000000, 0.666667] | 1999 |
| Candidate C | [0.3, 0.4) | 278 | 0.372587 | [0.369370, 0.375672] | 0.287770 | [0.233574, 0.339634] | 2000 |
| Candidate C | [0.4, 0.5) | 1798 | 0.421739 | [0.421276, 0.422217] | 0.398776 | [0.377036, 0.420965] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 5 | 0.276338 | [0.260408, 0.286293] | 0.200000 | [0.000000, 0.666667] | 1983 |
| Candidate D | [0.3, 0.4) | 353 | 0.378688 | [0.376473, 0.380930] | 0.308782 | [0.259490, 0.356039] | 2000 |
| Candidate D | [0.4, 0.5) | 1725 | 0.424237 | [0.423673, 0.424869] | 0.399420 | [0.377159, 0.422519] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League F1

1,237 matches. 476 half-time draws (38.48%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238530 [0.234531, 0.242648] | 0.670082 [0.662025, 0.678376] |
| League | 0.500000 [0.500000, 0.500000] | 0.242027 [0.239696, 0.244427] | 0.677168 [0.672494, 0.681979] |
| Market | 0.537583 [0.504198, 0.569969] | 0.235655 [0.230007, 0.241478] | 0.664060 [0.652416, 0.676073] |
| Candidate A | 0.537625 [0.504665, 0.570226] | 0.235972 [0.230517, 0.241627] | 0.664680 [0.653411, 0.676299] |
| Candidate B | 0.537630 [0.504685, 0.570248] | 0.237502 [0.233254, 0.241908] | 0.667840 [0.659164, 0.676827] |
| Candidate C | 0.531485 [0.497911, 0.564724] | 0.238208 [0.234211, 0.242346] | 0.669293 [0.661223, 0.677739] |
| Candidate D | 0.539991 [0.507432, 0.573363] | 0.237647 [0.233483, 0.241975] | 0.668142 [0.659643, 0.676918] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.000041 | [-0.003255, 0.003462] | no difference shown | [-0.003461, 0.003462] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.000047 | [-0.003259, 0.003481] | no difference shown | [-0.003463, 0.003481] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.006098 | [-0.012469, 0.000081] | no difference shown | [-0.012681, 0.000076] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.002407 | [-0.007816, 0.012685] | no difference shown | [-0.007819, 0.012685] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000317 | [-0.000286, 0.000920] | no difference shown | [-0.000273, 0.000940] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.001847 | [0.000235, 0.003438] | worse | [0.000267, 0.003438] | worse | 2000 |
| Candidate C | Brier | Market | 0.002553 | [0.000629, 0.004524] | worse | [0.000688, 0.004524] | worse | 2000 |
| Candidate D | Brier | Market | 0.001993 | [0.000221, 0.003773] | worse | [0.000235, 0.003773] | worse | 2000 |
| Candidate A | Log loss | Market | 0.000620 | [-0.000648, 0.001909] | no difference shown | [-0.000602, 0.001940] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.003780 | [0.000372, 0.007137] | worse | [0.000496, 0.007137] | worse | 2000 |
| Candidate C | Log loss | Market | 0.005233 | [0.001192, 0.009307] | worse | [0.001299, 0.009307] | worse | 2000 |
| Candidate D | Log loss | Market | 0.004082 | [0.000398, 0.007780] | worse | [0.000439, 0.007780] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1237 | 0.427239 | [0.427239, 0.427239] | 0.384802 | [0.357316, 0.413096] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1237 | 0.457589 | [0.457589, 0.457589] | 0.384802 | [0.357316, 0.413096] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 25 | 0.251403 | [0.240068, 0.262359] | 0.240000 | [0.076923, 0.416667] | 2000 |
| Market | [0.3, 0.4) | 495 | 0.370424 | [0.368503, 0.372379] | 0.351515 | [0.308942, 0.396000] | 2000 |
| Market | [0.4, 0.5) | 717 | 0.428061 | [0.426634, 0.429597] | 0.412831 | [0.377777, 0.448035] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 34 | 0.265892 | [0.257187, 0.274647] | 0.235294 | [0.100000, 0.382410] | 2000 |
| Candidate A | [0.3, 0.4) | 375 | 0.367171 | [0.364352, 0.369815] | 0.349333 | [0.299182, 0.399464] | 2000 |
| Candidate A | [0.4, 0.5) | 828 | 0.428155 | [0.427255, 0.429102] | 0.407005 | [0.375000, 0.440197] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 14 | 0.274374 | [0.264189, 0.284882] | 0.214286 | [0.000000, 0.454545] | 2000 |
| Candidate B | [0.3, 0.4) | 200 | 0.367166 | [0.363719, 0.370346] | 0.345000 | [0.279070, 0.413309] | 2000 |
| Candidate B | [0.4, 0.5) | 1023 | 0.443520 | [0.442416, 0.444645] | 0.394917 | [0.364886, 0.424740] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 10 | 0.286745 | [0.282525, 0.291445] | 0.200000 | [0.000000, 0.500000] | 2000 |
| Candidate C | [0.3, 0.4) | 179 | 0.366837 | [0.362992, 0.370631] | 0.335196 | [0.265426, 0.409364] | 2000 |
| Candidate C | [0.4, 0.5) | 1048 | 0.447808 | [0.446791, 0.448790] | 0.395038 | [0.364502, 0.424505] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 12 | 0.274138 | [0.264412, 0.284617] | 0.166667 | [0.000000, 0.400417] | 2000 |
| Candidate D | [0.3, 0.4) | 214 | 0.369235 | [0.365610, 0.372508] | 0.345794 | [0.280529, 0.412322] | 2000 |
| Candidate D | [0.4, 0.5) | 1011 | 0.446183 | [0.444960, 0.447405] | 0.395648 | [0.364635, 0.425696] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League F2

1,307 matches. 596 half-time draws (45.60%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.248892 [0.244992, 0.252680] | 0.690953 [0.683098, 0.698584] |
| League | 0.500000 [0.500000, 0.500000] | 0.248123 [0.246173, 0.250016] | 0.689388 [0.685482, 0.693182] |
| Market | 0.519912 [0.488193, 0.551549] | 0.248422 [0.244695, 0.252145] | 0.690025 [0.682477, 0.697565] |
| Candidate A | 0.519348 [0.487021, 0.551379] | 0.248318 [0.244687, 0.251855] | 0.689795 [0.682453, 0.696940] |
| Candidate B | 0.519347 [0.487016, 0.551375] | 0.247906 [0.245115, 0.250613] | 0.688952 [0.683317, 0.694401] |
| Candidate C | 0.517399 [0.484493, 0.549406] | 0.247789 [0.245206, 0.250339] | 0.688708 [0.683499, 0.693831] |
| Candidate D | 0.521234 [0.488920, 0.554085] | 0.247843 [0.245063, 0.250565] | 0.688824 [0.683238, 0.694299] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000564 | [-0.004260, 0.003173] | no difference shown | [-0.012979, 0.003109] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000565 | [-0.004254, 0.003167] | no difference shown | [-0.012984, 0.003115] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.002513 | [-0.010555, 0.005449] | no difference shown | [-0.015763, 0.005201] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.001322 | [-0.014318, 0.016743] | no difference shown | [-0.015837, 0.016105] | no difference shown | 2000 |
| Candidate A | Brier | League | 0.000195 | [-0.001683, 0.002063] | no difference shown | [-0.000314, 0.002063] | no difference shown | 2000 |
| Candidate B | Brier | League | -0.000217 | [-0.001440, 0.001015] | no difference shown | [-0.000529, 0.001132] | no difference shown | 2000 |
| Candidate C | Brier | League | -0.000333 | [-0.001401, 0.000735] | no difference shown | [-0.000633, 0.001034] | no difference shown | 2000 |
| Candidate D | Brier | League | -0.000279 | [-0.001552, 0.001024] | no difference shown | [-0.000727, 0.001160] | no difference shown | 2000 |
| Candidate A | Log loss | League | 0.000407 | [-0.003426, 0.004195] | no difference shown | [-0.000651, 0.004195] | no difference shown | 2000 |
| Candidate B | Log loss | League | -0.000436 | [-0.002920, 0.002060] | no difference shown | [-0.001075, 0.002315] | no difference shown | 2000 |
| Candidate C | Log loss | League | -0.000680 | [-0.002844, 0.001489] | no difference shown | [-0.001299, 0.002090] | no difference shown | 2000 |
| Candidate D | Log loss | League | -0.000564 | [-0.003144, 0.002076] | no difference shown | [-0.001476, 0.002345] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1307 | 0.427239 | [0.427239, 0.427239] | 0.456006 | [0.429208, 0.482039] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1307 | 0.463626 | [0.463626, 0.463626] | 0.456006 | [0.429208, 0.482039] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 142 | 0.380413 | [0.377422, 0.383291] | 0.429577 | [0.346772, 0.511111] | 2000 |
| Market | [0.4, 0.5) | 1151 | 0.443939 | [0.442476, 0.445434] | 0.459600 | [0.431660, 0.488628] | 2000 |
| Market | [0.5, 0.6) | 14 | 0.516486 | [0.513678, 0.520698] | 0.428571 | [0.153846, 0.692308] | 2000 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.3, 0.4) | 82 | 0.379413 | [0.375188, 0.383173] | 0.475610 | [0.367812, 0.583360] | 2000 |
| Candidate A | [0.4, 0.5) | 1225 | 0.439592 | [0.438706, 0.440499] | 0.454694 | [0.427501, 0.482159] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.3, 0.4) | 27 | 0.381039 | [0.374336, 0.386673] | 0.370370 | [0.181818, 0.555556] | 2000 |
| Candidate B | [0.4, 0.5) | 1280 | 0.452873 | [0.451970, 0.453748] | 0.457813 | [0.430018, 0.484801] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.3, 0.4) | 23 | 0.383494 | [0.374211, 0.391110] | 0.347826 | [0.150000, 0.560062] | 2000 |
| Candidate C | [0.4, 0.5) | 1284 | 0.455639 | [0.454826, 0.456426] | 0.457944 | [0.429906, 0.485180] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 32 | 0.386369 | [0.381043, 0.390813] | 0.406250 | [0.230769, 0.583333] | 2000 |
| Candidate D | [0.4, 0.5) | 1274 | 0.454174 | [0.453157, 0.455153] | 0.457614 | [0.429801, 0.484424] | 2000 |
| Candidate D | [0.5, 0.6) | 1 | 0.504752 | [0.504752, 0.504752] | 0.000000 | [0.000000, 0.000000] | 1285 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League G1

892 matches. 364 half-time draws (40.81%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241917 [0.237181, 0.246648] | 0.676903 [0.667365, 0.686433] |
| League | 0.500000 [0.500000, 0.500000] | 0.244006 [0.241249, 0.246760] | 0.681134 [0.675607, 0.686657] |
| Market | 0.568143 [0.532002, 0.605930] | 0.237475 [0.230500, 0.244050] | 0.667150 [0.652830, 0.680741] |
| Candidate A | 0.567399 [0.530614, 0.605024] | 0.236853 [0.230012, 0.243370] | 0.665931 [0.651788, 0.679456] |
| Candidate B | 0.567401 [0.530609, 0.605029] | 0.238274 [0.233523, 0.242882] | 0.669094 [0.659346, 0.678547] |
| Candidate C | 0.564542 [0.526612, 0.601871] | 0.238466 [0.233683, 0.243205] | 0.669530 [0.659664, 0.679212] |
| Candidate D | 0.563863 [0.525837, 0.602081] | 0.238025 [0.232971, 0.243018] | 0.668537 [0.658081, 0.678823] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000744 | [-0.004127, 0.002584] | no difference shown | [-0.004127, 0.002584] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000741 | [-0.004122, 0.002589] | no difference shown | [-0.004122, 0.002589] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.003601 | [-0.011170, 0.003597] | no difference shown | [-0.011170, 0.003597] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.004280 | [-0.020196, 0.010936] | no difference shown | [-0.020196, 0.010936] | no difference shown | 2000 |
| Candidate A | Brier | Market | -0.000622 | [-0.001539, 0.000334] | no difference shown | [-0.001536, 0.000348] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000799 | [-0.001755, 0.003268] | no difference shown | [-0.001705, 0.003268] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000991 | [-0.001648, 0.003505] | no difference shown | [-0.001589, 0.003505] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000550 | [-0.001777, 0.002837] | no difference shown | [-0.001716, 0.002837] | no difference shown | 2000 |
| Candidate A | Log loss | Market | -0.001219 | [-0.003182, 0.000805] | no difference shown | [-0.003178, 0.000849] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001944 | [-0.003368, 0.007191] | no difference shown | [-0.003262, 0.007191] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.002380 | [-0.003087, 0.007637] | no difference shown | [-0.002922, 0.007637] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.001387 | [-0.003521, 0.006246] | no difference shown | [-0.003409, 0.006246] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 892 | 0.427239 | [0.427239, 0.427239] | 0.408072 | [0.375533, 0.440583] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 892 | 0.457637 | [0.457637, 0.457637] | 0.408072 | [0.375533, 0.440583] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1268 |
| Market | [0.2, 0.3) | 47 | 0.261277 | [0.254901, 0.267160] | 0.212766 | [0.097561, 0.333511] | 2000 |
| Market | [0.3, 0.4) | 295 | 0.359762 | [0.357354, 0.362209] | 0.349153 | [0.295082, 0.402992] | 2000 |
| Market | [0.4, 0.5) | 541 | 0.448165 | [0.446042, 0.450184] | 0.452865 | [0.410908, 0.495257] | 2000 |
| Market | [0.5, 0.6) | 6 | 0.516954 | [0.513678, 0.523506] | 0.833333 | [0.500000, 1.000000] | 1992 |
| Market | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1725 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 55 | 0.269238 | [0.263148, 0.274839] | 0.200000 | [0.098039, 0.311111] | 2000 |
| Candidate A | [0.3, 0.4) | 252 | 0.356095 | [0.352464, 0.359649] | 0.373016 | [0.313203, 0.432004] | 2000 |
| Candidate A | [0.4, 0.5) | 583 | 0.441108 | [0.439772, 0.442310] | 0.442539 | [0.402053, 0.482939] | 2000 |
| Candidate A | [0.5, 0.6) | 2 | 0.518078 | [0.500157, 0.535998] | 0.500000 | [0.000000, 1.000000] | 1725 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 10 | 0.276154 | [0.263288, 0.287757] | 0.000000 | [0.000000, 0.000000] | 1999 |
| Candidate B | [0.3, 0.4) | 161 | 0.358847 | [0.354694, 0.363055] | 0.285714 | [0.215178, 0.357143] | 2000 |
| Candidate B | [0.4, 0.5) | 706 | 0.464902 | [0.463038, 0.466724] | 0.437677 | [0.400580, 0.474694] | 2000 |
| Candidate B | [0.5, 0.6) | 15 | 0.511610 | [0.505481, 0.520720] | 0.600000 | [0.333333, 0.846154] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 5 | 0.289592 | [0.286206, 0.293246] | 0.000000 | [0.000000, 0.000000] | 1991 |
| Candidate C | [0.3, 0.4) | 191 | 0.356397 | [0.352590, 0.360276] | 0.287958 | [0.222826, 0.354843] | 2000 |
| Candidate C | [0.4, 0.5) | 673 | 0.468524 | [0.466732, 0.470210] | 0.439822 | [0.403236, 0.478132] | 2000 |
| Candidate C | [0.5, 0.6) | 23 | 0.508086 | [0.504068, 0.513568] | 0.565217 | [0.359929, 0.761905] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 22 | 0.284596 | [0.277669, 0.290839] | 0.136364 | [0.000000, 0.294118] | 2000 |
| Candidate D | [0.3, 0.4) | 160 | 0.357748 | [0.353460, 0.361742] | 0.300000 | [0.228903, 0.372685] | 2000 |
| Candidate D | [0.4, 0.5) | 672 | 0.459466 | [0.457532, 0.461336] | 0.437500 | [0.399993, 0.476270] | 2000 |
| Candidate D | [0.5, 0.6) | 38 | 0.507221 | [0.504550, 0.510835] | 0.500000 | [0.341463, 0.657911] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League I1

1,439 matches. 612 half-time draws (42.53%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.244423 [0.240681, 0.248167] | 0.681951 [0.674415, 0.689493] |
| League | 0.500000 [0.500000, 0.500000] | 0.244459 [0.240942, 0.247979] | 0.682025 [0.674946, 0.689108] |
| Market | 0.558133 [0.529114, 0.588798] | 0.241959 [0.237158, 0.246723] | 0.676879 [0.667073, 0.686596] |
| Candidate A | 0.561350 [0.531964, 0.592471] | 0.242226 [0.237395, 0.246814] | 0.677455 [0.667606, 0.686905] |
| Candidate B | 0.561351 [0.531971, 0.592450] | 0.242253 [0.237683, 0.246544] | 0.677500 [0.668194, 0.686262] |
| Candidate C | 0.561729 [0.532514, 0.592842] | 0.242433 [0.238075, 0.246586] | 0.677886 [0.668999, 0.686372] |
| Candidate D | 0.561246 [0.532179, 0.589950] | 0.242123 [0.237622, 0.246379] | 0.677228 [0.668053, 0.685893] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.003217 | [0.000772, 0.005638] | better | [0.000772, 0.005638] | better | 2000 |
| Candidate B | AUC | Market | 0.003218 | [0.000754, 0.005628] | better | [0.000754, 0.005628] | better | 2000 |
| Candidate C | AUC | Market | 0.003596 | [-0.001243, 0.008664] | no difference shown | [-0.001243, 0.008664] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.003113 | [-0.009410, 0.015275] | no difference shown | [-0.009410, 0.015275] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000267 | [-0.000493, 0.000988] | no difference shown | [-0.000462, 0.000991] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000294 | [-0.000589, 0.001117] | no difference shown | [-0.000519, 0.001117] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000474 | [-0.000606, 0.001475] | no difference shown | [-0.000539, 0.001475] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000164 | [-0.000906, 0.001169] | no difference shown | [-0.000805, 0.001169] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000577 | [-0.001009, 0.002056] | no difference shown | [-0.000931, 0.002088] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.000621 | [-0.001196, 0.002317] | no difference shown | [-0.001065, 0.002317] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001008 | [-0.001224, 0.003068] | no difference shown | [-0.001115, 0.003068] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000350 | [-0.001863, 0.002424] | no difference shown | [-0.001671, 0.002424] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1439 | 0.427239 | [0.427239, 0.427239] | 0.425295 | [0.399583, 0.451025] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1439 | 0.431606 | [0.431606, 0.431606] | 0.425295 | [0.399583, 0.451025] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 17 | 0.272852 | [0.271137, 0.275424] | 0.235294 | [0.047619, 0.461538] | 2000 |
| Market | [0.3, 0.4) | 483 | 0.369647 | [0.367692, 0.371439] | 0.387164 | [0.344152, 0.428873] | 2000 |
| Market | [0.4, 0.5) | 919 | 0.440920 | [0.439198, 0.442669] | 0.445049 | [0.413138, 0.478601] | 2000 |
| Market | [0.5, 0.6) | 19 | 0.515914 | [0.513487, 0.519039] | 0.578947 | [0.347826, 0.812500] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1268 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 26 | 0.280226 | [0.274972, 0.284725] | 0.307692 | [0.130435, 0.500000] | 2000 |
| Candidate A | [0.3, 0.4) | 366 | 0.367762 | [0.365197, 0.370234] | 0.377049 | [0.326975, 0.425828] | 2000 |
| Candidate A | [0.4, 0.5) | 1046 | 0.436460 | [0.435428, 0.437534] | 0.444551 | [0.414012, 0.476061] | 2000 |
| Candidate A | [0.5, 0.6) | 1 | 0.503281 | [0.503281, 0.503281] | 1.000000 | [1.000000, 1.000000] | 1268 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 15 | 0.288316 | [0.283848, 0.292565] | 0.200000 | [0.000000, 0.428571] | 2000 |
| Candidate B | [0.3, 0.4) | 319 | 0.369336 | [0.366656, 0.371927] | 0.373041 | [0.320385, 0.425466] | 2000 |
| Candidate B | [0.4, 0.5) | 1105 | 0.436879 | [0.435892, 0.437908] | 0.443439 | [0.413788, 0.474291] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 14 | 0.291042 | [0.287778, 0.294119] | 0.214286 | [0.000000, 0.461538] | 2000 |
| Candidate C | [0.3, 0.4) | 260 | 0.364305 | [0.361084, 0.367314] | 0.353846 | [0.294635, 0.411018] | 2000 |
| Candidate C | [0.4, 0.5) | 1164 | 0.438457 | [0.437532, 0.439391] | 0.443299 | [0.415003, 0.472246] | 2000 |
| Candidate C | [0.5, 0.6) | 1 | 0.502557 | [0.502557, 0.502557] | 1.000000 | [1.000000, 1.000000] | 1268 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 11 | 0.289353 | [0.285090, 0.292879] | 0.272727 | [0.000000, 0.571429] | 2000 |
| Candidate D | [0.3, 0.4) | 324 | 0.368707 | [0.366239, 0.371098] | 0.358025 | [0.305989, 0.409696] | 2000 |
| Candidate D | [0.4, 0.5) | 1104 | 0.438228 | [0.437084, 0.439434] | 0.446558 | [0.417438, 0.476886] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League I2

1,414 matches. 632 half-time draws (44.70%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.247576 [0.243768, 0.251589] | 0.688302 [0.680631, 0.696386] |
| League | 0.500000 [0.500000, 0.500000] | 0.247353 [0.245251, 0.249568] | 0.687844 [0.683631, 0.692285] |
| Market | 0.546286 [0.516979, 0.576564] | 0.245467 [0.242252, 0.248775] | 0.684003 [0.677529, 0.690668] |
| Candidate A | 0.547572 [0.517927, 0.577869] | 0.245864 [0.242617, 0.249125] | 0.684817 [0.678286, 0.691382] |
| Candidate B | 0.547571 [0.517918, 0.577858] | 0.245957 [0.243292, 0.248644] | 0.685016 [0.679679, 0.690420] |
| Candidate C | 0.545053 [0.515429, 0.574610] | 0.246120 [0.243628, 0.248729] | 0.685354 [0.680335, 0.690589] |
| Candidate D | 0.548990 [0.517798, 0.580357] | 0.245975 [0.243322, 0.248707] | 0.685056 [0.679732, 0.690540] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.001286 | [-0.003084, 0.005585] | no difference shown | [-0.003084, 0.005585] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.001285 | [-0.003077, 0.005573] | no difference shown | [-0.003077, 0.005573] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.001232 | [-0.010382, 0.007952] | no difference shown | [-0.010382, 0.007952] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.002704 | [-0.010914, 0.016137] | no difference shown | [-0.010914, 0.016137] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000397 | [-0.000421, 0.001251] | no difference shown | [-0.000340, 0.001256] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000490 | [-0.000400, 0.001354] | no difference shown | [-0.000312, 0.001354] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000653 | [-0.000415, 0.001655] | no difference shown | [-0.000309, 0.001655] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000507 | [-0.000465, 0.001477] | no difference shown | [-0.000374, 0.001477] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000814 | [-0.000839, 0.002543] | no difference shown | [-0.000682, 0.002545] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001013 | [-0.000800, 0.002773] | no difference shown | [-0.000628, 0.002773] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001351 | [-0.000836, 0.003389] | no difference shown | [-0.000619, 0.003389] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.001053 | [-0.000934, 0.003038] | no difference shown | [-0.000747, 0.003038] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1414 | 0.427239 | [0.427239, 0.427239] | 0.446959 | [0.420792, 0.474540] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1414 | 0.459838 | [0.459838, 0.459838] | 0.446959 | [0.420792, 0.474540] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 105 | 0.383548 | [0.380094, 0.386627] | 0.333333 | [0.245283, 0.430108] | 2000 |
| Market | [0.4, 0.5) | 1269 | 0.450364 | [0.448918, 0.451760] | 0.455477 | [0.428127, 0.483670] | 2000 |
| Market | [0.5, 0.6) | 39 | 0.518072 | [0.515601, 0.520919] | 0.461538 | [0.311092, 0.621622] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1231 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 1 | 0.299836 | [0.299836, 0.299836] | 1.000000 | [1.000000, 1.000000] | 1277 |
| Candidate A | [0.3, 0.4) | 49 | 0.380626 | [0.374730, 0.385951] | 0.346939 | [0.219512, 0.488901] | 2000 |
| Candidate A | [0.4, 0.5) | 1364 | 0.443601 | [0.442712, 0.444479] | 0.450147 | [0.422906, 0.478172] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.3, 0.4) | 20 | 0.375884 | [0.365927, 0.384839] | 0.250000 | [0.076852, 0.454640] | 2000 |
| Candidate B | [0.4, 0.5) | 1391 | 0.453223 | [0.452395, 0.454038] | 0.448598 | [0.422221, 0.476158] | 2000 |
| Candidate B | [0.5, 0.6) | 3 | 0.503091 | [0.501629, 0.504877] | 1.000000 | [1.000000, 1.000000] | 1901 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.3, 0.4) | 16 | 0.372462 | [0.360006, 0.383721] | 0.250000 | [0.058824, 0.500000] | 2000 |
| Candidate C | [0.4, 0.5) | 1395 | 0.455301 | [0.454546, 0.456026] | 0.448029 | [0.422302, 0.474931] | 2000 |
| Candidate C | [0.5, 0.6) | 3 | 0.507931 | [0.504701, 0.512237] | 1.000000 | [1.000000, 1.000000] | 1897 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 18 | 0.378544 | [0.369194, 0.387234] | 0.333333 | [0.117647, 0.571429] | 2000 |
| Candidate D | [0.4, 0.5) | 1392 | 0.453268 | [0.452365, 0.454138] | 0.447557 | [0.421320, 0.474750] | 2000 |
| Candidate D | [0.5, 0.6) | 4 | 0.507040 | [0.500780, 0.515128] | 0.750000 | [0.005000, 1.000000] | 1962 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League N1

1,167 matches. 444 half-time draws (38.05%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.237899 [0.233909, 0.242014] | 0.668810 [0.660772, 0.677099] |
| League | 0.500000 [0.500000, 0.500000] | 0.235780 [0.229680, 0.242071] | 0.664436 [0.652028, 0.677231] |
| Market | 0.568010 [0.535054, 0.600960] | 0.232000 [0.225169, 0.238962] | 0.655976 [0.641720, 0.670714] |
| Candidate A | 0.563378 [0.530349, 0.597159] | 0.232285 [0.225611, 0.239127] | 0.656652 [0.642817, 0.671045] |
| Candidate B | 0.563379 [0.530355, 0.597162] | 0.232563 [0.225190, 0.240275] | 0.657236 [0.641692, 0.673329] |
| Candidate C | 0.567117 [0.534065, 0.599800] | 0.232387 [0.225299, 0.239784] | 0.656891 [0.642081, 0.672348] |
| Candidate D | 0.573306 [0.539850, 0.605995] | 0.231653 [0.224465, 0.239088] | 0.655207 [0.640282, 0.670780] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.004632 | [-0.008656, -0.000632] | worse | [-0.008656, -0.000632] | worse | 2000 |
| Candidate B | AUC | Market | -0.004631 | [-0.008648, -0.000629] | worse | [-0.008648, -0.000629] | worse | 2000 |
| Candidate C | AUC | Market | -0.000892 | [-0.008182, 0.005982] | no difference shown | [-0.008182, 0.005982] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.005296 | [-0.005501, 0.016381] | no difference shown | [-0.005501, 0.016381] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000285 | [-0.000422, 0.001015] | no difference shown | [-0.000422, 0.001016] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000563 | [-0.000368, 0.001562] | no difference shown | [-0.000368, 0.001562] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000387 | [-0.000553, 0.001376] | no difference shown | [-0.000552, 0.001381] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000346 | [-0.001354, 0.000624] | no difference shown | [-0.001354, 0.000624] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000676 | [-0.000917, 0.002285] | no difference shown | [-0.000917, 0.002287] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001260 | [-0.000764, 0.003464] | no difference shown | [-0.000764, 0.003480] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000915 | [-0.001294, 0.003131] | no difference shown | [-0.001278, 0.003135] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000769 | [-0.002996, 0.001402] | no difference shown | [-0.002996, 0.001402] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1167 | 0.427239 | [0.427239, 0.427239] | 0.380463 | [0.353042, 0.408740] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 1167 | 0.388768 | [0.388768, 0.388768] | 0.380463 | [0.353042, 0.408740] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 2 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1718 |
| Market | [0.2, 0.3) | 83 | 0.249400 | [0.243469, 0.255278] | 0.204819 | [0.114567, 0.291678] | 2000 |
| Market | [0.3, 0.4) | 607 | 0.367094 | [0.365251, 0.368982] | 0.355848 | [0.318027, 0.394090] | 2000 |
| Market | [0.4, 0.5) | 475 | 0.420294 | [0.419066, 0.421518] | 0.444211 | [0.401202, 0.486502] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 1 | 0.189920 | [0.189920, 0.189920] | 0.000000 | [0.000000, 0.000000] | 1247 |
| Candidate A | [0.2, 0.3) | 110 | 0.262524 | [0.257446, 0.267449] | 0.245455 | [0.162156, 0.325408] | 2000 |
| Candidate A | [0.3, 0.4) | 469 | 0.365092 | [0.362454, 0.367830] | 0.351812 | [0.309670, 0.395359] | 2000 |
| Candidate A | [0.4, 0.5) | 587 | 0.423104 | [0.422179, 0.424010] | 0.429302 | [0.389271, 0.469599] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 1 | 0.194281 | [0.194281, 0.194281] | 0.000000 | [0.000000, 0.000000] | 1247 |
| Candidate B | [0.2, 0.3) | 136 | 0.266699 | [0.262315, 0.270985] | 0.264706 | [0.192851, 0.338238] | 2000 |
| Candidate B | [0.3, 0.4) | 728 | 0.368533 | [0.366578, 0.370447] | 0.390110 | [0.355189, 0.425397] | 2000 |
| Candidate B | [0.4, 0.5) | 302 | 0.409170 | [0.408436, 0.409909] | 0.410596 | [0.353942, 0.466888] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 126 | 0.270457 | [0.267340, 0.273603] | 0.261905 | [0.186431, 0.341463] | 2000 |
| Candidate C | [0.3, 0.4) | 678 | 0.370547 | [0.368422, 0.372695] | 0.368732 | [0.332847, 0.404171] | 2000 |
| Candidate C | [0.4, 0.5) | 363 | 0.409127 | [0.408419, 0.409852] | 0.443526 | [0.391877, 0.495526] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 1 | 0.197490 | [0.197490, 0.197490] | 0.000000 | [0.000000, 0.000000] | 1247 |
| Candidate D | [0.2, 0.3) | 121 | 0.262438 | [0.257946, 0.266972] | 0.223140 | [0.150762, 0.298387] | 2000 |
| Candidate D | [0.3, 0.4) | 643 | 0.365022 | [0.362961, 0.367204] | 0.373250 | [0.336803, 0.410938] | 2000 |
| Candidate D | [0.4, 0.5) | 402 | 0.413276 | [0.412408, 0.414161] | 0.440299 | [0.393473, 0.487247] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League P1

1,148 matches. 472 half-time draws (41.11%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242365 [0.238308, 0.246421] | 0.677805 [0.669634, 0.685976] |
| League | 0.500000 [0.500000, 0.500000] | 0.242180 [0.237707, 0.246653] | 0.677427 [0.668403, 0.686451] |
| Market | 0.589469 [0.556350, 0.620750] | 0.236341 [0.230454, 0.241877] | 0.665003 [0.652505, 0.676675] |
| Candidate A | 0.585564 [0.552007, 0.617363] | 0.236702 [0.230689, 0.242441] | 0.665727 [0.653068, 0.677650] |
| Candidate B | 0.585564 [0.552001, 0.617337] | 0.236942 [0.231053, 0.242595] | 0.666261 [0.654113, 0.677876] |
| Candidate C | 0.583130 [0.550529, 0.615450] | 0.236948 [0.231211, 0.242496] | 0.666293 [0.654344, 0.677715] |
| Candidate D | 0.588237 [0.554213, 0.620188] | 0.236481 [0.230453, 0.242004] | 0.665303 [0.652832, 0.676770] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.003905 | [-0.007061, -0.000795] | worse | [-0.007061, -0.000795] | worse | 2000 |
| Candidate B | AUC | Market | -0.003905 | [-0.007060, -0.000796] | worse | [-0.007060, -0.000796] | worse | 2000 |
| Candidate C | AUC | Market | -0.006339 | [-0.012495, -0.000100] | worse | [-0.012495, -0.000100] | worse | 2000 |
| Candidate D | AUC | Market | -0.001232 | [-0.012289, 0.009742] | no difference shown | [-0.012289, 0.009742] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000361 | [-0.000441, 0.001160] | no difference shown | [-0.000441, 0.001162] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000601 | [-0.000307, 0.001464] | no difference shown | [-0.000307, 0.001469] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000607 | [-0.000415, 0.001596] | no difference shown | [-0.000415, 0.001596] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000140 | [-0.000904, 0.001205] | no difference shown | [-0.000904, 0.001205] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.000724 | [-0.001018, 0.002420] | no difference shown | [-0.001018, 0.002424] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001258 | [-0.000661, 0.003084] | no difference shown | [-0.000661, 0.003086] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001290 | [-0.000939, 0.003424] | no difference shown | [-0.000939, 0.003440] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000300 | [-0.001919, 0.002542] | no difference shown | [-0.001919, 0.002542] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1148 | 0.427239 | [0.427239, 0.427239] | 0.411150 | [0.383275, 0.439024] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1148 | 0.419769 | [0.419769, 0.419769] | 0.411150 | [0.383275, 0.439024] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 73 | 0.255426 | [0.249403, 0.261164] | 0.260274 | [0.164179, 0.362108] | 2000 |
| Market | [0.3, 0.4) | 371 | 0.358278 | [0.355944, 0.360725] | 0.328841 | [0.284931, 0.376927] | 2000 |
| Market | [0.4, 0.5) | 700 | 0.443926 | [0.442203, 0.445580] | 0.470000 | [0.433960, 0.507003] | 2000 |
| Market | [0.5, 0.6) | 4 | 0.513678 | [0.513678, 0.513678] | 0.500000 | [0.000000, 1.000000] | 1956 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 96 | 0.271769 | [0.267263, 0.276202] | 0.260417 | [0.173902, 0.350559] | 2000 |
| Candidate A | [0.3, 0.4) | 289 | 0.350760 | [0.347549, 0.354152] | 0.321799 | [0.269829, 0.378577] | 2000 |
| Candidate A | [0.4, 0.5) | 763 | 0.438690 | [0.437570, 0.439736] | 0.463958 | [0.429708, 0.497384] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 64 | 0.274494 | [0.269805, 0.279266] | 0.281250 | [0.176471, 0.392884] | 2000 |
| Candidate B | [0.3, 0.4) | 319 | 0.350648 | [0.347509, 0.353822] | 0.310345 | [0.262525, 0.364199] | 2000 |
| Candidate B | [0.4, 0.5) | 765 | 0.435019 | [0.434020, 0.435994] | 0.464052 | [0.430294, 0.498024] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 75 | 0.283350 | [0.280648, 0.286109] | 0.253333 | [0.159420, 0.353846] | 2000 |
| Candidate C | [0.3, 0.4) | 276 | 0.348777 | [0.345368, 0.352377] | 0.326087 | [0.273722, 0.383520] | 2000 |
| Candidate C | [0.4, 0.5) | 797 | 0.436028 | [0.435094, 0.436920] | 0.455458 | [0.422463, 0.488345] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 96 | 0.275896 | [0.272115, 0.279696] | 0.281250 | [0.192308, 0.371438] | 2000 |
| Candidate D | [0.3, 0.4) | 290 | 0.357116 | [0.353974, 0.360491] | 0.331034 | [0.280000, 0.385172] | 2000 |
| Candidate D | [0.4, 0.5) | 762 | 0.439331 | [0.438207, 0.440492] | 0.458005 | [0.423925, 0.492522] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC0

871 matches. 309 half-time draws (35.48%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.234159 [0.229815, 0.238503] | 0.661277 [0.652527, 0.670027] |
| League | 0.500000 [0.500000, 0.500000] | 0.231050 [0.225143, 0.236957] | 0.654873 [0.642901, 0.666844] |
| Market | 0.557584 [0.520700, 0.596531] | 0.229000 [0.221898, 0.235948] | 0.650462 [0.635593, 0.665175] |
| Candidate A | 0.559404 [0.523158, 0.598396] | 0.228583 [0.221666, 0.235591] | 0.649323 [0.634711, 0.664033] |
| Candidate B | 0.559395 [0.523152, 0.598387] | 0.227448 [0.219883, 0.235006] | 0.646976 [0.631214, 0.662810] |
| Candidate C | 0.552598 [0.516850, 0.592277] | 0.227825 [0.220454, 0.235380] | 0.647733 [0.632303, 0.663548] |
| Candidate D | 0.561736 [0.524853, 0.602251] | 0.227451 [0.219978, 0.235109] | 0.647014 [0.631213, 0.663117] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.001820 | [-0.001800, 0.005596] | no difference shown | [-0.001847, 0.005596] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.001811 | [-0.001789, 0.005585] | no difference shown | [-0.001853, 0.005585] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.004987 | [-0.012884, 0.002549] | no difference shown | [-0.012884, 0.002549] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.004152 | [-0.006383, 0.014676] | no difference shown | [-0.006383, 0.014676] | no difference shown | 2000 |
| Candidate A | Brier | Market | -0.000417 | [-0.001320, 0.000432] | no difference shown | [-0.001291, 0.000897] | no difference shown | 2000 |
| Candidate B | Brier | Market | -0.001552 | [-0.002814, -0.000280] | better | [-0.002747, 0.000016] | no difference shown | 2000 |
| Candidate C | Brier | Market | -0.001175 | [-0.002520, 0.000167] | no difference shown | [-0.002430, 0.000422] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.001549 | [-0.002933, -0.000204] | better | [-0.002863, 0.000112] | no difference shown | 2000 |
| Candidate A | Log loss | Market | -0.001140 | [-0.003282, 0.000836] | no difference shown | [-0.003143, 0.001927] | no difference shown | 2000 |
| Candidate B | Log loss | Market | -0.003487 | [-0.006379, -0.000619] | better | [-0.006161, -0.000012] | better | 2000 |
| Candidate C | Log loss | Market | -0.002729 | [-0.006017, 0.000344] | no difference shown | [-0.005688, 0.000891] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.003449 | [-0.006630, -0.000425] | better | [-0.006373, 0.000366] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 871 | 0.427239 | [0.427239, 0.427239] | 0.354765 | [0.324914, 0.384615] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 871 | 0.401062 | [0.401062, 0.401062] | 0.354765 | [0.324914, 0.384615] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Market | [0.2, 0.3) | 65 | 0.254127 | [0.247782, 0.260188] | 0.215385 | [0.119403, 0.313474] | 2000 |
| Market | [0.3, 0.4) | 274 | 0.360169 | [0.357290, 0.362952] | 0.328467 | [0.272401, 0.382902] | 2000 |
| Market | [0.4, 0.5) | 529 | 0.433103 | [0.431270, 0.435071] | 0.385633 | [0.347085, 0.428006] | 2000 |
| Market | [0.5, 0.6) | 2 | 0.513678 | [0.513678, 0.513678] | 0.000000 | [0.000000, 0.000000] | 1734 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 1 | 0.188959 | [0.188959, 0.188959] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Candidate A | [0.2, 0.3) | 88 | 0.270381 | [0.265678, 0.274792] | 0.215909 | [0.134003, 0.301411] | 2000 |
| Candidate A | [0.3, 0.4) | 208 | 0.354609 | [0.350357, 0.358888] | 0.341346 | [0.278302, 0.405660] | 2000 |
| Candidate A | [0.4, 0.5) | 574 | 0.432829 | [0.431704, 0.434042] | 0.379791 | [0.342100, 0.420495] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 1 | 0.196257 | [0.196257, 0.196257] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Candidate B | [0.2, 0.3) | 94 | 0.271901 | [0.267812, 0.276038] | 0.223404 | [0.141301, 0.306840] | 2000 |
| Candidate B | [0.3, 0.4) | 288 | 0.360538 | [0.357058, 0.364235] | 0.329861 | [0.277952, 0.384615] | 2000 |
| Candidate B | [0.4, 0.5) | 488 | 0.417566 | [0.416692, 0.418497] | 0.393443 | [0.351845, 0.437785] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 101 | 0.275792 | [0.272854, 0.278705] | 0.247525 | [0.164946, 0.333333] | 2000 |
| Candidate C | [0.3, 0.4) | 235 | 0.359984 | [0.355931, 0.364221] | 0.336170 | [0.275989, 0.397262] | 2000 |
| Candidate C | [0.4, 0.5) | 535 | 0.417569 | [0.416754, 0.418460] | 0.383178 | [0.344620, 0.424595] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 1 | 0.195960 | [0.195960, 0.195960] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Candidate D | [0.2, 0.3) | 105 | 0.265503 | [0.261200, 0.269724] | 0.247619 | [0.166667, 0.326737] | 2000 |
| Candidate D | [0.3, 0.4) | 262 | 0.360585 | [0.356961, 0.364168] | 0.328244 | [0.272378, 0.383459] | 2000 |
| Candidate D | [0.4, 0.5) | 503 | 0.421476 | [0.420444, 0.422627] | 0.389662 | [0.349420, 0.433491] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC1

665 matches. 262 half-time draws (39.40%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239867 [0.234609, 0.245337] | 0.672774 [0.662184, 0.683793] |
| League | 0.500000 [0.500000, 0.500000] | 0.238806 [0.231630, 0.246273] | 0.670591 [0.656047, 0.685726] |
| Market | 0.496008 [0.452397, 0.539469] | 0.240581 [0.233926, 0.247362] | 0.674258 [0.660701, 0.687976] |
| Candidate A | 0.501108 [0.457874, 0.544927] | 0.240356 [0.234337, 0.246553] | 0.673811 [0.661626, 0.686431] |
| Candidate B | 0.501118 [0.457873, 0.544917] | 0.239668 [0.232799, 0.246695] | 0.672412 [0.658462, 0.686698] |
| Candidate C | 0.497713 [0.455352, 0.541588] | 0.239610 [0.232755, 0.246568] | 0.672288 [0.658311, 0.686453] |
| Candidate D | 0.496174 [0.452572, 0.541054] | 0.240044 [0.233413, 0.246917] | 0.673191 [0.659664, 0.687129] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Constant, League | 0.001108 | [-0.042126, 0.044927] | no difference shown | [-0.042126, 0.010033] | no difference shown | 2000 |
| Candidate B | AUC | Constant, League | 0.001118 | [-0.042127, 0.044917] | no difference shown | [-0.042127, 0.010074] | no difference shown | 2000 |
| Candidate C | AUC | Constant, League | -0.002287 | [-0.044648, 0.041588] | no difference shown | [-0.044648, 0.010692] | no difference shown | 2000 |
| Candidate D | AUC | Constant, League | -0.003826 | [-0.047428, 0.041054] | no difference shown | [-0.047428, 0.014178] | no difference shown | 2000 |
| Candidate A | Brier | League | 0.001550 | [-0.000937, 0.003853] | no difference shown | [-0.000186, 0.003853] | no difference shown | 2000 |
| Candidate B | Brier | League | 0.000862 | [-0.000950, 0.002520] | no difference shown | [-0.000424, 0.002619] | no difference shown | 2000 |
| Candidate C | Brier | League | 0.000804 | [-0.000876, 0.002393] | no difference shown | [-0.000411, 0.002443] | no difference shown | 2000 |
| Candidate D | Brier | League | 0.001238 | [-0.000578, 0.002955] | no difference shown | [-0.000062, 0.002968] | no difference shown | 2000 |
| Candidate A | Log loss | League | 0.003220 | [-0.001953, 0.008014] | no difference shown | [-0.000382, 0.008014] | no difference shown | 2000 |
| Candidate B | Log loss | League | 0.001821 | [-0.001977, 0.005305] | no difference shown | [-0.000892, 0.005531] | no difference shown | 2000 |
| Candidate C | Log loss | League | 0.001697 | [-0.001808, 0.005087] | no difference shown | [-0.000856, 0.005143] | no difference shown | 2000 |
| Candidate D | Log loss | League | 0.002600 | [-0.001218, 0.006177] | no difference shown | [-0.000115, 0.006206] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 665 | 0.427239 | [0.427239, 0.427239] | 0.393985 | [0.357857, 0.431579] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 665 | 0.400692 | [0.400692, 0.400692] | 0.393985 | [0.357857, 0.431579] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 1 | 0.271137 | [0.271137, 0.271137] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Market | [0.3, 0.4) | 175 | 0.380026 | [0.377138, 0.382547] | 0.411429 | [0.340201, 0.488382] | 2000 |
| Market | [0.4, 0.5) | 487 | 0.428441 | [0.426587, 0.430370] | 0.388090 | [0.344464, 0.431826] | 2000 |
| Market | [0.5, 0.6) | 2 | 0.523506 | [0.513678, 0.533333] | 0.500000 | [0.000000, 1.000000] | 1738 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 1 | 0.282957 | [0.282957, 0.282957] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Candidate A | [0.3, 0.4) | 101 | 0.377560 | [0.373262, 0.381460] | 0.405941 | [0.313725, 0.500000] | 2000 |
| Candidate A | [0.4, 0.5) | 563 | 0.428889 | [0.427744, 0.430182] | 0.392540 | [0.350626, 0.432812] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 1 | 0.285075 | [0.285075, 0.285075] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Candidate B | [0.3, 0.4) | 185 | 0.380735 | [0.378019, 0.383141] | 0.421622 | [0.352941, 0.496901] | 2000 |
| Candidate B | [0.4, 0.5) | 479 | 0.418693 | [0.417714, 0.419705] | 0.384134 | [0.340509, 0.428571] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 2 | 0.289849 | [0.279800, 0.299898] | 0.500000 | [0.000000, 1.000000] | 1741 |
| Candidate C | [0.3, 0.4) | 162 | 0.383198 | [0.380058, 0.385965] | 0.395062 | [0.320982, 0.471602] | 2000 |
| Candidate C | [0.4, 0.5) | 501 | 0.416619 | [0.415727, 0.417553] | 0.393214 | [0.350903, 0.435326] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 1 | 0.299208 | [0.299208, 0.299208] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Candidate D | [0.3, 0.4) | 165 | 0.382464 | [0.379740, 0.384975] | 0.400000 | [0.327160, 0.475904] | 2000 |
| Candidate D | [0.4, 0.5) | 499 | 0.420728 | [0.419691, 0.421848] | 0.392786 | [0.350407, 0.436592] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC2

671 matches. 269 half-time draws (40.09%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.240872 [0.235667, 0.246294] | 0.674799 [0.664315, 0.685720] |
| League | 0.500000 [0.500000, 0.500000] | 0.240419 [0.232219, 0.248961] | 0.673879 [0.657182, 0.691272] |
| Market | 0.501776 [0.457838, 0.544981] | 0.240841 [0.233333, 0.248771] | 0.674596 [0.659131, 0.690952] |
| Candidate A | 0.496407 [0.451826, 0.539969] | 0.241125 [0.234076, 0.248536] | 0.675292 [0.660738, 0.690371] |
| Candidate B | 0.496407 [0.451826, 0.539969] | 0.241205 [0.232466, 0.250305] | 0.675548 [0.657566, 0.694399] |
| Candidate C | 0.501267 [0.457220, 0.546634] | 0.240956 [0.232269, 0.249955] | 0.675047 [0.657245, 0.693552] |
| Candidate D | 0.516257 [0.472216, 0.561027] | 0.240612 [0.232047, 0.249458] | 0.674306 [0.656579, 0.692443] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.005368 | [-0.013722, 0.002948] | no difference shown | [-0.048174, 0.001975] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.005368 | [-0.013722, 0.002948] | no difference shown | [-0.048174, 0.001975] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.000509 | [-0.015337, 0.014106] | no difference shown | [-0.042780, 0.011505] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.014481 | [-0.013298, 0.042832] | no difference shown | [-0.028578, 0.036894] | no difference shown | 2000 |
| Candidate A | Brier | League | 0.000706 | [-0.002143, 0.003550] | no difference shown | [-0.000231, 0.003740] | no difference shown | 2000 |
| Candidate B | Brier | League | 0.000786 | [-0.001293, 0.002933] | no difference shown | [-0.000366, 0.004291] | no difference shown | 2000 |
| Candidate C | Brier | League | 0.000537 | [-0.001425, 0.002554] | no difference shown | [-0.000583, 0.003973] | no difference shown | 2000 |
| Candidate D | Brier | League | 0.000193 | [-0.001861, 0.002303] | no difference shown | [-0.000954, 0.003464] | no difference shown | 2000 |
| Candidate A | Log loss | League | 0.001413 | [-0.004640, 0.007496] | no difference shown | [-0.000436, 0.007979] | no difference shown | 2000 |
| Candidate B | Log loss | League | 0.001668 | [-0.002958, 0.006491] | no difference shown | [-0.000703, 0.009241] | no difference shown | 2000 |
| Candidate C | Log loss | League | 0.001168 | [-0.003182, 0.005653] | no difference shown | [-0.001218, 0.008620] | no difference shown | 2000 |
| Candidate D | Log loss | League | 0.000427 | [-0.004145, 0.005060] | no difference shown | [-0.001886, 0.007432] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 671 | 0.427239 | [0.427239, 0.427239] | 0.400894 | [0.365127, 0.438152] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 671 | 0.385366 | [0.385366, 0.385366] | 0.400894 | [0.365127, 0.438152] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 2 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1700 |
| Market | [0.2, 0.3) | 10 | 0.258845 | [0.240407, 0.271137] | 0.500000 | [0.166667, 0.833333] | 2000 |
| Market | [0.3, 0.4) | 244 | 0.377722 | [0.375043, 0.380193] | 0.409836 | [0.348737, 0.471870] | 2000 |
| Market | [0.4, 0.5) | 415 | 0.416839 | [0.416036, 0.417649] | 0.395181 | [0.348441, 0.441320] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 1 | 0.188519 | [0.188519, 0.188519] | 0.000000 | [0.000000, 0.000000] | 1248 |
| Candidate A | [0.2, 0.3) | 15 | 0.267647 | [0.251943, 0.282131] | 0.333333 | [0.090909, 0.600000] | 2000 |
| Candidate A | [0.3, 0.4) | 150 | 0.373534 | [0.369547, 0.377433] | 0.453333 | [0.373331, 0.536923] | 2000 |
| Candidate A | [0.4, 0.5) | 505 | 0.421329 | [0.420456, 0.422219] | 0.388119 | [0.346445, 0.429430] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 1 | 0.189886 | [0.189886, 0.189886] | 0.000000 | [0.000000, 0.000000] | 1248 |
| Candidate B | [0.2, 0.3) | 19 | 0.267949 | [0.254912, 0.280447] | 0.368421 | [0.142857, 0.590909] | 2000 |
| Candidate B | [0.3, 0.4) | 502 | 0.379726 | [0.377842, 0.381442] | 0.394422 | [0.351884, 0.438274] | 2000 |
| Candidate B | [0.4, 0.5) | 149 | 0.405585 | [0.405023, 0.406202] | 0.429530 | [0.352941, 0.507471] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 21 | 0.270554 | [0.261170, 0.280213] | 0.285714 | [0.095238, 0.500000] | 2000 |
| Candidate C | [0.3, 0.4) | 530 | 0.381987 | [0.380329, 0.383568] | 0.400000 | [0.358627, 0.440688] | 2000 |
| Candidate C | [0.4, 0.5) | 120 | 0.405139 | [0.404470, 0.405850] | 0.425000 | [0.339793, 0.512200] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 14 | 0.263975 | [0.248494, 0.278654] | 0.285714 | [0.062500, 0.545707] | 2000 |
| Candidate D | [0.3, 0.4) | 429 | 0.377806 | [0.375854, 0.379773] | 0.386946 | [0.341567, 0.433826] | 2000 |
| Candidate D | [0.4, 0.5) | 228 | 0.408355 | [0.407572, 0.409181] | 0.434211 | [0.372873, 0.497909] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC3

661 matches. 254 half-time draws (38.43%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238452 [0.232949, 0.243956] | 0.669925 [0.658839, 0.681011] |
| League | 0.500000 [0.500000, 0.500000] | 0.236609 [0.227708, 0.245511] | 0.666122 [0.647979, 0.684265] |
| Market | 0.532575 [0.487631, 0.574937] | 0.236953 [0.230334, 0.243667] | 0.666832 [0.653402, 0.680435] |
| Candidate A | 0.531970 [0.484499, 0.577504] | 0.237551 [0.231432, 0.243668] | 0.668085 [0.655720, 0.680512] |
| Candidate B | 0.531980 [0.484499, 0.577514] | 0.236372 [0.228215, 0.244699] | 0.665640 [0.648959, 0.682625] |
| Candidate C | 0.533015 [0.486310, 0.577652] | 0.236439 [0.228261, 0.244765] | 0.665793 [0.649152, 0.682802] |
| Candidate D | 0.551752 [0.505403, 0.596144] | 0.235355 [0.227161, 0.243722] | 0.663459 [0.646710, 0.680517] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000605 | [-0.010948, 0.009905] | no difference shown | [-0.016145, 0.009846] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000595 | [-0.010919, 0.009923] | no difference shown | [-0.016145, 0.009887] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.000440 | [-0.016063, 0.016882] | no difference shown | [-0.019151, 0.016321] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.019177 | [-0.007053, 0.044361] | no difference shown | [-0.008147, 0.044152] | no difference shown | 2000 |
| Candidate A | Brier | League | 0.000942 | [-0.002146, 0.004087] | no difference shown | [-0.000070, 0.004087] | no difference shown | 2000 |
| Candidate B | Brier | League | -0.000238 | [-0.001564, 0.001124] | no difference shown | [-0.000794, 0.001528] | no difference shown | 2000 |
| Candidate C | Brier | League | -0.000170 | [-0.001394, 0.001043] | no difference shown | [-0.000667, 0.001504] | no difference shown | 2000 |
| Candidate D | Brier | League | -0.001254 | [-0.002663, 0.000100] | no difference shown | [-0.001970, 0.000571] | no difference shown | 2000 |
| Candidate A | Log loss | League | 0.001962 | [-0.004430, 0.008489] | no difference shown | [-0.000127, 0.008489] | no difference shown | 2000 |
| Candidate B | Log loss | League | -0.000482 | [-0.003286, 0.002390] | no difference shown | [-0.001695, 0.003202] | no difference shown | 2000 |
| Candidate C | Log loss | League | -0.000329 | [-0.002933, 0.002222] | no difference shown | [-0.001387, 0.003191] | no difference shown | 2000 |
| Candidate D | Log loss | League | -0.002664 | [-0.005615, 0.000186] | no difference shown | [-0.004187, 0.001209] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 661 | 0.427239 | [0.427239, 0.427239] | 0.384266 | [0.346445, 0.422088] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 661 | 0.382320 | [0.382320, 0.382320] | 0.384266 | [0.346445, 0.422088] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 168 | 0.386971 | [0.384866, 0.389042] | 0.351190 | [0.280195, 0.425303] | 2000 |
| Market | [0.4, 0.5) | 493 | 0.419803 | [0.418664, 0.421068] | 0.395538 | [0.351240, 0.439518] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.3, 0.4) | 62 | 0.381253 | [0.375935, 0.386528] | 0.322581 | [0.203704, 0.433983] | 2000 |
| Candidate A | [0.4, 0.5) | 599 | 0.423001 | [0.421941, 0.424037] | 0.390651 | [0.351840, 0.429990] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.3, 0.4) | 496 | 0.384734 | [0.383452, 0.386018] | 0.370968 | [0.329924, 0.412391] | 2000 |
| Candidate B | [0.4, 0.5) | 165 | 0.406504 | [0.405696, 0.407384] | 0.424242 | [0.347560, 0.502959] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.3, 0.4) | 530 | 0.385759 | [0.384669, 0.386830] | 0.377358 | [0.336465, 0.418793] | 2000 |
| Candidate C | [0.4, 0.5) | 131 | 0.406132 | [0.405363, 0.406949] | 0.412214 | [0.330882, 0.500000] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 503 | 0.382094 | [0.380740, 0.383357] | 0.371769 | [0.331371, 0.415023] | 2000 |
| Candidate D | [0.4, 0.5) | 158 | 0.408596 | [0.407442, 0.409770] | 0.424051 | [0.345906, 0.506252] | 2000 |
| Candidate D | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SP1

1,433 matches. 635 half-time draws (44.31%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.247018 [0.243260, 0.250676] | 0.687178 [0.679610, 0.694547] |
| League | 0.500000 [0.500000, 0.500000] | 0.247248 [0.243177, 0.251213] | 0.687650 [0.679438, 0.695646] |
| Market | 0.573541 [0.545025, 0.602266] | 0.243531 [0.238620, 0.248166] | 0.680117 [0.669867, 0.689664] |
| Candidate A | 0.573339 [0.544724, 0.602471] | 0.244273 [0.239426, 0.248921] | 0.681598 [0.671584, 0.691273] |
| Candidate B | 0.573338 [0.544734, 0.602474] | 0.244277 [0.239659, 0.248784] | 0.681576 [0.672117, 0.690700] |
| Candidate C | 0.574777 [0.546338, 0.604009] | 0.244412 [0.239872, 0.248765] | 0.681872 [0.672572, 0.690758] |
| Candidate D | 0.575962 [0.546554, 0.605616] | 0.243826 [0.239132, 0.248433] | 0.680693 [0.670991, 0.690185] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.000202 | [-0.002718, 0.002205] | no difference shown | [-0.002718, 0.002205] | no difference shown | 2000 |
| Candidate B | AUC | Market | -0.000203 | [-0.002710, 0.002199] | no difference shown | [-0.002710, 0.002199] | no difference shown | 2000 |
| Candidate C | AUC | Market | 0.001235 | [-0.003257, 0.005836] | no difference shown | [-0.003257, 0.005836] | no difference shown | 2000 |
| Candidate D | AUC | Market | 0.002420 | [-0.006793, 0.011793] | no difference shown | [-0.006793, 0.011793] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000742 | [-0.000026, 0.001543] | no difference shown | [-0.000015, 0.001543] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000746 | [-0.000148, 0.001612] | no difference shown | [-0.000131, 0.001612] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000880 | [-0.000162, 0.001950] | no difference shown | [-0.000146, 0.001950] | no difference shown | 2000 |
| Candidate D | Brier | Market | 0.000295 | [-0.000737, 0.001224] | no difference shown | [-0.000717, 0.001224] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.001481 | [-0.000108, 0.003162] | no difference shown | [-0.000074, 0.003162] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.001459 | [-0.000407, 0.003284] | no difference shown | [-0.000366, 0.003284] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.001755 | [-0.000418, 0.003991] | no difference shown | [-0.000388, 0.003991] | no difference shown | 2000 |
| Candidate D | Log loss | Market | 0.000576 | [-0.001608, 0.002521] | no difference shown | [-0.001583, 0.002521] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1433 | 0.427239 | [0.427239, 0.427239] | 0.443126 | [0.417306, 0.468266] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1433 | 0.421151 | [0.421151, 0.421151] | 0.443126 | [0.417306, 0.468266] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 30 | 0.262553 | [0.254205, 0.269382] | 0.300000 | [0.135090, 0.461538] | 2000 |
| Market | [0.3, 0.4) | 444 | 0.367573 | [0.365517, 0.369769] | 0.371622 | [0.326190, 0.418185] | 2000 |
| Market | [0.4, 0.5) | 918 | 0.446265 | [0.444399, 0.448087] | 0.476035 | [0.442997, 0.507659] | 2000 |
| Market | [0.5, 0.6) | 41 | 0.517727 | [0.514852, 0.520638] | 0.585366 | [0.428571, 0.736873] | 2000 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 50 | 0.277059 | [0.271571, 0.282101] | 0.340000 | [0.207517, 0.470629] | 2000 |
| Candidate A | [0.3, 0.4) | 326 | 0.364926 | [0.362069, 0.368010] | 0.371166 | [0.318577, 0.422625] | 2000 |
| Candidate A | [0.4, 0.5) | 1057 | 0.439829 | [0.438666, 0.440980] | 0.470199 | [0.439373, 0.499035] | 2000 |
| Candidate A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 29 | 0.281948 | [0.276079, 0.287375] | 0.310345 | [0.137931, 0.481481] | 2000 |
| Candidate B | [0.3, 0.4) | 287 | 0.361596 | [0.358634, 0.364766] | 0.369338 | [0.312925, 0.424125] | 2000 |
| Candidate B | [0.4, 0.5) | 1117 | 0.438122 | [0.437028, 0.439227] | 0.465533 | [0.436094, 0.493166] | 2000 |
| Candidate B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 27 | 0.285337 | [0.281748, 0.288541] | 0.333333 | [0.153846, 0.521739] | 2000 |
| Candidate C | [0.3, 0.4) | 241 | 0.356958 | [0.353527, 0.360662] | 0.360996 | [0.302116, 0.420002] | 2000 |
| Candidate C | [0.4, 0.5) | 1165 | 0.438376 | [0.437347, 0.439396] | 0.462661 | [0.433817, 0.490941] | 2000 |
| Candidate C | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 48 | 0.279278 | [0.274671, 0.283701] | 0.354167 | [0.219512, 0.489362] | 2000 |
| Candidate D | [0.3, 0.4) | 279 | 0.362351 | [0.358890, 0.365738] | 0.358423 | [0.305368, 0.415731] | 2000 |
| Candidate D | [0.4, 0.5) | 1105 | 0.443076 | [0.441794, 0.444353] | 0.468778 | [0.438977, 0.496941] | 2000 |
| Candidate D | [0.5, 0.6) | 1 | 0.501443 | [0.501443, 0.501443] | 0.000000 | [0.000000, 0.000000] | 1270 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SP2

1,734 matches. 810 half-time draws (46.71%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.250511 [0.246986, 0.253953] | 0.694214 [0.687114, 0.701149] |
| League | 0.500000 [0.500000, 0.500000] | 0.248954 [0.247077, 0.250787] | 0.691054 [0.687292, 0.694728] |
| Market | 0.541876 [0.514999, 0.567729] | 0.247917 [0.245010, 0.250853] | 0.688971 [0.683074, 0.694921] |
| Candidate A | 0.537146 [0.510040, 0.563260] | 0.248627 [0.245689, 0.251585] | 0.690403 [0.684485, 0.696361] |
| Candidate B | 0.537150 [0.510056, 0.563263] | 0.248073 [0.246056, 0.250125] | 0.689283 [0.685228, 0.693419] |
| Candidate C | 0.534091 [0.506989, 0.559886] | 0.248234 [0.246328, 0.250173] | 0.689610 [0.685784, 0.693528] |
| Candidate D | 0.540041 [0.513534, 0.567239] | 0.247877 [0.245816, 0.249934] | 0.688890 [0.684749, 0.693018] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | -0.004731 | [-0.008276, -0.001078] | worse | [-0.008305, -0.001078] | worse | 2000 |
| Candidate B | AUC | Market | -0.004726 | [-0.008271, -0.001076] | worse | [-0.008306, -0.001076] | worse | 2000 |
| Candidate C | AUC | Market | -0.007786 | [-0.014112, -0.001424] | worse | [-0.014113, -0.001424] | worse | 2000 |
| Candidate D | AUC | Market | -0.001836 | [-0.013342, 0.010937] | no difference shown | [-0.013342, 0.010937] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000710 | [-0.000104, 0.001535] | no difference shown | [0.000018, 0.001575] | worse | 2000 |
| Candidate B | Brier | Market | 0.000157 | [-0.000840, 0.001150] | no difference shown | [-0.000542, 0.001150] | no difference shown | 2000 |
| Candidate C | Brier | Market | 0.000317 | [-0.000808, 0.001439] | no difference shown | [-0.000464, 0.001439] | no difference shown | 2000 |
| Candidate D | Brier | Market | -0.000039 | [-0.001134, 0.001022] | no difference shown | [-0.000870, 0.001022] | no difference shown | 2000 |
| Candidate A | Log loss | Market | 0.001433 | [-0.000205, 0.003093] | no difference shown | [0.000034, 0.003194] | worse | 2000 |
| Candidate B | Log loss | Market | 0.000313 | [-0.001737, 0.002344] | no difference shown | [-0.001097, 0.002344] | no difference shown | 2000 |
| Candidate C | Log loss | Market | 0.000640 | [-0.001669, 0.002921] | no difference shown | [-0.000949, 0.002921] | no difference shown | 2000 |
| Candidate D | Log loss | Market | -0.000081 | [-0.002316, 0.002100] | no difference shown | [-0.001759, 0.002100] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1734 | 0.427239 | [0.427239, 0.427239] | 0.467128 | [0.442907, 0.490787] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1734 | 0.461252 | [0.461252, 0.461252] | 0.467128 | [0.442907, 0.490787] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 164 | 0.379646 | [0.376646, 0.382571] | 0.378049 | [0.305174, 0.450876] | 2000 |
| Market | [0.4, 0.5) | 1469 | 0.453780 | [0.452351, 0.455267] | 0.471069 | [0.445736, 0.497601] | 2000 |
| Market | [0.5, 0.6) | 98 | 0.517034 | [0.515572, 0.518693] | 0.551020 | [0.447368, 0.647632] | 2000 |
| Market | [0.6, 0.7) | 3 | 0.600000 | [0.600000, 0.600000] | 0.666667 | [0.000000, 1.000000] | 1904 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.3, 0.4) | 112 | 0.378754 | [0.374613, 0.382731] | 0.392857 | [0.304348, 0.485156] | 2000 |
| Candidate A | [0.4, 0.5) | 1619 | 0.446771 | [0.445900, 0.447645] | 0.471896 | [0.446768, 0.496591] | 2000 |
| Candidate A | [0.5, 0.6) | 3 | 0.531838 | [0.502883, 0.586615] | 0.666667 | [0.000000, 1.000000] | 1904 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.3, 0.4) | 35 | 0.379365 | [0.372872, 0.385109] | 0.371429 | [0.206897, 0.536632] | 2000 |
| Candidate B | [0.4, 0.5) | 1683 | 0.463959 | [0.463055, 0.464825] | 0.468806 | [0.443714, 0.493167] | 2000 |
| Candidate B | [0.5, 0.6) | 16 | 0.512608 | [0.505312, 0.525469] | 0.500000 | [0.260598, 0.750000] | 2000 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.3, 0.4) | 25 | 0.369264 | [0.361046, 0.377000] | 0.480000 | [0.285603, 0.681818] | 2000 |
| Candidate C | [0.4, 0.5) | 1690 | 0.465030 | [0.464244, 0.465836] | 0.466864 | [0.442080, 0.491156] | 2000 |
| Candidate C | [0.5, 0.6) | 19 | 0.512003 | [0.505792, 0.521464] | 0.473684 | [0.250000, 0.705882] | 2000 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.3, 0.4) | 33 | 0.380201 | [0.374690, 0.385201] | 0.363636 | [0.205128, 0.535714] | 2000 |
| Candidate D | [0.4, 0.5) | 1649 | 0.463668 | [0.462665, 0.464646] | 0.465130 | [0.440552, 0.489272] | 2000 |
| Candidate D | [0.5, 0.6) | 52 | 0.507233 | [0.504577, 0.511043] | 0.596154 | [0.466638, 0.731707] | 2000 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League T1

1,277 matches. 496 half-time draws (38.84%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239055 [0.235181, 0.242702] | 0.671140 [0.663335, 0.678485] |
| League | 0.500000 [0.500000, 0.500000] | 0.239248 [0.235502, 0.242774] | 0.671533 [0.663991, 0.678632] |
| Market | 0.578124 [0.546171, 0.609698] | 0.233322 [0.228052, 0.238664] | 0.658938 [0.648223, 0.669896] |
| Candidate A | 0.578270 [0.544957, 0.609967] | 0.233633 [0.228686, 0.238731] | 0.659567 [0.649454, 0.670045] |
| Candidate B | 0.578268 [0.544957, 0.609971] | 0.234313 [0.229849, 0.238915] | 0.661092 [0.652021, 0.670541] |
| Candidate C | 0.576485 [0.543422, 0.608434] | 0.234643 [0.230339, 0.238996] | 0.661800 [0.653043, 0.670624] |
| Candidate D | 0.572408 [0.538931, 0.604007] | 0.234543 [0.230057, 0.239097] | 0.661553 [0.652340, 0.670903] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A | AUC | Market | 0.000146 | [-0.004689, 0.004604] | no difference shown | [-0.004689, 0.004604] | no difference shown | 2000 |
| Candidate B | AUC | Market | 0.000143 | [-0.004694, 0.004604] | no difference shown | [-0.004694, 0.004604] | no difference shown | 2000 |
| Candidate C | AUC | Market | -0.001639 | [-0.009532, 0.005792] | no difference shown | [-0.009532, 0.005792] | no difference shown | 2000 |
| Candidate D | AUC | Market | -0.005717 | [-0.020025, 0.007556] | no difference shown | [-0.020025, 0.007556] | no difference shown | 2000 |
| Candidate A | Brier | Market | 0.000311 | [-0.000266, 0.000917] | no difference shown | [-0.000266, 0.000917] | no difference shown | 2000 |
| Candidate B | Brier | Market | 0.000991 | [0.000129, 0.001931] | worse | [0.000129, 0.001931] | worse | 2000 |
| Candidate C | Brier | Market | 0.001321 | [0.000228, 0.002462] | worse | [0.000228, 0.002462] | worse | 2000 |
| Candidate D | Brier | Market | 0.001221 | [0.000213, 0.002252] | worse | [0.000213, 0.002252] | worse | 2000 |
| Candidate A | Log loss | Market | 0.000630 | [-0.000595, 0.001912] | no difference shown | [-0.000595, 0.001912] | no difference shown | 2000 |
| Candidate B | Log loss | Market | 0.002154 | [0.000325, 0.004117] | worse | [0.000325, 0.004117] | worse | 2000 |
| Candidate C | Log loss | Market | 0.002863 | [0.000582, 0.005269] | worse | [0.000582, 0.005269] | worse | 2000 |
| Candidate D | Log loss | Market | 0.002615 | [0.000489, 0.004774] | worse | [0.000489, 0.004774] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1277 | 0.427239 | [0.427239, 0.427239] | 0.388410 | [0.361785, 0.413469] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1277 | 0.429648 | [0.429648, 0.429648] | 0.388410 | [0.361785, 0.413469] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 33 | 0.264222 | [0.256871, 0.269810] | 0.181818 | [0.062500, 0.321457] | 2000 |
| Market | [0.3, 0.4) | 458 | 0.369389 | [0.367246, 0.371525] | 0.331878 | [0.290386, 0.373920] | 2000 |
| Market | [0.4, 0.5) | 783 | 0.423419 | [0.422379, 0.424541] | 0.429119 | [0.394206, 0.463131] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1255 |
| Market | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.2, 0.3) | 40 | 0.275357 | [0.269131, 0.280653] | 0.200000 | [0.083333, 0.333333] | 2000 |
| Candidate A | [0.3, 0.4) | 327 | 0.364186 | [0.361284, 0.367197] | 0.290520 | [0.243901, 0.339939] | 2000 |
| Candidate A | [0.4, 0.5) | 908 | 0.426327 | [0.425510, 0.427164] | 0.431718 | [0.398895, 0.462058] | 2000 |
| Candidate A | [0.5, 0.6) | 2 | 0.544677 | [0.519356, 0.569999] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Candidate A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.2, 0.3) | 19 | 0.283781 | [0.275269, 0.291035] | 0.157895 | [0.000000, 0.347826] | 2000 |
| Candidate B | [0.3, 0.4) | 276 | 0.365218 | [0.362075, 0.368263] | 0.271739 | [0.221810, 0.325592] | 2000 |
| Candidate B | [0.4, 0.5) | 980 | 0.431959 | [0.431118, 0.432812] | 0.425510 | [0.394366, 0.454366] | 2000 |
| Candidate B | [0.5, 0.6) | 2 | 0.540198 | [0.517481, 0.562915] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Candidate B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.2, 0.3) | 12 | 0.285192 | [0.278621, 0.291561] | 0.166667 | [0.000000, 0.400000] | 2000 |
| Candidate C | [0.3, 0.4) | 226 | 0.361796 | [0.357904, 0.365698] | 0.274336 | [0.217386, 0.333333] | 2000 |
| Candidate C | [0.4, 0.5) | 1037 | 0.432825 | [0.432086, 0.433608] | 0.415622 | [0.386148, 0.444239] | 2000 |
| Candidate C | [0.5, 0.6) | 2 | 0.540909 | [0.519587, 0.562230] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Candidate C | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate C | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.2, 0.3) | 24 | 0.284953 | [0.279273, 0.289397] | 0.166667 | [0.037004, 0.333333] | 2000 |
| Candidate D | [0.3, 0.4) | 284 | 0.364674 | [0.361582, 0.367955] | 0.292254 | [0.240671, 0.345520] | 2000 |
| Candidate D | [0.4, 0.5) | 967 | 0.433587 | [0.432614, 0.434622] | 0.421923 | [0.390894, 0.451584] | 2000 |
| Candidate D | [0.5, 0.6) | 2 | 0.539919 | [0.518773, 0.561065] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Candidate D | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Candidate D | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>
