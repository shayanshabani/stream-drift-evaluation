| Config         | Stream             |   Resets |   TP |   FP |   Missed |   Precision |   Recall |    F1 |   Mean delay |
|:---------------|:-------------------|---------:|-----:|-----:|---------:|------------:|---------:|------:|-------------:|
| HT+HDDMAverage | S1_AGR_Abrupt      |        4 |    3 |    1 |        1 |       0.750 |    0.750 | 0.750 |      149.000 |
| HT+HDDMAverage | S2_SEA_Gradual     |        4 |    3 |    1 |        1 |       0.750 |    0.750 | 0.750 |     3548.000 |
| HT+HDDMAverage | S3_LED_Mixed       |       12 |    6 |    6 |        0 |       0.500 |    1.000 | 0.667 |      642.250 |
| HT+HDDMAverage | Pooled (12 drifts) |       20 |   12 |    8 |        2 |       0.600 |    0.833 | 0.698 |     1366.000 |
| HT+CUSUM       | S1_AGR_Abrupt      |        3 |    3 |    0 |        1 |       1.000 |    0.750 | 0.857 |      300.000 |
| HT+CUSUM       | S2_SEA_Gradual     |        4 |    4 |    0 |        0 |       1.000 |    1.000 | 1.000 |     3677.250 |
| HT+CUSUM       | S3_LED_Mixed       |        9 |    4 |    5 |        0 |       0.444 |    1.000 | 0.615 |      995.250 |
| HT+CUSUM       | Pooled (12 drifts) |       16 |   11 |    5 |        1 |       0.688 |    0.917 | 0.786 |     1780.909 |
| HT+ADWIN       | S1_AGR_Abrupt      |       14 |   14 |    0 |        1 |       1.000 |    0.750 | 0.857 |      117.333 |
| HT+ADWIN       | S2_SEA_Gradual     |       16 |   10 |    6 |        1 |       0.625 |    0.750 | 0.682 |     3054.667 |
| HT+ADWIN       | S3_LED_Mixed       |       30 |   18 |   12 |        0 |       0.600 |    1.000 | 0.750 |     1154.000 |
| HT+ADWIN       | Pooled (12 drifts) |       60 |   42 |   18 |        2 |       0.700 |    0.833 | 0.761 |     1413.200 |
| HT+Oracle      | S1_AGR_Abrupt      |        4 |    4 |    0 |        0 |       1.000 |    1.000 | 1.000 |        0.000 |
| HT+Oracle      | S2_SEA_Gradual     |        4 |    4 |    0 |        0 |       1.000 |    1.000 | 1.000 |     2500.000 |
| HT+Oracle      | S3_LED_Mixed       |        4 |    4 |    0 |        0 |       1.000 |    1.000 | 1.000 |     1250.000 |
| HT+Oracle      | Pooled (12 drifts) |       12 |   12 |    0 |        0 |       1.000 |    1.000 | 1.000 |     1250.000 |
