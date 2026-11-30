# Проверки гипотез по типам ошибок

Проверки с пометкой hindsight используют информацию из месяца t, недоступную на момент прогноза. День первой продажи берётся из sales_train.csv (первая запись с item_cnt_day > 0).

| type | check | group | n | metric | value |
|---|---|---|---|---|---|
| T1 | new items, item-month level (mean over shops): Spearman pred vs y | all | 1445 | spearman | 0.5979 |
| T1 | new items: sum pred / sum y | top 10% by y | 145 | ratio | 0.4788 |
| T1 | new items: sum pred / sum y | other 90% | 1300 | ratio | 2.6352 |
| T1 | new items by n_siblings (4 = 4+) | 1 | 51409 | bias | 0.0418 |
| T1 | new items by n_siblings (4 = 4+) | 1 | 51409 | rmse | 1.1250 |
| T1 | new items by n_siblings (4 = 4+) | 2 | 5363 | bias | 0.0393 |
| T1 | new items by n_siblings (4 = 4+) | 2 | 5363 | rmse | 2.6950 |
| T1 | new items by n_siblings (4 = 4+) | 3 | 1910 | bias | 0.3366 |
| T1 | new items by n_siblings (4 = 4+) | 3 | 1910 | rmse | 2.4598 |
| T1 | new items by n_siblings (4 = 4+) | 4 | 2771 | bias | -0.1036 |
| T1 | new items by n_siblings (4 = 4+) | 4 | 2771 | rmse | 4.3709 |
| T2 | bias and RMSE by item age (0 = new) | age 0 | 61453 | bias | 0.0442 |
| T2 | bias and RMSE by item age (0 = new) | age 0 | 61453 | rmse | 1.6560 |
| T2 | bias and RMSE by item age (0 = new) | age 1 | 40749 | bias | 0.0472 |
| T2 | bias and RMSE by item age (0 = new) | age 1 | 40749 | rmse | 1.3139 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 1 | 15822 | bias | 0.0738 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 1 | 15822 | rmse | 1.8609 |
| T2 | bias and RMSE by item age (0 = new) | age 2 | 37982 | bias | -0.0081 |
| T2 | bias and RMSE by item age (0 = new) | age 2 | 37982 | rmse | 0.9457 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 2 | 20737 | bias | -0.0026 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 2 | 20737 | rmse | 1.2396 |
| T2 | bias and RMSE by item age (0 = new) | age 3 | 35148 | bias | -0.0251 |
| T2 | bias and RMSE by item age (0 = new) | age 3 | 35148 | rmse | 0.8766 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 3 | 17584 | bias | -0.0403 |
| T2 | same, items with item_mean_lag_1 >= 0.256 (Q3 of known items; new items have no lag) | age 3 | 17584 | rmse | 1.1798 |
| T2 | age 1, item level: median y_t / item_mean_lag_1 | all age-1 items | 956 | median_ratio_y | 1.1859 |
| T2 | age 1, item level: median pred / item_mean_lag_1 | all age-1 items | 956 | median_ratio_pred | 1.8681 |
| T2 | age 1, item level: median y_t / item_mean_lag_1 | lag >= 0.256 | 371 | median_ratio_y | 0.8458 |
| T2 | age 1, item level: median pred / item_mean_lag_1 | lag >= 0.256 | 371 | median_ratio_pred | 1.1472 |
| T2 | share of rows with y == 0 that are type T2 | y == 0 | 81538 | share_rows | 0.0859 |
| T2 | share of SE of rows with y == 0 that comes from type T2 | y == 0 | 81538 | share_se | 0.4033 |
| T2 | share of rows with y > 0 that are type T2 | y > 0 | 4602 | share_rows | 0.0289 |
| T2 | share of SE of rows with y > 0 that comes from type T2 | y > 0 | 4602 | share_se | 0.0490 |
| T2 | age 1 items with item_mean_lag_1 > 0: number of items with lag >= Q3 (value) among all such items (n) | age 1 | 956 | n_items_above_q3 | 371.0000 |
| T2 | new items first sold in their release month: median day of month of first sale | new items | 1438 | median_day | 16.0000 |
| T2 | new items first sold in their release month: share with first sale after the 10th | new items | 1438 | share_after_10 | 0.6648 |
| T2 | age 1, item level, by day of first sale in the release month: median y_t / item_mean_lag_1 | first sale day <= 10 | 257 | median_ratio_y | 0.7777 |
| T2 | age 1, item level, by day of first sale in the release month: median pred / item_mean_lag_1 | first sale day <= 10 | 257 | median_ratio_pred | 1.3162 |
| T2 | age 1, item level, by day of first sale in the release month: median y_t / item_mean_lag_1 | first sale day > 10 | 699 | median_ratio_y | 1.6364 |
| T2 | age 1, item level, by day of first sale in the release month: median pred / item_mean_lag_1 | first sale day > 10 | 699 | median_ratio_pred | 2.2229 |
| T2 | new items with T2 SE > T1 SE (item level): share with first sale after the 25th of the release month | new items, T2 SE > T1 SE | 861 | share_after_25 | 0.2497 |
| T2 | all new items (item level): share with first sale after the 25th of the release month | new items | 1438 | share_after_25 | 0.1773 |
| T2 | item 4719 (Mad Max PC): day of month of first sale | item 4719 | 1 | day | 1.0000 |
| T2 | item 4719 (Mad Max PC): month (date_block_num) of first sale | item 4719 | 1 | date_block_num | 32.0000 |
| T3 | share of items whose mean price in t is >= 10% below t-1 (hindsight: price of month t) | items with T3 rows | 221 | share_price_drop | 0.4480 |
| T3 | share of items whose mean price in t is >= 10% below t-1 (hindsight: price of month t) | known items without spike | 20245 | share_price_drop | 0.0925 |
| T4 | all rows by shop-size quartile | Q1 small | 286143 | bias | 0.0022 |
| T4 | all rows by shop-size quartile | Q1 small | 286143 | rmse | 0.5526 |
| T4 | all rows by shop-size quartile | Q2 | 275754 | bias | 0.0000 |
| T4 | all rows by shop-size quartile | Q2 | 275754 | rmse | 0.6337 |
| T4 | all rows by shop-size quartile | Q3 | 260130 | bias | -0.0044 |
| T4 | all rows by shop-size quartile | Q3 | 260130 | rmse | 0.7214 |
| T4 | all rows by shop-size quartile | Q4 large | 286143 | bias | 0.0023 |
| T4 | all rows by shop-size quartile | Q4 large | 286143 | rmse | 1.0314 |
| T4 | share of T4 SE by shop-size quartile | Q1 small | 21758 | share_se | 0.1464 |
| T4 | share of T4 SE by shop-size quartile | Q2 | 23401 | share_se | 0.1843 |
| T4 | share of T4 SE by shop-size quartile | Q3 | 28687 | share_se | 0.2159 |
| T4 | share of T4 SE by shop-size quartile | Q4 large | 51365 | share_se | 0.4535 |
| T4 | rows with y == 20 (clip) | y == 20 | 872 | bias | -8.8901 |
| T4 | rows with y == 20 (clip) | y == 20 | 872 | rmse | 10.8011 |
| T4 | share of T4 SE from rows with y == 20 | y == 20 | 487 | share_se | 0.1080 |
| T4 | rows with y == 20 by error type | T1 | 281 | rows | 281.0000 |
| T4 | rows with y == 20 by error type | T2 | 0 | rows | 0.0000 |
| T4 | rows with y == 20 by error type | T3 | 73 | rows | 73.0000 |
| T4 | rows with y == 20 by error type | T4 | 487 | rows | 487.0000 |
| T4 | rows with y == 20 by error type | T5 | 31 | rows | 31.0000 |
| T5 | share of T5 rows with y == 0 | T5 | 883359 | share | 0.9822 |
| T5 | T5 rows with y == 0: pair never sold before (pair_age == -1) | y == 0 | 867601 | share | 0.4370 |
| T5 | T5 rows with y == 0: pair_last_sale_ago > 6 | y == 0 | 867601 | share | 0.2285 |
| T5 | T5 rows with y == 0, months before the last one: pair has no sales in months t+1..33 (hindsight) | y == 0 | 697380 | share | 0.8628 |
