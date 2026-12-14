# Агрегированные результаты моделей

- **Дата формирования (UTC):** 2026-12-14T05:11:56+00:00
- **Количество моделей:** 28
- **Метрика сравнения:** r2

## Параметры кросс-валидации

- **Тип кросс-валидации:** KFold
- **Количество фолдов (n_splits):** 10
- **Перемешивание (shuffle):** True
- **Random state:** 3402

## ТОП-10 моделей по test_score_mean

| Ранг | Pipeline | test_score_mean | test_score_std | val_score | Гиперпараметры |
|---:|---|---:|---:|---:|---|
| 1 | CatBoostRegressor | 0.980464 | 0.00444593 | 0.982714 | `{"model__iterations": 312, "model__depth": 4, "model__learning_rate": 0.09506538884311991, "model__l2_leaf_reg": 3.1061489538342664, "model__bagging_temperature": 0.03587721438769885}` |
| 2 | XGBRegressor | 0.979495 | 0.00406277 | 0.983572 | `{"model__n_estimators": 397, "model__max_depth": 4, "model__learning_rate": 0.05740837950473991, "model__subsample": 0.6655810102253799, "model__colsample_bytree": 0.6139250614447487}` |
| 3 | LGBMRegressor | 0.976573 | 0.00617867 | 0.98053 | `{"model__n_estimators": 365, "model__max_depth": 11, "model__learning_rate": 0.060242840920524926, "model__num_leaves": 55, "model__feature_fraction": 0.6192888217776297, "model__bagging_fraction": 0.6041858916568429}` |
| 4 | PolynomialFeatures -> RandomForestRegressor | 0.967407 | 0.0111009 | 0.974445 | `{"prep_0_PolynomialFeatures__degree": 2, "model__n_estimators": 141, "model__criterion": "squared_error", "model__max_depth": 14, "model__min_samples_split": 2, "model__min_samples_leaf": 1, "model__max_leaf_nodes": 502, "model__min_impurity_decrease": 4.713690256203593, "model__max_features": 0.640217610852542, "model__ccp_alpha": 5.680656841647619e-05, "model__bootstrap": true}` |
| 5 | RandomForestRegressor | 0.9582 | 0.0157057 | 0.967631 | `{"model__n_estimators": 195, "model__criterion": "squared_error", "model__max_depth": 39, "model__min_samples_split": 2, "model__min_samples_leaf": 1, "model__max_leaf_nodes": 589, "model__min_impurity_decrease": 227.4274659972005, "model__max_features": 0.9021375775032225, "model__ccp_alpha": 0.00010568986117602503, "model__bootstrap": true}` |
| 6 | RobustScaler -> PolynomialFeatures -> RobustScaler -> Ridge | 0.951479 | 0.0109586 | 0.967346 | `{"prep_1_PolynomialFeatures__degree": 3, "model__alpha": 0.8927363929883869, "model__positive": false}` |
| 7 | MinMaxScaler -> PolynomialFeatures -> MinMaxScaler -> Ridge | 0.950927 | 0.0110535 | 0.966543 | `{"prep_1_PolynomialFeatures__degree": 3, "model__alpha": 0.010701799192319339, "model__positive": false}` |
| 8 | StandardScaler -> PolynomialFeatures -> StandardScaler -> SGDRegressor | 0.950201 | 0.0110391 | 0.966255 | `{"prep_1_PolynomialFeatures__degree": 3, "model__alpha": 0.00018402093352840214, "model__l1_ratio": 0.049126385959368295, "model__penalty": "elasticnet", "model__loss": "squared_error"}` |
| 9 | StandardScaler -> PolynomialFeatures -> StandardScaler -> Ridge | 0.949995 | 0.0110758 | 0.966074 | `{"prep_1_PolynomialFeatures__degree": 3, "model__alpha": 1.5347174176400813, "model__positive": false}` |
| 10 | StandardScaler -> PolynomialFeatures -> StandardScaler -> LinearRegression | 0.949258 | 0.0112349 | 0.966035 | `{"prep_1_PolynomialFeatures__degree": 3, "model__positive": false}` |

## Все рассчитанные модели

CatBoostRegressor, XGBRegressor, LGBMRegressor, PolynomialFeatures -> RandomForestRegressor, RandomForestRegressor, RobustScaler -> PolynomialFeatures -> RobustScaler -> Ridge, MinMaxScaler -> PolynomialFeatures -> MinMaxScaler -> Ridge, StandardScaler -> PolynomialFeatures -> StandardScaler -> SGDRegressor, StandardScaler -> PolynomialFeatures -> StandardScaler -> Ridge, StandardScaler -> PolynomialFeatures -> StandardScaler -> LinearRegression, MinMaxScaler -> PolynomialFeatures -> MinMaxScaler -> LinearRegression, MaxAbsScaler -> PolynomialFeatures -> MaxAbsScaler -> LinearRegression, MaxAbsScaler -> PolynomialFeatures -> MaxAbsScaler -> Ridge, PolynomialFeatures -> DecisionTreeRegressor, RobustScaler -> PolynomialFeatures -> RobustScaler -> LinearRegression, MinMaxScaler -> PolynomialFeatures -> MinMaxScaler -> SGDRegressor, DecisionTreeRegressor, RobustScaler -> PolynomialFeatures -> RobustScaler -> SGDRegressor, QuantileTransformer -> PolynomialFeatures -> QuantileTransformer -> Ridge, QuantileTransformer -> PolynomialFeatures -> QuantileTransformer -> SGDRegressor, QuantileTransformer -> PolynomialFeatures -> QuantileTransformer -> LinearRegression, MaxAbsScaler -> PolynomialFeatures -> MaxAbsScaler -> SGDRegressor, Normalizer -> PolynomialFeatures -> Normalizer -> LinearRegression, Normalizer -> PolynomialFeatures -> Normalizer -> Ridge, Ridge, LinearRegression, Normalizer -> PolynomialFeatures -> Normalizer -> SGDRegressor, SGDRegressor

## Лучшая модель

- **Pipeline:** CatBoostRegressor
- **test_score_mean:** 0.9804644788938047
- **test_score_std:** 0.004445926474295936
- **val_score:** 0.9827135475508152
- **Гиперпараметры:** `{"model__iterations": 312, "model__depth": 4, "model__learning_rate": 0.09506538884311991, "model__l2_leaf_reg": 3.1061489538342664, "model__bagging_temperature": 0.03587721438769885}`

## Сравнение с бейзлайном (LinearRegression_None)

| Метрика | Лучшая модель | Бейзлайн | Разница |
|---|---:|---:|---:|
| test_score_mean | 0.980464 | 0.771587 | +0.208878 |
| test_score_std | 0.00444593 | 0.0462832 | — |
| val_score | 0.982714 | 0.81105 | +0.171663 |

## Графики лучшей модели

### Сравнение предсказанных и истинных значений

![Сравнение предсказанных и истинных значений](plots/actual_vs_predicted.png)

### Распределение остатков

![Распределение остатков](plots/residuals.png)

## Feature Importance лучшей модели

| Признак | Важность |
|---|---:|
| RainingDays | 37.7981 |
| clonesize | 24.0216 |
| AverageOfUpperTRange | 20.0841 |
| osmia | 10.702 |
| bumbles | 5.46137 |
| andrena | 1.43709 |
| honeybee | 0.495826 |
