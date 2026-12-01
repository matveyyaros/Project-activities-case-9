import hydra
from omegaconf import DictConfig, OmegaConf
import joblib

from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import pandas as pd
import numpy as np

from optuna_integration.sklearn import OptunaSearchCV
from optuna.distributions import IntDistribution, FloatDistribution, CategoricalDistribution

from project_activities_case_9.data.load_data import load_data
from project_activities_case_9.evaluation.GenerateReport import generate_report

import warnings
from sklearn.exceptions import ConvergenceWarning


def build_preprocessing(cfg_prep) -> list:
    """Собирает шаги препроцессинга из cfg.preprocessing.

    Требует, чтобы в YAML у каждого _target_-узла стоял `_convert_: all` —
    тогда Hydra рекурсивно приводит вложенные ListConfig/DictConfig
    к нативным list/dict, и sklearn получает корректные списки колонок.
    """
    if cfg_prep is None:
        return []

    items = list(cfg_prep) if OmegaConf.is_list(cfg_prep) else [cfg_prep]

    steps = []
    for i, item in enumerate(items):
        if "_target_" not in item:
            raise ValueError(f"preprocessing[{i}] не содержит _target_: {item}")
        cls_name = item._target_.split(".")[-1]
        name = f"prep_{i}_{cls_name}"
        steps.append((name, hydra.utils.instantiate(item)))

    return steps


def build_optuna_distributions(hyperparams_cfg) -> dict:
    """Преобразует конфигурацию гиперпараметров в распределения Optuna.
    
    Поддерживает форматы:
    - Список значений [v1, v2, v3] -> CategoricalDistribution
    - Словарь с type: int/float/categorical
    """
    distributions = {}
    
    for param_name, param_cfg in hyperparams_cfg.items():
        # Если это список -> категориальное распределение
        if isinstance(param_cfg, list):
            distributions[param_name] = CategoricalDistribution(choices=param_cfg)
        elif isinstance(param_cfg, dict) and "type" in param_cfg:
            # Явное указание типа распределения
            param_type = param_cfg["type"]
            
            if param_type == "int":
                distributions[param_name] = IntDistribution(
                    low=param_cfg.get("low", 1),
                    high=param_cfg.get("high", 10)
                )
            elif param_type == "float":
                distributions[param_name] = FloatDistribution(
                    low=param_cfg.get("low", 0.0),
                    high=param_cfg.get("high", 1.0),
                    log=param_cfg.get("log", False)
                )
            elif param_type == "categorical":
                distributions[param_name] = CategoricalDistribution(
                    choices=param_cfg["choices"]
                )
            else:
                raise ValueError(f"Неизвестный тип распределения: {param_type}")
        else:
            # Fallback: пытаемся интерпретировать как категориальное
            distributions[param_name] = CategoricalDistribution(choices=param_cfg)
    
    return distributions


@hydra.main(config_path="./conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # 1. Загрузка данных
    load_data()
    df = pd.read_csv("data/raw/saurabhshahane/wild-blueberry-yield-prediction/Data in Brief/Data in Brief/WildBlueberryPollinationSimulationData.csv")
    df = df[df["Row#"] < 759]
    X = df[cfg.data.numerical_features]
    y = df[cfg.data.target_feature]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.data.test_size,
        random_state=cfg.seed,
    )

    # 2. Пайплайн: препроцессинг (0..N шагов) + модель
    if "preprocessing" in cfg:
        steps = build_preprocessing(cfg.preprocessing)
    else:
        steps = []
    steps.append(("model", hydra.utils.instantiate(cfg.model)))
    pipeline = Pipeline(steps)
    print("Pipeline steps:", [name for name, _ in pipeline.steps])

    # 3. Настройка кросс-валидации
    cv = KFold(n_splits=cfg.cv.folds, shuffle=True, random_state=cfg.seed)
    scoring = cfg.cv.scoring

    # 4. OptunaSearchCV
    if "grid_param" in cfg:
        optuna_cfg = OmegaConf.to_container(cfg.grid_param, resolve=True)
        
        # Преобразуем hyperparams в распределения Optuna
        distributions = build_optuna_distributions(optuna_cfg["hyperparams"])
        
        # Определяем направление оптимизации
        scoring_metric = optuna_cfg.get("scoring", scoring)
        
        optuna_search = OptunaSearchCV(
            estimator=pipeline,
            param_distributions=distributions,
            n_trials=optuna_cfg.get("n_trials", 50),
            cv=cv,
            scoring=scoring_metric,
            n_jobs=optuna_cfg.get("n_jobs", -1),
            random_state=cfg.seed,
            refit=True,
            return_train_score=True,
            verbose=2,
            error_score="raise",
        )
        
        print(f"\n🔍 Запуск OptunaSearchCV ({optuna_search.n_trials} trials)...")
        optuna_search.fit(X_train, y_train)
        
        model = optuna_search.best_estimator_
        study = optuna_search.study_
        
        # Вывод результатов оптимизации
        print(f"\n📊 Лучший trial: {study.best_trial.value:.4f}")
        print(f"📋 Лучшие параметры: {study.best_trial.params}")
        
        grid = optuna_search  # Для совместимости с generate_report
    else:
        print("\n⚠️ grid_param не найден, обучение без подбора параметров")
        model = pipeline
        model.fit(X_train, y_train)
        grid = None

    # 5. Оценка на тесте
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"\n✅ R2 на тесте: {r2:.4f}")
    
    # 6. Генерация отчёта
    report_output = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir + cfg.output_path
    generate_report(y_true=y_test, y_pred=y_pred, cfg=cfg, model=model, output_dir=report_output, grid=grid)

    # 7. Сохранение модели
    model_output = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir + cfg.output_path
    joblib.dump(model, model_output)
    print(f"✅ Модель сохранена в {model_output}")


if __name__ == "__main__":
    main()
