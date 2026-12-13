"""
Hydra callback для агрегации результатов моделей машинного обучения.

Функционал:
- После завершения multirun агрегирует результаты всех запусков
- Извлекает лучшие комбинации гиперпараметров из grid_search.json каждой архитектуры
- Создаёт агрегированный файл со всеми результатами
- Сохраняет информацию о параметрах кросс-валидации
- Генерирует markdown отчёт с описанием самых эффективных моделей
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from hydra.experimental.callback import Callback
from omegaconf import DictConfig, OmegaConf
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


class AggregateResultsCallback(Callback):
    """
    Callback для агрегации результатов после завершения multirun.
    
    Автоматически запускается после каждого запуска (включая multirun)
    и агрегирует результаты из всех папок архитектур.
    """
    
    def __init__(
        self,
        enabled: bool = True,
        output_format: str = "csv",
        aggregate_on_multirun: bool = True,
    ):
        """
        Инициализация callback.
        
        Args:
            enabled: Включена ли агрегация результатов
            output_format: Формат выходного файла ('csv', 'json', 'excel', 'all')
            aggregate_on_multirun: Агрегировать ли только после multirun
        """
        self.enabled = enabled
        self.output_format = output_format
        self.aggregate_on_multirun = aggregate_on_multirun
    
    def on_job_end(self, config: DictConfig, **kwargs) -> None:
        """
        Вызывается после завершения каждого job.
        
        Args:
            config: Конфигурация Hydra
        """
        # on_job_end вызывается для каждого job, но агрегацию делаем только в on_multirun_end
        pass
    
    def on_multirun_end(self, config: DictConfig, **kwargs) -> None:
        """
        Вызывается после завершения всего multirun.
        
        Args:
            config: Конфигурация Hydra
        """
        if not self.enabled:
            return
        
        print("\n" + "="*60)
        print("[AGGREGATE] AggregateResultsCallback.on_multirun_end called")
        print("="*60)
        
        # Получаем информацию о текущем запуске
        try:
            # Используем HydraConfig для получения runtime информации
            print("[AGGREGATE] Attempting to get HydraConfig...")
            print(f"[AGGREGATE] HydraConfig obtained: {type(config)}")
            
            # Получаем путь к директории результатов
            runtime_output_dir = config.hydra.sweep.dir
            print(f"[AGGREGATE] runtime.output_dir: {runtime_output_dir}")
            
            if runtime_output_dir is None:
                print("[AGGREGATE] WARNING: runtime.output_dir is None")
                return
            
            output_dir = Path(runtime_output_dir)
            print(f"[AGGREGATE] Runtime output dir: {output_dir}")
            
            # Структура: reports/multirun/YYYY-MM-DD/HH-MM-SS/architecture/
            # Нужно подняться на уровень архитектуры
            base_path = output_dir
            
            # Если мы находимся в папке архитектуры, поднимаемся на уровень выше
            if (base_path / "report" / "grid_search.json").exists():
                base_path = base_path.parent
            
            print(f"[AGGREGATE] Base path for aggregation: {base_path}")
            
            df, cv_info = self._aggregate_results(base_path)
            
            if not df.empty:
                self._save_results(df, base_path)
                self._save_markdown_report(df, base_path)
                
                if cv_info:
                    self._save_cv_split_info(cv_info, base_path)
                
                print("="*60)
                print(f"[AGGREGATE] Total architectures processed: {len(df)}")
                
                if cv_info:
                    print(f"\n[AGGREGATE] CV parameters:")
                    print(f"   Type: {cv_info.get('cv_type', 'N/A')}")
                    print(f"   Folds: {cv_info.get('n_splits', 'N/A')}")
                    print(f"   Shuffle: {cv_info.get('shuffle', 'N/A')}")
                    print(f"   Random state: {cv_info.get('random_state', 'N/A')}")
            else:
                print("[AGGREGATE] WARNING: No data to aggregate")
        except Exception as e:
            print(f"[AGGREGATE] ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    def _find_architecture_folders(self, base_path: Path) -> List[Path]:
        """
        Находит все папки с архитектурами моделей.
        
        Папка архитектуры должна содержать подпапку 'report' с файлом grid_search.json.
        
        Args:
            base_path: Путь к базовой папке с результатами
            
        Returns:
            Список путей к папкам архитектур
        """
        if not base_path.exists():
            return []
        
        architecture_folders = []
        for item in base_path.iterdir():
            if item.is_dir() and item.name != 'total_result':
                grid_search_file = item / 'report' / 'grid_search.json'
                if grid_search_file.exists():
                    architecture_folders.append(item)
        
        return architecture_folders
    
    def _load_json_file(self, file_path: Path) -> Optional[Dict]:
        """Загружает JSON файл."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[AGGREGATE] WARNING: Error loading {file_path}: {e}")
            return None
    
    def _load_yaml_file(self, file_path: Path) -> Optional[Dict]:
        """Загружает YAML файл."""
        try:
            import yaml
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"[AGGREGATE] WARNING: Error loading {file_path}: {e}")
            return None
    
    def _extract_pipeline_info(self, arch_folder: Path) -> str:
        """
        Извлекает информацию о этапах пайплайна из конфигурации Hydra.
        
        Args:
            arch_folder: Путь к папке архитектуры
            
        Returns:
            Строка с описанием этапов пайплайна
        """
        config_file = arch_folder / '.hydra' / 'config.yaml'
        
        if not config_file.exists():
            return "N/A"
        
        config_data = self._load_yaml_file(config_file)
        
        if not config_data:
            return "N/A"
        
        pipeline_steps = []
        
        # Извлекаем preprocessing этапы
        preprocessing = config_data.get('preprocessing')
        if preprocessing:
            if isinstance(preprocessing, list):
                for step in preprocessing:
                    if isinstance(step, dict) and '_target_' in step:
                        # Извлекаем имя класса из _target_
                        target = step['_target_']
                        class_name = target.split('.')[-1]
                        pipeline_steps.append(class_name)
                    elif isinstance(step, str):
                        pipeline_steps.append(step)
            elif isinstance(preprocessing, dict) and '_target_' in preprocessing:
                target = preprocessing['_target_']
                class_name = target.split('.')[-1]
                pipeline_steps.append(class_name)
        
        # Извлекаем модель
        model = config_data.get('model')
        if model:
            if isinstance(model, dict) and '_target_' in model:
                target = model['_target_']
                class_name = target.split('.')[-1]
                pipeline_steps.append(class_name)
            elif isinstance(model, str):
                pipeline_steps.append(model)
        
        if pipeline_steps:
            return " -> ".join(pipeline_steps)
        
        return "N/A"
    
    def _extract_scoring_metric(self, grid_search_data: Dict) -> str:
        """Извлекает название scoring метрики из данных grid_search."""
        return grid_search_data.get('scoring', 'unknown')
    
    def _extract_val_score(self, metrics_data: Dict, scoring_metric: str) -> Optional[float]:
        """
        Извлекает значение метрики на валидации из metrics.json.
        
        Args:
            metrics_data: Данные из metrics.json
            scoring_metric: Название метрики
            
        Returns:
            Значение метрики или None
        """
        if not metrics_data:
            return None
        
        metrics = metrics_data.get('metrics', {})
        
        # Ищем метрику по названию
        if scoring_metric in metrics:
            return metrics[scoring_metric]
        
        # Пробуем частые варианты
        common_metrics = ['r2', 'accuracy', 'f1', 'roc_auc', 'mae', 'rmse', 'mse']
        for metric in common_metrics:
            if metric in metrics:
                return metrics[metric]
        
        return None
    
    def _extract_cv_split_info(self, grid_search_data: Dict) -> Dict[str, Any]:
        """
        Извлекает информацию о параметрах разбиения кросс-валидации.
        
        Args:
            grid_search_data: Данные из grid_search.json
            
        Returns:
            Словарь с информацией о разбиении
        """
        cv_info = {
            'cv_type': None,
            'n_splits': None,
            'shuffle': None,
            'random_state': None,
            'cv_raw': None
        }
        
        cv_raw = grid_search_data.get('cv', '')
        cv_info['cv_raw'] = cv_raw
        
        if cv_raw:
            # Определяем тип кросс-валидации
            if 'KFold' in cv_raw and 'StratifiedKFold' not in cv_raw:
                cv_info['cv_type'] = 'KFold'
            elif 'StratifiedKFold' in cv_raw:
                cv_info['cv_type'] = 'StratifiedKFold'
            elif 'RepeatedKFold' in cv_raw:
                cv_info['cv_type'] = 'RepeatedKFold'
            elif 'LeaveOneOut' in cv_raw:
                cv_info['cv_type'] = 'LeaveOneOut'
            else:
                cv_info['cv_type'] = 'Unknown'
            
            # Извлекаем n_splits
            if 'n_splits' in grid_search_data:
                cv_info['n_splits'] = grid_search_data['n_splits']
            elif 'n_splits=' in cv_raw:
                try:
                    n_splits_str = cv_raw.split('n_splits=')[1].split(',')[0].split(')')[0]
                    cv_info['n_splits'] = int(n_splits_str)
                except (IndexError, ValueError):
                    pass
            
            # Извлекаем shuffle
            if 'shuffle=True' in cv_raw:
                cv_info['shuffle'] = True
            elif 'shuffle=False' in cv_raw:
                cv_info['shuffle'] = False
            
            # Извлекаем random_state
            if 'random_state=' in cv_raw:
                try:
                    random_state_str = cv_raw.split('random_state=')[1].split(',')[0].split(')')[0]
                    cv_info['random_state'] = int(random_state_str)
                except (IndexError, ValueError):
                    pass
        
        return cv_info
    
    def _extract_cv_info_from_metrics(self, metrics_data: Dict) -> Dict[str, Any]:
        """
        Извлекает информацию о параметрах разбиения кросс-валидации из metrics.json.
        
        Args:
            metrics_data: Данные из metrics.json
            
        Returns:
            Словарь с информацией о разбиении
        """
        cv_info = {
            'cv_type': None,
            'n_splits': None,
            'shuffle': None,
            'random_state': None,
            'cv_raw': None
        }
        
        if not metrics_data:
            return cv_info
        
        grid_search = metrics_data.get('grid_search', {})
        cv_raw = grid_search.get('cv', '')
        cv_info['cv_raw'] = cv_raw
        
        if cv_raw:
            # Определяем тип кросс-валидации
            if 'KFold' in cv_raw and 'StratifiedKFold' not in cv_raw:
                cv_info['cv_type'] = 'KFold'
            elif 'StratifiedKFold' in cv_raw:
                cv_info['cv_type'] = 'StratifiedKFold'
            elif 'RepeatedKFold' in cv_raw:
                cv_info['cv_type'] = 'RepeatedKFold'
            elif 'LeaveOneOut' in cv_raw:
                cv_info['cv_type'] = 'LeaveOneOut'
            else:
                cv_info['cv_type'] = 'Unknown'
            
            # Извлекаем n_splits
            if 'n_splits' in grid_search:
                cv_info['n_splits'] = grid_search['n_splits']
            elif 'n_splits=' in cv_raw:
                try:
                    n_splits_str = cv_raw.split('n_splits=')[1].split(',')[0].split(')')[0]
                    cv_info['n_splits'] = int(n_splits_str)
                except (IndexError, ValueError):
                    pass
            
            # Извлекаем shuffle
            if 'shuffle=True' in cv_raw:
                cv_info['shuffle'] = True
            elif 'shuffle=False' in cv_raw:
                cv_info['shuffle'] = False
            
            # Извлекаем random_state
            if 'random_state=' in cv_raw:
                try:
                    random_state_str = cv_raw.split('random_state=')[1].split(',')[0].split(')')[0]
                    cv_info['random_state'] = int(random_state_str)
                except (IndexError, ValueError):
                    pass
        
        return cv_info
    
    def _is_linear_model(self, estimator) -> bool:
        """
        Проверяет, является ли модель линейной.
        
        Args:
            estimator: Объект модели
            
        Returns:
            True если модель линейная, иначе False
        """
        linear_models = [
            'LinearRegression', 'Ridge', 'Lasso', 'ElasticNet',
            'SGDRegressor', 'HuberRegressor', 'PassiveAggressiveRegressor',
            ' BayesianRidge', 'ARDRegression', 'OrthogonalMatchingPursuit',
            'Lars', 'LassoLars', 'LassoLarsIC', 'RidgeCV', 'LassoCV',
            'ElasticNetCV', 'LarsCV', 'LassoLarsCV', 'OrthogonalMatchingPursuitCV'
        ]
        model_name = type(estimator).__name__
        return model_name in linear_models
    
    def _calculate_permutation_importance(
        self, 
        model, 
        config_data: Dict, 
        random_state: Optional[int] = None
    ) -> Optional[Dict[str, float]]:
        """
        Вычисляет Feature Importance через permutation_importance для линейных моделей.
        
        Использует тестовую выборку для расчёта важности признаков.
        
        Args:
            model: Обученная модель (Pipeline)
            config_data: Данные конфигурации
            random_state: Random state для воспроизводимости
            
        Returns:
            Словарь {имя_признака: важность} или None
        """
        try:
            # Путь к данным
            data_path = Path("data/raw/saurabhshahane/wild-blueberry-yield-prediction/Data in Brief/Data in Brief/WildBlueberryPollinationSimulationData.csv")
            
            if not data_path.exists():
                print(f"[AGGREGATE] WARNING: Data file not found: {data_path}")
                return None
            
            # Загружаем данные
            df = pd.read_csv(data_path)
            
            # Получаем параметры из конфигурации
            target_feature = config_data.get('data', {}).get('target_feature', 'yield')
            numerical_features = config_data.get('data', {}).get('numerical_features', [])
            test_size = config_data.get('data', {}).get('test_size', 0.2)
            
            if not numerical_features:
                # Если признаки не указаны, используем все числовые кроме целевой
                numerical_features = [col for col in df.select_dtypes(include=[np.number]).columns 
                                      if col != target_feature and col != 'Row#']
            
            # Подготавливаем X и y
            X = df[numerical_features]
            y = df[target_feature]
            
            # Разделяем на train/test с тем же random_state
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            print(f"[AGGREGATE] Calculating permutation importance with random_state={random_state}")
            
            # Вычисляем permutation importance
            result = permutation_importance(
                model, X_test, y_test,
                n_repeats=10,
                random_state=random_state,
                n_jobs=-1
            )
            
            # Формируем словарь важности
            importance_dict = dict(zip(numerical_features, result.importances_mean))
            
            # Сортируем по важности
            sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True))
            
            print(f"[AGGREGATE] Permutation importance calculated for {len(sorted_importance)} features")
            
            return sorted_importance
            
        except Exception as e:
            print(f"[AGGREGATE] WARNING: Error calculating permutation importance: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _extract_feature_importance(
        self, 
        model_path: Path, 
        config_data: Dict, 
        cv_info: Optional[Dict] = None
    ) -> Optional[Dict[str, float]]:
        """
        Извлекает feature importance из обученной модели.
        
        Поддерживает:
        - Деревья решений (DecisionTree): feature_importances_
        - Ансамбли (RandomForest, GradientBoosting): feature_importances_
        - Линейные модели (Ridge, Lasso, LinearRegression): permutation_importance
        - Pipeline с препроцессингом
        
        Args:
            model_path: Путь к файлу модели (.joblib)
            config_data: Данные конфигурации с информацией о признаках
            cv_info: Информация о кросс-валидации (содержит random_state)
            
        Returns:
            Словарь {имя_признака: важность} или None
        """
        if not model_path.exists():
            print(f"[AGGREGATE] WARNING: Model file not found: {model_path}")
            return None
        
        try:
            model = joblib.load(model_path)
        except Exception as e:
            print(f"[AGGREGATE] WARNING: Could not load model: {e}")
            return None
        
        # Получаем имена признаков из конфигурации
        numerical_features = config_data.get('data', {}).get('numerical_features', [])
        
        # Если модель - Pipeline, извлекаем последний шаг (сама модель)
        estimator = model
        feature_names = list(numerical_features) if numerical_features else None
        
        if hasattr(model, 'steps'):
            # Это Pipeline
            for name, step in model.steps[:-1]:
                # Проверяем, меняет ли препроцессинг количество признаков
                if hasattr(step, 'get_feature_names_out'):
                    try:
                        feature_names = list(step.get_feature_names_out(feature_names))
                    except Exception:
                        pass
                elif hasattr(step, 'n_output_features_'):
                    # PolynomialFeatures и подобные
                    if feature_names and step.n_output_features_ != len(feature_names):
                        # Генерируем имена для полиномиальных признаков
                        feature_names = [f"feature_{i}" for i in range(step.n_output_features_)]
            
            # Последний шаг - модель
            estimator = model.steps[-1][1]
        
        # Для линейных моделей используем permutation_importance
        if self._is_linear_model(estimator):
            print(f"[AGGREGATE] Linear model detected: {type(estimator).__name__}")
            
            # Получаем random_state из cv_info
            random_state = None
            if cv_info:
                random_state = cv_info.get('random_state')
            
            # Вычисляем permutation importance
            perm_importance = self._calculate_permutation_importance(
                model, config_data, random_state
            )
            
            if perm_importance:
                return perm_importance
            
            # Fallback на coef_ если permutation_importance не удался
            print("[AGGREGATE] Fallback to coef_ for feature importance")
            if hasattr(estimator, 'coef_'):
                coef = estimator.coef_
                if coef.ndim > 1:
                    coef = coef.ravel()
                importances = np.abs(coef)  # Используем абсолютные значения
                
                if feature_names and len(feature_names) == len(importances):
                    return dict(zip(feature_names, importances))
                else:
                    feature_names_generated = [f"feature_{i}" for i in range(len(importances))]
                    return dict(zip(feature_names_generated, importances))
            
            return None
        
        # Деревья решений и ансамбли
        if hasattr(estimator, 'feature_importances_'):
            importances = estimator.feature_importances_
            
            if feature_names and len(feature_names) == len(importances):
                return dict(zip(feature_names, importances))
            elif feature_names and len(feature_names) != len(importances):
                feature_names_generated = [f"feature_{i}" for i in range(len(importances))]
                return dict(zip(feature_names_generated, importances))
            else:
                return {f"feature_{i}": imp for i, imp in enumerate(importances)}
        
        print(f"[AGGREGATE] WARNING: Model type {type(estimator).__name__} does not support feature importance")
        return None
    
    def _aggregate_results(self, base_path: Path) -> tuple:
        """
        Агрегирует результаты всех архитектур моделей.
        
        Args:
            base_path: Путь к папке с результатами моделей
            
        Returns:
            Кортеж (DataFrame с агрегированными результатами, словарь с информацией о разбиении)
        """
        architecture_folders = self._find_architecture_folders(base_path)
        
        if not architecture_folders:
            print(f"[AGGREGATE] WARNING: No architecture folders found in {base_path}")
            return pd.DataFrame(), None
        
        print(f"[AGGREGATE] Found {len(architecture_folders)} architecture folders")
        
        all_results = []
        cv_info = None
        
        for arch_folder in architecture_folders:
            architecture_name = arch_folder.name
            print(f"[AGGREGATE]    Processing: {architecture_name}")
            
            grid_search_file = arch_folder / 'report' / 'grid_search.json'
            grid_search_data = self._load_json_file(grid_search_file)
            
            if not grid_search_data:
                print(f"[AGGREGATE]    WARNING: Could not load grid_search.json")
                continue
            
            # Загружаем metrics.json для получения val_score
            metrics_file = arch_folder / 'report' / 'metrics.json'
            metrics_data = self._load_json_file(metrics_file)
            
            scoring_metric = self._extract_scoring_metric(grid_search_data)
            val_score = self._extract_val_score(metrics_data, scoring_metric)
            
            # Пропускаем архитектуру, если нет val_score
            if val_score is None:
                print(f"[AGGREGATE]    SKIPPED: no val_score")
                continue
            
            # Определяем индекс лучшей комбинации
            best_index = grid_search_data.get('best_index', 0)
            cv_results = grid_search_data.get('cv_results', [])
            
            if not cv_results or best_index >= len(cv_results):
                print(f"[AGGREGATE]    WARNING: no cv_results")
                continue
            
            # Берём только лучшую комбинацию
            best_result = cv_results[best_index]
            
            # Извлекаем информацию о разбиении только один раз (приоритетно из metrics.json)
            if cv_info is None:
                cv_info = self._extract_cv_info_from_metrics(metrics_data)
                # Fallback на grid_search.json если в metrics.json нет информации
                if cv_info.get('cv_raw') is None:
                    cv_info = self._extract_cv_split_info(grid_search_data)
            
            test_score = best_result.get('mean_test_score', 'N/A')
            if isinstance(test_score, (int, float)):
                print(f"[AGGREGATE]    OK: test_score={test_score:.4f}")
            else:
                print(f"[AGGREGATE]    OK: test_score={test_score}")
            
            # Извлекаем информацию о этапах пайплайна
            pipeline_info = self._extract_pipeline_info(arch_folder)
            
            # Гиперпараметры берём из best_params в корне grid_search_data
            best_params = grid_search_data.get('best_params', {})
            
            result = {
                'architecture': architecture_name,
                'pipeline': pipeline_info,
                'hyperparameters': best_params,
                'scoring_metric': scoring_metric,
                'train_score_mean': best_result.get('mean_train_score'),
                'train_score_std': best_result.get('std_train_score'),
                'test_score_mean': best_result.get('mean_test_score'),
                'test_score_std': best_result.get('std_test_score'),
                'val_score': val_score,
            }
            all_results.append(result)
        
        if not all_results:
            print("[AGGREGATE] WARNING: No data to aggregate")
            return pd.DataFrame(), cv_info
        
        # Создаём DataFrame
        df = pd.DataFrame(all_results)
        
        # Преобразуем гиперпараметры в строку JSON
        df['hyperparameters'] = df['hyperparameters'].apply(
            lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else str(x)
        )
        
        # Сортируем по test_score_mean в порядке убывания
        df = df.sort_values(by='test_score_mean', ascending=False).reset_index(drop=True)
        
        return df, cv_info
    
    def _save_results(self, df: pd.DataFrame, base_path: Path) -> None:
        """
        Сохраняет агрегированные результаты в папку total_result.
        
        Args:
            df: DataFrame с результатами
            base_path: Базовый путь для создания папки total_result
        """
        if df.empty:
            print("[AGGREGATE] WARNING: No data to save")
            return
        
        # Создаём папку total_result
        total_result_dir = base_path / 'total_result'
        total_result_dir.mkdir(parents=True, exist_ok=True)
        
        base_output = total_result_dir / 'aggregated_results'
        
        if self.output_format in ('csv', 'all'):
            csv_path = str(base_output) + '.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"[AGGREGATE] Results saved to {csv_path}")
        
        if self.output_format in ('json', 'all'):
            json_path = str(base_output) + '.json'
            df.to_json(json_path, orient='records', force_ascii=False, indent=2)
            print(f"[AGGREGATE] Results saved to {json_path}")
        
        if self.output_format in ('excel', 'all'):
            try:
                excel_path = str(base_output) + '.xlsx'
                df.to_excel(excel_path, index=False, engine='openpyxl')
                print(f"[AGGREGATE] Results saved to {excel_path}")
            except ImportError:
                print("[AGGREGATE] WARNING: openpyxl required for Excel export")
    
    def _save_markdown_report(self, df: pd.DataFrame, base_path: Path) -> None:
        """
        Сохраняет markdown отчёт с описанием самых эффективных моделей.
        
        Args:
            df: DataFrame с результатами (уже отсортирован по test_score_mean)
            base_path: Базовый путь для создания папки total_result
        """
        if df.empty:
            print("[AGGREGATE] WARNING: No data for markdown report")
            return
        
        total_result_dir = base_path / 'total_result'
        total_result_dir.mkdir(parents=True, exist_ok=True)
        
        generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        
        lines = [
            "# Агрегированные результаты моделей",
            "",
            f"- **Дата формирования (UTC):** {generated_at}",
            f"- **Количество моделей:** {len(df)}",
            f"- **Метрика сравнения:** {df["scoring_metric"][0]}",
            "",
        ]
        
        # Добавляем информацию о параметрах кросс-валидации
        # cv_info извлекается из _aggregate_results и передаётся через базовый класс
        # Нужно получить его повторно из первого доступного metrics.json
        cv_info_for_report = None
        architecture_folders = self._find_architecture_folders(base_path)
        for arch_folder in architecture_folders:
            metrics_file = arch_folder / 'report' / 'metrics.json'
            metrics_data = self._load_json_file(metrics_file)
            if metrics_data:
                cv_info_for_report = self._extract_cv_info_from_metrics(metrics_data)
                if cv_info_for_report.get('cv_raw'):
                    break
        
        if cv_info_for_report and cv_info_for_report.get('cv_type'):
            lines.extend([
                "## Параметры кросс-валидации",
                "",
                f"- **Тип кросс-валидации:** {cv_info_for_report.get('cv_type', 'N/A')}",
                f"- **Количество фолдов (n_splits):** {cv_info_for_report.get('n_splits', 'N/A')}",
                f"- **Перемешивание (shuffle):** {cv_info_for_report.get('shuffle', 'N/A')}",
                f"- **Random state:** {cv_info_for_report.get('random_state', 'N/A')}",
                "",
            ])
        
        lines.extend([
            "## ТОП-10 моделей по test_score_mean",
            "",
            "| Ранг | Pipeline | test_score_mean | test_score_std | val_score | Гиперпараметры |",
            "|---:|---|---:|---:|---:|---|",
        ])
        
        # Ограничиваем таблицу ТОП-10
        top_n = min(10, len(df))
        for rank, (_, row) in enumerate(df.head(top_n).iterrows(), start=1):
            pipeline = row.get('pipeline', 'N/A')
            test_mean = row.get('test_score_mean')
            test_std = row.get('test_score_std')
            val_score = row.get('val_score')
            hyperparams = row.get('hyperparameters', '{}')
            
            # Форматирование чисел
            test_mean_str = f"{test_mean:.6g}" if isinstance(test_mean, (int, float)) else str(test_mean)
            test_std_str = f"{test_std:.6g}" if isinstance(test_std, (int, float)) else str(test_std)
            val_str = f"{val_score:.6g}" if isinstance(val_score, (int, float)) else str(val_score)
            
            # Экранирование символов в гиперпараметрах для markdown таблицы
            hyperparams_escaped = str(hyperparams).replace('|', '\\|')
            
            lines.append(f"| {rank} | {pipeline} | {test_mean_str} | {test_std_str} | {val_str} | `{hyperparams_escaped}` |")
        
        lines.append("")
        
        # Список всех рассчитанных моделей
        lines.extend([
            "## Все рассчитанные модели",
            "",
        ])
        
        model_names = df['pipeline'].tolist()
        lines.append(", ".join(model_names))
        lines.append("")
        
        # Добавляем информацию о лучшей модели
        if len(df) > 0:
            best_row = df.iloc[0]
            lines.extend([
                "## Лучшая модель",
                "",
                f"- **Pipeline:** {best_row.get('pipeline', 'N/A')}",
                f"- **test_score_mean:** {best_row.get('test_score_mean', 'N/A')}",
                f"- **test_score_std:** {best_row.get('test_score_std', 'N/A')}",
                f"- **val_score:** {best_row.get('val_score', 'N/A')}",
                f"- **Гиперпараметры:** `{best_row.get('hyperparameters', '{}')}`",
                "",
            ])
            
            # Сравнение с бейзлайном (LinearRegression_None)
            baseline_row = df[df['architecture'] == 'LinearRegression_None']
            if not baseline_row.empty and best_row.get('architecture') != 'LinearRegression_None':
                baseline_row = baseline_row.iloc[0]
                best_test_mean = best_row.get('test_score_mean')
                baseline_test_mean = baseline_row.get('test_score_mean')
                
                lines.extend([
                    "## Сравнение с бейзлайном (LinearRegression_None)",
                    "",
                    "| Метрика | Лучшая модель | Бейзлайн | Разница |",
                    "|---|---:|---:|---:|",
                ])
                
                # test_score_mean
                if isinstance(best_test_mean, (int, float)) and isinstance(baseline_test_mean, (int, float)):
                    diff_mean = best_test_mean - baseline_test_mean
                    lines.append(f"| test_score_mean | {best_test_mean:.6g} | {baseline_test_mean:.6g} | {diff_mean:+.6g} |")
                else:
                    lines.append(f"| test_score_mean | {best_test_mean} | {baseline_test_mean} | N/A |")
                
                # test_score_std
                best_test_std = best_row.get('test_score_std')
                baseline_test_std = baseline_row.get('test_score_std')
                if isinstance(best_test_std, (int, float)) and isinstance(baseline_test_std, (int, float)):
                    lines.append(f"| test_score_std | {best_test_std:.6g} | {baseline_test_std:.6g} | — |")
                else:
                    lines.append(f"| test_score_std | {best_test_std} | {baseline_test_std} | — |")
                
                # val_score
                best_val = best_row.get('val_score')
                baseline_val = baseline_row.get('val_score')
                if isinstance(best_val, (int, float)) and isinstance(baseline_val, (int, float)):
                    diff_val = best_val - baseline_val
                    lines.append(f"| val_score | {best_val:.6g} | {baseline_val:.6g} | {diff_val:+.6g} |")
                else:
                    lines.append(f"| val_score | {best_val} | {baseline_val} | N/A |")
                
                lines.append("")
        
        # Копируем графики лучшей модели и добавляем в отчёт
        if len(df) > 0:
            best_architecture = df.iloc[0].get('architecture', '')
            best_plots_dir = base_path / best_architecture / 'report' / 'plots'
            
            if best_plots_dir.exists():
                # Создаём папку plots в total_result
                plots_target_dir = total_result_dir / 'plots'
                plots_target_dir.mkdir(parents=True, exist_ok=True)
                
                copied_plots = []
                
                # Копируем actual_vs_predicted.png
                actual_vs_pred_src = best_plots_dir / 'actual_vs_predicted.png'
                if actual_vs_pred_src.exists():
                    actual_vs_pred_dst = plots_target_dir / 'actual_vs_predicted.png'
                    shutil.copy2(actual_vs_pred_src, actual_vs_pred_dst)
                    copied_plots.append(('actual_vs_predicted', 'Сравнение предсказанных и истинных значений'))
                    print(f"[AGGREGATE] Copied: {actual_vs_pred_dst}")
                
                # Копируем residuals.png
                residuals_src = best_plots_dir / 'residuals.png'
                if residuals_src.exists():
                    residuals_dst = plots_target_dir / 'residuals.png'
                    shutil.copy2(residuals_src, residuals_dst)
                    copied_plots.append(('residuals', 'Распределение остатков'))
                    print(f"[AGGREGATE] Copied: {residuals_dst}")
                
                # Добавляем секцию с графиками в markdown
                if copied_plots:
                    lines.extend([
                        "## Графики лучшей модели",
                        "",
                    ])
                    for plot_name, plot_title in copied_plots:
                        lines.extend([
                            f"### {plot_title}",
                            "",
                            f"![{plot_title}](plots/{plot_name}.png)",
                            "",
                        ])
            
            # Feature Importance для лучшей модели
            best_architecture = df.iloc[0].get('architecture', '')
            model_path = base_path / best_architecture / 'model.joblib'
            config_path = base_path / best_architecture / '.hydra' / 'config.yaml'
            
            if model_path.exists() and config_path.exists():
                config_data = self._load_yaml_file(config_path)
                if config_data:
                    # Передаём cv_info для получения random_state
                    feature_importance = self._extract_feature_importance(model_path, config_data, cv_info_for_report)
                    
                    if feature_importance:
                        # Сортируем по важности
                        sorted_importance = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
                        
                        lines.extend([
                            "## Feature Importance лучшей модели",
                            "",
                            "| Признак | Важность |",
                            "|---|---:|",
                        ])
                        
                        for feature, importance in sorted_importance:
                            lines.append(f"| {feature} | {importance:.6g} |")
                        
                        lines.append("")
        
        markdown_content = "\n".join(lines)
        
        md_path = total_result_dir / 'aggregated_report.md'
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print(f"[AGGREGATE] Markdown report saved to {md_path}")
    
    def _save_cv_split_info(self, cv_info: Dict[str, Any], base_path: Path) -> None:
        """
        Сохраняет информацию о параметрах разбиения в отдельный файл.
        
        Args:
            cv_info: Словарь с информацией о разбиении
            base_path: Базовый путь для создания папки total_result
        """
        total_result_dir = base_path / 'total_result'
        total_result_dir.mkdir(parents=True, exist_ok=True)
        
        cv_info_path = total_result_dir / 'cv_split_info.json'
        
        with open(cv_info_path, 'w', encoding='utf-8') as f:
            json.dump(cv_info, f, ensure_ascii=False, indent=2)
        
        print(f"[AGGREGATE] CV split info saved to {cv_info_path}")
