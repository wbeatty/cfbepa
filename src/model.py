"""Expected Points model training and prediction."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb


class EPModel:
    """XGBoost model for predicting Expected Points."""

    DEFAULT_PARAMS = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "random_state": 42,
        "n_jobs": -1,
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        params: Optional[Dict] = None,
    ):
        """
        Initialize the Expected Points model.

        Args:
            model_path: Path to load a pre-trained model from
            params: XGBoost parameters (uses defaults if not specified)
        """
        self.params = params or self.DEFAULT_PARAMS.copy()
        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_columns: List[str] = []
        self.is_trained = False

        if model_path:
            self.load(model_path)

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        validation_split: float = 0.2,
        early_stopping_rounds: int = 50,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Train the Expected Points model.

        Args:
            X: Feature matrix
            y: Target values (next score value)
            validation_split: Fraction of data to use for validation
            early_stopping_rounds: Stop if no improvement after this many rounds
            verbose: Print training progress

        Returns:
            Dictionary with training and validation metrics
        """
        self.feature_columns = list(X.columns)

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )

        if verbose:
            print(f"Training set: {len(X_train):,} samples")
            print(f"Validation set: {len(X_val):,} samples")

        # Create and train model
        self.model = xgb.XGBRegressor(**self.params)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=verbose,
        )

        self.is_trained = True

        # Calculate metrics
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        metrics = {
            "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
            "train_mae": mean_absolute_error(y_train, train_pred),
            "train_r2": r2_score(y_train, train_pred),
            "val_rmse": np.sqrt(mean_squared_error(y_val, val_pred)),
            "val_mae": mean_absolute_error(y_val, val_pred),
            "val_r2": r2_score(y_val, val_pred),
        }

        if verbose:
            print("\n=== Training Metrics ===")
            print(f"Train RMSE: {metrics['train_rmse']:.4f}")
            print(f"Train MAE:  {metrics['train_mae']:.4f}")
            print(f"Train R²:   {metrics['train_r2']:.4f}")
            print(f"\nVal RMSE:   {metrics['val_rmse']:.4f}")
            print(f"Val MAE:    {metrics['val_mae']:.4f}")
            print(f"Val R²:     {metrics['val_r2']:.4f}")

        return metrics

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, cv: int = 5, verbose: bool = True
    ) -> Dict[str, float]:
        """
        Perform cross-validation to evaluate model performance.

        Args:
            X: Feature matrix
            y: Target values
            cv: Number of cross-validation folds
            verbose: Print results

        Returns:
            Dictionary with cross-validation metrics
        """
        model = xgb.XGBRegressor(**self.params)

        # Calculate cross-validation scores
        scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        rmse_scores = -scores

        metrics = {
            "cv_rmse_mean": rmse_scores.mean(),
            "cv_rmse_std": rmse_scores.std(),
            "cv_rmse_scores": rmse_scores.tolist(),
        }

        if verbose:
            print(f"\n=== {cv}-Fold Cross-Validation ===")
            print(f"RMSE: {metrics['cv_rmse_mean']:.4f} (+/- {metrics['cv_rmse_std']:.4f})")
            print(f"Fold scores: {[f'{s:.4f}' for s in rmse_scores]}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict expected points for given features.

        Args:
            X: Feature matrix with columns matching training data

        Returns:
            Array of expected point predictions
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained. Call train() or load() first.")

        # Ensure columns match
        if list(X.columns) != self.feature_columns:
            X = X[self.feature_columns]

        return self.model.predict(X)

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance scores.

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained.")

        importance = pd.DataFrame(
            {
                "feature": self.feature_columns,
                "importance": self.model.feature_importances_,
            }
        )
        importance = importance.sort_values("importance", ascending=False)
        return importance

    def save(self, path: str) -> None:
        """
        Save the trained model to disk.

        Args:
            path: File path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained.")

        model_data = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "params": self.params,
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_data, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """
        Load a trained model from disk.

        Args:
            path: File path to load the model from
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        model_data = joblib.load(path)
        self.model = model_data["model"]
        self.feature_columns = model_data["feature_columns"]
        self.params = model_data["params"]
        self.is_trained = True
        print(f"Model loaded from {path}")

    def predict_ep_for_situation(
        self,
        yardline_100: int,
        down: int,
        ydstogo: int,
        half_seconds_remaining: int = 900,
        score_differential: int = 0,
        posteam_timeouts_remaining: int = 3,
        defteam_timeouts_remaining: int = 3,
    ) -> float:
        """
        Predict expected points for a specific game situation.

        Convenience method for quick predictions.

        Args:
            yardline_100: Distance from opponent's end zone (0-100)
            down: Current down (1-4)
            ydstogo: Yards to first down
            half_seconds_remaining: Seconds remaining in half
            score_differential: Possession team score minus defense score
            posteam_timeouts_remaining: Timeouts for possession team
            defteam_timeouts_remaining: Timeouts for defense

        Returns:
            Expected points value
        """
        features = pd.DataFrame(
            [
                {
                    "yardline_100": yardline_100,
                    "down": down,
                    "ydstogo": ydstogo,
                    "half_seconds_remaining": half_seconds_remaining,
                    "score_differential": score_differential,
                    "posteam_timeouts_remaining": posteam_timeouts_remaining,
                    "defteam_timeouts_remaining": defteam_timeouts_remaining,
                    "is_goal_to_go": int(yardline_100 <= ydstogo),
                    "is_redzone": int(yardline_100 <= 20),
                    "log_ydstogo": np.log1p(max(0, ydstogo)),
                }
            ]
        )

        return float(self.predict(features)[0])

