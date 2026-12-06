"""Machine-learning forecasters, trained on log(target)."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from volforecast.features import ML_FEATURES


# Train XGBoost on log(target) and compute the exp() bias-correction factor
def xgb_fit(
    train: pd.DataFrame, params: dict, features: list[str] = ML_FEATURES
) -> tuple[XGBRegressor, float]:
    """Train XGBoost on log(target). Returns the model and the exp() bias-correction factor."""
    X = train[features]
    y = train["log_target"]
    model = XGBRegressor(**params).fit(X, y)
    factor = float(np.mean(np.exp(y - model.predict(X))))
    return model, factor


# Forecast with a trained XGBoost and map log predictions back to variance
def xgb_predict(
    model: XGBRegressor, factor: float, test: pd.DataFrame, features: list[str] = ML_FEATURES
) -> pd.Series:
    """Forecast on test. Returns a variance, indexed like test."""
    forecast = np.exp(model.predict(test[features])) * factor
    return pd.Series(forecast, index=test.index)
