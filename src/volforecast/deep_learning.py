"""LSTM forecaster: reads the last 22 daily log-variances as a sequence."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from volforecast.features import LAG_FEATURES

# Order in which the LSTM reads the past: from day t-21 up to day t
SEQUENCE = LAG_FEATURES[::-1]  # oldest first: lag21, ..., lag0

# Default training settings of the LSTM
LSTM_PARAMS = {
    "hidden": 16,  # size of the LSTM memory
    "epochs": 30,  # maximum number of passes over the data
    "lr": 1e-3,  # learning rate (Adam)
    "batch_size": 256,
    "patience": 5,  # stop if validation loss has not improved for 5 epochs
    "val_fraction": 0.1,  # last 10 % of training dates used for early stopping
    "embargo": 5,
    "seed": 0,
}


# The network: one LSTM layer reads the sequence, one linear layer outputs log(target)
class VolLSTM(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)  # out: (batch, 22, hidden)
        return self.head(out[:, -1, :]).squeeze(-1)  # use the state after the last day


# Standardize the 22-day sequences and shape them as (n, 22, 1) tensors
def _inputs(df: pd.DataFrame, mean: float, std: float) -> torch.Tensor:
    x = ((df[SEQUENCE].to_numpy() - mean) / std).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(-1)  # shape (n, 22, 1)


# Train the LSTM with time-ordered early stopping, then measure the exp() bias factor
def lstm_fit(train: pd.DataFrame, params: dict = LSTM_PARAMS) -> dict:
    """Train the LSTM on log(target), with early stopping on the last training dates."""
    torch.manual_seed(params["seed"])

    # Time-ordered split inside the training set: fit | embargo | validation
    dates = np.sort(train["date"].unique())
    n_val = max(1, int(len(dates) * params["val_fraction"]))
    val_start = dates[-n_val]
    fit_end = dates[-n_val - params["embargo"]]
    fit_part = train[train["date"] < fit_end]
    val_part = train[train["date"] >= val_start]

    # Standardize inputs and target with statistics of the fit part only
    x_mean, x_std = fit_part[SEQUENCE].to_numpy().mean(), fit_part[SEQUENCE].to_numpy().std()
    y_mean, y_std = fit_part["log_target"].mean(), fit_part["log_target"].std()
    x_fit, x_val = _inputs(fit_part, x_mean, x_std), _inputs(val_part, x_mean, x_std)
    y_fit = torch.tensor(
        ((fit_part["log_target"] - y_mean) / y_std).to_numpy(), dtype=torch.float32
    )
    y_val = torch.tensor(
        ((val_part["log_target"] - y_mean) / y_std).to_numpy(), dtype=torch.float32
    )

    model = VolLSTM(params["hidden"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.MSELoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_fit, y_fit), batch_size=params["batch_size"], shuffle=True
    )

    best_loss, best_state, epochs_without_gain = np.inf, None, 0
    for _epoch in range(params["epochs"]):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss, epochs_without_gain = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= params["patience"]:
                break
    model.load_state_dict(best_state)

    # Bias correction for exp(), measured on the held-out validation dates
    with torch.no_grad():
        val_pred_log = model(x_val).numpy() * y_std + y_mean
    factor = float(np.mean(np.exp(val_part["log_target"].to_numpy() - val_pred_log)))

    return {
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "factor": factor,
    }


# Forecast with a trained LSTM and map log predictions back to variance
def lstm_predict(fitted: dict, test: pd.DataFrame) -> pd.Series:
    """Forecast on test. Returns a variance, indexed like test."""
    model = fitted["model"]
    model.eval()
    with torch.no_grad():
        pred_log = model(_inputs(test, fitted["x_mean"], fitted["x_std"])).numpy()
    pred_log = pred_log * fitted["y_std"] + fitted["y_mean"]
    return pd.Series(np.exp(pred_log) * fitted["factor"], index=test.index)
