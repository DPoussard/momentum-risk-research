"""Own-stock historical/EWMA/GARCH forecasts with fingerprinted offline reuse.

Forecasts are indexed by origin month. Weights are indexed by holding month,
using the immediately preceding origin, never searching backward across gaps.
"""
import hashlib
import json
from pathlib import Path
import arch
import numpy as np
import pandas as pd
from .volatility import historical_volatility, ewma_volatility
from .garch import garch_monthly_volatility
from .wml_pipeline import file_sha256

MODEL_STRATEGIES = {"historical": "managed_own_risk", "ewma": "managed_ewma", "garch": "managed_garch"}
MODEL_LABELS = {"historical": "Historical", "ewma": "EWMA", "garch": "GARCH"}


def forecast_signature(daily, risk):
    params = {"window": risk["window"], "horizon": risk["trading_days_per_month"],
              "decay": risk.get("ewma_decay", .94), "garch_window": risk.get("garch_estimation_window", 756),
              "distribution": risk.get("garch_distribution", "normal")}
    code = {p.name: file_sha256(p) for p in [Path(__file__), Path(__file__).with_name("garch.py"), Path(__file__).with_name("volatility.py")]}
    return {"daily_sha256": hashlib.sha256(pd.util.hash_pandas_object(daily, index=True).values.tobytes()).hexdigest(),
            "params": params, "code": code, "pandas": pd.__version__, "numpy": np.__version__, "arch": arch.__version__}


def compute_forecasts(daily, risk):
    if not isinstance(daily.index, pd.DatetimeIndex) or not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("Own daily WML requires unique sorted daily dates")
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Own daily WML must be complete; no KF or aggregated-zero fallback")
    last = lambda x: x.groupby(x.index.to_period("M")).agg(lambda s: s.iloc[-1])
    params = dict(trading_days_per_month=risk["trading_days_per_month"])
    historical = last(historical_volatility(daily, window=risk["window"], **params))
    ewma = last(ewma_volatility(daily, decay=risk.get("ewma_decay", .94), initialization_window=risk["window"], **params))
    garch = garch_monthly_volatility(daily, estimation_window=risk.get("garch_estimation_window", 756),
        forecast_horizon=risk["trading_days_per_month"], distribution=risk.get("garch_distribution", "normal"))
    return pd.DataFrame({"historical": historical, "ewma": ewma, "garch": garch}).rename_axis("origin_month")


def holding_risk(forecasts, months, annual_target):
    if not isinstance(months, pd.PeriodIndex) or months.freqstr != "M" or not months.is_unique or not months.is_monotonic_increasing:
        raise ValueError("Holding months must be unique sorted monthly periods")
    if months.empty or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Holding months must be consecutive")
    if not forecasts.index.is_unique or not forecasts.index.is_monotonic_increasing:
        raise ValueError("Forecast origins must be unique and sorted")
    result = {}
    for name in MODEL_STRATEGIES:
        sigma = forecasts[name].reindex(months - 1)
        sigma.index = months
        if not np.isfinite(sigma).all() or not sigma.gt(0).all():
            raise ValueError(f"{name}: incomplete/nonpositive prior-month forecasts; no fallback or cash fill")
        result[name] = pd.DataFrame({"previous_month_sigma": sigma, "forecast_available": True,
            "weight": annual_target / np.sqrt(12) / sigma}, index=months)
    return result


def model_risk(build, months, risk, folder, *, allow_fit=True):
    if build.daily_reconstructed is None:
        raise ValueError("Reconstructed daily WML is required; KF fallback forbidden")
    folder = Path(folder)
    daily = build.daily_reconstructed.WML
    signature = forecast_signature(daily, risk)
    path, manifest = folder / "model_forecasts.csv", folder / "model_forecasts.json"
    valid = False
    if path.exists() and manifest.exists():
        metadata = json.loads(manifest.read_text())
        valid = metadata.get("signature") == signature and metadata.get("sha256") == file_sha256(path)
    if valid:
        forecasts = pd.read_csv(path, index_col=0)
        forecasts.index = pd.PeriodIndex(forecasts.index, freq="M", name="origin_month")
    else:
        if not allow_fit:
            raise ValueError("Missing/stale own-stock model forecasts; run python run_all.py")
        forecasts = compute_forecasts(daily, risk)
        folder.mkdir(parents=True, exist_ok=True)
        forecasts.to_csv(path)
        manifest.write_text(json.dumps({"signature": signature, "sha256": file_sha256(path),
            "source": "reconstructed daily WML only", "timing": "origin month-end -> next holding month"}, indent=2) + "\n")
    return holding_risk(forecasts, months, risk["annual_target"]), forecasts
