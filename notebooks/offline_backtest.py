"""Reproducible, offline walk-forward equity study using the checked-in prices."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from portfolio_weights import capped_weights

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["mom_1m", "mom_3m", "mom_6m", "vol_1m", "vol_3m", "vol_6m", "volume_ratio"]
PORTFOLIOS = ["top5_return", "risk_net_return", "universe_return"]


def validated_bars(prices):
    """Keep genuinely missing observations, but reject malformed supplied values."""
    columns = ["date", "ticker", "adj_close", "volume"]
    missing = [column for column in columns if column not in prices.columns]
    if missing:
        raise ValueError(f"Missing price columns: {', '.join(missing)}")
    data = prices[columns].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    if data[["date", "ticker"]].isna().any().any() or data.duplicated(["date", "ticker"]).any():
        raise ValueError("Dates and tickers must be non-null and unique as pairs")

    for column, positive in [("adj_close", True), ("volume", False)]:
        raw = data[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        valid = np.isfinite(numeric) & (numeric.gt(0) if positive else numeric.ge(0))
        # Pandas converts booleans to 0/1 in mixed columns.
        if pd.api.types.is_bool_dtype(raw) or not pd.api.types.is_numeric_dtype(raw):
            valid &= ~raw.map(lambda value: isinstance(value, (bool, np.bool_)))
        invalid = raw.notna() & ~valid
        if invalid.any():
            row = data.loc[invalid].iloc[0]
            rule = "positive" if positive else "nonnegative"
            raise ValueError(
                f"Invalid {column} for {row['ticker']} on {row['date'].date()}: "
                f"expected a finite {rule} number or a missing observation"
            )
        data[column] = numeric
    return data


def read_price_snapshot(path):
    """Preserve explicit bad CSV tokens instead of silently parsing them as missing."""
    # Only empty CSV fields mean missing observations.  In particular, pandas'
    # default NA aliases would otherwise hide supplied values such as "NaN"
    # and "NULL" from validated_bars().
    def parse_supplied_value(value):
        return None if value == "" else value

    prices = pd.read_csv(path, converters={
        column: parse_supplied_value for column in ("adj_close", "volume")
    })
    data = validated_bars(prices)
    # A genuinely absent bar may be an absent row or an empty placeholder
    # (as in the checked-in snapshot before a ticker's first trading session).
    # It cannot contain a volume or another observed price but no adjusted close.
    observed = [column for column in ("open", "high", "low", "close", "volume")
                if column in prices.columns]
    incomplete = data["adj_close"].isna() & prices[observed].notna().any(axis=1)
    if incomplete.any():
        row = data.loc[incomplete].iloc[0]
        raise ValueError(
            f"Invalid adj_close for {row['ticker']} on {row['date'].date()}: "
            "missing adjusted close in an otherwise observed bar"
        )
    return data


def modeling_panel(prices):
    """Use a common observed session grid; never fill prices across absent bars."""
    data = validated_bars(prices)
    close = data.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    # A date with no observed adjusted close is not a trading session in
    # this snapshot. Empty placeholders must not change session lags or
    # become month-ends. Keep missing closes on dates other tickers traded.
    close = close.dropna(how="all")
    if close.empty:
        raise ValueError("No observed adjusted closes in the price snapshot")
    volume = data.pivot(index="date", columns="ticker", values="volume").reindex_like(close)
    returns = close.pct_change(fill_method=None)
    month_ends = pd.Series(close.index, index=close.index.to_period("M")).groupby(level=0).last()
    ends = pd.DatetimeIndex(month_ends)
    features = {}
    for months, sessions in [(1, 21), (3, 63), (6, 126)]:
        features[f"mom_{months}m"] = close.pct_change(sessions, fill_method=None).loc[ends]
        features[f"vol_{months}m"] = returns.rolling(sessions).std().loc[ends]
    features["volume_ratio"] = (volume / volume.rolling(63).mean()).loc[ends]
    now = close.loc[ends]
    consecutive = pd.Series(
        np.r_[np.diff(month_ends.index.asi8) == 1, False], index=ends
    )
    features["target"] = (now.shift(-1) / now - 1).where(consecutive, axis=0)
    index = pd.MultiIndex.from_product([ends, close.columns], names=["date", "ticker"])
    out = pd.DataFrame({key: frame.to_numpy().ravel() for key, frame in features.items()}, index=index)
    out = out.reset_index().replace([np.inf, -np.inf], np.nan)
    next_end = pd.Series(ends, index=ends).shift(-1).where(consecutive)
    out["target_end"] = out["date"].map(next_end)
    return out


def walk_forward(panel, train_months=24):
    """Fit only observations with terminal closes strictly before the signal date."""
    ready = panel.dropna(subset=FEATURES).sort_values(["date", "ticker"])
    signals = []
    for signal_date, candidates in ready.groupby("date", sort=True):
        earliest = (signal_date.to_period("M") - train_months).start_time
        train = ready.loc[
            ready["date"].ge(earliest) & ready["target_end"].lt(signal_date)
        ].dropna(subset=["target"])
        if train["date"].nunique() < train_months - 1:
            continue
        model = make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42))
        model.fit(train[FEATURES], train["target"])
        predicted = candidates.copy()
        predicted["prediction"] = model.predict(candidates[FEATURES])
        predicted["latest_training_label_end"] = train["target_end"].max()
        signals.append(predicted)
    if not signals:
        raise ValueError("Insufficient matured monthly labels for walk-forward evaluation")
    return pd.concat(signals, ignore_index=True)


def evaluate(signals, transaction_cost=0.002):
    """Do not use target availability for ranking; report only fully realized months."""
    rows = []
    previous = pd.Series(dtype=float)
    for date, month in signals.groupby("date", sort=True):
        ranked = month.sort_values(["prediction", "ticker"], ascending=[False, True]).set_index("ticker")
        pos = ranked.loc[ranked["prediction"] > 0]
        pos = pos.loc[pos["vol_3m"].gt(0)]
        if not pos.empty:
            pos = pos.loc[pos["vol_3m"] <= pos["vol_3m"].quantile(0.8)].head(6)
        weights = pd.Series(
            capped_weights(pos["prediction"] / pos["vol_3m"], cap=0.25), index=pos.index
        )
        # Target-to-target turnover proxy; do not imply drift-adjusted actual fills.
        turnover = weights.subtract(previous, fill_value=0).abs().sum()
        previous = weights
        if ranked["target"].isna().any() or ranked["target_end"].nunique() != 1:
            continue
        gross = float(weights.dot(ranked.loc[weights.index, "target"]))
        rows.append({
            "signal_date": date, "return_end_date": ranked["target_end"].iloc[0],
            "latest_training_label_end": ranked["latest_training_label_end"].iloc[0],
            "universe_size": len(ranked), "top5_return": ranked.head(5)["target"].mean(),
            "risk_gross_return": gross, "risk_net_return": gross - turnover * transaction_cost,
            "risk_cash_weight": max(0.0, 1 - weights.sum()), "risk_turnover": turnover,
            "max_risk_weight": weights.max() if len(weights) else 0.0,
            "universe_return": ranked["target"].mean(),
        })
    if not rows:
        raise ValueError("No fully realized evaluation periods")
    return pd.DataFrame(rows)


def metrics(monthly):
    """Compute annualized growth only for a contiguous set of completed months."""
    end = monthly["return_end_date"].dt.to_period("M")
    contiguous = (end.max() - end.min()).n + 1 == len(end)
    rows = []
    for name in PORTFOLIOS:
        ret = monthly[name].to_numpy()
        wealth = np.r_[1.0, np.cumprod(1 + ret)]
        vol = np.std(ret, ddof=1) if len(ret) > 1 else np.nan
        rows.append({
            "portfolio": name, "months": len(ret),
            "cagr": wealth[-1] ** (12 / len(ret)) - 1 if contiguous else np.nan,
            "annualized_volatility": np.sqrt(12) * vol,
            "sharpe_zero_cash_rate": np.sqrt(12) * ret.mean() / vol if vol > 0 else np.nan,
            "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min() if contiguous else np.nan,
        })
    return pd.DataFrame(rows)


def run(prices):
    return evaluate(walk_forward(modeling_panel(prices)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "data/processed/prices_clean.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/validated")
    args = parser.parse_args()
    monthly = run(read_price_snapshot(args.prices))
    summary = metrics(monthly)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(args.output_dir / "monthly_returns.csv", index=False, float_format="%.8f")
    summary.to_csv(args.output_dir / "performance_summary.csv", index=False, float_format="%.8f")
    print(f"Evaluated {len(monthly)} fully realized periods.")


if __name__ == "__main__":
    main()
