"""
Historical SSVI Volatility Surface Calibration Engine (v3).

Pipeline guarantees:
1. Causal spot alignment: Uses the prior 1-minute close (`close.shift(1)`) to prevent
   look-ahead bias against option quotes opened at the start of the minute.
2. Causal volume tracking: Computes cumulative intraday volume prior to forward-filling
   missing minutes (`cumsum().shift(1)`) so stale quotes never inflate volume.
3. Calendar arbitrage enforcement: Applies a running maximum across sorted expiries
   for ATM total variance (`theta`) prior to global SSVI optimization.

Usage:
    python historical_ssvi_engine.py                  # Run full historical dataset
    python historical_ssvi_engine.py --sample         # Run sample dataset (./data/sample)
    python historical_ssvi_engine.py 2026-10-05       # Filter by trading date
    python historical_ssvi_engine.py 2026-10-05 AAPL  # Filter by date and ticker
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from realtime.options_pricer import OptionsPricer
from realtime.rates_and_divs import DividendManager, YieldCurve, YieldCurveHistory


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Filesystem paths (preserved for local environment compatibility)
MARKET_DATA_DIR: Path = Path("./analysis/MarketData")
SAMPLE_DATA_DIR: Path = Path("./data/sample")
RESULTS_DIR: Path = Path("./calibrated_surfaces")

OPTION_FILENAME_PATTERN: re.Pattern[str] = re.compile(
    r"^(?P<right>[CP])_(?P<expiry>\d{8})_(?P<strike>\d+(?:\.\d+)?)\.csv$"
)

# Filtering & calibration hyperparameters
SPREAD_THRESHOLD_PCT: float = 15.0
SNAPSHOT_STEP_MINUTES: int = 1
MAX_STALE_MINUTES: int = 5
MIN_EXPIRY_DAYS: float = 1.0
MIN_OTM_POINTS: int = 10
SECONDS_PER_YEAR: float = 365.0 * 24.0 * 3600.0


def compute_time_to_expiry(expiry: str, timestamp: pd.Timestamp) -> float:
    """Compute annualized time to expiration assuming a 16:00 market close.


    """
    expiry_dt: datetime = datetime.strptime(expiry, "%Y%m%d") + timedelta(hours=16)
    current_dt: datetime = pd.Timestamp(timestamp).to_pydatetime()
    return max((expiry_dt - current_dt).total_seconds() / SECONDS_PER_YEAR, 1e-6)


def align_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """Resample an intraday time series onto a 1-minute grid with bounded forward-fill."""
    if df.empty:
        return df

    aligned: pd.DataFrame = df.copy()
    aligned["datetime"] = pd.to_datetime(aligned["datetime"])
    aligned = aligned.set_index("datetime").sort_index()
    aligned = aligned[~aligned.index.duplicated(keep="last")]
    return aligned.resample("1min").ffill(limit=MAX_STALE_MINUTES).dropna()


def load_aligned_spot(stock_file: Path) -> pd.DataFrame:
    """Load underlying spot prices lagged by 1 minute on a uniform grid to avoid look-ahead bias.
    returns Pandas DataFrame with datetime and spot (underlying)
    """
    df_raw: pd.DataFrame = pd.read_csv(stock_file, usecols=["datetime", "close"])
    if df_raw.empty:
        return pd.DataFrame()

    df_raw["datetime"] = pd.to_datetime(df_raw["datetime"])
    df_raw = df_raw.set_index("datetime").sort_index()
    df_raw = df_raw[~df_raw.index.duplicated(keep="last")]

    close_grid: pd.Series = df_raw["close"].resample("1min").ffill(limit=MAX_STALE_MINUTES)
    return close_grid.shift(1).dropna().rename("spot").to_frame()


def load_and_filter_options(
    ticker_path: Path,
    df_spot: pd.DataFrame,
    metrics: dict[str, Any],
) -> pd.DataFrame:
    """Ingest raw option contract CSVs, apply liquidity/spread filters, and align with spot.
    Returns a Pandas DataFrame of all the options of one derivative 
    """
    valid_contracts: list[pd.DataFrame] = []

    for csv_file in sorted(ticker_path.glob("*.csv")):
        match: re.Match[str] | None = OPTION_FILENAME_PATTERN.match(csv_file.name)
        if match is None:
            continue

        metrics["files_scanned"] += 1
        right: str = match.group("right")
        expiry: str = match.group("expiry")
        strike: float = float(match.group("strike"))

        df_opt: pd.DataFrame = pd.read_csv(csv_file, usecols=["datetime", "bid", "ask", "vol"])
        if df_opt.empty:
            metrics["empty_after_filters"] += 1
            continue

        df_opt = df_opt.sort_values("datetime")
        total_daily_vol: float = float(df_opt["vol"].sum())
        if total_daily_vol == 0.0:
            metrics["zero_volume_contracts"] += 1

        # Compute causal cumulative volume before resampling so forward-fill does not duplicate volume
        df_opt["cum_volume"] = df_opt["vol"].cumsum().shift(1).fillna(0.0)
        df_opt = df_opt.drop(columns=["vol"])

        df_opt = align_time_series(df_opt)
        if df_opt.empty:
            metrics["empty_after_filters"] += 1
            continue

        df_merged: pd.DataFrame = df_opt.join(df_spot["spot"], how="inner").reset_index()
        df_merged = df_merged[(df_merged["bid"] > 0.0) & (df_merged["ask"] >= df_merged["bid"])]
        df_merged["spread_pct"] = (
            (df_merged["ask"] - df_merged["bid"]) / df_merged["bid"] * 100.0
        )
        df_merged = df_merged[df_merged["spread_pct"] <= SPREAD_THRESHOLD_PCT]

        if df_merged.empty:
            metrics["empty_after_filters"] += 1
            continue

        df_merged["right"] = right
        df_merged["expiry"] = expiry
        df_merged["strike"] = strike
        df_merged["mid"] = (df_merged["bid"] + df_merged["ask"]) / 2.0
        df_merged["daily_volume_noncausal"] = total_daily_vol

        valid_contracts.append(df_merged)
        metrics["valid_contracts"] += 1

    if not valid_contracts:
        return pd.DataFrame()

    return pd.concat(valid_contracts, ignore_index=True)


def calibrate_snapshot(
    minute: pd.Timestamp,
    df_minute: pd.DataFrame,
    yield_curve: YieldCurve,
    spot: float,
    dividend_yield: float,
) -> tuple[list[dict[str, Any]], str]:
    """Calibrate a global SSVI surface for a single timestamp and evaluate fitted IVs."""
    extracted_chains: dict[str, pd.DataFrame] = {}
    expiry_years: dict[str, float] = {}
    atm_thetas: dict[str, float] = {}

    #create dicctionary of df, with all the expiries
    #dicctionary with thetas and time to expiry
    for expiry, df_exp in df_minute.groupby("expiry"):
        expiry_str: str = str(expiry)
        t: float = compute_time_to_expiry(expiry_str, minute)
        if t < MIN_EXPIRY_DAYS / 365.0:
            continue

        rate: float = yield_curve.get_rate(t)
        df_slice: pd.DataFrame = df_exp.copy()
        df_slice["market_iv"] = df_slice.apply(
            lambda row: OptionsPricer.implied_vol_bisection(
                row["mid"], spot, row["strike"], t, rate, dividend_yield, row["right"]
            ),
            axis=1,
        )
        df_slice = df_slice.dropna(subset=["market_iv"])
        if df_slice.empty:
            continue

        df_slice["dist_spot"] = (df_slice["strike"] - spot).abs()
        atm_quotes: pd.DataFrame = df_slice.sort_values("dist_spot").head(3)
        atm_thetas[expiry_str] = float(atm_quotes["market_iv"].mean() ** 2 * t)
        expiry_years[expiry_str] = t
        extracted_chains[expiry_str] = df_slice

    if not atm_thetas:
        return [], "INSUFFICIENT_OTM_POINTS"

    # Build flat 1D calibration vectors while enforcing non-decreasing ATM total variance
    otm_k: list[float] = []
    otm_w: list[float] = []
    otm_theta: list[float] = []
    running_max_theta: float = 0.0

    for expiry_str in sorted(atm_thetas.keys()):
        running_max_theta = max(running_max_theta, atm_thetas[expiry_str])
        atm_thetas[expiry_str] = running_max_theta

        df_slice = extracted_chains[expiry_str]
        otm_mask: pd.Series = (
            ((df_slice["right"] == "C") & (df_slice["strike"] >= spot))
            | ((df_slice["right"] == "P") & (df_slice["strike"] < spot))
        )
        df_otm: pd.DataFrame = df_slice[otm_mask]
        if df_otm.empty:
            continue

        t = expiry_years[expiry_str]
        rate = yield_curve.get_rate(t)
        k_arr, w_arr = OptionsPricer.compute_ssvi_inputs(
            spot,
            df_otm["strike"].to_numpy(),
            df_otm["market_iv"].to_numpy(),
            t,
            rate,
            dividend_yield,
        )
        otm_k.extend(k_arr)
        otm_w.extend(w_arr)
        otm_theta.extend([running_max_theta] * len(k_arr))

    if len(otm_k) <= MIN_OTM_POINTS:
        return [], "INSUFFICIENT_OTM_POINTS"

    params = OptionsPricer.calibrate_global_ssvi(
        np.asarray(otm_k, dtype=np.float64),
        np.asarray(otm_theta, dtype=np.float64),
        np.asarray(otm_w, dtype=np.float64),
    )
    if params is None:
        return [], "CALIBRATION_FAILED"

    rho_0, rho_infty, lam, eta, gamma = params

    # Evaluate calibrated SSVI surface across all valid contracts in the snapshot
    snapshot_rows: list[dict[str, Any]] = []
    for expiry_str, df_slice in extracted_chains.items():
        t = expiry_years[expiry_str]
        theta: float = atm_thetas[expiry_str]
        rate = yield_curve.get_rate(t)
        forward: float = spot * math.exp((rate - dividend_yield) * t)

        for _, row in df_slice.iterrows():
            k_val: float = math.log(row["strike"] / forward)
            w_fit: float = float(
                OptionsPricer.ssvi_total_variance(
                    np.array([k_val], dtype=np.float64),
                    theta,
                    rho_0,
                    rho_infty,
                    lam,
                    eta,
                    gamma,
                )[0]
            )
            ssvi_iv: float = math.sqrt(max(w_fit, 0.0) / t)
            is_otm: bool = (row["right"] == "C" and row["strike"] >= spot) or (
                row["right"] == "P" and row["strike"] < spot
            )

            snapshot_rows.append(
                {
                    "datetime": minute,
                    "expiry": expiry_str,
                    "strike": row["strike"],
                    "right": row["right"],
                    "is_otm": is_otm,
                    "spot": spot,
                    "forward": forward,
                    "time_to_expiry": t,
                    "mid_price": row["mid"],
                    "spread_pct": row["spread_pct"],
                    "bid": row["bid"],
                    "ask": row["ask"],
                    "cum_volume": row["cum_volume"],
                    "daily_volume_noncausal": row["daily_volume_noncausal"],
                    "market_iv": row["market_iv"],
                    "ssvi_iv": ssvi_iv,
                    "abs_iv_error": abs(row["market_iv"] - ssvi_iv),
                    "theta": theta,
                    "rho_0": rho_0,
                    "rho_infty": rho_infty,
                    "lambda": lam,
                    "eta": eta,
                    "gamma": gamma,
                }
            )

    return snapshot_rows, "OK"


def process_ticker_day(
    date_str: str,
    ticker: str,
    ticker_path: Path,
    yield_curve: YieldCurve,
    dividend_manager: DividendManager,
) -> dict[str, Any]:
    """Run full SSVI surface calibration pipeline for a single ticker and trading date."""
    metrics: dict[str, Any] = {
        "date": date_str,
        "ticker": ticker,
        "files_scanned": 0,
        "zero_volume_contracts": 0,
        "empty_after_filters": 0,
        "valid_contracts": 0,
        "snapshots_selected": 0,
        "insufficient_points": 0,
        "calibration_failed": 0,
        "calibrated_snapshots": 0,
        "output_rows": 0,
        "status": "",
    }

    output_dir: Path = RESULTS_DIR / date_str
    output_file: Path = output_dir / f"{ticker}_calibrated_surface.csv"
    if output_file.exists():
        metrics["status"] = "ALREADY_EXISTS"
        return metrics

    stock_file: Path = ticker_path / f"{ticker}_STOCK.csv"
    if not stock_file.exists():
        metrics["status"] = "MISSING_STOCK_FILE"
        logger.warning("%s %s: missing STOCK file.", ticker, date_str)
        return metrics

    df_spot: pd.DataFrame = load_aligned_spot(stock_file)
    if df_spot.empty:
        metrics["status"] = "EMPTY_STOCK_DATA"
        return metrics

    dividend_yield: float = dividend_manager.get_dividend_yield(ticker)

    df_master: pd.DataFrame = load_and_filter_options(ticker_path, df_spot, metrics)
    if df_master.empty:
        metrics["status"] = "NO_CONTRACTS_AFTER_FILTERS"
        return metrics

    unique_minutes: pd.DatetimeIndex = pd.DatetimeIndex(df_master["datetime"].unique()).sort_values()
    selected_minutes: set[pd.Timestamp] = set(unique_minutes[::SNAPSHOT_STEP_MINUTES])
    metrics["snapshots_selected"] = len(selected_minutes)

    calibrated_rows: list[dict[str, Any]] = []
    for minute, df_minute in df_master.groupby("datetime"):
        ts_minute: pd.Timestamp = pd.Timestamp(minute)
        if ts_minute not in selected_minutes:
            continue

        spot: float = float(df_minute["spot"].iloc[0])
        snapshot_rows, status = calibrate_snapshot(
            ts_minute, df_minute, yield_curve, spot, dividend_yield
        )

        if status == "INSUFFICIENT_OTM_POINTS":
            metrics["insufficient_points"] += 1
        elif status == "CALIBRATION_FAILED":
            metrics["calibration_failed"] += 1
        elif status == "OK":
            metrics["calibrated_snapshots"] += 1
            calibrated_rows.extend(snapshot_rows)

    if calibrated_rows:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(calibrated_rows).to_csv(output_file, index=False, float_format="%.6g")
        metrics["output_rows"] = len(calibrated_rows)
        metrics["status"] = "OK"
    elif metrics["calibrated_snapshots"] == 0 and metrics["calibration_failed"] == 0:
        metrics["status"] = "INSUFFICIENT_OTM_ALL_SNAPSHOTS"
    elif metrics["calibrated_snapshots"] == 0:
        metrics["status"] = "CALIBRATION_FAILED_ALL_SNAPSHOTS"
    else:
        metrics["status"] = "NO_OUTPUT_ROWS"

    return metrics


def run_calibration_engine() -> None:
    """Entry point: traverse historical market data directories and calibrate SSVI surfaces."""
    parser = argparse.ArgumentParser(description="Historical SSVI Calibration Engine")
    parser.add_argument("date", nargs="?", default=None, help="Filter by trading date (YYYY-MM-DD)")
    parser.add_argument("ticker", nargs="?", default=None, help="Filter by ticker symbol")
    parser.add_argument("--sample", action="store_true", help="Use ./data/sample instead of ./analysis/MarketData")
    args = parser.parse_args()

    data_dir: Path = SAMPLE_DATA_DIR if args.sample else MARKET_DATA_DIR
    date_filter: str | None = args.date
    ticker_filter: str | None = args.ticker

    if not data_dir.exists():
        logger.error("Market data directory not found: %s", data_dir)
        return

    logger.info("Initializing FRED yield curve history and dividend manager...")
    yield_curve_history: YieldCurveHistory = YieldCurveHistory.from_fred(
        datetime(2026, 9, 1), datetime.now()
    )
    dividend_manager: DividendManager = DividendManager()

    summary_records: list[dict[str, Any]] = []
    for year_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for date_dir in sorted(p for p in year_dir.iterdir() if p.is_dir()):
            if date_filter and date_dir.name != date_filter:
                continue

            for ticker_dir in sorted(p for p in date_dir.iterdir() if p.is_dir()):
                if ticker_filter and ticker_dir.name != ticker_filter:
                    continue

                start_time: float = time.time()
                try:
                    yield_curve: YieldCurve = yield_curve_history.for_date(date_dir.name)
                    record: dict[str, Any] = process_ticker_day(
                        date_dir.name,
                        ticker_dir.name,
                        ticker_dir,
                        yield_curve,
                        dividend_manager,
                    )
                except Exception:
                    logger.exception(
                        "Unexpected failure processing %s on %s",
                        ticker_dir.name,
                        date_dir.name,
                    )
                    record = {
                        "date": date_dir.name,
                        "ticker": ticker_dir.name,
                        "status": "EXCEPTION",
                    }

                record["elapsed_seconds"] = round(time.time() - start_time, 1)
                summary_records.append(record)
                logger.info(
                    "%s %s: %s | calibrated=%s rows=%s | %.1fs",
                    record["ticker"],
                    record["date"],
                    record["status"],
                    record.get("calibrated_snapshots"),
                    record.get("output_rows"),
                    record["elapsed_seconds"],
                )

    if summary_records:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary_filename: str = (
            "engine_summary.csv"
            if not date_filter
            else f"engine_summary_{date_filter}.csv"
        )
        df_summary: pd.DataFrame = pd.DataFrame(summary_records)
        df_summary.to_csv(RESULTS_DIR / summary_filename, index=False)
        logger.info(
            "Execution summary by status:\n%s",
            df_summary["status"].value_counts().to_string(),
        )


if __name__ == "__main__":
    run_calibration_engine()