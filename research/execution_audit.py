"""
Causal backtest for intraday SSVI implied-volatility mean reversion.

Evaluates delta-hedged option trades triggered by causal rolling z-scores of
(market_iv - ssvi_iv), accounting for bid-ask spread crossing, per-contract
commissions, daily block-bootstrap confidence intervals, and randomized placebos.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

RAW_COLS = [
    "datetime",
    "expiry",
    "strike",
    "right",
    "is_otm",
    "spot",
    "time_to_expiry",
    "bid",
    "ask",
    "market_iv",
    "ssvi_iv",
    "eta",
    "rho_0",
    "cum_volume",
]

MERGE_KEY = ["date", "contract_id", "datetime"]
DEFAULT_TICKERS = [
    "INTC", "PLTR", "RIVN", "SMCI", "SPY", "AAPL",
    "XYZ", "UBER", "SBUX", "PYPL", "FTNT", "APP",
]

rng = np.random.default_rng(0)


def bs_delta(
    spot: np.ndarray,
    strike: np.ndarray,
    ttm: np.ndarray,
    iv: np.ndarray,
    right: np.ndarray,
    r: float = 0.04,
) -> np.ndarray:
    ttm = np.maximum(ttm, 1e-6)
    iv = np.maximum(iv, 1e-4)
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * ttm) / (iv * np.sqrt(ttm))
    call_delta = norm.cdf(d1)
    return np.where(right == "C", call_delta, call_delta - 1.0)


def bs_vega(
    spot: np.ndarray,
    strike: np.ndarray,
    ttm: np.ndarray,
    iv: np.ndarray,
    r: float = 0.04,
) -> np.ndarray:
    ttm = np.maximum(ttm, 1e-6)
    iv = np.maximum(iv, 1e-4)
    d1 = (np.log(spot / strike) + (r + 0.5 * iv * iv) * ttm) / (iv * np.sqrt(ttm))
    return spot * norm.pdf(d1) * np.sqrt(ttm)


def load_surface_data(ticker: str, data_dir: str, start_date: str) -> pd.DataFrame | None:
    files = [
        f for f in sorted(Path(data_dir).glob(f"*/{ticker}_calibrated_surface.csv*"))
        if f.parent.name >= start_date
    ]
    if not files:
        return None

    frames = []
    for path in files:
        df = pd.read_csv(path, usecols=RAW_COLS)
        df["date"] = path.parent.name
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["datetime"] = pd.to_datetime(data["datetime"])
    data["is_otm"] = data["is_otm"].astype(bool)
    data["contract_id"] = (
        data["right"] + "_" + data["strike"].astype(str) + "_" + data["expiry"].astype(str)
    )

    return (
        data.dropna(subset=["market_iv", "ssvi_iv", "bid", "ask", "spot"])
        .sort_values(MERGE_KEY)
        .reset_index(drop=True)
    )


def prepare_signals(data: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    comm_per_share = args.commission / 100.0

    quotes = data[(data["bid"] > 0) & (data["ask"] >= data["bid"])].copy()
    quotes["mid"] = (quotes["bid"] + quotes["ask"]) / 2.0
    quotes["spread_rel"] = (quotes["ask"] - quotes["bid"]) / quotes["mid"]
    quotes["delta"] = bs_delta(
        quotes["spot"].to_numpy(),
        quotes["strike"].to_numpy(),
        quotes["time_to_expiry"].to_numpy(),
        quotes["market_iv"].to_numpy(),
        quotes["right"].to_numpy(),
    )
    quotes["vega"] = bs_vega(
        quotes["spot"].to_numpy(),
        quotes["strike"].to_numpy(),
        quotes["time_to_expiry"].to_numpy(),
        quotes["ssvi_iv"].to_numpy(),
    )

    grouped_quotes = quotes.groupby(["date", "contract_id"])
    quotes["stale_quote"] = (
        (grouped_quotes["bid"].shift(1) == quotes["bid"])
        & (grouped_quotes["ask"].shift(1) == quotes["ask"])
    )

    bad_calibration = (quotes["eta"] < args.min_eta) | (quotes["rho_0"].abs() >= args.max_rho)
    liquid_otm = quotes[
        ~bad_calibration & quotes["is_otm"] & (quotes["cum_volume"] > args.min_vol)
    ].copy()
    liquid_otm["iv_dev"] = liquid_otm["market_iv"] - liquid_otm["ssvi_iv"]

    grouped_dev = liquid_otm.groupby(["date", "contract_id"])["iv_dev"]
    liquid_otm["bias"] = grouped_dev.transform(
        lambda s: s.shift(1).rolling(args.window, min_periods=30).mean()
    )
    liquid_otm["std"] = grouped_dev.transform(
        lambda s: s.shift(1).rolling(args.window, min_periods=30).std()
    )

    eff_std = np.maximum(liquid_otm["std"], args.sd_min)
    liquid_otm["z"] = (liquid_otm["iv_dev"] - liquid_otm["bias"]) / eff_std

    liquid_otm["est_edge"] = liquid_otm["vega"] * (liquid_otm["iv_dev"] - liquid_otm["bias"]).abs()
    roundtrip_cost = (liquid_otm["ask"] - liquid_otm["bid"]) + 2.0 * comm_per_share

    eligible = liquid_otm[
        (~liquid_otm["stale_quote"])
        & (liquid_otm["mid"] >= args.min_price)
        & (liquid_otm["spread_rel"] <= args.max_spread)
        & np.isfinite(liquid_otm["z"])
        & (liquid_otm["std"] >= args.sd_min)
        & (liquid_otm["est_edge"] >= np.maximum(args.edge_min, args.edge_mult * roundtrip_cost))
    ].copy()

    return quotes, eligible


def lookup_quotes(
    signals: pd.DataFrame, quotes: pd.DataFrame, offset_min: int, suffix: str
) -> pd.DataFrame:
    keys = signals[MERGE_KEY].copy()
    keys["datetime"] = keys["datetime"] + pd.Timedelta(minutes=offset_min)
    merged = keys.merge(quotes[MERGE_KEY + ["bid", "ask", "mid", "spot"]], on=MERGE_KEY, how="left")
    return (
        merged[["bid", "ask", "mid", "spot"]]
        .rename(columns=lambda col: f"{col}{suffix}")
        .reset_index(drop=True)
    )


def simulate_trades(
    signals: pd.DataFrame,
    quotes: pd.DataFrame,
    direction: np.ndarray,
    horizon_min: int,
    comm_per_share: float,
) -> pd.DataFrame:
    """Simulate delta-hedged trades (-1: short overpriced IV, +1: long underpriced IV)."""
    signals = signals.reset_index(drop=True).copy()
    signals["direction"] = np.asarray(direction)

    trades = pd.concat(
        [
            signals,
            lookup_quotes(signals, quotes, 0, "_entry"),
            lookup_quotes(signals, quotes, horizon_min, "_exit"),
            lookup_quotes(signals, quotes, horizon_min, "_mid_exit"),
        ],
        axis=1,
    )
    trades = trades.dropna(
        subset=[
            "bid_entry", "ask_entry", "bid_exit", "ask_exit",
            "spot_entry", "spot_exit", "mid_mid_exit", "spot_mid_exit",
        ]
    )

    is_short = trades["direction"] == -1
    option_pnl = np.where(
        is_short,
        trades["bid_entry"] - trades["ask_exit"],
        trades["bid_exit"] - trades["ask_entry"],
    )
    hedge_pnl = -(trades["direction"] * trades["delta"]) * (trades["spot_exit"] - trades["spot_entry"])
    trades["pnl"] = option_pnl + hedge_pnl - 2.0 * comm_per_share

    naive_mid_pnl = np.where(
        is_short,
        trades["mid"] - trades["mid_mid_exit"],
        trades["mid_mid_exit"] - trades["mid"],
    )
    trades["pnl_mid"] = naive_mid_pnl - (trades["direction"] * trades["delta"]) * (
        trades["spot_mid_exit"] - trades["spot"]
    )
    return trades


def daily_bootstrap_ci(trades: pd.DataFrame, col: str, n_boot: int = 2000) -> tuple[float, float]:
    daily = trades.groupby("date")[col].agg(["sum", "count"])
    if len(daily) < 3:
        return (np.nan, np.nan)
    sums = daily["sum"].to_numpy()
    counts = daily["count"].to_numpy()
    idx = rng.integers(0, len(daily), size=(n_boot, len(daily)))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return tuple(np.percentile(boot_means, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal SSVI intraday volatility arbitrage backtest.")
    parser.add_argument("tickers", nargs="*", default=DEFAULT_TICKERS)
    parser.add_argument("--data-dir", default="calibrated_surfaces")
    parser.add_argument("--start-date", default="0000-00-00")
    parser.add_argument("--z", type=float, default=4.0)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--commission", type=float, default=0.65, help="$/contract/side")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--min-vol", type=float, default=100.0)
    parser.add_argument("--min-price", type=float, default=1.0)
    parser.add_argument("--max-spread", type=float, default=0.08)
    parser.add_argument("--min-eta", type=float, default=0.08)
    parser.add_argument("--max-rho", type=float, default=0.95)
    parser.add_argument("--sd-min", type=float, default=0.0015)
    parser.add_argument("--edge-mult", type=float, default=1.5)
    parser.add_argument("--edge-min", type=float, default=0.02)
    args = parser.parse_args()

    comm_per_share = args.commission / 100.0
    summary_rows = []

    for ticker in args.tickers:
        data = load_surface_data(ticker, args.data_dir, args.start_date)
        if data is None:
            print(f"{ticker}: no data")
            continue

        quotes, eligible = prepare_signals(data, args)
        signals = eligible[eligible["z"].abs() > args.z]
        if signals.empty:
            print(f"{ticker}: no signals with |z| > {args.z}")
            continue

        direction = np.where(signals["z"].to_numpy() > 0, -1, 1)
        trades = simulate_trades(signals, quotes, direction, args.horizon, comm_per_share)
        if trades.empty:
            print(f"{ticker}: no signals with complete exit quotes")
            continue

        placebo_pnls = []
        for _ in range(5):
            sample = eligible.sample(
                n=min(len(trades), len(eligible)),
                random_state=int(rng.integers(1e9)),
            )
            rand_dir = rng.choice([-1, 1], size=len(sample))
            rand_trades = simulate_trades(sample, quotes, rand_dir, args.horizon, comm_per_share)
            placebo_pnls.append(rand_trades["pnl"].mean())

        ci_low, ci_high = daily_bootstrap_ci(trades, "pnl")
        summary_rows.append({
            "ticker": ticker,
            "signals": len(signals),
            "executed": len(trades),
            "days": trades["date"].nunique(),
            "stale_signal_%": round(100.0 * signals["stale_quote"].mean(), 1),
            "stale_base_%": round(100.0 * eligible["stale_quote"].mean(), 1),
            "pnl_mid_$": round(trades["pnl_mid"].mean(), 4),
            "pnl_exec_$": round(trades["pnl"].mean(), 4),
            "ci95_days": f"[{ci_low:.3f},{ci_high:.3f}]",
            "winrate_%": round(100.0 * (trades["pnl"] > 0).mean(), 1),
            "$/contract": round(100.0 * trades["pnl"].mean(), 1),
            "placebo_$": round(float(np.mean(placebo_pnls)), 4),
            "short_trades": int((trades["direction"] == -1).sum()),
        })

        #trades[["date", "datetime", "contract_id", "z", "direction", "pnl", "pnl_mid"]].to_csv(f"trades_{ticker}.csv", index=False) 

    if summary_rows:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", None)
        summary = pd.DataFrame(summary_rows)
        print(
            f"\nz > {args.z} | horizon {args.horizon} min | spread-crossing execution | "
            f"commission ${args.commission}/contract/side"
        )
        print(summary.to_string(index=False))
        summary.to_csv("backtest_summary.csv", index=False)


if __name__ == "__main__":
    main()