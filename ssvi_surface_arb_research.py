"""
Strategy A validation tests (SSVI volatility smile dislocations).

Reads <results_dir>/<YYYY-MM-DD>/<TICKER>_calibrated_surface.csv(.gz)

  TEST 1 - EXECUTABILITY: Does the model price fall outside [bid, ask]?
           Buys at ask / sells at bid, evaluated `lag` minutes after the signal
           (signal uses model IV at t; execution uses market quotes at t + lag)
           net of one-way commissions. Lag 0 is shown only as an unreachable bound.
  TEST 2 - PERSISTENCE: Autocorrelation of dev = iv_market - iv_ssvi at 1, 5, 15,
           30, and 60 min, raw vs. contract-demeaned (separating static model bias
           from mean-reverting dislocations) and expiry-demeaned (idiosyncratic).
           Standard errors are computed across days, not correlated intraday rows.

Usage:
    python run_dislocation_tests.py historical_results_v3
    python run_dislocation_tests.py historical_results_v3 --start-date 2026-10-05 --commission 0.65
    python run_dislocation_tests.py historical_results_v3 --exclude-backfilled
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.special import ndtr

# --- Parameters ---------------------------------------------------------------
LAGS_MIN: list[int] = [1, 5, 15, 30, 60]
START_MIN: int = 9 * 60 + 45        # skip 09:30-09:44 open (unstable calibration)
END_MIN: int = 15 * 60 + 59
MIN_OTM_POINTS: int = 25
MIN_EXPIRIES: int = 3
MIN_ETA: float = 0.05
MAX_RHO0: float = 0.98
MIN_QUALITY_ROWS: int = 500
CONTROL: set[str] = {"AAPL", "SPY"}
TOP_FRAC: float = 0.10              # top 10% of |dev| defines large dislocations
MIN_CONTRACT_OBS: int = 60
MIN_PAIRS: int = 2000
MIN_TAIL_PAIRS: int = 200
MAX_SAMPLE_ROWS: int = 2000
CONTRACT_MULT: int = 100

COLS: list[str] = [
    "datetime", "expiry", "strike", "right", "otm", "spot", "forward",
    "t_years", "mid_price", "bid", "ask", "iv_market", "iv_ssvi", "eta", "rho_0",
]
KEYS: list[str] = ["datetime", "expiry", "strike", "right"]


class DayTest1(NamedTuple):
    date: str
    n0: int
    pos0: int
    net0: int
    n_lag: int
    pos_lag: int
    net_lag: int
    edges_pos: NDArray[np.float64]
    half_spread: NDArray[np.float64]
    dev_abs: NDArray[np.float64]


class DayTest2(NamedTuple):
    rho_raw: float
    rho_dm: float
    persist_top: float
    rho_idio: float


class DayStats(NamedTuple):
    mean: float
    se: float
    days: int



def load_excluded_dates(enabled: bool) -> set[str]:
    """Load session dates to skip when --exclude-backfilled is active."""
    if not enabled:
        return set()
    excluded: set[str] = set()
    for fname in ("backfilled_dates.txt", "excluded_dates.txt"):
        p = Path(fname)
        if p.exists():
            excluded |= {line.split()[0] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}
    return excluded


def load_surface(path: Path) -> pd.DataFrame:
    """Load a calibrated surface CSV and parse timestamps and OTM flags."""
    try:
        df = pd.read_csv(path, usecols=COLS)
    except ValueError as err:
        raise SystemExit(f"{path}: missing columns ({err}). Regenerate surface files.") from err
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["otm"] = df["otm"].astype(bool)
    return df


def filter_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Keep OTM quotes inside regular hours that pass surface quality checks."""
    mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    otm = df[df["otm"] & (mins >= START_MIN) & (mins <= END_MIN)]
    by_ts = otm.groupby("datetime")
    ok = (
        (by_ts["strike"].transform("size") >= MIN_OTM_POINTS)
        & (by_ts["expiry"].transform("nunique") >= MIN_EXPIRIES)
        & (otm["eta"] >= MIN_ETA)
        & (otm["rho_0"].abs() < MAX_RHO0)
    )
    return otm[ok]


def b76(
    F: NDArray[np.float64],
    K: NDArray[np.float64],
    t: NDArray[np.float64],
    sigma: NDArray[np.float64],
    is_call: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Undiscounted Black-76 price (discount factor cancels in B76 ratios)."""
    with np.errstate(all="ignore"):
        sd = sigma * np.sqrt(t)
        d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        call = F * ndtr(d1) - K * ndtr(d2)
        put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.where(is_call, call, put)


def calc_edges(quotes: pd.DataFrame, model_iv: NDArray[np.float64]) -> NDArray[np.float64]:
    """Gross executable edge ($/share): max(model_price - ask, bid - model_price).

    Uses model_price = mid_price * B76(model_iv) / B76(iv_market), which avoids
    needing risk-free rate or dividend yield inputs.
    """
    is_call = (quotes["right"] == "C").to_numpy(dtype=bool)
    F = quotes["forward"].to_numpy(dtype=float)
    K = quotes["strike"].to_numpy(dtype=float)
    t = quotes["t_years"].to_numpy(dtype=float)

    den = b76(F, K, t, quotes["iv_market"].to_numpy(dtype=float), is_call)
    num = b76(F, K, t, np.asarray(model_iv, dtype=float), is_call)

    with np.errstate(all="ignore"):
        model_px = quotes["mid_price"].to_numpy(dtype=float) * num / den
    model_px[~(den > 1e-12)] = np.nan

    ask = quotes["ask"].to_numpy(dtype=float)
    bid = quotes["bid"].to_numpy(dtype=float)
    return np.fmax(model_px - ask, bid - model_px)


# --- Test 1: Executability ----------------------------------------------------
def run_test1_day(
    q: pd.DataFrame,
    df_all: pd.DataFrame,
    date_str: str,
    lag: int,
    comm_per_share: float,
    rng: np.random.Generator,
) -> DayTest1:
    """Evaluate lag-0 upper bound and lagged executable edges for one ticker-day."""
    # Lag 0: unreachable bound (simultaneous signal and execution)
    e0 = calc_edges(q, q["iv_ssvi"].to_numpy(dtype=float))
    ok0 = np.isfinite(e0)
    n0 = int(ok0.sum())
    pos0 = int((e0[ok0] > 0).sum())
    net0 = int((e0[ok0] > comm_per_share).sum())

    # Lagged execution: signal uses model IV at t; quotes come from t + lag
    fut_cols = KEYS + ["forward", "t_years", "mid_price", "bid", "ask", "iv_market"]
    nxt = df_all[fut_cols].copy()
    nxt["datetime"] = nxt["datetime"] - pd.Timedelta(minutes=lag)
    merged = q.merge(nxt, on=KEYS, suffixes=("", "_n"), how="inner")

    if merged.empty:
        empty = np.array([], dtype=float)
        return DayTest1(date_str, n0, pos0, net0, 0, 0, 0, empty, empty, empty)

    exec_df = pd.DataFrame({
        "right": merged["right"],
        "strike": merged["strike"],
        "forward": merged["forward_n"],
        "t_years": merged["t_years_n"],
        "mid_price": merged["mid_price_n"],
        "iv_market": merged["iv_market_n"],
        "bid": merged["bid_n"],
        "ask": merged["ask_n"],
    })
    e_lag = calc_edges(exec_df, merged["iv_ssvi"].to_numpy(dtype=float))
    ok = np.isfinite(e_lag)
    valid_e = e_lag[ok]

    hs = ((merged["ask_n"] - merged["bid_n"]) / 2.0).to_numpy(dtype=float)
    dev_abs = np.abs(merged["iv_market"] - merged["iv_ssvi"]).to_numpy(dtype=float) * 100.0
    idx = rng.choice(len(hs), size=min(MAX_SAMPLE_ROWS, len(hs)), replace=False)

    return DayTest1(
        date=date_str,
        n0=n0,
        pos0=pos0,
        net0=net0,
        n_lag=int(ok.sum()),
        pos_lag=int((valid_e > 0).sum()),
        net_lag=int((valid_e > comm_per_share).sum()),
        edges_pos=valid_e[valid_e > 0],
        half_spread=hs[idx],
        dev_abs=dev_abs[idx],
    )



def corr_pair(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Pearson correlation over finite pairs, returning NaN below MIN_PAIRS."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < MIN_PAIRS:
        return np.nan
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def run_test2_day(q: pd.DataFrame, step: int) -> dict[int, DayTest2]:
    """Compute intraday autocorrelation and tail retention across LAGS_MIN."""
    df = q.assign(
        dev=(q["iv_market"] - q["iv_ssvi"]) * 100.0,
        cid=q["expiry"].astype(str) + "|" + q["strike"].astype(str) + "|" + q["right"],
    )
    # Subtract expiry-wide mean each minute to isolate contract-specific moves
    # from whole-smile calibration jitter
    df["dev_idio"] = df["dev"] - df.groupby(["datetime", "expiry"])["dev"].transform("mean")

    grid = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq=f"{step}min")
    A = df.pivot(index="datetime", columns="cid", values="dev").reindex(grid).to_numpy(float)
    I = df.pivot(index="datetime", columns="cid", values="dev_idio").reindex(grid).to_numpy(float)

    keep = np.isfinite(A).sum(axis=0) >= MIN_CONTRACT_OBS
    A, I = A[:, keep], I[:, keep]
    if A.shape[1] == 0:
        return {}

    B = A - np.nanmean(A, axis=0)
    Bi = I - np.nanmean(I, axis=0)
    thr = float(np.nanquantile(np.abs(B), 1.0 - TOP_FRAC))

    out: dict[int, DayTest2] = {}
    for L in LAGS_MIN:
        if L % step != 0:
            continue
        k = L // step
        if k >= A.shape[0]:
            continue

        xa, ya = A[:-k], A[k:]
        xb, yb = B[:-k], B[k:]
        top = np.isfinite(xb) & np.isfinite(yb) & (np.abs(xb) >= thr)
        if top.sum() >= MIN_TAIL_PAIRS:
            ret = float(np.mean(np.sign(xb[top]) * yb[top]) / np.mean(np.abs(xb[top])))
        else:
            ret = np.nan

        out[L] = DayTest2(
            rho_raw=corr_pair(xa, ya),
            rho_dm=corr_pair(xb, yb),
            persist_top=ret,
            rho_idio=corr_pair(Bi[:-k], Bi[k:]),
        )
    return out


# --- Cross-day aggregation & reporting ----------------------------------------
def day_stats(vals: list[float]) -> DayStats:
    """Compute cross-day mean, standard error (ddof=1), and valid day count."""
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return DayStats(np.nan, np.nan, 0)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return DayStats(mean, se, n)


def build_t1(t1: dict[str, list[DayTest1]]) -> pd.DataFrame:
    """Summarize daily Test 1 results into one row per ticker."""
    rows: list[dict[str, object]] = []
    for tk, days_res in sorted(t1.items()):
        n_days = len(days_res)
        n0 = sum(r.n0 for r in days_res)
        pos0 = sum(r.pos0 for r in days_res)
        n_lag = sum(r.n_lag for r in days_res)
        pos_lag = sum(r.pos_lag for r in days_res)
        net_lag = sum(r.net_lag for r in days_res)

        pos_edges = np.concatenate([r.edges_pos for r in days_res]) if days_res else np.array([])
        hs = np.concatenate([r.half_spread for r in days_res])
        da = np.concatenate([r.dev_abs for r in days_res])

        rows.append({
            "ticker": tk,
            "group": "CONTROL" if tk in CONTROL else "other",
            "days": n_days,
            "otm_rows": n0,
            "%edge_lag0(bound)": round(100.0 * pos0 / max(n0, 1), 2),
            "%lag_coverage": round(100.0 * n_lag / max(n0, 1), 1),
            "%edge_lagL": round(100.0 * pos_lag / max(n_lag, 1), 2),
            "%edge_lagL_net": round(100.0 * net_lag / max(n_lag, 1), 3),
            "net_edges/day": round(net_lag / n_days, 1),
            "median_edge_$/sh": round(float(np.median(pos_edges)), 4) if len(pos_edges) else np.nan,
            "median_halfspread_$": round(float(np.median(hs)), 4) if len(hs) else np.nan,
            "median_|dev|_volpts": round(float(np.median(da)), 3) if len(da) else np.nan,
        })
    return pd.DataFrame(rows)


def build_t2(t2: dict[tuple[str, int], list[DayTest2]]) -> pd.DataFrame:
    """Summarize daily Test 2 metrics into one row per (ticker, lag_min)."""
    rows: list[dict[str, object]] = []
    for (tk, L), days_res in sorted(t2.items()):
        raw = day_stats([r.rho_raw for r in days_res])
        dm = day_stats([r.rho_dm for r in days_res])
        ret = day_stats([r.persist_top for r in days_res])
        idio = day_stats([r.rho_idio for r in days_res])

        rows.append({
            "ticker": tk,
            "lag_min": L,
            "days": dm.days,
            "rho_raw": round(raw.mean, 3),
            "rho_demeaned": round(dm.mean, 3),
            "SE_demeaned": round(dm.se, 3),
            "persist_top10%": round(ret.mean, 3),
            "rho_idio": round(idio.mean, 3),
            "SE_idio": round(idio.se, 3),
        })
    return pd.DataFrame(rows)


def build_report(
    T1: pd.DataFrame,
    T2: pd.DataFrame,
    lags_used: set[int],
    comm_contract: float,
    comm_share: float,
) -> str:
    """Format console and text report combining Test 1 and Test 2 tables."""
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.max_columns", None):
        out: list[str] = [
            "=" * 110,
            f"PARAMETERS: start 09:45 | snapshot quality: >={MIN_OTM_POINTS} OTM pts, >={MIN_EXPIRIES} exp, eta>={MIN_ETA}, |rho0|<{MAX_RHO0}",
            f"effective execution lag: {sorted(lags_used)} min | commission ${comm_contract}/contract/side = ${comm_share:.4f}/share (ASSUMED)",
            "=" * 110,
            "\nTEST 1 - EXECUTABILITY (edge in $/share; positive = buy at ask / sell at bid beyond model value)",
            "%edge_lag0 = unreachable upper bound | %edge_lagL = executing after lag | _net = after entry commission",
            T1.to_string(index=False),
        ]

        if len(T1):
            grp1 = T1.groupby("group")[["%edge_lagL", "%edge_lagL_net", "net_edges/day"]].mean().round(3)
            out.append("\nGroup mean (equal-weighted across tickers):")
            out.append(grp1.to_string())

        out.extend([
            "\nTEST 2 - PERSISTENCE of dev = iv_market - iv_ssvi (volatility points)",
            "rho_raw includes static contract bias | rho_demeaned removes it | SE = standard error ACROSS DAYS",
            "persist_top10% = fraction of large deviations still present after L minutes",
            "rho_idio = like rho_demeaned after subtracting the expiry-wide mean each minute (filters whole-fit jitter)",
        ])

        if len(T2):
            for L in sorted(T2["lag_min"].unique()):
                out.append(f"\n  lag {L} min")
                out.append(T2[T2["lag_min"] == L].drop(columns="lag_min").to_string(index=False))

            t2_grouped = T2.assign(group=T2["ticker"].map(lambda t: "CONTROL" if t in CONTROL else "other"))
            grp2 = (
                t2_grouped.groupby(["group", "lag_min"])[["rho_raw", "rho_demeaned", "rho_idio", "persist_top10%"]]
                .mean()
                .round(3)
            )
            out.append("\nGroup mean by lag:")
            out.append(grp2.to_string())

        return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate SSVI smile dislocations (executability & persistence).")
    ap.add_argument("path", nargs="?", default="historical_results_v3")
    ap.add_argument("--start-date", default="0000-00-00")
    ap.add_argument("--lag", type=int, default=1, help="minutes between signal and execution (>= snapshot step)")
    ap.add_argument("--commission", type=float, default=0.65, help="$ per contract per side (verify IBKR schedule)")
    ap.add_argument("--step", type=int, default=1, help="snapshot interval in minutes (default: 1)")
    ap.add_argument("--exclude-backfilled", action="store_true")
    args = ap.parse_args()

    comm_share = args.commission / CONTRACT_MULT
    excluded = load_excluded_dates(args.exclude_backfilled)

    files = sorted(Path(args.path).glob("*/*_calibrated_surface.csv*"))
    files = [f for f in files if f.parent.name >= args.start_date and f.parent.name not in excluded]
    if not files:
        raise SystemExit("No calibrated surface files found in that path.")

    print(
        f"{len(files)} ticker-days | commission ${args.commission}/contract/side | requested lag {args.lag} min",
        flush=True,
    )

    rng = np.random.default_rng(0)
    t1: dict[str, list[DayTest1]] = {}
    t2: dict[tuple[str, int], list[DayTest2]] = {}
    lags_used: set[int] = set()
    t0 = time.time()

    for i, f in enumerate(files, 1):
        tk, day = f.name.split("_")[0], f.parent.name
        df = load_surface(f)
        step = args.step
        lag = int(np.ceil(args.lag / step) * step)
        lags_used.add(lag)

        q = filter_quality(df)
        if len(q) < MIN_QUALITY_ROWS:
            continue

        t1.setdefault(tk, []).append(run_test1_day(q, df, day, lag, comm_share, rng))
        for L, metrics in run_test2_day(q, step).items():
            t2.setdefault((tk, L), []).append(metrics)

        if i % 25 == 0:
            print(f"  {i}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)

    T1 = build_t1(t1)
    T2 = build_t2(t2)
    report = build_report(T1, T2, lags_used, args.commission, comm_share)

    print("\n" + report)
    Path("dislocation_tests_report.txt").write_text(report, encoding="utf-8")
    T1.to_csv("test1_summary_by_ticker.csv", index=False)
    T2.to_csv("test2_autocorr_by_ticker.csv", index=False)
    print("\nSaved: dislocation_tests_report.txt, test1_summary_by_ticker.csv, test2_autocorr_by_ticker.csv")


if __name__ == "__main__":
    main()