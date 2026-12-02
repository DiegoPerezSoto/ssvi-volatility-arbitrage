"""Dynamic interest rate term structure and dividend yield modeling.

Fetches live US Treasury yield curve rates via FRED API and 
continuous dividend yields via yfinance for options pricing.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas_datareader.data as web
import yfinance as yf

import pandas as pd 

logger = logging.getLogger(__name__)


class YieldCurve:
    """Linearly interpolated yield curve for risk-free rate calculations."""

    def __init__(self, tenors_years: list[float], rates: list[float]) -> None:
        if len(tenors_years) != len(rates):
            raise ValueError("Tenors and rates arrays must have the same length.")
            
        sorted_indices = np.argsort(tenors_years)
        self.tenors = np.array(tenors_years)[sorted_indices]
        self.rates = np.array(rates)[sorted_indices]

    def get_rate(self, t: float) -> float:
        """Returns the interpolated interest rate for a specific time to expiration."""
        return float(np.interp(t, self.tenors, self.rates))

    @classmethod
    def from_fred_api(cls) -> YieldCurve:
        """
        Fetches the latest US Treasury yield curve from the Federal Reserve.
        Covers maturities from 1 month (0.083 years) to 30 years.
        """
        logger.info("Fetching live US Treasury yield curve from FRED API...")
        
        series_map = {
            0.083: "DGS1MO",  # 1 Month
            0.25: "DGS3MO",   # 3 Months
            0.5: "DGS6MO",    # 6 Months
            1.0: "DGS1",      # 1 Year
            2.0: "DGS2",      # 2 Years
            5.0: "DGS5",      # 5 Years
            10.0: "DGS10",    # 10 Years
            30.0: "DGS30",    # 30 Years
        }
        
        try:
            end = datetime.now()
            start = end - timedelta(days=7)
            
            df = web.DataReader(list(series_map.values()), "fred", start, end)
            latest_rates = df.ffill().iloc[-1].to_dict() 
            
            tenors = []
            rates = []
            
            for tenor, series_id in series_map.items():
                rate_pct = latest_rates.get(series_id)
                if not np.isnan(rate_pct):
                    tenors.append(tenor)
                    rates.append(rate_pct / 100.0)
            
            logger.info("Yield curve successfully built with %d tenors.", len(tenors))
            return cls(tenors, rates)
            
        except Exception as e:
            logger.error("Failed to fetch live rates from FRED: %s. Falling back to flat 4%% rate.", e)
            return cls([0.1, 30.0], [0.04, 0.04])


class DividendManager:
    """Fetches and caches continuous dividend yields for specific tickers."""

    def __init__(self) -> None:
        self._cache: dict[str, float] = {}

    def get_dividend_yield(self, ticker: str) -> float:
        """
        Fetches the forward annual dividend yield for a given ticker.
        Uses cached value if already fetched during this session to avoid API limits.
        """
        if ticker in self._cache:
            return self._cache[ticker]

        try:
            logger.info("Fetching dividend yield for %s...", ticker)
            stock = yf.Ticker(ticker)
            info = stock.info
            
            rate = info.get("dividendRate") or info.get("trailingAnnualDividendRate") or 0.0
            price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0.0
            div_yield = float(rate) / float(price) if rate and price else 0.0
                        
            if div_yield > 0.15:
                logger.warning("ALERTA: Dividendo irreal detectado (%.2f) para %s. Forzando a 0.0 para proteger SSVI.", div_yield, ticker)
                div_yield = 0.0
            
            self._cache[ticker] = float(div_yield)
            logger.info("Dividend yield for %s set to %.4f", ticker, self._cache[ticker])
            return self._cache[ticker]
            
        except Exception as e:
            logger.error("Failed to fetch dividend for %s: %s. Defaulting to 0.0", ticker, e)
            self._cache[ticker] = 0.0
            return 0.0


class YieldCurveHistory:
   
    SERIES = {0.083: "DGS1MO", 0.25: "DGS3MO", 0.5: "DGS6MO", 1.0: "DGS1",
              2.0: "DGS2", 5.0: "DGS5", 10.0: "DGS10", 30.0: "DGS30"}

    def __init__(self, df):
        self.df = df.sort_index().ffill()
        self._cache = {}

    @classmethod
    def from_fred(cls, start, end):
        df = web.DataReader(list(cls.SERIES.values()), "fred", start - timedelta(days=10), end)
        return cls(df)

    def for_date(self, fecha: str) -> YieldCurve:
        if fecha in self._cache:
            return self._cache[fecha]
        previos = self.df[self.df.index < pd.Timestamp(fecha)]
        if previos.empty:
            raise ValueError(f"Sin datos FRED anteriores a {fecha}")
        fila = previos.iloc[-1]
        tenors, rates = [], []
        for tenor, sid in self.SERIES.items():
            v = fila.get(sid)
            if pd.notna(v):
                tenors.append(tenor); rates.append(float(v) / 100.0)
        self._cache[fecha] = YieldCurve(tenors, rates)
        return self._cache[fecha]