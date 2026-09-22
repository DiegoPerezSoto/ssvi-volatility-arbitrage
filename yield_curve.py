"""Dynamic interest rate term structure modeling via FRED API.

Fetches live US Treasury yield curve rates and provides linear 
interpolation for precise, time-matched options discounting.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas_datareader.data as web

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
        
        # FRED series IDs for Treasury Constant Maturity rates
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
            # Fetch last 7 days to guarantee we hit the latest active trading day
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
                    rates.append(rate_pct / 100.0)  # Convert 5.25% to 0.0525
            
            logger.info("Yield curve successfully built with %d tenors.", len(tenors))
            return cls(tenors, rates)
            
        except Exception as e:
            logger.error("Failed to fetch live rates from FRED: %s. Falling back to flat 4%% rate.", e)
            return cls([0.1, 30.0], [0.04, 0.04])