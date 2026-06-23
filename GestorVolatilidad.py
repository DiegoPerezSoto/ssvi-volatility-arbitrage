import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.stats import norm
from collections import deque, defaultdict
from ib_insync import Option
import yfinance as yf
from arch import arch_model

# 🎯 IMPORTAMOS TU MODULO MATEMÁTICO
from OpcionesPricer import OpcionesPricer

class GestorVolatilidad:
    def __init__(self, symbol, ib_instancia, gestor_suscripciones, r_interes, div_yield):
        self.symbol              = symbol
        self.ib                  = ib_instancia
        self.suscripciones       = gestor_suscripciones
        self.r_interes           = r_interes
        self.div_yield           = div_yield

        self.memoria_residuos = defaultdict(lambda: deque(maxlen=900))
        self.periodo_calentamiento = 30

        self.__valor_cache       = 0.333
        self.__timestamp_cache   = 0
        self.cached_contracts    = []
        self.last_chain_update   = 0
        self.df_radar            = pd.DataFrame()
        self.fecha_vencimiento   = 'N/A'

    def obtener_vol_garch(self):
        ahora = time.time()
        if ahora - self.__timestamp_cache > 900:
            try:
                df = yf.download(self.symbol, period="1mo", interval="5m", progress=False)
                if not df.empty:
                    retornos = 100 * np.log(df['Close'] / df['Close'].shift(1)).dropna()
                    var = (
                        arch_model(retornos, vol='Garch', p=1, q=1, dist='t')
                        .fit(disp='off')
                        .forecast(horizon=1)
                        .variance.values[-1, 0]
                    )
                    self.__valor_cache    = np.sqrt(var * 12 * 6.5 * 252) / 100
                    self.__timestamp_cache = ahora
            except:
                pass
        return self.__valor_cache

    def _actualizar_contratos_radar(self, ticker_stock, current_price):
        self.suscripciones.cancelar_por_owner('radar')
        c = ticker_stock.contract
        chains = self.ib.reqSecDefOptParams(c.symbol, '', c.secType, c.conId)
        chain  = next((ch for ch in chains if ch.exchange == 'SMART'), None)

        if not chain:
            return

        objetivo = datetime.now() + timedelta(days=12)
        while objetivo.weekday() != 4:
            objetivo += timedelta(days=1)
        target = objetivo.strftime('%Y%m%d')

        exps_validas           = [e for e in sorted(chain.expirations) if e >= target]
        self.fecha_vencimiento = exps_validas[0] if exps_validas else sorted(chain.expirations)[-1]

        strikes_atm            = sorted(chain.strikes, key=lambda x: abs(x - current_price))[:35]
        strikes_ordenados      = sorted(strikes_atm)

        candidatos_call = [Option(self.symbol, self.fecha_vencimiento, s, 'C', 'SMART') for s in strikes_ordenados if s >= current_price]   
        candidatos_put = [Option(self.symbol, self.fecha_vencimiento, s, 'P', 'SMART') for s in strikes_ordenados if s < current_price]
        candidatos = candidatos_call + candidatos_put 
        
        contratos_validos = self.ib.qualifyContracts(*candidatos)
        top_8 = sorted(contratos_validos, key = lambda x : abs(x.strike - current_price)) [:15]
        self.cached_contracts = sorted(top_8, key = lambda x: x.strike)

        for cont in self.cached_contracts:
            self.suscripciones.suscribir(cont, 'radar')

    def _procesar_calculos_radar(self, current_price):
        if self.fecha_vencimiento == 'N/A' or not self.cached_contracts:
            return

        t_val = OpcionesPricer.calcular_t(self.fecha_vencimiento)
        
        strikes_validos = []
        ivs_validas = []
        datos_temporales = []

        for contract in self.cached_contracts:
            ticker = self.suscripciones.get_ticker(contract)
            if ticker is None:
                continue

            bid = float(ticker.bid) if ticker.bid and not np.isnan(ticker.bid) else 0.0
            ask = float(ticker.ask) if ticker.ask and not np.isnan(ticker.ask) else 0.0
            
            if bid <= 0 and ask <= 0:
                continue

            op_price = (bid + ask) / 2
            strike = contract.strike

            bid_size = float(ticker.bidSize) if ticker.bidSize and not np.isnan(ticker.bidSize) else 0.0
            ask_size = float(ticker.askSize) if ticker.askSize and not np.isnan(ticker.askSize) else 0.0

            total_size = bid_size + ask_size
            obi = (bid_size - ask_size) / total_size if total_size > 0 else 0
            
            iv_dec = max(
                OpcionesPricer.hallar_iv_biseccion(
                    op_price, current_price, strike, t_val, self.r_interes, self.div_yield, contract.right
                ), 0.0001
            )
            
            strikes_validos.append(strike)
            ivs_validas.append(iv_dec)
            
            datos_temporales.append({
                "strike": strike, "bid": bid, "ask": ask, "iv_dec": iv_dec, "obi": obi
            })

        if len(strikes_validos) < 5: 
            return

        iv_teoricas_svi, params_svi = OpcionesPricer.calibrar_svi(
            strikes_validos, ivs_validas, current_price, t_val
        )

        datos_finales = []
        for i, dt in enumerate(datos_temporales):
            strike = dt["strike"]
            iv_real = dt["iv_dec"]
            iv_teorica = iv_teoricas_svi[i] 
            obi_actual = dt["obi"]
            spread_pct = (dt['ask'] - dt['bid']) / dt['bid'] * 100 if dt['bid'] > 0 else 0
            residuo_actual = iv_real - iv_teorica

            self.memoria_residuos[strike].append(residuo_actual)
            historial_strike = list(self.memoria_residuos[strike])

            alerta = ""
            if len(historial_strike) < self.periodo_calentamiento:
                z_score_dinamico = 0.0
                alerta = "⏳ CALIBRANDO"
            else:
                std_historica = np.std(historial_strike)
                media_historica = np.mean(historial_strike)
                z_score_dinamico = 0.0 if std_historica == 0 else (residuo_actual - media_historica) / std_historica

                diferencia_iv = abs(iv_real - iv_teorica)
                if z_score_dinamico > 2.0 and spread_pct < 15.0 and diferencia_iv > 0.015:
                    alerta = "🔥 OVER"
                elif z_score_dinamico < -2.0 and spread_pct < 15.0 and diferencia_iv > 0.015:
                    alerta = "💎 UNDER"

            if obi_actual > 0.4:
                obi_str = f"+{obi_actual:.2f} 🟢"
            elif obi_actual < -0.4:
                obi_str = f"{obi_actual:.2f} 🔴"
            else:
                obi_str = f"{obi_actual:+.2f} ⚪"
                
            d1 = OpcionesPricer.calcular_d1(current_price, strike, t_val, self.r_interes, iv_real, self.div_yield)
            delta = norm.cdf(d1)
            gamma = OpcionesPricer.calcular_gamma(current_price, strike, t_val, self.r_interes, iv_real, self.div_yield)

            datos_finales.append({
                "Strike":  f"{strike:.1f}",
                "Bid":     f"{dt['bid']:.2f}",
                "Ask":     f"{dt['ask']:.2f}",
                "Sprd %":  f"{spread_pct:.1f}%",
                "IV Real": f"{iv_real * 100:.1f}%",
                "IV Teor": f"{iv_teorica * 100:.1f}%",
                "Z-Dyn":   f"{z_score_dinamico:+.2f} {alerta}",
                "OBI":     obi_str,
                "Delta":   f"{delta:.2f}",
                "Gamma":   f"{gamma:.4f}",
            })

        if datos_finales:
            self.df_radar = pd.DataFrame(datos_finales)

    def crear_radar(self, ticker_stock):
        ahora = time.time()
        if not ticker_stock or np.isnan(ticker_stock.marketPrice()):
            return

        current_price = ticker_stock.marketPrice()
        if np.isnan(current_price) or current_price <= 0:
            return

        if ahora - self.last_chain_update > 600 or not self.cached_contracts:
            self._actualizar_contratos_radar(ticker_stock, current_price)
            self.last_chain_update = ahora

        self._procesar_calculos_radar(current_price)