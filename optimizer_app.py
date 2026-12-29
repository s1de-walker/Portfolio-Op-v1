"""Run with:  streamlit run optimizer_app.py"""
import pandas as pd
import streamlit as st
import yfinance as yf

import optimizer as op

CURRENT = {"EQWL": .17, "URTH": .15, "IXUS": .14, "SCHD": .10, "IXC": .07, "VYMI": .06,
           "IXJ": .04, "JXI": .03, "BOTZ": .02, "UFOX": .02, "GLD": .10, "CASH": .10}


@st.cache_data(ttl=86400)
def download(tickers):
    return yf.download(list(tickers), period="5y", auto_adjust=True)["Close"]


st.title("Portfolio weight optimiser")
tickers = list(op.FUNDS) + ["GLD"]

upload = st.file_uploader("Optional: price CSV (Date column, then one column per ticker)")
prices = pd.read_csv(upload, index_col=0, parse_dates=True) if upload else download(tuple(tickers))

missing = [t for t in tickers if t not in prices or prices[t].dropna().empty]
if missing:
    st.error(f"No prices for {missing}. Try again or upload a CSV.")
    st.stop()

returns = op.weekly_returns(prices[tickers])
if len(returns) < 60:
    st.error("Need at least 60 weeks of prices shared by all funds.")
    st.stop()
st.caption(f"{len(returns)} weeks: {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y} (USD)")

s = st.sidebar
caps = {g: s.slider(f"{g} cap %", 1, 40, int(c * 100)) / 100 for g, c in op.CAPS.items()}
fixed = {"GLD": s.slider("Gold %", 0, 30, 10) / 100, "CASH": s.slider("Cash %", 0, 30, 10) / 100}
floor = s.slider("Minimum per fund %", 0, 5, 2) / 100
cash_rate = s.number_input("Cash rate %", 0.0, 10.0, 3.5) / 100
shrink = s.slider("Distrust of past returns (max Sharpe)", 0.0, 1.0, 0.5)
kw = dict(caps=caps, fixed=fixed, floor=floor, cash_rate=cash_rate, shrink_mean=shrink)

weights = {"My list": pd.Series(CURRENT)}
try:
    for label, m in [("Min volatility", "min_vol"), ("Max Sharpe", "max_sharpe"),
                     ("Risk parity", "risk_parity")]:
        weights[label] = op.optimise(returns, m, **kw)
except (ValueError, RuntimeError) as e:
    st.error(str(e))
    st.stop()

table = pd.DataFrame(weights)
st.subheader("Weights (%)")
st.dataframe((table * 100).round(1))

amount = st.number_input("Portfolio value ($)", 0, value=10000, step=500)
st.subheader("Amounts ($)")
st.dataframe((table * amount).round(0))

st.subheader("On the same history the weights were fitted to (flattering)")
st.dataframe(pd.DataFrame({k: op.stats(w, returns, cash_rate) for k, w in weights.items()}).T)

if len(returns) > 130 and st.checkbox("Run out-of-sample test"):
    res = {}
    for label, m in [("Min volatility", "min_vol"), ("Max Sharpe", "max_sharpe"),
                     ("Risk parity", "risk_parity")]:
        res[label] = op.walk_forward(returns, m, **kw)
    res["My list"] = sum(CURRENT[a] * returns[a] for a in tickers).iloc[104:] + .10 * cash_rate / 52
    curves = (1 + pd.DataFrame(res)).cumprod()
    st.line_chart(curves)
