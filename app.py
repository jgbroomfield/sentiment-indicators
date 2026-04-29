import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="MECORA Backtest Engine", layout="wide")
st.title("MECORA Suite: Dynamic Backtest Dashboard")

# --- CACHED DATA LOADING ---
# We cache the data loading so the app doesn't reload 2 million rows every time you change a slider!
@st.cache_data
def load_and_prepare_data(file1="MNQ_Day1.parquet", file2="MNQ_Day2.parquet"):
    def process_file(file_name, fake_date):
        df = pd.read_parquet(file_name)
        trades = df.dropna(subset=['TAS Price']).copy()
        
        # Fast Time Parsing
        time_str = fake_date + ' ' + trades['Time'].str[0:2] + ':' + trades['Time'].str[3:5] + ':' + trades['Time'].str[6:8] + '.' + trades['Time'].str[9:]
        trades['datetime'] = pd.to_datetime(time_str)
        trades['time_ms'] = trades['datetime'].astype('int64') // 10**6 
        trades['Minute'] = trades['datetime'].dt.floor('min')
        
        ohlc = trades.groupby('Minute').agg({'TAS Price': ['first', 'max', 'min', 'last']})
        ohlc.columns = ['Open', 'High', 'Low', 'Close']
        ohlc['min_start_ms'] = ohlc.index.astype('int64') // 10**6
        
        return ohlc, trades
    
    ohlc1, trades1 = process_file(file1, "2026-06-26")
    ohlc2, trades2 = process_file(file2, "2026-06-27")
    
    return pd.concat([ohlc1, ohlc2]), pd.concat([trades1, trades2])

st.write("Loading tick data...")
ohlc_combined, trades_combined = load_and_prepare_data()
st.success(f"Data Loaded: {len(ohlc_combined):,} Bars | {len(trades_combined):,} Ticks")

# --- SIDEBAR: INTERACTIVE PARAMETERS ---
st.sidebar.header("⚙️ 1. Core Indicators")
pulse_period = st.sidebar.slider("PULSE Lookback (Bars)", 5, 20, 10)
pulse_thresh = st.sidebar.slider("PULSE Trend Threshold", 0.30, 0.80, 0.50, step=0.05)
grav_thresh = st.sidebar.slider("GRAVITY Trend Threshold", 5, 50, 20)
flow_thresh = st.sidebar.slider("FLOW Aggression Threshold", 5, 50, 15)

st.sidebar.header("🎯 2. Trade Execution")
logic_type = st.sidebar.radio("System Logic", ["Full MECORA (Trend)", "Reverse PULSE (Mean Reversion)"])
commissions = st.sidebar.number_input("Round Trip Commission (Points)", value=0.26, step=0.01)

st.sidebar.header("🛡️ 3. Risk Management")
use_pt = st.sidebar.checkbox("Use Fixed Profit Target", value=False)
pt_pts = st.sidebar.number_input("Profit Target (Points)", value=20) if use_pt else None

use_sl = st.sidebar.checkbox("Use Hard Stop Loss", value=True)
sl_pts = st.sidebar.number_input("Stop Loss (Points)", value=15) if use_sl else None

# --- BACKTEST ENGINE ---
def run_backtest():
    # 1. Recalculate Indicators based on user sliders
    ohlc = ohlc_combined.copy()
    trades = trades_combined.copy()
    
    ohlc['PULSE'] = ohlc['Close'].diff(pulse_period - 1).abs() / ohlc['Close'].diff(1).abs().rolling(window=pulse_period - 1).sum()
    ohlc['Direction'] = ohlc['Close'].diff(pulse_period)
    
    ohlc['BCP'] = (ohlc['Close'] - ohlc['Low']) / (ohlc['High'] - ohlc['Low']).replace(0, 1e-5)
    ohlc['GRAVITY'] = (ohlc['BCP'].rolling(5).mean() - 0.5) * 200
    
    # Simplified FLOW (Tick based)
    take_ticks = trades[trades['Hit/Take'] == 'Take'].groupby('Minute').size()
    hit_ticks = trades[trades['Hit/Take'] == 'Hit'].groupby('Minute').size()
    tot_ticks = trades.groupby('Minute').size()
    ohlc['FLOW'] = ((take_ticks.fillna(0) - hit_ticks.fillna(0)) / tot_ticks.fillna(1)) * 100
    
    # Master SHAPE Classifier
    def get_shape(row):
        if row['PULSE'] > pulse_thresh and row['GRAVITY'] > grav_thresh and row['FLOW'] > flow_thresh: return 'TREND UP'
        if row['PULSE'] > pulse_thresh and row['GRAVITY'] < -grav_thresh and row['FLOW'] < -flow_thresh: return 'TREND DOWN'
        return 'DRIFT'
        
    ohlc['SHAPE'] = ohlc.apply(get_shape, axis=1).shift(1) # Shift to prevent repainting
    
    # 2. Execution Loop
    prices = trades['TAS Price'].values
    times_ms = trades['time_ms'].values
    min_start_ms = ohlc['min_start_ms'].values
    shape_vals = ohlc['SHAPE'].values
    pulse_vals = ohlc['PULSE'].shift(1).values
    dir_vals = ohlc['Direction'].shift(1).values
    
    trade_history = []
    position = 0
    
    i = 25 
    while i < len(min_start_ms):
        time_diff = min_start_ms[i-1] - min_start_ms[i-2] if i > 1 else 0
        if time_diff > 3600000: i += 25; continue # Reset overnight
            
        # Entry Logic
        if logic_type == "Full MECORA (Trend)":
            if shape_vals[i] == 'TREND UP': position = 1
            elif shape_vals[i] == 'TREND DOWN': position = -1
        else: # Reverse Pulse
            if pulse_vals[i] > pulse_thresh and not np.isnan(pulse_vals[i]):
                position = -1 if dir_vals[i] > 0 else 1
                
        if position != 0:
            target_time = min_start_ms[i] + 20 # 20ms latency
            idx = np.searchsorted(times_ms, target_time)
            if idx >= len(prices): break
            
            entry_price = prices[idx]
            tick_idx, exit_price, exit_reason = idx, 0.0, ""
            
            while tick_idx < len(prices):
                curr_price = prices[tick_idx]
                curr_time = times_ms[tick_idx]
                pnl = (curr_price - entry_price) * position
                
                # Exits
                if tick_idx > 0 and (times_ms[tick_idx] - times_ms[tick_idx-1]) > 3600000:
                    exit_price, exit_reason = prices[tick_idx-1], "End of Day"
                    break
                if use_pt and pnl >= pt_pts:
                    exit_price, exit_reason = curr_price, "Target"
                    break
                if use_sl and pnl <= -sl_pts:
                    exit_price, exit_reason = curr_price, "Stop Loss"
                    break
                    
                # Shape Exit for Trend System
                if logic_type == "Full MECORA (Trend)":
                    curr_min_idx = np.searchsorted(min_start_ms, curr_time, side='right') - 1
                    if curr_min_idx > i and curr_time >= min_start_ms[curr_min_idx] + 20:
                        if position == 1 and shape_vals[curr_min_idx] != 'TREND UP': exit_price, exit_reason = curr_price, "Shape Exit"; break
                        if position == -1 and shape_vals[curr_min_idx] != 'TREND DOWN': exit_price, exit_reason = curr_price, "Shape Exit"; break
                                
                tick_idx += 1
                
            if exit_price == 0.0: exit_price, exit_reason = prices[-1], "End of Data"
            
            trade_history.append({'Entry': entry_price, 'Exit': exit_price, 'PnL_Gross': (exit_price - entry_price) * position, 'Reason': exit_reason})
            position = 0
            i = max(i, np.searchsorted(min_start_ms, times_ms[min(tick_idx, len(prices)-1)], side='right') - 1)
            
        i += 1
        
    return pd.DataFrame(trade_history)

# --- DASHBOARD UI ---
if st.button("🚀 Run Simulation", type="primary", use_container_width=True):
    with st.spinner("Crunching tick data..."):
        res = run_backtest()
        
        if len(res) > 0:
            res['PnL_Net'] = res['PnL_Gross'] - commissions
            res['Cumulative'] = res['PnL_Net'].cumsum()
            
            # Metrics Row
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Trades", len(res))
            col2.metric("Net Profit (Points)", f"{res['PnL_Net'].sum():.2f}")
            col3.metric("Win Rate", f"{(len(res[res['PnL_Net'] > 0]) / len(res)) * 100:.1f}%")
            col4.metric("Average Trade", f"{res['PnL_Net'].mean():.2f}")
            
            # Chart
            st.subheader("Cumulative Net PnL")
            st.line_chart(res['Cumulative'])
            
            # Data Table
            st.subheader("Trade Log")
            st.dataframe(res, use_container_width=True)
        else:
            st.warning("No trades triggered with these parameters.")