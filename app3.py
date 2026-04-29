import streamlit as st
import polars as pl
import numpy as np
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="MECORA Backtest Engine (Polars)", layout="wide")
st.title("⚡ MECORA Suite: Regime-Aware Polars Engine")

# --- CACHED DATA LOADING ---
@st.cache_data
def load_and_prepare_data(file1="MNQ_Day1.parquet", file2="MNQ_Day2.parquet"):
    def process_file(file_name, fake_date):
        df = pl.read_parquet(file_name)
        trades = df.drop_nulls(subset=['TAS Price'])
        
        time_str = pl.concat_str([
            pl.lit(fake_date + " "),
            pl.col("Time").str.slice(0, 2), pl.lit(":"),
            pl.col("Time").str.slice(3, 2), pl.lit(":"),
            pl.col("Time").str.slice(6, 2), pl.lit("."),
            pl.col("Time").str.slice(9)
        ])
        
        trades = trades.with_columns(
            datetime = time_str.str.to_datetime("%Y-%m-%d %H:%M:%S.%f")
        ).with_columns(
            time_ms = pl.col("datetime").dt.epoch("ms")
        )
        
        ohlc = trades.group_by_dynamic("datetime", every="1m").agg(
            pl.col("TAS Price").first().alias("Open"),
            pl.col("TAS Price").max().alias("High"),
            pl.col("TAS Price").min().alias("Low"),
            pl.col("TAS Price").last().alias("Close"),
            (pl.col("Hit/Take") == "Take").sum().alias("Take"),
            (pl.col("Hit/Take") == "Hit").sum().alias("Hit"),
            pl.len().alias("Total_Ticks")
        ).with_columns(
            min_start_ms = pl.col("datetime").dt.epoch("ms")
        )
        return ohlc, trades
    
    ohlc1, trades1 = process_file(file1, "2026-06-26")
    ohlc2, trades2 = process_file(file2, "2026-06-27")
    
    ohlc_combined = pl.concat([ohlc1, ohlc2]).sort("datetime")
    trades_combined = pl.concat([trades1, trades2]).sort("datetime")
    return ohlc_combined, trades_combined

st.write("Loading tick data into RAM...")
ohlc_combined, trades_combined = load_and_prepare_data()
st.success(f"Data Loaded: {ohlc_combined.height:,} Bars | {trades_combined.height:,} Ticks")

# --- SIDEBAR: INTERACTIVE PARAMETERS ---
st.sidebar.header("⚙️ 1. Core Indicators")
pulse_period = st.sidebar.slider("PULSE Lookback (Bars)", 5, 20, 10)
pulse_thresh = st.sidebar.slider("PULSE Trend Threshold", 0.30, 0.80, 0.50, step=0.05)
grav_thresh = st.sidebar.slider("GRAVITY Trend Threshold", 5, 50, 20)
flow_thresh = st.sidebar.slider("FLOW Aggression Threshold", 5, 50, 15)

st.sidebar.header("⚖️ 2. TENSION Regime Filter")
logic_type = st.sidebar.radio("System Logic", [
    "Dynamic TENSION Regime (Auto-Switch)", 
    "Full MECORA (Trend Only)", 
    "Reverse PULSE (Mean Reversion Only)"
])
# Only show Tension threshold if Dynamic Regime is selected
tension_thresh = st.sidebar.slider("TENSION Activation Threshold (+/-)", 10, 80, 30, step=5) if "Dynamic" in logic_type else 30

st.sidebar.header("🎯 3. Trade Execution")
commissions = st.sidebar.number_input("Round Trip Commission (Points)", value=0.26, step=0.01)

st.sidebar.header("🛡️ 4. Risk Management")
use_pt = st.sidebar.checkbox("Use Fixed Profit Target", value=False)
pt_pts = st.sidebar.number_input("Profit Target (Points)", value=20) if use_pt else None

use_sl = st.sidebar.checkbox("Use Hard Stop Loss", value=True)
sl_pts = st.sidebar.number_input("Stop Loss (Points)", value=15) if use_sl else None

# --- BACKTEST ENGINE ---
def run_backtest():
    ohlc = ohlc_combined.clone()
    
    # 1. Base Indicators
    ohlc = ohlc.with_columns(
        net_change = pl.col("Close").diff(pulse_period - 1).abs(),
        path_length = pl.col("Close").diff(1).abs().rolling_sum(window_size=pulse_period - 1)
    ).with_columns(
        PULSE = pl.col("net_change") / pl.col("path_length"),
        Direction = pl.col("Close").diff(pulse_period),
        BCP = (pl.col("Close") - pl.col("Low")) / pl.when(pl.col("High") == pl.col("Low")).then(1e-5).otherwise(pl.col("High") - pl.col("Low"))
    ).with_columns(
        GRAVITY = (pl.col("BCP").rolling_mean(window_size=5) - 0.5) * 200,
        FLOW = ((pl.col("Take") - pl.col("Hit")) / pl.when(pl.col("Total_Ticks") == 0).then(1).otherwise(pl.col("Total_Ticks"))) * 100
    )
    
    # 2. TENSION (Variance Ratio)
    ohlc = ohlc.with_columns(
        ret1 = (pl.col("Close") / pl.col("Close").shift(1)) - 1,
        ret5 = (pl.col("Close") / pl.col("Close").shift(5)) - 1
    ).with_columns(
        var1 = pl.col("ret1").rolling_var(window_size=20),
        var5 = pl.col("ret5").rolling_var(window_size=20)
    ).with_columns(
        vr = (pl.col("var5") / 5) / pl.when(pl.col("var1") == 0).then(1e-9).otherwise(pl.col("var1"))
    ).with_columns(
        TENSION = (pl.col("vr") - 1.0) * 100
    )
    
    # 3. Master SHAPE Classifier & Repaint Shifting
    ohlc = ohlc.with_columns(
        SHAPE = pl.when(
            (pl.col("PULSE") > pulse_thresh) & (pl.col("GRAVITY") > grav_thresh) & (pl.col("FLOW") > flow_thresh)
        ).then(pl.lit("TREND UP"))
        .when(
            (pl.col("PULSE") > pulse_thresh) & (pl.col("GRAVITY") < -grav_thresh) & (pl.col("FLOW") < -flow_thresh)
        ).then(pl.lit("TREND DOWN"))
        .otherwise(pl.lit("DRIFT"))
    ).with_columns(
        SHAPE = pl.col("SHAPE").shift(1), 
        PULSE_prev = pl.col("PULSE").shift(1),
        Direction_prev = pl.col("Direction").shift(1),
        TENSION_prev = pl.col("TENSION").shift(1)
    )
    
    # 4. Numpy Handoff
    prices = trades_combined.get_column("TAS Price").to_numpy()
    times_ms = trades_combined.get_column("time_ms").to_numpy()
    
    min_start_ms = ohlc.get_column("min_start_ms").to_numpy()
    shape_vals = ohlc.get_column("SHAPE").to_numpy()
    pulse_vals = ohlc.get_column("PULSE_prev").to_numpy()
    dir_vals = ohlc.get_column("Direction_prev").to_numpy()
    tension_vals = ohlc.get_column("TENSION_prev").to_numpy()
    
    trade_history = []
    position = 0
    
    i = 25 
    while i < len(min_start_ms):
        time_diff = min_start_ms[i-1] - min_start_ms[i-2] if i > 1 else 0
        if time_diff > 3600000: i += 25; continue 
            
        # --- ENTRY LOGIC ---
        trade_regime = ""
        
        if "Dynamic" in logic_type:
            t_val = tension_vals[i]
            if not np.isnan(t_val):
                if t_val > tension_thresh: # Trend Regime
                    if shape_vals[i] == 'TREND UP': position, trade_regime = 1, "Trend"
                    elif shape_vals[i] == 'TREND DOWN': position, trade_regime = -1, "Trend"
                elif t_val < -tension_thresh: # Mean Reversion Regime
                    if pulse_vals[i] > pulse_thresh and not np.isnan(pulse_vals[i]):
                        position, trade_regime = (-1 if dir_vals[i] > 0 else 1), "Mean Reversion"
                        
        elif "Full MECORA" in logic_type:
            if shape_vals[i] == 'TREND UP': position, trade_regime = 1, "Trend"
            elif shape_vals[i] == 'TREND DOWN': position, trade_regime = -1, "Trend"
            
        else: # Reverse PULSE
            if pulse_vals[i] > pulse_thresh and not np.isnan(pulse_vals[i]):
                position, trade_regime = (-1 if dir_vals[i] > 0 else 1), "Mean Reversion"
                
        # --- EXIT LOGIC ---
        if position != 0:
            target_time = min_start_ms[i] + 20 
            idx = np.searchsorted(times_ms, target_time)
            if idx >= len(prices): break
            
            entry_price = prices[idx]
            tick_idx, exit_price, exit_reason = idx, 0.0, ""
            
            while tick_idx < len(prices):
                curr_price = prices[tick_idx]
                curr_time = times_ms[tick_idx]
                pnl = (curr_price - entry_price) * position
                
                # Global Exits (Time, Target, Stop)
                if tick_idx > 0 and (times_ms[tick_idx] - times_ms[tick_idx-1]) > 3600000:
                    exit_price, exit_reason = prices[tick_idx-1], "End of Day"
                    break
                if use_pt and pnl >= pt_pts:
                    exit_price, exit_reason = curr_price, "Target"
                    break
                if use_sl and pnl <= -sl_pts:
                    exit_price, exit_reason = curr_price, "Stop Loss"
                    break
                    
                # Dynamic Indicator Exits based on how the trade was entered
                curr_min_idx = np.searchsorted(min_start_ms, curr_time, side='right') - 1
                if curr_min_idx > i and curr_time >= min_start_ms[curr_min_idx] + 20:
                    
                    if trade_regime == "Trend":
                        if position == 1 and shape_vals[curr_min_idx] != 'TREND UP': 
                            exit_price, exit_reason = curr_price, "Shape Exit"; break
                        if position == -1 and shape_vals[curr_min_idx] != 'TREND DOWN': 
                            exit_price, exit_reason = curr_price, "Shape Exit"; break
                            
                    elif trade_regime == "Mean Reversion":
                        if pulse_vals[curr_min_idx] <= pulse_thresh:
                            exit_price, exit_reason = curr_price, "Pulse Fade"; break
                                
                tick_idx += 1
                
            if exit_price == 0.0: exit_price, exit_reason = prices[-1], "End of Data"
            
            trade_history.append({
                'Entry': entry_price, 'Exit': exit_price, 
                'PnL_Gross': (exit_price - entry_price) * position, 
                'Reason': exit_reason, 'Regime': trade_regime
            })
            position = 0
            i = max(i, np.searchsorted(min_start_ms, times_ms[min(tick_idx, len(prices)-1)], side='right') - 1)
            
        i += 1
        
    return pl.DataFrame(trade_history) if trade_history else pl.DataFrame()

# --- DASHBOARD UI ---
if st.button("🚀 Run Simulation", type="primary", use_container_width=True):
    with st.spinner("Calculating Regime Data & Routing Orders..."):
        res = run_backtest()
        
        if res.height > 0:
            res = res.with_columns(
                PnL_Net = pl.col("PnL_Gross") - commissions
            ).with_columns(
                Cumulative = pl.col("PnL_Net").cum_sum()
            )
            
            total_pnl = res.get_column("PnL_Net").sum()
            win_rate = (res.filter(pl.col("PnL_Net") > 0).height / res.height) * 100
            avg_trade = res.get_column("PnL_Net").mean()
            
            # Metrics Row
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Trades", res.height)
            col2.metric("Net Profit (Points)", f"{total_pnl:.2f}")
            col3.metric("Win Rate", f"{win_rate:.1f}%")
            col4.metric("Average Trade", f"{avg_trade:.2f}")
            
            st.subheader("Cumulative Net PnL")
            st.line_chart(res.get_column("Cumulative").to_list())
            
            # Optional: Show breakdown if Dynamic mode was used
            if "Dynamic" in logic_type:
                st.subheader("Performance by Market Regime")
                regime_breakdown = res.group_by("Regime").agg(
                    pl.len().alias("Trades"),
                    pl.col("PnL_Net").sum().round(2).alias("Net Points")
                ).to_pandas()
                st.dataframe(regime_breakdown, use_container_width=True, hide_index=True)
            
            st.subheader("Trade Log")
            st.dataframe(res.to_pandas(), use_container_width=True)
        else:
            st.warning("No trades triggered. The TENSION filter might be keeping you safely sidelined!")