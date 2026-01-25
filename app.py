import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
from monte_carlo import MonteCarloEngine
from analytical import black_scholes_price, geometric_asian_price
from market_data import fetch_market_data

# Set page config
st.set_page_config(page_title="Monte Carlo Option Pricing", layout="wide")

# Initialize Session State
if 'S0' not in st.session_state: st.session_state['S0'] = 100.0
if 'K' not in st.session_state: st.session_state['K'] = 105.0
if 'T' not in st.session_state: st.session_state['T'] = 1.0
if 'r' not in st.session_state: st.session_state['r'] = 0.05
if 'sigma' not in st.session_state: st.session_state['sigma'] = 0.2

st.title("Monte Carlo Option Pricing Engine v2.0")
st.markdown("""
Pricing **European**, **Asian**, and **American** options using a high-performance 
vectorized Monte Carlo engine with **Variance Reduction** and **Real-Time Data**.
""")

# --- Sidebar Inputs ---
st.sidebar.header("Market Data")
data_source = st.sidebar.radio("Data Source", ["Manual Input", "Live Ticker (yfinance)"])

if data_source == "Live Ticker (yfinance)":
    ticker = st.sidebar.text_input("Ticker Symbol", value="AAPL")
    if st.sidebar.button("Fetch Data"):
        with st.sidebar.spinner(f"Fetching data for {ticker}..."):
            data = fetch_market_data(ticker)
            if data.get('error'):
                st.sidebar.error(data['error'])
            else:
                st.session_state['S0'] = float(data['S0'])
                st.session_state['sigma'] = float(data['sigma'])
                st.session_state['r'] = float(data['r'])
                st.sidebar.success(f"Updated: Price=${data['S0']:.2f}, Vol={data['sigma']:.2%}, Rate={data['r']:.2%}")

st.sidebar.markdown("---")
st.sidebar.header("Option Parameters")

option_style = st.sidebar.selectbox("Option Style", ["European", "Asian (Arithmetic)", "American (LSM)"])
option_type = st.sidebar.selectbox("Option Type", ["Call", "Put"]).lower()

# Inputs using session_state keys to allow auto-update
S0 = st.sidebar.number_input("Initial Asset Price (S0)", step=1.0, key='S0')
K = st.sidebar.number_input("Strike Price (K)", step=1.0, key='K')
T = st.sidebar.number_input("Time to Maturity (Years)", step=0.1, key='T')
r = st.sidebar.number_input("Risk-Free Rate (r)", step=0.001, format="%.3f", key='r')
sigma = st.sidebar.number_input("Volatility (sigma)", step=0.01, key='sigma')

st.sidebar.markdown("---")
st.sidebar.header("Simulation Settings")
simulations = st.sidebar.slider("Number of Simulations", min_value=10000, max_value=2000000, value=100000, step=10000)
antithetic = st.sidebar.checkbox("Use Antithetic Variates", value=True, help="Reduces variance/error by using mirrored paths.")

steps = 1
if option_style == "Asian (Arithmetic)":
    steps = st.sidebar.number_input("Available Averaging Points (Daily=252)", value=252, step=1)
elif option_style == "American (LSM)":
    steps = st.sidebar.number_input("Exercise Opportunities (Daily=252)", value=50, step=1)
    poly_degree = st.sidebar.slider("LSM Polynomial Degree", 2, 5, 2)

# --- Main Logic ---

if st.button("Run Simulation", type="primary"):
    
    # Initialize Engine
    engine = MonteCarloEngine(S0, K, T, r, sigma)
    
    st.subheader(f"Pricing {option_style} {option_type.capitalize()} Option")
    
    col1, col2, col3 = st.columns(3)
    
    # Placeholder for Analytical
    with col1:
        st.markdown("### Analytical Benchmark")
        if option_style == "European":
            bs_start = time.time()
            analytical_price = black_scholes_price(S0, K, T, r, sigma, option_type)
            bs_time = time.time() - bs_start
            st.metric("Black-Scholes Price", f"${analytical_price:.4f}")
            st.caption(f"computed in {bs_time:.5f}s")
        elif option_style == "Asian (Arithmetic)":
            geo_price = geometric_asian_price(S0, K, T, r, sigma, steps, option_type)
            st.metric("Geometric Asian (Lower Bound)", f"${geo_price:.4f}")
            analytical_price = geo_price
        else:
            st.info("No analytical formula for American Options (Approximation only).")
            analytical_price = None

    # Monte Carlo Pricing
    with col2:
        st.markdown("### Monte Carlo Simulation")
        
        with st.spinner('Simulating...'):
            if option_style == "European":
                mc_price, mc_se, mc_time = engine.price_option_vectorized(simulations, option_type, antithetic)
            elif option_style == "Asian (Arithmetic)":
                mc_price, mc_se, mc_time = engine.price_asian_vectorized(simulations, steps, option_type)
            else: # American
                mc_price, mc_se, mc_time = engine.price_american_option_lsm(simulations, steps, option_type, poly_degree)
        
        st.metric("MC Price", f"${mc_price:.4f}")
        st.caption(f"computed in {mc_time:.4f}s")
        st.write(f"Standard Error: **{mc_se:.5f}**")
        if antithetic and option_style == "European":
            st.caption("Antithetic Variates Active")

    # Comparison / Greeks
    with col3:
        st.markdown("### Comparison")
        if analytical_price and option_style == "European":
            error = mc_price - analytical_price
            pct_error = (abs(error) / analytical_price) * 100
            st.metric("Difference", f"${error:.4f}", delta_color="off")
            st.write(f"Error: **{pct_error:.4f}%**")
        elif option_style == "American (LSM)":
            # Compare to European Black-Scholes (American Premium)
            bs_euro = black_scholes_price(S0, K, T, r, sigma, option_type)
            premium = mc_price - bs_euro
            # Prevent negative premium in display if noise
            st.metric("Early Exercise Premium", f"${max(premium, 0):.4f}")
            st.caption(f"vs European: ${bs_euro:.4f}")

    # --- Greeks Calculation ---
    st.markdown("---")
    st.subheader("Risk Sensitivity (The Greeks)")
    if st.button("Calculate Greeks"):
        with st.spinner("Calculating Greeks using Finite Difference Method..."):
            greeks = engine.calculate_greeks(simulations, option_type)
        
        g_cols = st.columns(5)
        g_cols[0].metric("Delta", f"{greeks['Delta']:.4f}")
        g_cols[1].metric("Gamma", f"{greeks['Gamma']:.4f}")
        g_cols[2].metric("Vega", f"{greeks['Vega']:.4f}")
        g_cols[3].metric("Theta", f"{greeks['Theta']:.4f}")
        g_cols[4].metric("Rho", f"{greeks['Rho']:.4f}")

    # --- Visualizations ---
    st.markdown("---")
    st.subheader("Visual Analysis")
    
    tab1, tab2, tab3 = st.tabs(["Convergence", "Heatmap", "Path Distribution"])
    
    with tab1:
        st.markdown("#### Convergence of Monte Carlo Estimate")
        if option_style == "European":
            if st.button("Run Convergence Analysis"):
                with st.spinner("Generating Convergence Plot..."):
                     # Re-run simulation getting payoffs
                     _, _, _, payoffs = engine.price_option_vectorized(simulations, option_type, antithetic, return_payoffs=True)
                     # Calculate cumulative mean
                     cumulative_means = np.cumsum(payoffs) / np.arange(1, len(payoffs) + 1)
                     
                     fig_conv, ax_conv = plt.subplots(figsize=(10, 4))
                     ax_conv.plot(cumulative_means, label="MC Estimate")
                     ax_conv.axhline(cumulative_means[-1], color='r', linestyle='--', label=f"Final Price (${cumulative_means[-1]:.2f})")
                     if analytical_price:
                         ax_conv.axhline(analytical_price, color='g', linestyle='-', label=f"Analytical (${analytical_price:.2f})")
                     
                     ax_conv.set_title("Convergence of Price Estimate")
                     ax_conv.set_xlabel("Number of Simulations")
                     ax_conv.set_ylabel("Price")
                     ax_conv.legend()
                     st.pyplot(fig_conv)
        else:
            st.info("Convergence plot currently supported for European options.")
            
    with tab2:
        st.markdown("#### Option Price Heatmap (Spot vs Volatility)")
        # Sliders for heatmap range
        vol_range = st.slider("Volatility Range", 0.05, 1.0, (0.1, 0.5))
        spot_range = st.slider("Spot Price Range", float(K*0.5), float(K*1.5), (float(K*0.8), float(K*1.2)))
        
        if st.button("Generate Heatmap"):
            # Create grid
            spots = np.linspace(spot_range[0], spot_range[1], 10)
            vols = np.linspace(vol_range[0], vol_range[1], 10)
            X, Y = np.meshgrid(spots, vols)
            
            # Vectorized BS Price
            # We can use the analytical function since it uses numpy
            Z = black_scholes_price(X, K, T, r, Y, option_type)
            
            fig_heat, ax_heat = plt.subplots(figsize=(10, 6))
            cp = ax_heat.contourf(X, Y, Z, 20, cmap='viridis')
            fig_heat.colorbar(cp)
            ax_heat.set_title(f"{option_type.capitalize()} Option Price Surface")
            ax_heat.set_xlabel("Spot Price ($S_0$)")
            ax_heat.set_ylabel("Volatility ($\sigma$)")
            st.pyplot(fig_heat)

    with tab3:
        # Path Simulation Plot (Lightweight)
        plot_sims = 100 
        plot_steps = 252 
        dt = T / plot_steps
        Z = np.random.standard_normal((plot_steps, plot_sims))
        drift = (r - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        log_paths = np.cumsum(drift + diffusion, axis=0)
        log_paths = np.vstack([np.zeros(plot_sims), log_paths])
        price_paths = S0 * np.exp(log_paths)
        time_axis = np.linspace(0, T, plot_steps + 1)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(time_axis, price_paths, alpha=0.3, lw=1)
        ax.axhline(K, color='r', linestyle='--', label=f"Strike (${K})")
        ax.set_title(f"Simulated Asset Price Paths ({plot_sims} paths)")
        ax.set_xlabel("Time (Years)")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)
        
        # Distribution
        st.write("Generating distribution of terminal prices...")
        Z_final = np.random.standard_normal(simulations)
        ST_final = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z_final)
        
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.hist(ST_final, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(K, color='r', linestyle='--', label="Strike Price")
        ax2.axvline(np.mean(ST_final), color='g', linestyle='-', label="Mean Price")
        ax2.set_title("Distribution of Terminal Asset Prices")
        ax2.legend()
        st.pyplot(fig2)
