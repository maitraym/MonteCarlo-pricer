import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
from monte_carlo import MonteCarloEngine
from analytical import black_scholes_price, geometric_asian_price

# Set page config
st.set_page_config(page_title="Monte Carlo Option Pricing", layout="wide")

st.title("Monte Carlo Option Pricing Engine")
st.markdown("""
This application prices **European** and **Asian** options using a high-performance 
vectorized Monte Carlo simulation engine built with NumPy.
""")

# --- Sidebar Inputs ---
st.sidebar.header("Option Parameters")

option_style = st.sidebar.selectbox("Option Style", ["European", "Asian (Arithmetic)"])
option_type = st.sidebar.selectbox("Option Type", ["Call", "Put"]).lower()

S0 = st.sidebar.number_input("Initial Asset Price (S0)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike Price (K)", value=105.0, step=1.0)
T = st.sidebar.number_input("Time to Maturity (Years)", value=1.0, step=0.1)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, step=0.001, format="%.3f")
sigma = st.sidebar.number_input("Volatility (sigma)", value=0.2, step=0.01)

st.sidebar.markdown("---")
st.sidebar.header("Simulation Settings")
simulations = st.sidebar.slider("Number of Simulations (Paths)", min_value=10000, max_value=2000000, value=100000, step=10000)

if option_style == "Asian (Arithmetic)":
    steps = st.sidebar.number_input("Time Steps (Daily=252)", value=252, step=1)
else:
    steps = 1 # Not used for 'European' vectorized logical, but good to keep consistent

# --- Main Logic ---

if st.button("Run Simulation"):
    
    # Initialize Engine
    engine = MonteCarloEngine(S0, K, T, r, sigma)
    
    st.subheader(f"Pricing {option_style} {option_type.capitalize()} Option")
    
    col1, col2, col3 = st.columns(3)
    
    # 1. Analytical Benchmark
    with col1:
        st.markdown("### Analytical Benchmark")
        if option_style == "European":
            bs_start = time.time()
            analytical_price = black_scholes_price(S0, K, T, r, sigma, option_type)
            bs_time = time.time() - bs_start
            st.metric("Black-Scholes Price", f"${analytical_price:.4f}")
            st.caption(f"computed in {bs_time:.5f}s")
            
        else: # Asian
            # Geometric Asian is the benchmark lower bound
            geo_start = time.time()
            geo_price = geometric_asian_price(S0, K, T, r, sigma, steps, option_type)
            geo_time = time.time() - geo_start
            analytical_price = geo_price # For reference
            st.metric("Geometric Asian Price", f"${geo_price:.4f}")
            st.caption("Lower bound benchmark")

    # 2. Monte Carlo Simulation
    with col2:
        st.markdown("### Monte Carlo Simulation")
        
        # Progress bar for UX
        with st.spinner('Simulating paths...'):
            if option_style == "European":
                mc_price, mc_se, mc_time = engine.price_option_vectorized(simulations, option_type)
            else:
                mc_price, mc_se, mc_time = engine.price_asian_vectorized(simulations, steps, option_type)
        
        st.metric("MC Price", f"${mc_price:.4f}")
        st.caption(f"computed in {mc_time:.4f}s")
        st.write(f"Standard Error: {mc_se:.5f}")

    # 3. Accuracy/Diff
    with col3:
        st.markdown("### Comparison")
        if option_style == "European":
            error = mc_price - analytical_price
            pct_error = (abs(error) / analytical_price) * 100
            st.metric("Difference", f"${error:.4f}", delta_color="off")
            st.write(f"Error: **{pct_error:.3f}%**")
        else:
            diff = mc_price - geo_price
            st.metric("Arithmetic Premium", f"${diff:.4f}")
            st.info("Arithmetic Average ≥ Geometric Average")

    # --- Visualizations ---
    st.markdown("---")
    st.subheader("Visual Analysis")
    
    # We want to show some paths. To do this efficiently, we'll re-run a small batch of paths 
    # just for plotting (plotting 1M lines is impossible).
    
    plot_sims = 100 
    plot_steps = 252 # Use daily steps for visualization even if European (to show the path)
    dt = T / plot_steps
    
    # Generate Plot Paths
    # S_t = S_{t-1} * exp(...)
    Z = np.random.standard_normal((plot_steps, plot_sims))
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    
    log_paths = np.cumsum(drift + diffusion, axis=0)
    log_paths = np.vstack([np.zeros(plot_sims), log_paths]) # Add starting 0
    price_paths = S0 * np.exp(log_paths)
    
    # X-axis
    time_axis = np.linspace(0, T, plot_steps + 1)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time_axis, price_paths, alpha=0.5, lw=1)
    ax.axhline(K, color='r', linestyle='--', label=f"Strike (${K})")
    ax.set_title(f"Simulated Asset Price Paths ({plot_sims} simulations)")
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Price")
    ax.legend()
    
    st.pyplot(fig)
    
    # Histogram of Final Prices (from the main simulation?? No, we didn't store them all to save memory in the main run function)
    # We can perform a quick re-run of just final prices for distribution if needed, 
    # OR we can modify the engine to return them. For now, let's just generate a distribution for the plot locally 
    # to avoid modifying the engine again.
    
    st.write("Generating distribution of terminal prices...")
    Z_final = np.random.standard_normal(simulations)
    ST_final = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z_final)
    
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.hist(ST_final, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.axvline(K, color='r', linestyle='--', label="Strike Price")
    ax2.axvline(np.mean(ST_final), color='g', linestyle='-', label="Mean Price")
    ax2.set_title("Distribution of Terminal Asset Prices")
    ax2.set_xlabel("Price")
    ax2.set_ylabel("Frequency")
    ax2.legend()
    
    st.pyplot(fig2)

