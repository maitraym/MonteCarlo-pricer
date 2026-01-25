import streamlit as st
import numpy as np
import plotly.graph_objects as go
import time
from monte_carlo import MonteCarloEngine
from analytical import black_scholes_price, geometric_asian_price
from market_data import fetch_market_data

# Set page config
st.set_page_config(page_title="Monte Carlo Option Pricing", layout="wide")

# --- Glassmorphism Custom CSS (Enhanced) ---
st.markdown("""
<style>
    /* Global Text Color */
    .stApp, .stMarkdown, .stText {
        color: #ffffff;
    }

    /* Buttons - Glass Effect */
    div.stButton > button {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        color: white;
        border-radius: 12px;
        transition: all 0.3s ease-in-out;
    }
    
    div.stButton > button:hover {
        background: rgba(255, 255, 255, 0.15);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
        transform: scale(1.02);
        border: 1px solid rgba(255, 255, 255, 0.3);
        color: #ffffff;
    }

    /* Metric Cards - Enhanced Glass */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.01) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        padding: 20px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        border-color: rgba(255, 255, 255, 0.3);
        transform: translateY(-2px);
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0E1117;
    }
    
    /* Input Fields & Selectboxes - Glass & Motion */
    div[data-testid="stNumberInput"], 
    div[data-testid="stSelectbox"], 
    div[data-testid="stTextInput"],
    div.stSlider {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 12px;
        padding: 10px;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        border: 1px solid transparent;
    }

    div[data-testid="stNumberInput"]:hover, 
    div[data-testid="stSelectbox"]:hover, 
    div[data-testid="stTextInput"]:hover,
    div.stSlider:hover {
        background: rgba(255, 255, 255, 0.05);
        transform: translateX(5px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }

    /* Checkboxes */
    label[data-testid="stCheckbox"] {
        transition: all 0.3s ease;
        padding: 5px;
        border-radius: 8px;
    }
    label[data-testid="stCheckbox"]:hover {
        background: rgba(255, 255, 255, 0.1);
        transform: translateX(5px);
    }
    
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'S0' not in st.session_state: st.session_state['S0'] = 100.0
if 'K' not in st.session_state: st.session_state['K'] = 105.0
if 'T' not in st.session_state: st.session_state['T'] = 1.0
if 'r' not in st.session_state: st.session_state['r'] = 0.05
if 'sigma' not in st.session_state: st.session_state['sigma'] = 0.2

st.title("Monte Carlo Option Pricing Engine")
st.markdown("Pricing **European**, **Asian**, and **American** options using a high-performance vectorized Monte Carlo engine.")

# --- Sidebar Inputs ---
st.sidebar.header("Configuration")

# 1. Market Data
with st.sidebar.expander("📊 Market Data", expanded=True):
    data_source = st.radio("Source", ["Manual Input", "Live Ticker (yfinance)"])
    if data_source == "Live Ticker (yfinance)":
        ticker = st.text_input("Ticker Symbol", value="AAPL")
        if st.button("Fetch Data"):
            with st.spinner(f"Fetching {ticker}..."):
                data = fetch_market_data(ticker)
                if data.get('error'):
                    st.error(data['error'])
                else:
                    st.session_state['S0'] = float(data['S0'])
                    st.session_state['sigma'] = float(data['sigma'])
                    st.session_state['r'] = float(data['r'])
                    st.success(f"Updated: ${data['S0']:.2f}")

# 2. Option Params
with st.sidebar.expander("⚙️ Option Parameters", expanded=True):
    option_style = st.selectbox("Style", ["European", "Asian (Arithmetic)", "American (LSM)"])
    option_type = st.selectbox("Type", ["Call", "Put"]).lower()
    
    S0 = st.number_input("Asset Price (S0)", value=st.session_state['S0'], step=1.0, key='S0_input')
    K = st.number_input("Strike Price (K)", value=st.session_state['K'], step=1.0, key='K_input')
    T = st.number_input("Time (Years)", value=st.session_state['T'], step=0.1, key='T_input')
    r = st.number_input("Risk-Free Rate (r)", value=st.session_state['r'], step=0.001, format="%.3f", key='r_input')
    sigma = st.number_input("Volatility (sigma)", value=st.session_state['sigma'], step=0.01, key='sigma_input')
    
    # Sync simple inputs back to main session keys if changed manually
    st.session_state['S0'] = S0
    st.session_state['K'] = K
    st.session_state['T'] = T
    st.session_state['r'] = r
    st.session_state['sigma'] = sigma

# 3. Simulation Sim Setting
with st.sidebar.expander("🎲 Simulation Settings", expanded=False):
    simulations = st.slider("Paths (N)", min_value=10000, max_value=1000000, value=100000, step=10000)
    antithetic = st.checkbox("Antithetic Variates", value=True)
    
    steps = 1
    poly_degree = 2
    if option_style == "Asian (Arithmetic)":
         steps = st.number_input("Averaging Points", value=252)
    elif option_style == "American (LSM)":
         steps = st.number_input("Exercise Steps", value=50)
         poly_degree = st.slider("Polynomial Degree", 2, 5, 2)

# Controls
st.sidebar.markdown("---")
auto_refresh = st.sidebar.checkbox("Auto-Refresh", value=True)
show_greeks = st.sidebar.checkbox("Calculate Greeks", value=False)

# Trigger
run_sim = True if auto_refresh else st.sidebar.button("Run Simulation", type="primary")

# --- Main Logic ---

if run_sim:
    engine = MonteCarloEngine(S0, K, T, r, sigma)
    
    # Pricing
    if option_style == "European":
        mc_price, mc_se, mc_time = engine.price_option_vectorized(simulations, option_type, antithetic)
        analytical_price = black_scholes_price(S0, K, T, r, sigma, option_type)
    elif option_style == "Asian (Arithmetic)":
        mc_price, mc_se, mc_time = engine.price_asian_vectorized(simulations, steps, option_type)
        analytical_price = geometric_asian_price(S0, K, T, r, sigma, steps, option_type)
    else: # American
        mc_price, mc_se, mc_time = engine.price_american_option_lsm(simulations, steps, option_type, poly_degree)
        analytical_price = None

    # Greeks
    greeks_res = engine.calculate_greeks(simulations, option_type) if show_greeks else None

    state = {
        'mc_price': mc_price, 'mc_se': mc_se, 'mc_time': mc_time,
        'analytical_price': analytical_price, 'greeks': greeks_res,
        'option_style': option_style, 'option_type': option_type,
        'simulations': simulations, 'antithetic': antithetic,
        'S0': S0, 'K': K, 'T': T, 'r': r, 'sigma': sigma
    }
    st.session_state['results'] = state
    st.session_state['sim_done'] = True

# Display
if st.session_state.get('sim_done'):
    res = st.session_state['results']
    
    # Results Area
    st.divider()
    
    # Metrics
    c1, c2, c3 = st.columns([1, 1, 1])
    
    with c1:
        st.subheader("Analytical")
        if res['analytical_price']:
            st.metric("Benchmark Price", f"${res['analytical_price']:.4f}")
        else:
            st.info("N/A for American")
            
    with c2:
        st.subheader("Monte Carlo")
        st.metric("MC Price", f"${res['mc_price']:.4f}", delta=None)
        st.caption(f"SE: {res['mc_se']:.4f} | Time: {res['mc_time']:.4f}s")
        
    with c3:
        st.subheader("Error")
        if res['analytical_price']:
             err = res['mc_price'] - res['analytical_price']
             per = (err / res['analytical_price']) * 100
             st.metric("Difference", f"${err:.4f}")
             st.write(f"Err: **{abs(per):.4f}%**")
        else:
             st.write("Implied Vol Premium etc.")

    # Greeks
    if res['greeks']:
        st.divider()
        st.subheader("Greeks")
        g = res['greeks']
        gc1, gc2, gc3, gc4, gc5 = st.columns(5)
        gc1.metric("Delta", f"{g['Delta']:.4f}")
        gc2.metric("Gamma", f"{g['Gamma']:.4f}")
        gc3.metric("Vega", f"{g['Vega']:.4f}")
        gc4.metric("Theta", f"{g['Theta']:.4f}")
        gc5.metric("Rho", f"{g['Rho']:.4f}")
        
    # Visuals
    st.divider()
    t1, t2, t3 = st.tabs(["📉 Convergence", "🔥 Heatmap", "📊 Distribution"])
    
    with t1:
         engine = MonteCarloEngine(res['S0'], res['K'], res['T'], res['r'], res['sigma'])
         # Always run small convergence/viz for UX (it's fast)
         _, _, _, payoffs = engine.price_option_vectorized(min(res['simulations'], 10000), res['option_type'], res['antithetic'], return_payoffs=True)
         means = np.cumsum(payoffs) / np.arange(1, len(payoffs)+1)
         
         fig = go.Figure()
         fig.add_trace(go.Scatter(y=means, mode='lines', name='MC Estimate', line=dict(color='#00CC96')))
         fig.add_hline(y=means[-1], line_dash="dash", line_color="#EF553B", annotation_text="Final Price")
         
         fig.update_layout(
             title="Convergence (First 10k Simulations)", 
             xaxis_title="Simulations", 
             yaxis_title="Price",
             template="plotly_dark",
             paper_bgcolor='rgba(0,0,0,0)',
             plot_bgcolor='rgba(0,0,0,0)'
         )
         st.plotly_chart(fig, use_container_width=True)
             
    with t2:
        # Heatmap - ALWAYS Render (No Checkbox)
        # Use Contour plot for 2D "Map" feel which is more stable/readable than 3D Surface for this use case
        spots = np.linspace(res['K']*0.5, res['K']*1.5, 20)
        vols = np.linspace(0.1, 0.8, 20)
        X, Y = np.meshgrid(spots, vols)
        Z = black_scholes_price(X, res['K'], res['T'], res['r'], Y, res['option_type'])
        
        fig = go.Figure(data=[go.Contour(
            z=Z, x=spots, y=vols, 
            colorscale='Viridis', 
            contours=dict(coloring='heatmap', showlabels=True)
        )])
        
        fig.update_layout(
            title="Option Price Heatmap", 
            xaxis_title="Spot Price", 
            yaxis_title="Volatility",
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
             plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
            
    with t3:
        # Distribution
        Z_final = np.random.standard_normal(min(res['simulations'], 5000))
        ST = res['S0'] * np.exp((res['r'] - 0.5 * res['sigma']**2) * res['T'] + res['sigma'] * np.sqrt(res['T']) * Z_final)
        
        fig = go.Figure(data=[go.Histogram(x=ST, nbinsx=50, name='frequency', marker_color='#636EFA')])
        fig.add_vline(x=res['K'], line_dash="dash", line_color="#EF553B", annotation_text="Strike")
        fig.update_layout(
            title="Distribution of Terminal Asset Prices", 
            xaxis_title="Price at Maturity", 
            yaxis_title="Frequency",
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
             plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
