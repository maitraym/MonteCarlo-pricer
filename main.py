from monte_carlo import MonteCarloEngine
from analytical import black_scholes_price, geometric_asian_price
import time

def main():
    # --- Simulation Parameters ---
    S0 = 100.0      # Initial Stock Price
    K = 105.0       # Strike Price
    T = 1.0         # Time to Maturity (1 year)
    r = 0.05        # Risk-free Rate (5%)
    sigma = 0.2     # Volatility (20%)
    simulations = 2000000  # Number of Monte Carlo simulations
    option_type = 'call'

    print(f"--- Pricing European {option_type.capitalize()} Option ---")
    print(f"Parameters: S0={S0}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"Simulations: {simulations:,}\n")

    # --- Analytical Solution (Benchmark) ---
    print("Calculating Analytical Price (Black-Scholes)...")
    t0 = time.time()
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type)
    bs_time = time.time() - t0
    print(f"Analytical Price: {bs_price:.6f} (Time: {bs_time:.6f}s)\n")

    # --- Monte Carlo Simulation (Vectorized) ---
    print("Running Vectorized Monte Carlo Simulation...")
    engine = MonteCarloEngine(S0, K, T, r, sigma)
    mc_price, mc_se, mc_time = engine.price_option_vectorized(simulations, option_type)
    
    print(f"Monte Carlo Price: {mc_price:.6f}")
    print(f"Standard Error:   {mc_se:.6f}")
    print(f"Execution Time:   {mc_time:.6f}s\n")

    # --- Comparison ---
    error = abs(mc_price - bs_price)
    percent_error = (error / bs_price) * 100
    
    print("--- Results ---")
    print(f"Absolute Error: {error:.6f}")
    print(f"Percentage Error: {percent_error:.4f}%")
    
    if percent_error < 1.0:
        print("\nSUCCESS: Monte Carlo simulation converged to Analytical solution (< 1% error).")
    else:
        print("\nWARNING: Discrepancy detected between Monte Carlo and Analytical solution.")

    # --- Asian Option Extension ---
    print("\n" + "="*40)
    print("--- Pricing Asian Option (Arithmetic Average) ---")
    steps = 252 # Daily monitoring
    
    print(f"Steps: {steps} (Daily monitoring)")
    
    # Geometric Average Benchmark (Analytical)
    print("Calculating Geometric Average Price (Benchmark Lower Bound)...")
    geo_price = geometric_asian_price(S0, K, T, r, sigma, steps, option_type)
    print(f"Geometric Analytical Price: {geo_price:.6f}\n")
    
    # Arithmetic Average MC
    print("Running Vectorized Path Simulation for Asian Option...")
    # Reduce simulations slightly specifically for path-dependent to manage memory if needed, 
    # but 500k-1M usually fits in RAM for 252 steps. (252 * 10^6 * 8 bytes ~= 2GB)
    asian_sims = 500000 
    
    asian_price, asian_se, asian_time = engine.price_asian_vectorized(asian_sims, steps, option_type)
    
    print(f"Asian Arithmetic MC Price: {asian_price:.6f}")
    print(f"Standard Error:           {asian_se:.6f}")
    print(f"Execution Time:           {asian_time:.6f}s")
    
    print("\n--- Validation ---")
    print(f"Arithmetic Price ({asian_price:.4f}) vs Geometric Price ({geo_price:.4f})")
    
    if asian_price >= geo_price:
        print("SUCCESS: Arithmetic Average >= Geometric Average (Theoretical Requirement Met).")
    else:
        print("WARNING: Arithmetic Price is lower than Geometric Price (Unexpected).")


if __name__ == "__main__":
    main()
