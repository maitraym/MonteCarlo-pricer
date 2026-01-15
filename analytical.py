import numpy as np
from scipy.stats import norm

def geometric_asian_price(S0, K, T, r, sigma, steps, option_type='call'):
    """
    Calculates the exact theoretical price of a Geometric Average Asian Option.
    This serves as a lower bound/benchmark for the Arithmetic Average Asian Option.
    
    Formula Reference: Kemna and Vorst (1990) extended for discrete sampling.
    Effective volatility sigma_a = sigma * sqrt((2m+1)/(6(m+1)))
    Effective drift b_a = 0.5 * (r - 0.5*sigma^2) ... (simplification for continuous case: sigma/sqrt(3), b = 0.5(r - 0.5sigma^2))
    
    For discrete monitoring (m steps):
    sig_sq = sigma^2
    nu = r - 0.5 * sig_sq
    
    T_bar = T * (steps + 1) / (2 * steps) # Average time ??? 
    
    Actually, simpler continuous approximation is often used:
    sigma_g = sigma / sqrt(3)
    b_g = 0.5 * (r - 0.5 * sigma^2)
    """
    
    # Adjusted parameters for Geometric Brownian Motion of the average
    # Exact moments for discrete case are complex, using continuous approximation usually sufficient for bounds check
    # But let's use the standard adjustment for Geometric Average:
    
    sig_sq = sigma ** 2
    # Adjusted volatility
    sigma_g = sigma * np.sqrt(1/3)
    # Adjusted drift (risk-neutral)
    b = 0.5 * (r - 0.5 * sig_sq)
    
    # We essentially price a European option with these adjusted parameters
    # The effective dividend yield q would be such that drift becomes b.
    # r - q = b  => q = r - b = r - 0.5(r - 0.5sig^2) = 0.5r + 0.25sig^2
    
    # However, simpler standard formula for Continuous Geometric Asian:
    # d1 = (ln(S0/K) + (b + 0.5*sigma_g^2)T) / (sigma_g * sqrt(T))
    # Price = S0 * exp((b-r)T) * N(d1) - K * exp(-rT) * N(d2)
    
    # Re-calculating b to be safe: Exponent of Geometric Mean has mean (r - 0.5sigma^2)/2 
    # and variance sigma^2 / 3 per unit time.
    
    adj_r = 0.5 * (r - 0.5 * sig_sq) + 0.5 * (sigma_g ** 2)
    
    d1 = (np.log(S0 / K) + (adj_r + 0.5 * sigma_g ** 2) * T) / (sigma_g * np.sqrt(T))
    d2 = d1 - sigma_g * np.sqrt(T)
    
    if option_type == 'call':
        price = S0 * np.exp((adj_r - r) * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp((adj_r - r) * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
        
    return price

def black_scholes_price(S0, K, T, r, sigma, option_type='call'):
    """
    Calculates the theoretical price of a European option using the Black-Scholes formula.
    
    Parameters:
    S0 (float): Initial stock price
    K (float): Strike price
    T (float): Time to maturity in years
    r (float): Risk-free interest rate (annualized)
    sigma (float): Volatility of the underlying stock (annualized)
    option_type (str): 'call' or 'put'
    
    Returns:
    float: Option price
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
        
    return price
