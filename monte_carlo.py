import numpy as np
import time

class MonteCarloEngine:
    def __init__(self, S0, K, T, r, sigma):
        """
        Initialize the Monte Carlo Option Pricing Engine.
        
        Parameters:
        S0 (float): Initial stock price
        K (float): Strike price
        T (float): Time to maturity in years
        r (float): Risk-free interest rate (annualized)
        sigma (float): Volatility of the underlying stock (annualized)
        """
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def price_option_vectorized(self, simulations=1000000, option_type='call'):
        """
        Prices the option using a fully vectorized Monte Carlo simulation.
        This method generates all random variables at once and calculates the 
        terminal prices in a single vector operation, offering significant 
        performance improvements over iterative loops.
        
        Parameters:
        simulations (int): Number of simulated paths
        option_type (str): 'call' or 'put'
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        # 1. Generate random variables (standard normal distribution)
        # Vectorized generation of 'simulations' number of random variables
        z = np.random.standard_normal(simulations)
        
        # 2. Calculate terminal stock prices for all paths at once
        # Geometric Brownian Motion formula: S_T = S_0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z)
        ST = self.S0 * np.exp((self.r - 0.5 * self.sigma ** 2) * self.T + 
                              self.sigma * np.sqrt(self.T) * z)
        
        # 3. Calculate payoffs
        if option_type == 'call':
            payoffs = np.maximum(ST - self.K, 0)
        elif option_type == 'put':
            payoffs = np.maximum(self.K - ST, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
            
        # 4. Discount payoffs to present value
        discounted_payoffs = np.exp(-self.r * self.T) * payoffs
        
        # 5. Calculate price and statistics
        price = np.mean(discounted_payoffs)
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        return price, standard_error, execution_time

    def price_asian_vectorized(self, simulations=100000, steps=252, option_type='call'):
        """
        Prices an Arithmetic Average Asian Option using vectorized Monte Carlo.
        
        Parameters:
        simulations (int): Number of simulated paths
        steps (int): Number of time steps (e.g., 252 for daily monitoring)
        option_type (str): 'call' or 'put'
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        dt = self.T / steps
        
        # 1. Generate random variables: Matrix of (steps, simulations)
        # We need 'steps' increments for each path
        z = np.random.standard_normal((steps, simulations))
        
        # 2. Simulate Paths Vectorized
        # S_t = S_{t-1} * exp(...)
        # Log S_t = Log S_0 + sum(...)
        # Using cumsum is much faster than iterating
        
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        
        # Increments of log price
        log_increments = drift + diffusion
        
        # Cumulative sum of log increments to get log price path relative to S0
        log_path = np.cumsum(log_increments, axis=0)
        
        # Convert back to prices: S_t = S0 * exp(log_path)
        # Result is (steps, simulations) matrix
        price_paths = self.S0 * np.exp(log_path)
        
        # 3. Calculate Arithmetic Average for each path
        # Note: Asian options usually include S0 or start from S1. 
        # We will take average of S1...ST (matching the generated paths)
        average_prices = np.mean(price_paths, axis=0)
        
        # 4. Payoffs
        if option_type == 'call':
            payoffs = np.maximum(average_prices - self.K, 0)
        elif option_type == 'put':
            payoffs = np.maximum(self.K - average_prices, 0)
        
        # 5. Discount
        discounted_payoffs = np.exp(-self.r * self.T) * payoffs
        
        price = np.mean(discounted_payoffs)
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        return price, standard_error, execution_time
