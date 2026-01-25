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

    def price_option_vectorized(self, simulations=1000000, option_type='call', antithetic=True, return_payoffs=False):
        """
        Prices the option using a fully vectorized Monte Carlo simulation.
        Supports Antithetic Variates for variance reduction.
        
        Parameters:
        simulations (int): Number of simulated paths
        option_type (str): 'call' or 'put'
        antithetic (bool): If True, uses antithetic variates (pairs of Z and -Z)
        return_payoffs (bool): If True, returns the array of discounted payoffs
        
        Returns:
        tuple: (price, standard_error, execution_time) or (..., discounted_payoffs)
        """
        start_time = time.time()
        
        # 1. Generate random variables
        if antithetic:
            # Generate N/2 random variables and mirror them
            # This ensures mean of Z is exactly 0 for the sample set
            half_sims = int(simulations / 2)
            z_half = np.random.standard_normal(half_sims)
            z = np.concatenate((z_half, -z_half))
            # Update simulations count to match actual generated paths
            simulations = len(z)
        else:
            z = np.random.standard_normal(simulations)
        
        # 2. Calculate terminal stock prices
        # Geometric Brownian Motion formula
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
        
        if return_payoffs:
            return price, standard_error, execution_time, discounted_payoffs
            
        return price, standard_error, execution_time

    def calculate_greeks(self, simulations=100000, option_type='call'):
        """
        Calculates Option Greeks using Finite Difference Method.
        
        Returns:
        dict: Delta, Gamma, Vega, Theta, Rho
        """
        # Perturbation sizes
        dS = self.S0 * 0.01 if self.S0 > 0 else 0.01
        dSigma = 0.01  # 1% vol change
        dr = 0.001     # 10 bps rate change
        dT = 1/365     # 1 day time decay
        
        # Helper to price with temporary parameters
        def get_price(S, K, T, r, sigma):
            p_engine = MonteCarloEngine(S, K, T, r, sigma)
            p, _, _ = p_engine.price_option_vectorized(simulations, option_type, antithetic=True)
            return p

        # 1. Delta & Gamma (Price sensitivity to S)
        # Central difference for better accuracy
        p_up = get_price(self.S0 + dS, self.K, self.T, self.r, self.sigma)
        p_down = get_price(self.S0 - dS, self.K, self.T, self.r, self.sigma)
        p_base = get_price(self.S0, self.K, self.T, self.r, self.sigma)
        
        delta = (p_up - p_down) / (2 * dS)
        gamma = (p_up - 2 * p_base + p_down) / (dS ** 2)
        
        # 2. Vega (Sensitivity to Volatility)
        # Change in price per 1% change in volatility
        v_up = get_price(self.S0, self.K, self.T, self.r, self.sigma + dSigma)
        v_down = get_price(self.S0, self.K, self.T, self.r, self.sigma - dSigma)
        vega = (v_up - v_down) / (2 * dSigma)
        
        # 3. Theta (Sensitivity to Time)
        # Change in price as time passes (T decreases)
        if self.T > dT:
            t_minus = get_price(self.S0, self.K, self.T - dT, self.r, self.sigma)
            theta = (t_minus - p_base) / dT 
        else:
            theta = 0.0 
            
        # 4. Rho (Sensitivity to Interest Rate)
        r_up = get_price(self.S0, self.K, self.T, self.r + dr, self.sigma)
        r_down = get_price(self.S0, self.K, self.T, self.r - dr, self.sigma)
        rho = (r_up - r_down) / (2 * dr)
        
        return {
            "Delta": delta,
            "Gamma": gamma,
            "Vega": vega,
            "Theta": theta,
            "Rho": rho
        }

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
        z = np.random.standard_normal((steps, simulations))
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        log_increments = drift + diffusion
        log_path = np.cumsum(log_increments, axis=0)
        price_paths = self.S0 * np.exp(log_path)
        average_prices = np.mean(price_paths, axis=0)
        
        if option_type == 'call':
            payoffs = np.maximum(average_prices - self.K, 0)
        elif option_type == 'put':
            payoffs = np.maximum(self.K - average_prices, 0)
        
        discounted_payoffs = np.exp(-self.r * self.T) * payoffs
        price = np.mean(discounted_payoffs)
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        return price, standard_error, execution_time

    def price_american_option_lsm(self, simulations=10000, steps=50, option_type='put', poly_degree=2):
        """
        Prices an American Option using the Longstaff-Schwartz Method (LSM).
        
        Parameters:
        simulations (int): Number of simulated paths
        steps (int): Number of time steps
        option_type (str): 'call' or 'put'
        poly_degree (int): Degree of polynomial for regression (e.g., 2 or 3)
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        dt = self.T / steps
        df = np.exp(-self.r * dt)
        
        # 1. Simulate Paths (Full paths needed)
        # Using vectorized path generation
        z = np.random.standard_normal((steps, simulations))
        drift = (self.r - 0.5 * self.sigma**2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        
        log_increments = drift + diffusion
        log_path = np.cumsum(log_increments, axis=0)
        # Add t=0 (which is 0 log return)
        log_path = np.vstack([np.zeros((1, simulations)), log_path])
        price_paths = self.S0 * np.exp(log_path)
        
        # 2. Initialize Cash Flows at Maturity
        if option_type == 'put':
            payoffs = np.maximum(self.K - price_paths[-1], 0)
        elif option_type == 'call':
            payoffs = np.maximum(price_paths[-1] - self.K, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
            
        cash_flows = payoffs.copy()
        
        # 3. Backward Induction
        # Loop from t = steps - 1 down to 1
        for t in range(steps - 1, 0, -1):
            # Discount cash flows one step back
            cash_flows = cash_flows * df
            
            S_t = price_paths[t]
            
            # Determine in-the-money paths
            if option_type == 'put':
                itm_mask = self.K > S_t
                exercise_values = np.maximum(self.K - S_t, 0)
            else:
                itm_mask = S_t > self.K
                exercise_values = np.maximum(S_t - self.K, 0)
                
            # If no paths are ITM, skip regression
            if np.count_nonzero(itm_mask) == 0:
                continue
                
            # Regression: Y = discounted future cash flows, X = current S_t
            # We only use ITM paths for regression as per LSM paper
            X = S_t[itm_mask]
            Y = cash_flows[itm_mask]
            
            # Polynomial fit (Least Squares)
            try:
                coefs = np.polyfit(X, Y, deg=poly_degree)
                continuation_values = np.polyval(coefs, X)
                
                # Exercise decision: Exercise if Immediate > Continuation
                # Logic: We update cash_flows ONLY if we exercise.
                # If we don't exercise, cash_flows remains the discounted future value.
                exercise_indices = exercise_values[itm_mask] > continuation_values
                
                # Careful mapping back to full array
                # Get the indices in the full array that correspond to the exercisers
                full_indices = np.arange(simulations)
                itm_indices = full_indices[itm_mask]
                exercised_indices = itm_indices[exercise_indices]
                
                cash_flows[exercised_indices] = exercise_values[exercised_indices]
            except Exception:
                continue
            
        # Final discount from t=1 to t=0
        cash_flows = cash_flows * df
        
        price = np.mean(cash_flows)
        std_dev = np.std(cash_flows)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        return price, standard_error, execution_time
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

    def price_option_vectorized(self, simulations=1000000, option_type='call', antithetic=True):
        """
        Prices the option using a fully vectorized Monte Carlo simulation.
        Supports Antithetic Variates for variance reduction.
        
        Parameters:
        simulations (int): Number of simulated paths
        option_type (str): 'call' or 'put'
        antithetic (bool): If True, uses antithetic variates (pairs of Z and -Z)
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        # 1. Generate random variables
        if antithetic:
            # Generate N/2 random variables and mirror them
            # This ensures mean of Z is exactly 0 for the sample set
            half_sims = int(simulations / 2)
            z_half = np.random.standard_normal(half_sims)
            z = np.concatenate((z_half, -z_half))
            # Update simulations count to match actual generated paths (in case input was odd)
            simulations = len(z)
        else:
            z = np.random.standard_normal(simulations)
        
        # 2. Calculate terminal stock prices
        # Geometric Brownian Motion formula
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

    def calculate_greeks(self, simulations=100000, option_type='call'):
        """
        Calculates Option Greeks using Finite Difference Method.
        
        Returns:
        dict: Delta, Gamma, Vega, Theta, Rho
        """
        # Perturbation sizes
        dS = self.S0 * 0.01 if self.S0 > 0 else 0.01
        dSigma = 0.01  # 1% vol change
        dr = 0.001     # 10 bps rate change
        dT = 1/365     # 1 day time decay
        
        # Helper to price with temporary parameters
        def get_price(S, K, T, r, sigma):
            p_engine = MonteCarloEngine(S, K, T, r, sigma)
            p, _, _ = p_engine.price_option_vectorized(simulations, option_type, antithetic=True)
            return p

        # 1. Delta & Gamma (Price sensitivity to S)
        # Central difference for better accuracy
        p_up = get_price(self.S0 + dS, self.K, self.T, self.r, self.sigma)
        p_down = get_price(self.S0 - dS, self.K, self.T, self.r, self.sigma)
        p_base = get_price(self.S0, self.K, self.T, self.r, self.sigma)
        
        delta = (p_up - p_down) / (2 * dS)
        gamma = (p_up - 2 * p_base + p_down) / (dS ** 2)
        
        # 2. Vega (Sensitivity to Volatility)
        # Change in price per 1% change in volatility (usually scaled by 0.01 or 1 depending on convention)
        v_up = get_price(self.S0, self.K, self.T, self.r, self.sigma + dSigma)
        v_down = get_price(self.S0, self.K, self.T, self.r, self.sigma - dSigma)
        vega = (v_up - v_down) / (2 * dSigma)
        
        # 3. Theta (Sensitivity to Time)
        # Change in price as time passes (T decreases)
        if self.T > dT:
            t_minus = get_price(self.S0, self.K, self.T - dT, self.r, self.sigma)
            theta = (t_minus - p_base) / dT 
        else:
            theta = 0.0 
            
        # 4. Rho (Sensitivity to Interest Rate)
        r_up = get_price(self.S0, self.K, self.T, self.r + dr, self.sigma)
        r_down = get_price(self.S0, self.K, self.T, self.r - dr, self.sigma)
        rho = (r_up - r_down) / (2 * dr)
        
        return {
            "Delta": delta,
            "Gamma": gamma,
            "Vega": vega,
            "Theta": theta,
            "Rho": rho
        }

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
        z = np.random.standard_normal((steps, simulations))
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        log_increments = drift + diffusion
        log_path = np.cumsum(log_increments, axis=0)
        price_paths = self.S0 * np.exp(log_path)
        average_prices = np.mean(price_paths, axis=0)
        
        if option_type == 'call':
            payoffs = np.maximum(average_prices - self.K, 0)
        elif option_type == 'put':
            payoffs = np.maximum(self.K - average_prices, 0)
        
        discounted_payoffs = np.exp(-self.r * self.T) * payoffs
        price = np.mean(discounted_payoffs)
        std_dev = np.std(discounted_payoffs)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        return price, standard_error, execution_time

    def price_american_option_lsm(self, simulations=10000, steps=50, option_type='put', poly_degree=2):
        """
        Prices an American Option using the Longstaff-Schwartz Method (LSM).
        
        Parameters:
        simulations (int): Number of simulated paths
        steps (int): Number of time steps
        option_type (str): 'call' or 'put'
        poly_degree (int): Degree of polynomial for regression (e.g., 2 or 3)
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        dt = self.T / steps
        df = np.exp(-self.r * dt)
        
        # 1. Simulate Paths (Full paths needed)
        # Using vectorized path generation
        z = np.random.standard_normal((steps, simulations))
        drift = (self.r - 0.5 * self.sigma**2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        
        log_increments = drift + diffusion
        log_path = np.cumsum(log_increments, axis=0)
        # Add t=0 (which is 0 log return)
        log_path = np.vstack([np.zeros((1, simulations)), log_path])
        price_paths = self.S0 * np.exp(log_path)
        
        # 2. Initialize Cash Flows at Maturity
        if option_type == 'put':
            payoffs = np.maximum(self.K - price_paths[-1], 0)
        elif option_type == 'call':
            payoffs = np.maximum(price_paths[-1] - self.K, 0)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
            
        cash_flows = payoffs.copy()
        
        # 3. Backward Induction
        # Loop from t = steps - 1 down to 1
        for t in range(steps - 1, 0, -1):
            # Discount cash flows one step back
            cash_flows = cash_flows * df
            
            S_t = price_paths[t]
            
            # Determine in-the-money paths
            if option_type == 'put':
                itm_mask = self.K > S_t
                exercise_values = np.maximum(self.K - S_t, 0)
            else:
                itm_mask = S_t > self.K
                exercise_values = np.maximum(S_t - self.K, 0)
                
            # If no paths are ITM, skip regression
            if np.count_nonzero(itm_mask) == 0:
                continue
                
            # Regression: Y = discounted future cash flows, X = current S_t
            # We only use ITM paths for regression as per LSM paper
            X = S_t[itm_mask]
            Y = cash_flows[itm_mask]
            
            # Polynomial fit (Least Squares)
            try:
                coefs = np.polyfit(X, Y, deg=poly_degree)
                continuation_values = np.polyval(coefs, X)
                
                # Exercise decision: Exercise if Immediate > Continuation
                # Logic: We update cash_flows ONLY if we exercise.
                # If we don't exercise, cash_flows remains the discounted future value.
                exercise_indices = exercise_values[itm_mask] > continuation_values
                
                # Careful mapping back to full array
                # Get the indices in the full array that correspond to the exercisers
                full_indices = np.arange(simulations)
                itm_indices = full_indices[itm_mask]
                exercised_indices = itm_indices[exercise_indices]
                
                cash_flows[exercised_indices] = exercise_values[exercised_indices]
            except Exception:
                continue
            
        # Final discount from t=1 to t=0
        cash_flows = cash_flows * df
        
        price = np.mean(cash_flows)
        std_dev = np.std(cash_flows)
        standard_error = std_dev / np.sqrt(simulations)
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        return price, standard_error, execution_time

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

    def price_option_vectorized(self, simulations=1000000, option_type='call', antithetic=True):
        """
        Prices the option using a fully vectorized Monte Carlo simulation.
        Supports Antithetic Variates for variance reduction.
        
        Parameters:
        simulations (int): Number of simulated paths
        option_type (str): 'call' or 'put'
        antithetic (bool): If True, uses antithetic variates (pairs of Z and -Z)
        
        Returns:
        tuple: (price, standard_error, execution_time)
        """
        start_time = time.time()
        
        # 1. Generate random variables
        if antithetic:
            # Generate N/2 random variables and mirror them
            # This ensures mean of Z is exactly 0 for the sample set
            half_sims = int(simulations / 2)
            z_half = np.random.standard_normal(half_sims)
            z = np.concatenate((z_half, -z_half))
            # Update simulations count to match actual generated paths (in case input was odd)
            simulations = len(z)
        else:
            z = np.random.standard_normal(simulations)
        
        # 2. Calculate terminal stock prices
        # Geometric Brownian Motion formula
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

    def calculate_greeks(self, simulations=100000, option_type='call'):
        """
        Calculates Option Greeks using Finite Difference Method.
        
        Returns:
        dict: Delta, Gamma, Vega, Theta, Rho
        """
        # Perturbation sizes
        dS = self.S0 * 0.01 if self.S0 > 0 else 0.01
        dSigma = 0.01  # 1% vol change
        dr = 0.001     # 10 bps rate change
        dT = 1/365     # 1 day time decay
        
        # Helper to price with temporary parameters
        def get_price(S, K, T, r, sigma):
            # We create a temporary engine. 
            # Note: For maximum precision in Greeks, using Common Random Numbers (CRN) would be best.
            # Here we rely on the law of large numbers with antithetic variates to keep variance low.
            engine = MonteCarloEngine(S, K, T, r, sigma)
            p, _, _ = engine.price_option_vectorized(simulations, option_type, antithetic=True)
            return p

        # 1. Delta & Gamma (Price sensitivity to S)
        # Central difference for better accuracy
        p_up = get_price(self.S0 + dS, self.K, self.T, self.r, self.sigma)
        p_down = get_price(self.S0 - dS, self.K, self.T, self.r, self.sigma)
        p_base = get_price(self.S0, self.K, self.T, self.r, self.sigma)
        
        delta = (p_up - p_down) / (2 * dS)
        gamma = (p_up - 2 * p_base + p_down) / (dS ** 2)
        
        # 2. Vega (Sensitivity to Volatility)
        # Change in price per 1% change in volatility (usually scaled by 0.01 or 1 depending on convention)
        # We will report raw derivative dV/dSigma
        v_up = get_price(self.S0, self.K, self.T, self.r, self.sigma + dSigma)
        v_down = get_price(self.S0, self.K, self.T, self.r, self.sigma - dSigma)
        vega = (v_up - v_down) / (2 * dSigma)
        
        # 3. Theta (Sensitivity to Time)
        # Change in price as time passes (T decreases)
        # Usually negative for long positions
        if self.T > dT:
            t_minus = get_price(self.S0, self.K, self.T - dT, self.r, self.sigma)
            theta = (t_minus - p_base) / dT # (Price_later - Price_now) / dt
        else:
            theta = 0.0 # Close to expiry
            
        # 4. Rho (Sensitivity to Interest Rate)
        r_up = get_price(self.S0, self.K, self.T, self.r + dr, self.sigma)
        r_down = get_price(self.S0, self.K, self.T, self.r - dr, self.sigma)
        rho = (r_up - r_down) / (2 * dr)
        
        return {
            "Delta": delta,
            "Gamma": gamma,
            "Vega": vega,
            "Theta": theta,
            "Rho": rho
        }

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
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * np.sqrt(dt) * z
        
        log_increments = drift + diffusion
        log_path = np.cumsum(log_increments, axis=0)
        price_paths = self.S0 * np.exp(log_path)
        
        # 3. Calculate Arithmetic Average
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
