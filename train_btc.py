# train.py - Train/Re-train PPO model for BTC/USDT daily trading

import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import os

# -------------------------- CONFIG --------------------------
DATA_PATH = './data/BTCUSDT_daily.csv'  # Your existing CSV
MODEL_SAVE_PATH = './models/ppo_btcusdt_upgraded.zip'  # New model name
LOOKBACK_WINDOW = 50
INITIAL_BALANCE = 10000
TOTAL_TIMESTEPS = 100_000  # Increase for better training (e.g., 500k+ on good PC)

# -------------------------- LOAD & CLEAN DATA --------------------------
print("Loading and cleaning data...")
df = pd.read_csv(DATA_PATH, skiprows=1)
df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume BTC']].rename(columns={'Volume BTC': 'Volume'})
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').set_index('Date')
print(f"Data loaded: {len(df)} days from {df.index[0].date()} to {df.index[-1].date()}")

# -------------------------- CUSTOM TRADING ENVIRONMENT --------------------------
class CryptoTradingEnv(gym.Env):
    def __init__(self, df, initial_balance=INITIAL_BALANCE, lookback_window=LOOKBACK_WINDOW):
        super().__init__()
        self.df = df
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        
        self.action_space = spaces.Discrete(3)  # 0=HOLD, 1=BUY, 2=SELL
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(lookback_window, 2), dtype=np.float32)
        
        self.reset()

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.net_worth = self.initial_balance
        self.btc_held = 0
        self.current_step = self.lookback_window
        self.max_steps = len(self.df) - 1
        return self._get_observation(), {}

    def _get_observation(self):
        start = self.current_step - self.lookback_window
        end = self.current_step
        window = self.df.iloc[start:end][['Close', 'Volume']].values
        eps = 1e-8
        window = (window - window.mean(axis=0)) / (window.std(axis=0) + eps)
        return window.astype(np.float32)

    def step(self, action):
        current_price = self.df.iloc[self.current_step]['Close']
        prev_net_worth = self.net_worth
        
        if action == 1:  # BUY all-in
            self.btc_held += self.balance / current_price
            self.balance = 0
        elif action == 2 and self.btc_held > 0:  # SELL all
            self.balance += self.btc_held * current_price
            self.btc_held = 0
        
        self.current_step += 1
        self.net_worth = self.balance + self.btc_held * current_price
        reward = self.net_worth - prev_net_worth  # Daily P&L
        
        done = self.current_step >= self.max_steps or self.net_worth <= 0
        truncated = False
        
        return self._get_observation(), reward, done, truncated, {}

# -------------------------- TRAIN THE MODEL --------------------------
print("Creating environment...")
env = DummyVecEnv([lambda: CryptoTradingEnv(df)])

print(f"Starting training for {TOTAL_TIMESTEPS} timesteps...")
model = PPO("MlpPolicy", env, verbose=1, device="cpu")  # Use "cuda" if you have GPU
model.learn(total_timesteps=TOTAL_TIMESTEPS)

print(f"Saving upgraded model to {MODEL_SAVE_PATH}")
model.save(MODEL_SAVE_PATH)
print("Training complete! Replace your old model in live_trade.py with this new one.")