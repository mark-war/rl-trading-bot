import gymnasium as gym
from gym_anytrading.envs import StocksEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import pandas as pd

# Robust loading: Skip the typical 2 bad header rows from bad yfinance CSVs
df = pd.read_csv(
    "data/AAPL_daily.csv",
    skiprows=3,
    names=['Date', 'Open', 'High', 'Low', 'Close', 'Volume'],
    parse_dates=['Date'],
    index_col='Date'
)

# If your CSV has 'Price' as first column header, rename during load
# Uncomment if needed: header mapping
# df = pd.read_csv(..., names=['Date', 'Open', 'High', 'Low', 'Close', 'Volume'], skiprows=3, ...)

df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

# Clean and sort
df.dropna(inplace=True)
df = df.sort_index()
df = df[~df.index.duplicated(keep='first')]

# Debug prints
print("Is index monotonic increasing?", df.index.is_monotonic_increasing)
print("First date:", df.index[0])
print("Last date:", df.index[-1])
print("Total rows:", len(df))

train_df = df[:'2023-12-31']

window_size = 50
env_maker = lambda: gym.make(
    'stocks-v0',
    df=train_df,
    window_size=window_size,
    frame_bound=(window_size, len(train_df))
)
env = DummyVecEnv([env_maker])

model = PPO('MlpPolicy', env, verbose=1, tensorboard_log="./logs/")
model.learn(total_timesteps=500_000)
model.save("models/ppo_aapl_final")
print("Training complete!")