import gymnasium as gym
from stable_baselines3 import PPO
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/AAPL_daily.csv", parse_dates=['Date'], index_col='Date')
df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
test_df = df['2024-01-01':]

window_size = 50
env = gym.make('stocks-v0', df=test_df, window_size=window_size,
               frame_bound=(window_size, len(test_df)))

model = PPO.load("models/ppo_aapl_final")  # or ppo_aapl_v1

obs, _ = env.reset()
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.render()
plt.suptitle("PPO Backtest on 2024-2025 AAPL")
plt.show()

print(f"Total Profit: {info['total_profit']:.2%}")
print(f"Total Reward: {info['total_reward']:.2f}")