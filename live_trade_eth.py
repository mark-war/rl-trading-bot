# live_trade.py - RL ETH/USDT Trading Bot (Binance Testnet / Live)

import pandas as pd
import numpy as np
from binance.client import Client
from binance.exceptions import BinanceAPIException
from stable_baselines3 import PPO
import os
import logging
import warnings
import requests
from dotenv import load_dotenv

# -------------------------- SUPPRESS GYM WARNING --------------------------
warnings.filterwarnings("ignore", message=".*Gym has been unmaintained since 2022.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gym")
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

# -------------------------- LOAD ENV & CONFIG --------------------------
load_dotenv()

API_KEY = os.getenv('BINANCE_TESTNET_KEY')
API_SECRET = os.getenv('BINANCE_TESTNET_SECRET')

TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

TESTNET = True  # Set to False ONLY when going live with real money
MODEL_PATH = './models/ppo_ethusdt.zip'

# -------------------------- LOGGING SETUP --------------------------
logging.basicConfig(
    filename='trade_log_eth.txt',
    filemode='a',
    format='%(asctime)s UTC | %(levelname)s | %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)

console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s UTC | %(message)s', '%H:%M:%S')
console.setFormatter(formatter)
logging.getLogger('').addHandler(console)

# -------------------------- TELEGRAM ALERT FUNCTION --------------------------
def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.warning("Telegram not configured - skipping alert")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        'chat_id': TELEGRAM_CHAT_ID,
        'text': message,
        'parse_mode': 'HTML'
    }
    try:
        response = requests.post(url, data=payload, timeout=10)
        if response.status_code != 200:
            logging.error(f"Telegram alert failed: {response.text}")
    except Exception as e:
        logging.error(f"Telegram alert error: {e}")

# -------------------------- TRADER CLASS --------------------------
class LiveETHTrader:
    def __init__(self, api_key, api_secret, model, testnet=True):
        self.client = Client(api_key, api_secret, testnet=testnet)
        self.model = model
        self.symbol = 'ETHUSDT'
        self.lookback = 50
        self.position = 0  # 0 = USDT (flat), 1 = ETH (long)

        logging.info("=== Live ETH/USDT Trader Initialized ===")
        logging.info(f"Mode: {'TESTNET (Fake Money)' if testnet else 'LIVE (REAL MONEY!)'}")
        self.update_position()

    def update_position(self):
        try:
            eth = float(self.client.get_asset_balance(asset='ETH')['free'])
            usdt = float(self.client.get_asset_balance(asset='USDT')['free'])
            logging.info(f"ETH: {eth:.6f} | USDT: {usdt:.2f}")

            self.position = 1 if eth > 0.001 else 0
            logging.info(f"Current position: {'LONG (ETH)' if self.position else 'FLAT (USDT)'}")
        except Exception as e:
            logging.error(f"Balance check error: {e}")

    def get_recent_data(self):
        klines = self.client.get_klines(symbol=self.symbol, interval='1d', limit=100)
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'Open', 'High', 'Low', 'Close', 'Volume',
            'close_time', 'quote_asset_volume', 'trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore'
        ])
        df = df[['Close', 'Volume']].astype(float)

        if len(df) < self.lookback:
            logging.warning(f"Only {len(df)} days available. Padding with oldest row to reach {self.lookback}.")
            oldest_row = df.iloc[0:1]
            padding = pd.DataFrame(np.repeat(oldest_row.values, self.lookback - len(df), axis=0),
                                   columns=oldest_row.columns)
            df = pd.concat([padding, df], ignore_index=True)

        return df.iloc[-self.lookback:]

    def get_observation(self):
        df = self.get_recent_data()
        window = df[['Close', 'Volume']].values
        eps = 1e-8
        window = (window - window.mean(axis=0)) / (window.std(axis=0) + eps)
        return window.astype(np.float32)

    def execute_action(self, action):
        try:
            current_time = pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')

            if action == 1 and self.position == 0:  # BUY
                usdt = float(self.client.get_asset_balance(asset='USDT')['free'])
                if usdt < 20:
                    logging.info("Insufficient USDT to buy")
                    return
                order = self.client.order_market_buy(
                    symbol=self.symbol,
                    quoteOrderQty=round(usdt * 0.995, 2)
                )
                logging.info(f"BUY ORDER EXECUTED: {order.get('fills', 'No fills info')}")
                send_telegram_alert(
                    f"🚀 <b>BUY EXECUTED</b>\n"
                    f"ETH/USDT Long Position Opened\n"
                    f"Time: {current_time}"
                )
                self.position = 1

            elif action == 2 and self.position == 1:  # SELL
                eth = float(self.client.get_asset_balance(asset='ETH')['free'])
                order = self.client.order_market_sell(
                    symbol=self.symbol,
                    quantity=round(eth * 0.995, 6)
                )
                logging.info(f"SELL ORDER EXECUTED: {order.get('fills', 'No fills info')}")
                send_telegram_alert(
                    f"💰 <b>SELL EXECUTED</b>\n"
                    f"ETH/USDT Position Closed\n"
                    f"Time: {current_time}"
                )
                self.position = 0

            else:
                logging.info(f"HOLD (no action needed) - Action: {action}, Position: {'LONG' if self.position else 'FLAT'}")

        except BinanceAPIException as e:
            logging.error(f"Binance Error {e.code}: {e.message}")
        except Exception as e:
            logging.error(f"Unexpected error during execution: {e}")

    def run_once(self):
        logging.info(f"--- Run started at {pd.Timestamp.now(tz='UTC')} UTC ---")
        obs = self.get_observation()
        action, _ = self.model.predict(obs, deterministic=True)
        logging.info(f"Model Action: {action} → {'BUY' if action==1 else 'SELL' if action==2 else 'HOLD'}")
        self.execute_action(action)
        self.update_position()


# -------------------------- MAIN --------------------------
if __name__ == "__main__":
    if not API_KEY or not API_SECRET:
        logging.error("API keys not found! Check your .env file.")
        exit()

    logging.info(f"Loading model from {os.path.abspath(MODEL_PATH)}")
    model = PPO.load(MODEL_PATH)
    logging.info("Model loaded successfully!")

    trader = LiveETHTrader(API_KEY, API_SECRET, model, testnet=TESTNET)
    trader.run_once()