#!/usr/bin/env python3
"""
Simple Trading Bot - Run manually when you want to trade
Usage: python trade.py
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

# Load .env
env_file = os.path.join(os.path.dirname(__file__), "trading_bot", "config", ".env")
load_dotenv(env_file)

# Run the trading bot
if __name__ == "__main__":
    from trading_bot.main import main
    main()