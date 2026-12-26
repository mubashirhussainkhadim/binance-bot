#!/bin/bash
# Simple run script - starts trading bot with venv
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating venv..."
source venv/bin/activate

echo "Installing dependencies..."
pip install -q -r trading_bot/requirements.txt 2>/dev/null
pip install -q -e . 2>/dev/null

echo "Starting trading bot..."
python -c "
import sys
sys.path.insert(0, '.')
from dotenv import load_dotenv
load_dotenv('trading_bot/config/.env')
from trading_bot.main import main
main()
"