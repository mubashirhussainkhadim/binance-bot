import sys
import os

# ── Auto-relaunch inside virtualenv if run with system python ──────────────────
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "bin", "python3")
if os.path.exists(venv_python) and sys.executable != venv_python and "VIRTUAL_ENV" not in os.environ:
    os.execv(venv_python, [venv_python] + sys.argv)

import time
from datetime import datetime, timedelta
from typing import List, Dict

from trading_bot.config import settings
from trading_bot.core.exchange import Exchange
from trading_bot.utils.database import Database
from trading_bot.ai.memory import BotMemory
from trading_bot.utils.logger import setup_logger

logger = setup_logger("SyncHistory")

def sync_trades():
    logger.info("Starting Binance trade history sync...")
    
    exchange = Exchange()
    db = Database()
    memory = BotMemory()
    
    # Calculate start time (30 days ago)
    start_date = datetime.now() - timedelta(days=30)
    start_time_ms = int(start_date.timestamp() * 1000)
    logger.info(f"Filtering trades starting from {start_date.strftime('%Y-%m-%d %H:%M:%S')} (timestamp ms: {start_time_ms})")
    
    # 1. Discover symbols
    symbols = exchange.get_trade_symbols()
    logger.info(f"Discovered {len(symbols)} potential symbols to check.")
    
    total_imported = 0
    
    # Clean all existing coin profiles
    try:
        memory.clear_all_coin_profiles()
        logger.info("Successfully cleared all existing coin profiles.")
    except Exception as e:
        logger.warning(f"Failed to clear coin profiles: {e}")
        
    for symbol in symbols:
        logger.info(f"Checking trade history for {symbol}...")
        
        try:
            if settings.MARKET_TYPE == "FUTURES":
                raw_trades = exchange.get_futures_trades(symbol, startTime=start_time_ms)
            else:
                raw_trades = exchange.get_my_trades(symbol, startTime=start_time_ms)
        except Exception as e:
            logger.warning(f"Failed to fetch trades for {symbol}: {e}")
            continue
            
        if not raw_trades:
            continue
            
        logger.info(f"Found {len(raw_trades)} fills for {symbol}.")
        
        # Group fills by orderId
        orders = {}
        for fill in raw_trades:
            oid = fill['orderId']
            if oid not in orders:
                orders[oid] = {
                    'symbol': fill['symbol'],
                    'orderId': oid,
                    'side': 'BUY' if fill.get('isBuyer', fill.get('side') == 'BUY') else 'SELL',
                    'quantity': 0.0,
                    'quote_quantity': 0.0,
                    'time': fill['time'],
                    'fills': []
                }
            
            qty = float(fill['qty'])
            price = float(fill['price'])
            orders[oid]['quantity'] += qty
            orders[oid]['quote_quantity'] += qty * price
            orders[oid]['fills'].append(fill)
            # Use the latest time for the order
            orders[oid]['time'] = max(orders[oid]['time'], fill['time'])
            
        # Sort orders by time
        sorted_orders = sorted(orders.values(), key=lambda x: x['time'])
        
        # Now try to pair BUYs and SELLs to create logical trades
        open_positions = [] # list of (quantity, price) for Spot FIFO
        
        for order in sorted_orders:
            order_pnl = 0.0
            pnl_pct = 0.0
            entry_price = order['quote_quantity'] / order['quantity'] if order['quantity'] > 0 else 0.0
            exit_price = None
            
            # --- PnL and Price calculations based on Market Type ---
            if settings.MARKET_TYPE == "FUTURES":
                # In futures, sum realizedPnl from all fills of this order
                order_pnl = sum(float(f.get('realizedPnl', 0.0)) for f in order['fills'])
                if order_pnl != 0.0:
                    exit_price = entry_price
                    # Estimate position entry price:
                    # For long close (pnl = (exit - entry) * qty): entry = exit - (pnl / qty)
                    # For short close (pnl = (entry - exit) * qty): entry = exit + (pnl / qty)
                    # Since side is BUY (closing short) or SELL (closing long), we can determine position entry price:
                    qty = order['quantity']
                    if order['side'] == 'BUY':  # Closed SHORT
                        entry_price = exit_price + (order_pnl / qty) if qty > 0 else exit_price
                    else:  # Closed LONG
                        entry_price = exit_price - (order_pnl / qty) if qty > 0 else exit_price
                        
                    est_cost = max(1.0, qty * entry_price)
                    pnl_pct = (order_pnl / est_cost) * 100
            else:
                # SPOT Mode FIFO tracking
                if order['side'] == 'BUY':
                    open_positions.append({
                        'qty': order['quantity'],
                        'price': entry_price
                    })
                else:
                    qty_to_close = order['quantity']
                    exit_price = entry_price
                    total_cost = 0.0
                    
                    while qty_to_close > 0 and open_positions:
                        pos = open_positions[0]
                        if pos['qty'] <= qty_to_close:
                            order_pnl += pos['qty'] * (exit_price - pos['price'])
                            total_cost += pos['qty'] * pos['price']
                            qty_to_close -= pos['qty']
                            open_positions.pop(0)
                        else:
                            order_pnl += qty_to_close * (exit_price - pos['price'])
                            total_cost += qty_to_close * pos['price']
                            pos['qty'] -= qty_to_close
                            qty_to_close = 0
                            
                    if total_cost > 0:
                        entry_price = total_cost / order['quantity']
                        pnl_pct = (order_pnl / total_cost) * 100
            
            # Save individual order to database as a trade record for visibility
            trade_data = {
                'symbol': order['symbol'],
                'side': order['side'],
                'quantity': order['quantity'],
                'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl': order_pnl,
                'status': 'CLOSED',
                'exchange_id': str(order['orderId']),
                'strategy': 'HISTORICAL',
                'timestamp': datetime.fromtimestamp(order['time'] / 1000).strftime('%Y-%m-%d %H:%M:%S')
            }
            
            if db.import_trade(trade_data):
                total_imported += 1
                
                # Also record in BotMemory for RAG usage
                try:
                    outcome = 'WIN' if order_pnl > 0.0 else 'LOSS' if order_pnl < 0.0 else 'NEUTRAL'
                    ctx = (f"Historical {order['side']} on {symbol}. "
                           f"Entry Price={entry_price:.6f}, Exit Price={exit_price or 0.0:.6f}, Qty={order['quantity']:.6f}. "
                           f"Outcome={outcome}, PnL=${order_pnl:.2f}. Strategy=HISTORICAL.")
                    
                    # Insert directly into trade_memory table of BotMemory
                    with memory._lock:
                        cur = memory._conn.cursor()
                        cur.execute(
                            """INSERT INTO trade_memory
                               (symbol, side, strategy, regime, entry_price, exit_price, pnl, outcome, context_text, timestamp)
                                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (symbol, order['side'], 'HISTORICAL', 'UNKNOWN', 
                             entry_price, exit_price, 
                             order_pnl, outcome, ctx, trade_data['timestamp']),
                        )
                        memory._conn.commit()
                except Exception as e:
                    logger.warning(f"Failed to record in BotMemory: {e}")
                
                # Update coin profile (only on realized closures)
                if order_pnl != 0.0 or (settings.MARKET_TYPE == "SPOT" and order['side'] == 'SELL' and total_cost > 0):
                    try:
                        memory.update_coin_profile(symbol, {
                            'pnl': order_pnl,
                            'pnl_pct': pnl_pct,
                            'strategy': 'HISTORICAL',
                            'regime': 'UNKNOWN',
                            'rsi': 50,
                            'vol_profile': 'NORMAL'
                        })
                    except Exception as e:
                        logger.warning(f"Failed to update coin profile: {e}")
                    
        # Small delay to respect rate limits if many symbols
        time.sleep(0.1)
        
    logger.info(f"Sync complete. Imported {total_imported} orders into database.")
    print(f"\n✅ Successfully imported {total_imported} historical orders from Binance.")
    print(f"✅ Updated coin profiles in bot memory.")

if __name__ == "__main__":
    sync_trades()
