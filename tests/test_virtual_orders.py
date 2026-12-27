"""
Offline tests for "virtual_orders" mode: stops, targets, entries, exits and waiting buys are kept by the
bot. Nothing may ever rest on the exchange; the bot sends MARKET orders when the price gets there.
Fake exchange, no network, no Telegram.

Run:  python tests/test_virtual_orders.py     (or: pytest tests/test_virtual_orders.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_limit_orders import COMMISSION, SYMBOL, make_engine
from test_manual_trading import Tap, trading
from test_order_buttons import find, press
from test_tg_commands import ctx, run, text_of, update
import services.tg_commands as tg


def virtual_engine():
    eng, ex, clock = make_engine()
    eng.virtual_orders = True
    eng.config = {'trend_hold_live_enabled': True}
    return eng, ex, clock


def resting(ex):
    """Orders waiting on the exchange. In virtual mode this must always be empty."""
    return [o for o in ex.orders.values() if o['status'] == 'NEW']


def market(ex, side):
    return [o for o in ex.orders.values() if o['type'] == 'MARKET' and o['side'] == side]


def open_virtual(eng, ex, target=109.0):
    """Signal at 100.05 (ask 100.1), stop 97."""
    assert eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, target, signal_type='test')
    return eng.open_positions[SYMBOL]


# ---------------------------------------------------------------- entries
def test_entry_is_a_market_buy_and_the_stop_stays_in_memory():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex)
    assert not resting(ex), "nothing may wait on the exchange"
    (buy,) = market(ex, 'BUY')
    assert abs(pos['amount'] - buy['qty'] * (1 - COMMISSION)) < 1e-9, "position holds the net of the fee"
    assert pos['oco']['kind'] == 'virtual' and abs(pos['oco']['stop'] - pos['stop_loss']) < 1e-9
    assert pos['entry_price'] == 100.1 and not eng.pending_entries


def test_entry_is_skipped_when_price_ran_away_from_the_signal():
    eng, ex, clock = virtual_engine()
    ex.set_market(101.0)                                            # ask 101.1, cap 100.05 * 1.003 = 100.35
    assert not eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, 109.0, signal_type='test')
    assert not ex.orders and SYMBOL not in eng.open_positions


# ---------------------------------------------------------------- stops / targets
def test_stop_hit_sells_at_market_within_the_fast_check():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    ex.set_market(98.0)
    eng.watch_virtual_orders()
    assert SYMBOL in eng.open_positions, "above the stop: keep holding"
    ex.set_market(96.9)
    eng.watch_virtual_orders()
    assert SYMBOL not in eng.open_positions and not resting(ex)
    (sell,) = market(ex, 'SELL')
    close = [t for t in eng.trades if t['action'] == 'close'][-1]
    assert close['reason'] == 'stop_loss' and close['exit_price'] == 96.9 and sell['qty'] > 0


def test_target_hit_sells_at_market():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    ex.set_market(109.5)
    eng.watch_virtual_orders()
    assert SYMBOL not in eng.open_positions
    assert [t for t in eng.trades if t['action'] == 'close'][-1]['reason'] == 'take_profit'


def test_trailing_raise_is_just_a_number_no_exchange_traffic():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex, target=0.0)
    n = len(ex.orders)
    pos['stop_loss'], pos['trailing_stop_active'] = 99.5, True
    ex.set_market(100.0)
    eng.manage_orders()
    assert len(ex.orders) == n and pos['oco']['stop'] == 99.5
    ex.set_market(99.4)
    eng.watch_virtual_orders()
    assert [t for t in eng.trades if t['action'] == 'close'][-1]['reason'] == 'trailing_stop'


def test_exit_signal_from_the_strategy_sells_at_market_at_once():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex)
    eng._handle_exit_signal(SYMBOL, pos, 100.0, 'stop_loss')     # e.g. the minute check saw it first
    assert SYMBOL not in eng.open_positions and not resting(ex) and not eng.pending_exits


def test_failed_market_sell_keeps_the_stop_and_retries():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    real, notes = ex.order_market_sell, []
    eng._notify = notes.append

    def down(**kw):
        raise RuntimeError('exchange down')
    ex.order_market_sell = down
    ex.set_market(96.0)
    eng.watch_virtual_orders()
    eng.watch_virtual_orders()
    pos = eng.open_positions[SYMBOL]
    assert pos['oco']['kind'] == 'virtual' and len(notes) == 1, "one alert, stop kept"
    ex.order_market_sell = real
    eng.watch_virtual_orders()
    assert SYMBOL not in eng.open_positions


def test_old_exchange_stop_is_moved_into_memory():
    eng, ex, clock = make_engine()                                 # exchange mode first
    eng.config = {'trend_hold_live_enabled': True}
    assert eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, 109.0, signal_type='test')
    for _ in range(4):
        clock.advance(61)
        eng.manage_orders()
    assert eng.open_positions[SYMBOL]['oco']['kind'] == 'oco' and resting(ex)
    eng.virtual_orders = True                                      # restart with the new setting
    eng.manage_orders()
    pos = eng.open_positions[SYMBOL]
    assert pos['oco']['kind'] == 'virtual' and not resting(ex)
    assert abs(ex.bal['ETH'] - pos['amount']) < 1e-9, "the coins are free again"


# ---------------------------------------------------------------- manual buys
def test_buy_now_is_a_market_buy_with_a_bot_stop():
    with trading() as x:
        x.eng.virtual_orders = True
        t = Tap(Tap('trd:ask:ETHUSDC:100:now').find('Yes')).text
        assert 'Bought' in t and not resting(x.ex)
        pos = x.eng.open_positions[SYMBOL]
        assert pos['oco']['kind'] == 'virtual' and pos['signal_type'] == 'manual'


def test_buy_at_a_price_waits_in_memory_then_buys_at_market():
    with trading() as x:
        x.eng.virtual_orders = True
        confirm = Tap('trd:ask:ETHUSDC:100:-1')
        assert 'Nothing is placed on Binance' in confirm.text
        done = Tap(confirm.find('Yes'))
        assert 'when the price reaches' in done.text and not x.ex.orders and len(x.eng.waiting_buys) == 1
        x.eng.watch_virtual_orders()
        assert not x.ex.orders, "price not there yet"
        x.ex.set_market(98.8)
        x.eng.watch_virtual_orders()
        pos = x.eng.open_positions[SYMBOL]
        assert not x.eng.waiting_buys and not resting(x.ex) and pos['oco']['kind'] == 'virtual'
        x.eng.sync_manual_positions(force=True)                     # not adopted a second time
        assert len([t for t in x.eng.trades if t['action'] == 'open']) == 1


def test_waiting_buy_shows_in_orders_and_can_be_cancelled():
    with trading() as x:
        x.eng.virtual_orders = True
        Tap(Tap('trd:ask:ETHUSDC:100:-1').find('Yes'))
        u = update()
        run(tg.cmd_orders(u, ctx()))
        assert 'Buys waiting for a price' in text_of(u)
        assert 'Cancelled' in press(find(u, 'BUY')).callback_query.edits[-1]
        assert not x.eng.waiting_buys
        x.ex.set_market(90.0)
        x.eng.watch_virtual_orders()
        assert not x.ex.orders and SYMBOL not in x.eng.open_positions


def test_waiting_buy_with_too_little_cash_is_dropped_with_a_message():
    with trading() as x:
        x.eng.virtual_orders = True
        Tap(Tap('trd:ask:ETHUSDC:100:-1').find('Yes'))
        x.ex.bal['USDC'] = 1.0                                     # spent elsewhere meanwhile
        x.ex.set_market(98.0)
        x.eng.watch_virtual_orders()
        assert not x.eng.waiting_buys and not x.ex.orders
        assert any('Not enough free cash' in n for n in x.notes)


def test_closing_a_position_is_one_market_sell():
    with trading() as x:
        x.eng.virtual_orders = True
        open_virtual(x.eng, x.ex)
        text = tg.do_close(SYMBOL, False)
        assert 'market sell now' in text and SYMBOL not in x.eng.open_positions and not resting(x.ex)


# ---------------------------------------------------------------- your own trades on Binance
def adopted_next_to_kept_coins():
    """1 ETH you keep (left alone) + a 0.2 ETH buy you made on Binance, adopted by the bot."""
    eng, ex, clock = virtual_engine()
    eng._notify = lambda *_: None
    ex.bal['ETH'] = 1.0
    eng._manual_baseline = None
    eng.sync_manual_positions(force=True)
    assert eng._manual_baseline[SYMBOL] == 1.0 and SYMBOL not in eng.open_positions
    ex.user_buy(0.2, 100.0)
    eng.sync_manual_positions(force=True)
    pos = eng.open_positions[SYMBOL]
    assert pos['oco']['kind'] == 'virtual' and abs(pos['amount'] - 0.2 * (1 - COMMISSION)) < 1e-9
    return eng, ex, pos


def test_selling_the_managed_coins_yourself_is_noticed_next_to_kept_coins():
    eng, ex, pos = adopted_next_to_kept_coins()
    ex.user_sell(pos['amount'])
    eng.sync_manual_positions(force=True)
    assert SYMBOL not in eng.open_positions, "the bot must notice you sold them"
    assert eng.trades[-1]['reason'] == 'manual_sell' and eng._manual_baseline[SYMBOL] == 1.0
    ex.set_market(50.0)
    eng.watch_virtual_orders()
    assert abs(ex.bal['ETH'] - 1.0) < 1e-9 and not market(ex, 'SELL'), "your kept coins are never sold"


def test_selling_part_yourself_shrinks_the_position_not_the_kept_coins():
    eng, ex, pos = adopted_next_to_kept_coins()
    ex.user_sell(0.1)
    eng.sync_manual_positions(force=True)
    pos = eng.open_positions[SYMBOL]
    assert abs(pos['amount'] - (0.2 * (1 - COMMISSION) - 0.1)) < 1e-9 and pos['oco']['kind'] == 'virtual'
    assert eng._manual_baseline[SYMBOL] == 1.0
    ex.set_market(50.0)
    eng.watch_virtual_orders()
    assert SYMBOL not in eng.open_positions and 1.0 <= ex.bal['ETH'] < 1.001, "stop sells only the managed rest (lot-size dust stays)"


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            import traceback
            print(f"FAIL  {name}: {e!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
