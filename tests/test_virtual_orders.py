"""
Offline tests for "virtual_orders" mode: stops, targets, entries, exits and waiting buys are kept by the
bot. Nothing rests on the exchange until a price is reached; then the bot trades with LIMIT orders at the
middle of the spread, moved toward the touch, and NEVER sends a market order.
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
    """Orders waiting on the exchange."""
    return [o for o in ex.orders.values() if o['status'] == 'NEW']


def market(ex):
    """Market orders. In virtual mode there must never be one."""
    return [o for o in ex.orders.values() if o['type'] == 'MARKET']


def limits(ex, side):
    return [o for o in ex.orders.values() if o['type'] == 'LIMIT' and o['side'] == side]


def settle(eng, seconds=30, every=10):
    """Let the bot's fast check run for a while."""
    for _ in range(int(seconds // every)):
        eng.order_manager._now.advance(every)
        eng.watch_virtual_orders()


def closes(eng):
    return [t for t in eng.trades if t['action'] == 'close']


def open_virtual(eng, ex, target=109.0):
    """Signal at 100.05 (book 100.0 / 100.1): a limit buy at the mid, filled when the ask comes down."""
    assert eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, target, signal_type='test')
    (buy,) = limits(ex, 'BUY')
    assert buy['price'] == 100.05 and buy['status'] == 'NEW', "starts at the middle of the spread"
    ex.set_market(99.95)                                            # ask 100.05: fills
    eng.watch_virtual_orders()
    ex.set_market(100.0)
    return eng.open_positions[SYMBOL]


# ---------------------------------------------------------------- entries
def test_entry_is_a_limit_buy_at_the_spread_and_the_stop_stays_in_memory():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex)
    assert not resting(ex) and not market(ex), "after the fill nothing waits on the exchange"
    (buy,) = limits(ex, 'BUY')
    assert abs(pos['amount'] - buy['qty'] * (1 - COMMISSION)) < 1e-9, "position holds the net of the fee"
    assert pos['oco']['kind'] == 'virtual' and abs(pos['oco']['stop'] - pos['stop_loss']) < 1e-9
    assert pos['entry_price'] == 100.05 and not eng.pending_entries


def test_entry_steps_toward_the_ask_and_gives_up_without_a_market_order():
    eng, ex, clock = virtual_engine()
    assert eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, 109.0, signal_type='test')
    ex.set_market(101.0)                                            # ran away: cap 100.05 * 1.003 = 100.35
    settle(eng, 200)
    assert eng.pending_entries, "keeps trying at the cap for 5 minutes"
    settle(eng, 120)
    assert SYMBOL not in eng.open_positions and not eng.pending_entries
    assert not resting(ex) and not market(ex)
    assert max(o['price'] for o in limits(ex, 'BUY')) <= 100.35, "never chases past the cap"


def test_entry_follows_a_rising_ask_within_the_cap_until_filled():
    eng, ex, clock = virtual_engine()
    real, runs = ex.order_limit_buy, {'n': 0}

    def runs_away(**kw):                                            # the ask ticks up just as our order arrives
        if runs['n'] < 4:
            runs['n'] += 1
            ex.set_market(round(ex.bid + 0.05, 2))
        return real(**kw)
    ex.order_limit_buy = runs_away
    assert eng.open_position(SYMBOL, 'long', 100.05, 1.0, 97.0, 109.0, signal_type='test')
    settle(eng, 290)
    pos = eng.open_positions.get(SYMBOL)
    assert pos and not market(ex), "kept following the ask instead of giving up after 3 tries"
    assert len(limits(ex, 'BUY')) > 3 and pos['entry_price'] <= 100.35, (len(limits(ex, 'BUY')), pos['entry_price'])


# ---------------------------------------------------------------- stops / targets
def test_stop_hit_sells_with_a_limit_at_the_spread_then_at_the_bid():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    ex.set_market(98.0)
    eng.watch_virtual_orders()
    assert SYMBOL in eng.open_positions and not eng.pending_exits, "above the stop: keep holding"
    ex.set_market(96.9)                                             # book 96.9 / 97.0
    eng.watch_virtual_orders()
    (first,) = limits(ex, 'SELL')
    assert first['price'] == 96.95 and SYMBOL in eng.pending_exits, "first try: the middle of the spread"
    settle(eng, 20)                                                 # re-priced at 10s, recorded at 20s
    assert SYMBOL not in eng.open_positions and not resting(ex) and not market(ex)
    close = closes(eng)[-1]
    assert close['reason'] == 'stop_loss' and close['exit_price'] == 96.9, "then at the bid, filled"


def test_stop_in_a_falling_market_follows_the_bid_never_market():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    ex.freeze_limit_sells = True                                    # nobody takes our price for now
    ex.set_market(96.9)
    eng.watch_virtual_orders()
    settle(eng, 300)                                                # way past the old 45s market fallback
    assert SYMBOL in eng.open_positions and not market(ex), "no market order, ever"
    ex.set_market(95.0)
    settle(eng, 10)
    ex.freeze_limit_sells = False
    ex.set_market(95.0)
    settle(eng, 20)
    assert SYMBOL not in eng.open_positions and not market(ex)
    assert closes(eng)[-1]['exit_price'] == 95.0, "the order moved down with the bid"


def test_target_hit_sells_with_a_limit_at_the_spread():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    ex.set_market(109.5)
    eng.watch_virtual_orders()
    (sell,) = limits(ex, 'SELL')
    assert sell['price'] == 109.55
    ex.set_market(109.6)                                            # a buyer takes it
    eng.watch_virtual_orders()
    assert SYMBOL not in eng.open_positions and not market(ex)
    close = closes(eng)[-1]
    assert close['reason'] == 'take_profit' and close['exit_price'] == 109.55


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
    settle(eng, 20)
    assert closes(eng)[-1]['reason'] == 'trailing_stop' and not market(ex)


def test_exit_signal_from_the_strategy_sells_with_limit_orders():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex)
    eng._handle_exit_signal(SYMBOL, pos, 100.0, 'stop_loss')     # e.g. the minute check saw it first
    settle(eng, 20)
    assert SYMBOL not in eng.open_positions and not resting(ex) and not eng.pending_exits and not market(ex)


def test_failed_sell_keeps_the_stop_and_retries():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex)
    real, notes = ex.order_limit_sell, []
    eng._notify = notes.append

    def down(**kw):
        raise RuntimeError('exchange down')
    ex.order_limit_sell = down
    ex.set_market(96.0)
    eng.watch_virtual_orders()
    eng.watch_virtual_orders()
    pos = eng.open_positions[SYMBOL]
    assert pos['oco']['kind'] == 'virtual' and len(notes) == 1, "one alert, stop kept"
    ex.order_limit_sell = real
    eng.watch_virtual_orders()
    settle(eng, 20)
    assert SYMBOL not in eng.open_positions and not market(ex)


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
def test_buy_now_is_a_limit_buy_at_the_spread_with_a_bot_stop():
    with trading() as x:
        x.eng.virtual_orders = True
        t = Tap(Tap('trd:ask:ETHUSDC:100:now').find('Yes')).text
        assert 'limit order' in t and 'middle of the spread' in t, t
        x.ex.set_market(99.95)                                      # the ask comes to our price
        x.eng.watch_virtual_orders()
        pos = x.eng.open_positions[SYMBOL]
        assert pos['oco']['kind'] == 'virtual' and pos['signal_type'] == 'manual'
        assert not resting(x.ex) and not market(x.ex)


def test_buy_at_a_price_waits_in_memory_then_buys_with_a_limit():
    with trading() as x:
        x.eng.virtual_orders = True
        confirm = Tap('trd:ask:ETHUSDC:100:-1')
        assert 'Nothing is placed on Binance' in confirm.text and 'limit order at the spread' in confirm.text
        done = Tap(confirm.find('Yes'))
        assert 'when the price reaches' in done.text and not x.ex.orders and len(x.eng.waiting_buys) == 1
        x.eng.watch_virtual_orders()
        assert not x.ex.orders, "price not there yet"
        x.ex.set_market(98.8)                                       # book 98.8 / 98.9
        x.eng.watch_virtual_orders()
        (buy,) = limits(x.ex, 'BUY')
        assert buy['price'] == 98.85 and not x.eng.waiting_buys
        x.ex.set_market(98.7)
        x.eng.watch_virtual_orders()
        pos = x.eng.open_positions[SYMBOL]
        assert not resting(x.ex) and pos['oco']['kind'] == 'virtual' and not market(x.ex)
        x.eng.sync_manual_positions(force=True)                     # not adopted a second time
        assert len([t for t in x.eng.trades if t['action'] == 'open']) == 1


def test_waiting_buy_that_does_not_fill_waits_for_its_price_again():
    with trading() as x:
        x.eng.virtual_orders = True
        Tap(Tap('trd:ask:ETHUSDC:100:-1').find('Yes'))
        (key,) = x.eng.waiting_buys
        x.ex.set_market(98.8)
        x.eng.watch_virtual_orders()
        x.ex.set_market(105.0)                                      # jumped away before it filled
        settle(x.eng, 320)
        assert key in x.eng.waiting_buys and not x.eng.pending_entries and not resting(x.ex)
        assert SYMBOL not in x.eng.open_positions and not market(x.ex)
        assert len([n for n in x.notes if 'did not fill' in n]) == 1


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


def test_closing_a_position_uses_limit_orders():
    with trading() as x:
        x.eng.virtual_orders = True
        open_virtual(x.eng, x.ex)
        text = tg.do_close(SYMBOL, False)
        assert 'limit order at the spread' in text
        settle(x.eng, 200)
        assert SYMBOL not in x.eng.open_positions and not resting(x.ex) and not market(x.ex)


def test_sell_half_uses_a_limit_and_keeps_the_stop_on_the_rest():
    eng, ex, clock = virtual_engine()
    pos = open_virtual(eng, ex, target=0.0)
    notes = []
    eng._notify = notes.append
    assert 'limit order' in eng.sell_part(SYMBOL, 0.5)
    settle(eng, 200)
    pos = eng.open_positions[SYMBOL]
    assert abs(pos['amount'] - (0.999 - 0.499)) < 1e-9 and pos['oco']['kind'] == 'virtual'
    assert not resting(ex) and not market(ex) and closes(eng)[-1]['reason'] == 'manual_partial'
    assert any('left' in n for n in notes)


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
    settle(eng, 30)
    assert abs(ex.bal['ETH'] - 1.0) < 1e-9 and not limits(ex, 'SELL'), "your kept coins are never sold"


def test_selling_part_yourself_shrinks_the_position_not_the_kept_coins():
    eng, ex, pos = adopted_next_to_kept_coins()
    ex.user_sell(0.1)
    eng.sync_manual_positions(force=True)
    pos = eng.open_positions[SYMBOL]
    assert abs(pos['amount'] - (0.2 * (1 - COMMISSION) - 0.1)) < 1e-9 and pos['oco']['kind'] == 'virtual'
    assert eng._manual_baseline[SYMBOL] == 1.0
    ex.set_market(50.0)
    eng.watch_virtual_orders()
    settle(eng, 30)
    assert SYMBOL not in eng.open_positions and 1.0 <= ex.bal['ETH'] < 1.001, "stop sells only the managed rest (lot-size dust stays)"


# ---------------------------------------------------------------- /limitsell = a sell price kept in memory
def limitsell(x, *args):
    u = update()
    run(tg.cmd_limitsell(u, ctx(SYMBOL, *args)))
    return text_of(u)


def test_limitsell_for_more_than_held_sells_the_whole_position_at_the_price():
    with trading() as x:
        x.eng.virtual_orders = True
        pos = open_virtual(x.eng, x.ex, target=0.0)
        held = pos['amount']                                        # 0.999: the fee was taken in ETH
        t = limitsell(x, '1', '110')                                # what was bought, not what is held
        assert 'I will sell all' in t and 'fee' in t and not resting(x.ex), t
        x.ex.set_market(109.0)
        x.eng.watch_virtual_orders()
        assert SYMBOL in x.eng.open_positions, "below the sell price: keep holding"
        x.ex.set_market(110.2)
        x.eng.watch_virtual_orders()
        settle(x.eng, 200)
        assert SYMBOL not in x.eng.open_positions and not resting(x.ex) and not market(x.ex)
        (sell,) = [o for o in limits(x.ex, 'SELL') if o['status'] == 'FILLED']
        assert sell['qty'] <= held + 1e-12, "never more than the account holds"
        close = [t for t in x.eng.trades if t['action'] == 'close'][-1]
        assert close['reason'] == 'limit_sell'


def test_limitsell_part_sells_that_amount_and_keeps_the_stop_on_the_rest():
    with trading() as x:
        x.eng.virtual_orders = True
        stop = open_virtual(x.eng, x.ex, target=0.0)['stop_loss']
        t = limitsell(x, '0.4', '110')
        assert '0.4 of your' in t, t
        u = update()
        run(tg.cmd_orders(u, ctx()))
        assert 'sell 0.4 coins @' in text_of(u)
        x.ex.set_market(110.5)
        x.eng.watch_virtual_orders()
        settle(x.eng, 200)                                          # must not sell a second time
        (sell,) = [o for o in limits(x.ex, 'SELL') if o['status'] == 'FILLED']
        assert not market(x.ex)
        pos = x.eng.open_positions[SYMBOL]
        assert abs(sell['qty'] - 0.4) < 1e-9 and abs(pos['amount'] - 0.599) < 1e-9
        assert pos['oco']['kind'] == 'virtual' and pos['stop_loss'] == stop and 'sell_target' not in pos
        assert len([n for n in x.notes if 'reached your sell price' in n]) == 1 and any('left' in n for n in x.notes)
        assert not resting(x.ex)


def test_limitsell_below_the_price_is_refused_and_cancel_works():
    with trading() as x:
        x.eng.virtual_orders = True
        open_virtual(x.eng, x.ex, target=0.0)
        assert 'not above the current price' in limitsell(x, 'all', '95')
        assert 'I will sell all' in limitsell(x, '120')            # SYMBOL PRICE = all
        assert 'cancelled' in limitsell(x, 'cancel')
        x.ex.set_market(125.0)
        x.eng.watch_virtual_orders()
        assert SYMBOL in x.eng.open_positions and not limits(x.ex, 'SELL')


def test_stop_still_wins_when_a_sell_price_is_set():
    eng, ex, clock = virtual_engine()
    open_virtual(eng, ex, target=0.0)
    eng.set_sell_target(SYMBOL, 115.0)
    ex.set_market(96.5)
    eng.watch_virtual_orders()
    settle(eng, 20)
    close = closes(eng)[-1]
    assert close['reason'] == 'stop_loss'


def test_order_quantity_is_rounded_down_never_up():
    eng, ex, clock = virtual_engine()
    ok, qty, _ = eng.validate_and_adjust_order(SYMBOL, 0.9996)      # step 0.001: 1.000 would be too many
    assert ok and qty == 0.999, qty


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
