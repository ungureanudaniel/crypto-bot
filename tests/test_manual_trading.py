"""
Offline tests for buying by hand from Telegram: the /trade menu, buys that wait at a price, /limitbuy,
selling half and moving the stop to the entry price. Fake exchange, no network, no Telegram.

Run:  python tests/test_manual_trading.py     (or: pytest tests/test_manual_trading.py)
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from test_limit_orders import COMMISSION, SYMBOL, Err
from test_order_buttons import buttons, find, press
from test_tg_commands import cb_update, ctx, env, run, text_of, update
import modules.trade_engine as te
import modules.trend_hold as th
import services.tg_commands as tg


class trading(env):
    def __enter__(self):
        x = super().__enter__() or self
        x.eng._manual_baseline = {}
        x.eng._current_equity = lambda: 1000.0
        tg._AWAITING_PRICE.clear(), tg._PENDING_BUYS.clear(), tg._USED_BUTTONS.clear()
        x.notes = []
        x.eng._notify = x.notes.append
        return x


class Tap:
    """Press a /trade button; keeps the edited message and its new buttons."""
    def __init__(self, data):
        u = cb_update(data)
        self.markup = None

        async def edit_text(text, **kw):
            u.callback_query.edits.append(text)
            self.markup = kw.get('reply_markup')
        u.callback_query.edit_message_text = edit_text
        run((tg.on_confirm if data.startswith('buy:') else tg.on_trade_button)(u, ctx()))
        self.text = u.callback_query.edits[-1]

    def find(self, word):
        return next(b.callback_data for row in self.markup.inline_keyboard for b in row if word in b.text)


def say(text):
    u = update()
    u.message.text = text
    run(tg.on_typed_price(u, ctx()))
    return u


def buys(x):
    return [o for o in x.ex.orders.values() if o['side'] == 'BUY']


def stops(x):
    return [o for o in x.ex.orders.values() if o['type'] == 'STOP_LOSS_LIMIT' and o['status'] == 'NEW']


def later(x, minutes=1):
    for _ in range(minutes):
        x.clock.advance(61)
        x.eng.manage_orders()


def buy(x, *args):
    u = update()
    run(tg.cmd_buy(u, ctx(*args)))
    return Tap(find(u, 'Yes')).text


def part_fill(x, oid, qty):
    """The exchange fills part of a waiting buy (fee ignored)."""
    o = x.ex.orders[oid]
    more = qty - float(o['executedQty'])
    o['executedQty'], o['cummulativeQuoteQty'] = str(qty), str(qty * o['price'])
    x.ex.bal['ETH'] += more


def test_trade_menu_buys_now_in_four_taps():
    with trading() as x:
        u = update()
        run(tg.cmd_trade(u, ctx()))
        amount = Tap(find(u, 'ETH'))
        price = Tap(amount.find('$100'))
        confirm = Tap(price.find('Now'))
        assert not buys(x), "nothing may be bought before the confirmation"
        assert 'If the stop is hit' in confirm.text and 'of your account' in confirm.text and 'Stop' in confirm.text
        Tap(confirm.find('Yes'))
        (order,) = buys(x)
        pos = x.eng.open_positions[SYMBOL]
        assert abs(order['qty'] * order['price'] - 100) < 0.2 and pos['signal_type'] == 'manual'
        (stop,) = stops(x)
        assert abs(stop['qty'] - pos['amount']) < 0.001 and abs(stop['stop'] - pos['stop_loss']) < 0.02


def test_every_menu_button_fits_telegram_and_back_works():
    with trading() as x:
        x.eng.symbols = [SYMBOL]
        for data in ('trd:coin', 'trd:usd:ETHUSDC', 'trd:price:ETHUSDC:25%'):
            t = Tap(data)
            assert all(len(b.callback_data.encode()) <= 64 for row in t.markup.inline_keyboard for b in row)
        assert 'how much' in Tap(t.find('Back')).text
        assert '$2,500' in Tap('trd:ask:ETHUSDC:25%:now').text                  # a quarter of the $10,000


def test_lower_price_waits_then_gets_its_stop_when_it_fills():
    with trading() as x:
        confirm = Tap('trd:ask:ETHUSDC:100:-1')
        assert 'Waits at' in confirm.text
        done = Tap(confirm.find('Yes'))
        assert 'Waiting to buy' in done.text and SYMBOL not in x.eng.open_positions
        later(x, 600)                                                          # hours later it still waits
        (order,) = buys(x)
        assert order['status'] == 'NEW' and abs(order['price'] - 99.0) < 0.01
        x.ex.set_market(98.8)
        later(x)
        pos = x.eng.open_positions[SYMBOL]
        assert abs(pos['amount'] - order['qty'] * (1 - COMMISSION)) < 1e-9 and not x.eng.waiting_buys
        assert len(stops(x)) == 1 and any('Bought' in n for n in x.notes)
        later(x, 5)                                                            # never adopted a second time
        assert abs(x.eng.open_positions[SYMBOL]['amount'] - pos['amount']) < 1e-9
        assert len([t for t in x.eng.trades if t['action'] == 'open']) == 1


def test_my_price_is_typed_and_bad_text_is_asked_again():
    with trading() as x:
        assert 'Send me the price' in Tap('trd:ask:ETHUSDC:100:type').text
        assert 'not a price' in text_of(say('cheap'))
        assert 'Waits at $95' in text_of(say('$95'))
        assert say('94').message.sent == [], "plain messages mean nothing outside the menu"
        Tap('trd:ask:ETHUSDC:100:type')
        assert 'typo' in text_of(say('9'))
        Tap('trd:ask:ETHUSDC:100:type')
        tg._AWAITING_PRICE[42] = tg._AWAITING_PRICE[42][:2] + (0,)
        assert say('95').message.sent == [] and not buys(x)


def test_buy_command_with_a_price_and_stop():
    with trading() as x:
        assert 'Waiting' in buy(x, 'ETH', '100', '@95', '5%')
        x.ex.set_market(94.9)
        later(x)
        assert abs(x.eng.open_positions[SYMBOL]['stop_loss'] - 95 * 0.95) < 0.01
        for bad in (('ETH', '5'), ('ETH', '99999'), ('ETH', 'nan'), ('ETH', '100', '@nan'), ('ETH', '100', '@500'),
                    ('ETH', '100', '@90', '91'), ('ETH', '100', '@')):
            u = update()
            run(tg.cmd_buy(u, ctx(*bad)))
            assert not buttons(u), bad


def test_limitbuy_places_exactly_one_order():
    with trading() as x:
        u = update()
        run(tg.cmd_limitbuy(u, ctx('ETH', '1', '99', '95', '120')))
        assert not buys(x)
        Tap(find(u, 'Yes'))
        later(x, 3)
        assert len(buys(x)) == 1 and buys(x)[0]['qty'] == 1.0
        x.ex.set_market(98.9)
        later(x, 3)
        pos = x.eng.open_positions[SYMBOL]
        assert len(buys(x)) == 1 and pos['stop_loss'] == 95 and pos['take_profit'] == 120 and pos['oco']


def test_confirming_twice_or_after_the_price_ran_away_buys_nothing_more():
    with trading() as x:
        confirm = Tap('trd:ask:ETHUSDC:100:now')
        x.ex.set_market(103.0)
        assert 'Nothing was bought' in Tap(confirm.find('Yes')).text and not buys(x)
        confirm = Tap('trd:ask:ETHUSDC:100:now')
        Tap(confirm.find('Yes')), Tap(confirm.find('Yes'))
        assert len(buys(x)) == 1
        a, b = Tap('trd:ask:ETHUSDC:50:now'), Tap('trd:ask:ETHUSDC:200:now')   # same second, own buttons
        assert a.find('Yes') != b.find('Yes')


def test_unfilled_buy_now_is_cancelled_after_three_minutes():
    with trading() as x:
        real = x.ex.order_limit_buy
        def slow(**kw):
            x.ex.set_market(100.6)                                             # the price jumps as the order arrives
            return real(**kw)
        x.ex.order_limit_buy = slow
        assert '3 minutes' in buy(x, 'ETH', '100')
        later(x, 4)
        assert buys(x)[0]['status'] == 'CANCELED' and not x.eng.waiting_buys and not x.eng.open_positions


def test_waiting_buy_is_listed_and_cancelled_from_orders():
    with trading() as x:
        buy(x, 'ETH', '100', '@95')
        oid = buys(x)[0]['orderId']
        u = update()
        run(tg.cmd_orders(u, ctx()))
        assert 'your buy' in text_of(u)
        ask = press(f'ord:pick:ETHUSDC:{oid}')
        assert 'Cancelled' in press(find(ask, 'Yes')).callback_query.edits[-1]
        assert buys(x)[0]['status'] == 'CANCELED' and not x.eng.waiting_buys
        buy(x, 'ETH', '100', '@95')
        tg.do_close_all(True)                                                  # selling everything stops buying too
        assert all(o['status'] == 'CANCELED' for o in buys(x)) and not x.eng.waiting_buys


def test_partial_fills_are_protected_and_never_counted_twice():
    with trading() as x:
        buy(x, 'ETH', '1000', '@95')
        oid = buys(x)[0]['orderId']
        part_fill(x, oid, 0.1)                                                 # $9.50: too little for a stop yet
        later(x, 4)
        assert SYMBOL not in x.eng.open_positions
        part_fill(x, oid, 4.0)
        x.eng.sync_manual_positions(force=True)                                # sync looks first: must not adopt it
        assert SYMBOL not in x.eng.open_positions
        later(x, 4)
        assert abs(x.eng.open_positions[SYMBOL]['amount'] - 4.0) < 1e-9 and stops(x)[0]['qty'] == 4.0
        part_fill(x, oid, 6.0)
        x.eng.binance_client.cancel_order(symbol='ETHUSDC', orderId=oid)
        later(x, 4)
        (stop,) = stops(x)
        assert stop['qty'] == 6.0 and abs(x.eng.open_positions[SYMBOL]['amount'] - 6.0) < 1e-9
        assert not x.eng.waiting_buys


def test_buying_more_joins_the_position_and_keeps_its_stop():
    with trading() as x:
        buy(x, 'ETH', '100', '8%')
        first = dict(x.eng.open_positions[SYMBOL])
        u = update()
        run(tg.cmd_buy(u, ctx('ETH', '100')))
        assert 'Joins your open position' in text_of(u)
        Tap(find(u, 'Yes'))
        pos = x.eng.open_positions[SYMBOL]
        (stop,) = stops(x)
        assert pos['amount'] > 1.9 * first['amount'] and pos['stop_loss'] == first['stop_loss']
        assert abs(stop['qty'] - pos['amount']) < 0.001


def test_waiting_buys_survive_a_restart():
    with trading() as x:
        buy(x, 'ETH', '100', '@95')
        path, old = os.path.join(tempfile.mkdtemp(), 'pending.json'), te.PENDING_ORDERS_FILE
        te.PENDING_ORDERS_FILE = path
        try:
            te.TradingEngine._save_pending(x.eng)
            before, x.eng.waiting_buys = x.eng.waiting_buys, {}
            x.eng._load_pending()
            assert x.eng.waiting_buys == before and json.load(open(path))['waiting_buys']
            json.dump({'entries': {}, 'exits': {}}, open(path, 'w'))            # file written by the old version
            x.eng._load_pending()
            assert x.eng.waiting_buys == {}
            x.eng.waiting_buys = before
        finally:
            te.PENDING_ORDERS_FILE = old
        x.ex.set_market(94.9)
        later(x)
        assert len(stops(x)) == 1


def test_a_refused_order_is_reported_and_forgotten():
    with trading() as x:
        def refuse(**kw):
            raise Err(-1013, 'Filter failure')
        x.ex.order_limit_buy = refuse
        assert 'Check /orders' in buy(x, 'ETH', '100') and not x.eng.waiting_buys


def test_sell_half_keeps_the_stop_on_the_rest_and_ignores_a_double_tap():
    with trading() as x:
        buy(x, 'ETH', '200')
        had = x.eng.open_positions[SYMBOL]['amount']
        half = find(press('ord:ask:ETHUSDC'), 'Sell half')
        assert 'The stop is on the rest' in press(half).callback_query.edits[-1]
        press(half)
        pos = x.eng.open_positions[SYMBOL]
        (stop,) = stops(x)
        assert abs(pos['amount'] - had / 2) < 0.002 and abs(stop['qty'] - pos['amount']) < 0.001
        assert [t['reason'] for t in x.eng.trades if t['action'] == 'close'] == ['manual_partial']


def test_sell_half_puts_the_stop_back_when_the_sale_fails():
    with trading() as x:
        buy(x, 'ETH', '200')
        had = x.eng.open_positions[SYMBOL]['amount']
        def refuse(**kw):
            raise Err(-1001, 'timeout')
        x.ex.order_market_sell = refuse
        assert 'did not confirm' in x.eng.sell_part(SYMBOL)
        assert x.eng.open_positions[SYMBOL]['amount'] == had and abs(stops(x)[0]['qty'] - had) < 0.001


def test_a_tiny_position_is_not_split():
    with trading() as x:
        buy(x, 'ETH', '10.5')
        assert 'too small' in x.eng.sell_part(SYMBOL) and len(stops(x)) == 1


def test_stop_to_entry_appears_only_in_profit():
    with trading() as x:
        buy(x, 'ETH', '100')
        assert not any('entry price' in b for b in buttons(press('ord:ask:ETHUSDC')))
        x.ex.set_market(104.0)
        press(find(press('ord:ask:ETHUSDC'), 'entry price'))
        pos = x.eng.open_positions[SYMBOL]
        assert pos['stop_loss'] > pos['entry_price'] and abs(stops(x)[0]['stop'] - pos['stop_loss']) < 0.02
        assert not any('entry price' in b for b in buttons(press('ord:ask:ETHUSDC')))


def test_a_dip_buy_is_not_sold_because_the_20_day_low_is_above_it():
    cfg = {}
    real = th.exit_level
    df = pd.DataFrame({'high': [101.0], 'low': [99.0], 'close': [100.0]})
    try:
        for level, price, expected in ((98.0, 95.5, 90.0), (94.0, 95.5, 90.0), (98.0, 110.0, 98.0)):
            th.exit_level = lambda *a, **k: level
            pos = {'entry_price': 95.0, 'stop_loss': 90.0, 'signal_type': 'manual'}
            out, _ = th.evaluate_exit(pos, price, df, cfg)
            assert not out and pos['stop_loss'] == expected, (level, price, pos['stop_loss'])
    finally:
        th.exit_level = real


def test_a_dip_bought_on_binance_keeps_its_stop_too():
    with trading() as x:
        x.ex.user_buy(1.0, 100.0)
        x.eng.sync_manual_positions(force=True)
        pos = x.eng.open_positions[SYMBOL]
        stop, real = pos['stop_loss'], th.exit_level
        df = pd.DataFrame({'high': [104.0], 'low': [99.0], 'close': [100.0]})
        try:
            for level, price, expected in ((101.0, 99.5, stop), (99.0, 99.5, stop), (103.0, 110.0, 103.0)):
                th.exit_level = lambda *a, **k: level
                out, _ = th.evaluate_exit(pos, price, df, {})
                assert pos['signal_type'] == 'manual_adopted' and not out and pos['stop_loss'] == expected
            assert th.evaluate_exit(pos, 102.0, df, {})[0], "a real stop hit must still sell"
            auto = {'entry_price': 100.0, 'stop_loss': 90.0, 'signal_type': 'trend_hold'}
            th.exit_level = lambda *a, **k: 95.0
            th.evaluate_exit(auto, 98.0, df, {})
            assert auto['stop_loss'] == 95.0, "automatic trades keep the normal rule"
        finally:
            th.exit_level = real


def test_the_old_double_buying_limitbuy_is_gone():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(here, 'services', 'telegram_bot.py'), encoding='utf-8').read()
    assert 'order_limit_buy' not in src and any('limitbuy' in names for names, _ in tg.HANDLERS)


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
