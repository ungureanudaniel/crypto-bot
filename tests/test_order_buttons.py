"""
Offline tests for closing orders by id or by button in Telegram (services/tg_commands.py).
Fake exchange, no network, no Telegram.

Run:  python tests/test_order_buttons.py     (or: pytest tests/test_order_buttons.py)
"""
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_limit_orders import SYMBOL, Err, open_filled_position
from test_tg_commands import cb_update, ctx, env, run, text_of, update
from test_trend_hold_live import open_trend_position
import services.tg_commands as tg


def buttons(u):
    """{label: callback_data} of the last message sent."""
    markup = u.message.sent[-1][1].get('reply_markup')
    return {b.text: b.callback_data for row in markup.inline_keyboard for b in row} if markup else {}


def find(u, word):
    return next(d for label, d in buttons(u).items() if word in label)


def press(data):
    u = cb_update(data)
    run(tg.on_order_button(u, ctx()))
    return u


def user_order(x, price=90.0):
    return x.ex.order_limit_buy('ETHUSDC', 0.5, price)['orderId']


def is_open(x, oid):
    return x.ex.orders[oid]['status'] == 'NEW'


def test_orders_shows_the_id_and_a_button_for_every_order():
    with env() as x:
        pos = open_trend_position(x.eng, x.ex, x.clock)
        mine = user_order(x)
        u = update()
        run(tg.cmd_orders(u, ctx()))
        t = text_of(u)
        assert f"<code>{mine}</code>" in t and f"<code>{pos['oco']['order_id']}</code>" in t
        assert "the bot's stop" in t and 'not managed by the bot' in t
        assert find(u, 'BUY') == f"ord:pick:ETHUSDC:{mine}" and find(u, 'stop')
        assert all(len(d.encode()) <= 64 for d in buttons(u).values())             # Telegram's limit


def test_cancel_with_the_button_asks_first_then_cancels_only_that_order():
    with env() as x:
        a, b = user_order(x, 90.0), user_order(x, 91.0)
        ask = press(f"ord:pick:ETHUSDC:{a}")
        assert is_open(x, a), "nothing may happen before the confirmation"
        done = press(find(ask, 'Yes'))
        assert not is_open(x, a) and is_open(x, b)
        assert 'Cancelled' in done.callback_query.edits[-1]


def test_cancel_and_close_accept_an_id_without_the_symbol():
    with env() as x:
        for command in (tg.cmd_cancel, tg.cmd_close):
            oid = user_order(x)
            u = update()
            run(command(u, ctx(f"#{oid}")))
            assert is_open(x, oid) and 'Cancel this order?' in text_of(u)
            press(find(u, 'Yes'))
            assert not is_open(x, oid)
        u = update()
        run(tg.cmd_cancel(u, ctx('999999')))
        assert 'No open order' in text_of(u)


def test_the_same_id_on_two_coins_lets_you_choose():
    with env() as x:
        row = {'side': 'BUY', 'type': 'LIMIT', 'orderId': 7, 'origQty': '1', 'executedQty': '0', 'price': '5', 'stopPrice': '0'}
        x.ex.get_open_orders = lambda **kw: [{**row, 'symbol': 'ETHUSDC'}, {**row, 'symbol': 'BTCUSDC'}]
        u = update()
        run(tg.cmd_cancel(u, ctx('7')))
        assert len(u.message.sent) == 2 and 'ETH/USDC' in text_of(u) and 'BTC/USDC' in text_of(u)


def test_the_bots_stop_offers_to_sell_and_is_never_cancelled_directly():
    with env() as x:
        oid = open_trend_position(x.eng, x.ex, x.clock)['oco']['order_id']
        u = update()
        run(tg.cmd_close(u, ctx(str(oid))))
        assert "the bot's stop" in text_of(u) and find(u, 'Sell all (') and find(u, 'remove the stop')
        assert 'left it alone' in tg.do_cancel('ETHUSDC', oid) and is_open(x, oid)
        press(find(u, 'Sell all ('))
        assert x.eng.pending_exits[SYMBOL]['st']['urgent'] is False and not is_open(x, oid)


def test_both_legs_of_an_oco_are_recognised_as_the_bots():
    with env() as x:
        open_filled_position(x.eng, x.ex, x.clock)
        assert [tg.order_role(o)[0] for o in tg.exchange_orders()] == ['stop', 'stop']


def test_removing_the_stop_keeps_the_coins_and_the_bot_stays_away():
    with env() as x:
        x.eng._manual_baseline = {}
        oid = open_trend_position(x.eng, x.ex, x.clock)['oco']['order_id']
        press(find(press(f"ord:pick:ETHUSDC:{oid}"), 'remove the stop'))
        assert not is_open(x, oid) and SYMBOL not in x.eng.open_positions and x.ex.bal['ETH'] > 0.99
        x.eng.sync_manual_positions(force=True)
        assert SYMBOL not in x.eng.open_positions


def test_positions_have_sell_buttons_that_confirm_first():
    with env() as x:
        open_trend_position(x.eng, x.ex, x.clock)
        u = update()
        run(tg.cmd_positions(u, ctx()))
        ask = press(find(u, 'Sell ETH/USDC'))
        assert SYMBOL not in x.eng.pending_exits
        press(find(ask, 'fast'))
        assert x.eng.pending_exits[SYMBOL]['st']['urgent'] is True


def test_a_working_bot_buy_is_cancelled_through_the_engine():
    with env() as x:
        x.eng.config = {}
        assert x.eng._submit_limit_entry(SYMBOL, 100.05, 1.0, 97.0, 109.0, 'test', 1.0)
        oid = x.eng.pending_entries[SYMBOL]['order_id']
        out = tg.do_cancel('ETHUSDC', oid)
        assert 'Cancelled' in out and SYMBOL not in x.eng.pending_entries and not is_open(x, oid)
        x.clock.advance(120)
        x.eng.manage_orders()
        assert not tg.exchange_orders(), "the bot must not place the buy again"


def test_old_buttons_and_keep_do_nothing():
    with env() as x:
        oid = user_order(x)
        old = press(f"ord:cancel:ETHUSDC:{oid}:{int(time.time()) - 3600}")
        assert is_open(x, oid) and 'expired' in old.callback_query.edits[-1]
        assert 'nothing was changed' in press('ord:keep').callback_query.edits[-1] and is_open(x, oid)


def test_orders_that_filled_meanwhile_and_exchange_errors_are_reported():
    with env() as x:
        oid = user_order(x)
        ok = x.ex.cancel_order

        def broken(**kw):
            raise Err(-1001, 'Internal <error>')
        x.ex.cancel_order = broken
        out = tg.do_cancel('ETHUSDC', oid)
        assert 'did not cancel' in out and '&lt;error&gt;' in out and is_open(x, oid)
        x.ex.cancel_order = ok
        x.ex.set_market(89.0)                                                      # it fills
        assert 'no longer open' in tg.do_cancel('ETHUSDC', oid)
        x.ex.get_open_orders = lambda **kw: (_ for _ in ()).throw(RuntimeError('down'))
        u = update()
        run(tg.cmd_orders(u, ctx()))
        run(tg.cmd_cancel(u, ctx('5')))
        assert text_of(u).count('Could not read') == 2


def test_cancelall_keeps_the_bots_stops():
    with env() as x:
        stop = open_trend_position(x.eng, x.ex, x.clock)['oco']['order_id']
        a, b = user_order(x, 90.0), user_order(x, 91.0)
        u = update()
        run(tg.cmd_cancelall(u, ctx()))
        assert is_open(x, a) and 'Cancel these 2' in text_of(u)
        press(find(u, 'Yes'))
        assert not is_open(x, a) and not is_open(x, b) and is_open(x, stop)


def test_order_buttons_are_registered_behind_the_chat_guard():
    added = []
    tg.register_commands(types.SimpleNamespace(add_handler=lambda h, group=0: added.append((h, group))))
    assert added[0][1] == -1 and added[0][0].callback is tg.guard
    assert any(getattr(h, 'callback', None) is tg.on_order_button for h, _ in added)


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
