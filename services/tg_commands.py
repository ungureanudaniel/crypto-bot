"""
tg_commands.py - the Telegram command layer.

Registered BEFORE the older handlers in telegram_bot.py, so for any command defined here this
version answers and the old one is never reached; every other old command keeps working.

  Security   only your chat (TELEGRAM_CHAT_ID) can use the bot; anyone else is dropped silently.
             /sellall, /closeall and /stop ask for confirmation with buttons.
  Overview   /status  /positions  /orders  /trades  /gate  /breaker
  Control    /pause  /resume  /close SYMBOL|ID [now]  /cancel ID  /cancelall  /closeall  /sellall
             /orders and /positions carry a button per order / position, each asking to confirm.
  Help       /help (grouped) and the command menu Telegram shows next to the message box.

Everything that talks to the exchange runs in a worker thread so the bot stays responsive.
"""
import asyncio
import html
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional

from telegram import (BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, Update)
from telegram.constants import ParseMode
from telegram.ext import (ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, ContextTypes,
                          MessageHandler, TypeHandler, filters)

from config_loader import config as _cfg
from modules import trend_hold
from modules.trade_engine import trading_engine as engine

logger = logging.getLogger(__name__)

CONFIRM_TTL_SECONDS = 60
URGENT = 'emergency_sell'
NORMAL = 'manual_close'


# =====================================================================
# small helpers
# =====================================================================
def esc(x) -> str:
    return html.escape(str(x))


def price_fmt(p: Optional[float]) -> str:
    if p is None:
        return '?'
    return f"{p:,.2f}" if p >= 100 else (f"{p:,.4f}" if p >= 1 else f"{p:.6f}")


def age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 90:
        return f"{s}s"
    m = s // 60
    if m < 120:
        return f"{m}m"
    h = m / 60
    return f"{h:.1f}h" if h < 48 else f"{h / 24:.1f}d"


def split_message(text: str, limit: int = 3800) -> List[str]:
    """Telegram rejects messages over 4096 characters; split on line boundaries."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ''
    for line in text.split('\n'):
        if len(cur) + len(line) + 1 > limit and cur:
            parts.append(cur)
            cur = ''
        cur += line + '\n'
    if cur.strip():
        parts.append(cur)
    return parts


async def reply(update: Update, text: str, **kw):
    kw.setdefault('parse_mode', ParseMode.HTML)
    msg = update.effective_message
    chunks = split_message(text)
    for i, chunk in enumerate(chunks):
        await msg.reply_text(chunk, **(kw if i == len(chunks) - 1 else {'parse_mode': kw['parse_mode']}))


_price_cache = (0.0, {})


def prices() -> Dict[str, float]:
    """Current prices for all symbols, cached for 10 seconds (each call is one request per symbol)."""
    global _price_cache
    now = time.time()
    if now - _price_cache[0] < 10 and _price_cache[1]:
        return _price_cache[1]
    _price_cache = (now, engine.get_current_prices())
    return _price_cache[1]


def parse_symbol(text: str) -> Optional[str]:
    """'btc', 'BTC/USDC', 'btcusdc' -> the configured symbol, preferring ones we hold."""
    t = text.strip().upper().replace('-', '/')
    universe = list(dict.fromkeys(list(engine.open_positions) + list(engine.pending_entries) + list(engine.symbols)))
    if t in universe:
        return t
    flat = t.replace('/', '')
    for s in universe:
        if s.replace('/', '') == flat or s.split('/')[0] == flat:
            return s
    return None


def virtual() -> bool:
    """Stops, targets, buys and sells are kept by the bot (nothing waits on Binance)."""
    return bool(getattr(engine, 'virtual', False))


def exit_style(urgent: bool) -> str:
    if virtual():
        return 'limit order at the spread, moved toward the bid until sold (no market orders)'
    return 'limit at the bid, market after 45s' if urgent else 'limit orders, market fallback after 3 min'


def protection_label(pos: dict) -> str:
    p = pos.get('oco')
    if not p:
        return "⚠️ no stop"
    if p.get('kind') == 'virtual':
        tgt = f", target {price_fmt(p['target'])}" if p.get('target') else ''
        st = pos.get('sell_target')
        if st:
            part = f"{st['qty']:.6g} coins" if st.get('qty') else 'all'
            tgt += f", sell {part} @ {price_fmt(st['price'])}"
        return f"🧠 bot stop @ {price_fmt(p.get('stop'))}{tgt} (not on Binance)"
    kind = 'stop' if p.get('kind') == 'stop' else 'stop + target'
    return f"🛡️ exchange {kind} @ {price_fmt(p.get('stop'))}"


def virtual_buys() -> List[tuple]:
    """[(key, buy)] for buys the bot is waiting to make at a price."""
    return [(k, b) for k, b in list(engine.waiting_buys.items()) if b.get('virtual')]


# =====================================================================
# security
# =====================================================================
def authorized(update: Update) -> bool:
    allowed = str(_cfg.config.get('telegram_chat_id') or '').strip()
    chat = update.effective_chat
    return bool(allowed) and chat is not None and str(chat.id) == allowed


async def guard(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Runs before every handler. Anyone but the configured chat is ignored (no reply, so the bot
    does not even confirm it exists)."""
    if authorized(update):
        return
    user = update.effective_user
    logger.warning(f"🚫 Blocked unauthorized Telegram access: chat={getattr(update.effective_chat, 'id', None)} "
                   f"user={getattr(user, 'id', None)} @{getattr(user, 'username', None)}")
    raise ApplicationHandlerStop


# =====================================================================
# builders (blocking - call through asyncio.to_thread)
# =====================================================================
def build_status() -> str:
    e = engine
    state = "⏸️ PAUSED" if getattr(e, 'paused', False) else "▶️ running"
    lines = [f"🤖 <b>Bot status</b> [{esc(e.trading_mode.upper())}] {state}"]

    if e.strategy_mode == 'trend_hold':
        p = trend_hold.params(e.config)
        lines.append(f"📐 Strategy: <b>trend_hold</b> ({p['entry_days']}d breakout / {p['exit_days']}d exit)")
    else:
        lines.append(f"📐 Strategy: {esc(e.strategy_mode)}")

    g = e.gate_status()
    if g['enabled']:
        detail = ''
        if g['btc'] and g['ema']:
            detail = f" - BTC {price_fmt(g['btc'])} vs {g['days']}d EMA {price_fmt(g['ema'])} ({(g['btc'] / g['ema'] - 1) * 100:+.1f}%)"
        lines.append(f"🚦 BTC gate: {'🟢 OPEN' if g['allowed'] else '🔴 CLOSED (no new longs)'}{detail}")
    else:
        lines.append("🚦 BTC gate: off")

    equity = e._current_equity()
    peak = getattr(e, '_equity_peak', None)
    limit = float(e.config.get('max_drawdown', 0.05)) * 100
    if e.circuit_breaker_triggered:
        since = age(time.time() - e.circuit_breaker_time) if e.circuit_breaker_time else '?'
        lines.append(f"🚨 Circuit breaker: <b>TRIPPED</b> {since} ago - new entries paused")
    else:
        dd = ((peak - equity) / peak * 100) if (peak and equity is not None) else 0.0
        lines.append(f"🛡️ Circuit breaker: OK (drawdown {dd:.1f}% of {limit:.0f}% limit)")

    quotes = sorted({s.split('/')[1] for s in e.symbols if '/' in s})
    cash = max((e.get_cash_balance(q) for q in quotes), default=0.0)
    lines.append(f"💰 Equity: <b>{'$' + format(equity, ',.2f') if equity is not None else 'unavailable'}</b>"
                 f" | free cash ${cash:,.2f}")

    extra = ''
    if e.pending_entries:
        extra += f" | {len(e.pending_entries)} entry order(s) working"
    if e.pending_exits:
        extra += f" | {len(e.pending_exits)} exit(s) in progress"
    lines.append(f"📊 Positions: <b>{len(e.open_positions)}/{e.max_positions}</b>{extra}")
    manual = sum(1 for p in e.open_positions.values() if p.get('signal_type') in trend_hold.MANUAL_TYPES)
    auto_cap = int(e.config.get('auto_max_positions', 2))
    lines.append(f"🤝 Manual {manual} | automatic {len(e.open_positions) - manual}"
                 + (f"/{auto_cap} allowed" if auto_cap > 0 else '')
                 + ('' if e.config.get('auto_entries', True) else ' - automatic entries are OFF'))

    if e.order_manager:
        bare = [s for s, p in e.open_positions.items()
                if p.get('side') == 'long' and not p.get('oco') and s not in e.pending_exits]
        if bare:
            lines.append(f"⚠️ No stop on: {esc(', '.join(bare))}")
        if virtual():
            lines.append("🧠 Orders are kept by the bot: nothing waits on Binance until the price gets there, "
                         "then it trades with limit orders at the spread (never market). "
                         "Positions are unprotected while the bot is down.")
    return '\n'.join(lines)


def build_positions() -> str:
    e = engine
    if not e.open_positions and not e.pending_entries:
        return "📭 No open positions."
    px = prices()
    total = 0.0
    lines = [f"📊 <b>Open positions</b> ({len(e.open_positions)})"]
    for sym, p in sorted(e.open_positions.items()):
        price = px.get(sym) or p.get('current_price') or p['entry_price']
        entry, amt, side = p['entry_price'], p['amount'], p.get('side', 'long')
        pnl = (price - entry) * amt if side == 'long' else (entry - price) * amt
        pct = (price / entry - 1) * 100 if side == 'long' else (1 - price / entry) * 100
        total += pnl
        stop = p.get('stop_loss') or 0
        stop_txt = f"stop {price_fmt(stop)} ({(stop / price - 1) * 100:+.1f}%)" if stop else "no stop"
        held = '?'
        if p.get('entry_time'):
            try:
                held = age((datetime.now() - datetime.fromisoformat(p['entry_time'])).total_seconds())
            except ValueError:
                pass
        exiting = ' 🔚 exiting' if sym in e.pending_exits else ''
        lines.append(f"{'🟢' if pnl >= 0 else '🔴'} <b>{esc(sym)}</b> {pct:+.1f}% (${pnl:+,.2f}){exiting}\n"
                     f"   {price_fmt(entry)} → {price_fmt(price)} | {stop_txt} | held {held}\n"
                     f"   {protection_label(p)} | <i>{esc(p.get('signal_type', '?'))}</i>")
    if e.open_positions:
        lines.append(f"\nOpen P&amp;L: <b>${total:+,.2f}</b>")
    for sym, st in e.pending_entries.items():
        lines.append(f"⏳ <b>{esc(sym)}</b> entry order working: {st['qty']} @ {price_fmt(st.get('price'))}")
    return '\n'.join(lines)


ROLE_LABEL = {'stop': "🛡️ the bot's stop", 'entry': "🤖 the bot is buying", 'exit': "🤖 the bot is selling",
              'waiting': "⏳ your buy; the bot adds the stop when it fills",
              'yours': "👤 not managed by the bot"}


def _num(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def pair_of(flat: str) -> str:
    """'ETHUSDC' -> 'ETH/USDC'"""
    for s in list(engine.open_positions) + list(engine.pending_entries) + list(engine.symbols):
        if s.replace('/', '') == flat:
            return s
    for quote in ('USDC', 'USDT', 'FDUSD', 'EUR', 'BTC', 'ETH', 'BNB'):
        if flat.endswith(quote) and len(flat) > len(quote):
            return f"{flat[:-len(quote)]}/{quote}"
    return flat


def exchange_orders() -> List[dict]:
    """Every open order in the account, in one request."""
    return list(engine.binance_client.get_open_orders()) if engine.binance_client else []


def order_role(o: dict) -> tuple:
    """(role, symbol). Role: 'stop' = protects a managed position, 'entry' / 'exit' = the bot is working
    this order right now, 'yours' = anything else. Order ids are only unique per symbol on Binance."""
    symbol, oid = pair_of(o['symbol']), o['orderId']
    prot = (engine.open_positions.get(symbol) or {}).get('oco') or {}
    if prot.get('order_id') == oid:
        return 'stop', symbol
    if prot.get('order_list_id') is not None and prot['order_list_id'] == o.get('orderListId'):
        return 'stop', symbol
    if (engine.pending_entries.get(symbol) or {}).get('order_id') == oid:
        return 'entry', symbol
    if ((engine.pending_exits.get(symbol) or {}).get('st') or {}).get('order_id') == oid:
        return 'exit', symbol
    if f"{o['symbol']}:{oid}" in engine.waiting_buys:
        return 'waiting', symbol
    return 'yours', symbol


def describe_order(o: dict) -> str:
    stop, price = _num(o.get('stopPrice')), _num(o.get('price'))
    at = f"stop {price_fmt(stop)}" if stop else (f"@ {price_fmt(price)}" if price else 'at market')
    return f"{o['side']} {_num(o['origQty']):.6g} {pair_of(o['symbol'])} {at}"


def build_orders(orders: List[dict] = (), error: str = '') -> str:
    e = engine
    lines = ["🧾 <b>Orders</b>"]
    now = time.time()
    if e.pending_entries:
        lines.append("\n<b>Entries working</b> (limit buy, repriced then cancelled)")
        for sym, st in e.pending_entries.items():
            lines.append(f"• {esc(sym)} {st['qty']} @ {price_fmt(st.get('price'))} "
                         f"(step {st.get('step', 0) + 1}, {age(now - st.get('created_at', now))})")
    if e.pending_exits:
        lines.append("\n<b>Exits in progress</b> " + ("(limit sell at the spread, follows the bid until sold)"
                                                     if virtual() else "(limit sell, market fallback)"))
        for sym, ex in e.pending_exits.items():
            st = ex['st']
            lines.append(f"• {esc(sym)} {esc(ex['reason'])}{' (urgent)' if st.get('urgent') else ''} "
                         f"{age(now - st.get('created_at', now))}")
    prot = [(s, p) for s, p in e.open_positions.items() if p.get('oco')]
    if prot:
        lines.append("\n<b>Stops</b>")
        for sym, p in prot:
            o = p['oco']
            tgt = f", target {price_fmt(o['target'])}" if o.get('target') else ''
            where = ' - kept by the bot' if o.get('kind') == 'virtual' else f" (limit {price_fmt(o.get('limit'))}) - on Binance"
            lines.append(f"• {esc(sym)} stop {price_fmt(o.get('stop'))}{tgt}{where}")
    sells = [(s, p['sell_target']) for s, p in e.open_positions.items() if p.get('sell_target')]
    if sells:
        lines.append("\n<b>Sells waiting for a price</b> (kept by the bot, limit sell at the spread when the price gets there)")
        for sym, st in sells:
            part = f"{st['qty']:.6g} coins" if st.get('qty') else 'all'
            lines.append(f"• {esc(sym)} sell {part} @ {price_fmt(st['price'])} "
                         f"(cancel: /limitsell {esc(sym)} cancel)")
    vb = virtual_buys()
    if vb:
        lines.append("\n<b>Buys waiting for a price</b> (kept by the bot, limit buy at the spread when the ask gets there)")
        for _, b in vb:
            lines.append(f"• {esc(b['symbol'])} {b['qty']:.6g} @ {price_fmt(b['price'])}, stop {price_fmt(b['stop'])} "
                         f"({age(now - b.get('created_at', now))})")
    if error:
        lines.append(f"\n⚠️ Could not read exchange orders: {esc(error[:80])}")
    elif e.binance_client:
        lines.append(f"\n<b>Open on the exchange</b>: {len(orders)}")
        for o in orders:
            role, _ = order_role(o)
            done = _num(o.get('executedQty'))
            part = f", {done / _num(o['origQty']):.0%} filled" if done and _num(o['origQty']) else ''
            lines.append(f"• {esc(describe_order(o))}{part}\n   ID <code>{o['orderId']}</code> | {ROLE_LABEL[role]}")
        if orders:
            lines.append("\nTap a button below, or send <code>/cancel ID</code> (tap an ID to copy it).")
    if len(lines) == 1:
        lines.append("Nothing pending.")
    return '\n'.join(lines)


def build_trades(n: int = 10) -> str:
    from modules.portfolio import get_trade_history
    closed = [t for t in get_trade_history(1000)
              if t.get('action') == 'close' and t.get('mode', engine.trading_mode) == engine.trading_mode]
    if not closed:
        return "📭 No closed trades yet."
    last = closed[-n:][::-1]
    wins = sum(1 for t in closed if t.get('pnl', 0) > 0)
    total = sum(t.get('pnl', 0) for t in closed)
    lines = [f"📜 <b>Last {len(last)} closed trades</b>"]
    for t in last:
        when = str(t.get('timestamp', ''))[:16].replace('T', ' ')
        lines.append(f"{'🟢' if t.get('pnl', 0) >= 0 else '🔴'} {esc(t.get('symbol'))} "
                     f"{t.get('pnl_pct', 0):+.1f}% (${t.get('pnl', 0):+,.2f}) <i>{esc(t.get('reason', ''))}</i> {esc(when)}")
    lines.append(f"\nAll {len(closed)} trades: win rate {wins / len(closed) * 100:.0f}%, net <b>${total:+,.2f}</b>")
    return '\n'.join(lines)


def build_gate() -> str:
    g = engine.gate_status()
    if not g['enabled']:
        return "🚦 The BTC gate is <b>off</b> (set btc_gate_days in config.json)."
    lines = [f"🚦 <b>BTC gate</b>: {'🟢 OPEN - new longs allowed' if g['allowed'] else '🔴 CLOSED - no new longs'}"]
    if g['btc'] and g['ema']:
        lines.append(f"{esc(g['symbol'])} closed at {price_fmt(g['btc'])} vs its {g['days']}-day EMA {price_fmt(g['ema'])} "
                     f"({(g['btc'] / g['ema'] - 1) * 100:+.1f}%)")
    else:
        lines.append("BTC data unavailable or too short - the gate fails closed.")
    lines.append("Existing positions and their stops are not affected by the gate.")
    return '\n'.join(lines)


def build_breaker() -> str:
    e = engine
    equity, peak = e._current_equity(), getattr(e, '_equity_peak', None)
    limit = float(e.config.get('max_drawdown', 0.05)) * 100
    dd = ((peak - equity) / peak * 100) if (peak and equity is not None) else 0.0
    lines = ["🛡️ <b>Circuit breaker</b>"]
    if e.circuit_breaker_triggered:
        lines.append(f"🚨 <b>TRIPPED</b> {age(time.time() - e.circuit_breaker_time) if e.circuit_breaker_time else '?'} ago. "
                     f"New entries are paused; stops and exits still work.")
        lines.append(f"Resets by itself when drawdown < {limit * float(e.config.get('circuit_breaker_reset_ratio', 0.8)):.1f}% "
                     f"or after {e.config.get('circuit_breaker_cooldown_hours', 48)}h.")
        lines.append("Manual reset: /resetcircuitbreaker")
    else:
        lines.append(f"✅ OK - drawdown {dd:.1f}% from the peak (trips above {limit:.0f}%)")
    if peak:
        lines.append(f"Peak equity ${peak:,.2f}" + (f" | now ${equity:,.2f}" if equity is not None else ''))
    return '\n'.join(lines)


def do_close_all(urgent: bool) -> str:
    """Pause automatic entries, cancel working entry orders, then exit every position."""
    e = engine
    e.set_paused(True)
    cancelled = e.cancel_pending_entries()
    px = e.get_current_prices()
    reason = URGENT if urgent else NORMAL
    started, failed = [], []
    for sym, pos in list(e.open_positions.items()):
        if sym in e.pending_exits:
            continue
        try:
            price = px.get(sym) or pos.get('current_price') or pos['entry_price']
            (started if e.close_position(sym, price, reason) else failed).append(sym)
        except Exception as ex:
            failed.append(f"{sym} ({str(ex)[:30]})")
    out = ["⏸️ Trading is now <b>paused</b> (use /resume when you want new entries again)."]
    if cancelled:
        out.append(f"🧹 Cancelled {cancelled} working entry order(s).")
    if started:
        out.append(f"📤 Exiting: {esc(', '.join(started))} "
                   f"({exit_style(urgent)})")
    if failed:
        out.append(f"❌ Could not start: {esc(', '.join(failed))}")
    if not started and not failed:
        out.append("📭 No open positions.")
    return '\n'.join(out)


# =====================================================================
# orders and positions by button / by id
#   ord:list | ord:pick:SYMBOL:ID | ord:ask:SYMBOL | ord:keep              -> change nothing
#   ord:cancel:SYMBOL:ID:TIME | ord:(sell|fast|half|even|release):SYMBOL:TIME | ord:all:TIME  -> act, valid for 60s
# =====================================================================
def _button(label: str, *parts) -> List[InlineKeyboardButton]:
    return [InlineKeyboardButton(label, callback_data=':'.join(['ord', *map(str, parts)]))]


KEEP = _button("↩️ Do nothing", 'keep')
_USED_BUTTONS: set = set()


def orders_view(only: Optional[str] = None) -> tuple:
    orders, error = [], ''
    try:
        orders = [o for o in exchange_orders() if only is None or pair_of(o['symbol']) == only]
    except Exception as ex:
        error = str(ex) or type(ex).__name__
    rows = []
    for o in orders[:40]:
        role, _ = order_role(o)
        if role != 'exit':
            rows.append(_button(f"{'🛡️' if role == 'stop' else '❌'} {describe_order(o)}", 'pick', o['symbol'], o['orderId']))
    stamp = int(time.time())
    for key, b in virtual_buys():
        if only is None or b['symbol'] == only:
            flat, vid = key.split(':', 1)
            rows.append(_button(f"❌ BUY {b['qty']:.6g} {b['symbol']} @ {price_fmt(b['price'])}", 'vcancel', flat, vid, stamp))
    rows.append(_button("🔄 Refresh", 'list'))
    return build_orders(orders, error), InlineKeyboardMarkup(rows)


def positions_view() -> tuple:
    rows = [_button(f"💰 Sell {s}", 'ask', s.replace('/', '')) for s, p in sorted(engine.open_positions.items())
            if p.get('side', 'long') == 'long' and s not in engine.pending_exits]
    return build_positions(), InlineKeyboardMarkup(rows) if rows else None


def position_menu(symbol: str) -> tuple:
    pos = engine.open_positions.get(symbol)
    if not pos:
        return f"📭 No open position in <b>{esc(symbol)}</b>.", None
    if symbol in engine.pending_exits:
        return f"🔚 <b>{esc(symbol)}</b> is already being sold.", None
    flat, now = symbol.replace('/', ''), int(time.time())
    if virtual():
        rows = [_button("💰 Sell all now (limit at the spread)", 'fast', flat, now)]
    else:
        rows = [_button("💰 Sell all (limit, market after 3 min)", 'sell', flat, now),
                _button("🚨 Sell all fast (market after 45s)", 'fast', flat, now)]
    rows.append(_button("✂️ Sell half now (limit at the spread)" if virtual() else "✂️ Sell half now (market)",
                        'half', flat, now))
    if engine.order_manager and pos['stop_loss'] < engine.breakeven_price(symbol) \
            and engine.order_manager.last_price(symbol) >= engine.breakeven_price(symbol) * 1.002:
        rows.append(_button("🔒 Move the stop to my entry price", 'even', flat, now))
    rows += [_button("🔓 Keep the coins, remove the stop", 'release', flat, now), KEEP]
    return (f"<b>{esc(symbol)}</b>: {pos['amount']:.6g} coins, bought at {price_fmt(pos['entry_price'])}\n"
            f"{protection_label(pos)}\n\nWhat do you want to do?",
            InlineKeyboardMarkup(rows))


def order_menu(flat: str, oid: int) -> tuple:
    o = next((x for x in exchange_orders() if x['symbol'] == flat and x['orderId'] == oid), None)
    if o is None:
        return f"Order <code>{oid}</code> is no longer open (filled or cancelled).", None
    role, symbol = order_role(o)
    if role == 'stop':
        text, markup = position_menu(symbol)
        return f"🛡️ Order <code>{oid}</code> is the bot's stop for:\n{text}", markup
    if role == 'exit':
        return f"🤖 The bot is selling {esc(symbol)} with order <code>{oid}</code>. Let it finish.", None
    note = ''
    if role == 'yours' and o['side'] == 'SELL' and _num(o.get('stopPrice')):
        note = "\n⚠️ This is a stop. Without it these coins may be unprotected."
    return (f"❌ <b>Cancel this order?</b>\n{esc(describe_order(o))}\nID <code>{oid}</code>{note}",
            InlineKeyboardMarkup([_button("✅ Yes, cancel it", 'cancel', flat, oid, int(time.time())), KEEP]))


def do_cancel(flat: str, oid: int) -> str:
    """Cancel one order. Checked again under the engine lock: it may have filled or become the bot's stop."""
    e = engine
    with e._lock:
        o = next((x for x in exchange_orders() if x['symbol'] == flat and x['orderId'] == oid), None)
        if o is None:
            return f"Order <code>{oid}</code> is no longer open (filled or cancelled). Nothing was done."
        role, symbol = order_role(o)
        if role in ('stop', 'exit'):
            return f"Order <code>{oid}</code> now belongs to the bot, so I left it alone. Use /positions."
        if role == 'entry':
            e.pending_entries[symbol]['cancel_requested'] = True
            e.manage_orders()
            if symbol in e.pending_entries:
                return f"⏳ Asked the bot to stop buying {esc(symbol)}. Check /orders in a minute."
            if symbol in e.open_positions:
                return f"The {esc(symbol)} buy had already filled (at least partly). Those coins are now managed: /positions"
            return f"✅ Cancelled {esc(describe_order(o))} (<code>{oid}</code>)."
        try:
            call = e.order_manager._signed if e.order_manager else (lambda fn, **kw: fn(**kw))
            call(e.binance_client.cancel_order, symbol=flat, orderId=oid)
        except Exception as ex:
            if getattr(ex, 'code', None) == -2011:
                return f"Order <code>{oid}</code> had already filled or been cancelled."
            return f"❌ Binance did not cancel <code>{oid}</code>: {esc(str(ex)[:120])}"
        if role == 'waiting':
            e._manage_waiting_buys()                          # puts a stop on any part that had filled
    done = _num(o.get('executedQty'))
    return (f"✅ Cancelled {esc(describe_order(o))} (<code>{oid}</code>)."
            + (f"\n{done:.6g} had already filled and stays in your account." if done else ''))


def do_cancel_all() -> str:
    """Everything except the bot's stops and sells in progress."""
    todo = [o for o in exchange_orders() if order_role(o)[0] in ('yours', 'waiting', 'entry')]
    out = [do_cancel(o['symbol'], o['orderId']) for o in todo]
    out += [esc(engine.cancel_virtual_buy(k)) for k, _ in virtual_buys()]
    return '\n'.join(out) or "📭 No orders to cancel."


def do_close(symbol: str, urgent: bool) -> str:
    if symbol in engine.pending_entries and symbol not in engine.open_positions:
        engine.pending_entries[symbol]['cancel_requested'] = True
        engine.manage_orders()
        return f"🧹 Cancelled the working entry order for <b>{esc(symbol)}</b>."
    pos = engine.open_positions.get(symbol)
    if not pos:
        return f"📭 No open position in <b>{esc(symbol)}</b>."
    if symbol in engine.pending_exits:
        return f"🔚 <b>{esc(symbol)}</b> is already being closed."
    price = engine.get_current_prices().get(symbol) or pos.get('current_price') or pos['entry_price']
    ok = engine.close_position(symbol, price, URGENT if urgent else NORMAL)
    if not ok:
        return f"❌ Could not start closing <b>{esc(symbol)}</b> - check /orders and the logs."
    return (f"📤 Closing <b>{esc(symbol)}</b> "
            f"({exit_style(urgent)}). "
            f"You will get a message when it is done.")


async def on_order_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    _, action, *rest = q.data.split(':')
    try:
        if action == 'keep':
            await q.edit_message_text("OK, nothing was changed.")
            return
        if action in ('list', 'pick', 'ask'):                 # read-only: answer in a new message
            view = {'list': orders_view, 'ask': lambda: position_menu(pair_of(rest[0])),
                    'pick': lambda: order_menu(rest[0], int(rest[1]))}[action]
            text, markup = await asyncio.to_thread(view)
            await reply(update, text, reply_markup=markup)
            return
        if time.time() - int(rest[-1]) > CONFIRM_TTL_SECONDS:
            await q.edit_message_text(f"⌛ That button expired (over {CONFIRM_TTL_SECONDS}s). Nothing was done. Use /orders again.")
            return
        if action == 'half':                                  # a double tap must not sell half twice
            if q.data in _USED_BUTTONS:
                await reply(update, "That button was already used. See /positions.")
                return
            _USED_BUTTONS.add(q.data)
        act = {'half': lambda: esc(engine.sell_part(pair_of(rest[0]))),
               'even': lambda: esc(engine.stop_to_breakeven(pair_of(rest[0]))),
               'cancel': lambda: do_cancel(rest[0], int(rest[1])), 'all': do_cancel_all,
               'vcancel': lambda: esc(engine.cancel_virtual_buy(f"{rest[0]}:{rest[1]}")),
               'sell': lambda: do_close(pair_of(rest[0]), False), 'fast': lambda: do_close(pair_of(rest[0]), True),
               'release': lambda: esc(engine.release_position(pair_of(rest[0])))}[action]
        await q.edit_message_text("⏳ Working...")
        await q.edit_message_text(split_message(await asyncio.to_thread(act))[0], parse_mode=ParseMode.HTML)
    except Exception as ex:
        logger.error(f"❌ Order button {q.data}: {ex}")
        await reply(update, f"❌ Something went wrong: {esc(str(ex)[:120])}\nCheck /orders before trying again.")


async def by_order_id(update: Update, text: str) -> bool:
    """Handle '/close 123456' and '/cancel 123456'. False when the argument is not an order id."""
    text = text.lstrip('#')
    if not text.isdigit():
        return False
    try:
        found = [o['symbol'] for o in await asyncio.to_thread(exchange_orders) if o['orderId'] == int(text)]
        if not found:
            await reply(update, f"No open order with ID <code>{text}</code>. Send /orders to see them all.")
        for flat in found:
            menu_text, markup = await asyncio.to_thread(order_menu, flat, int(text))
            await reply(update, menu_text, reply_markup=markup)
    except Exception as ex:
        await reply(update, f"❌ Could not read the orders: {esc(str(ex)[:120])}")
    return True


# =====================================================================
# command handlers
# =====================================================================
KEYBOARD = ReplyKeyboardMarkup([["/trade", "/positions", "/orders"], ["/status", "/gate"], ["/pause", "/resume"]],
                               resize_keyboard=True)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = await asyncio.to_thread(build_status)
    await reply(update, text + "\n\nSend /help for all commands.", reply_markup=KEYBOARD)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await reply(update, await asyncio.to_thread(build_status))


async def cmd_positions(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text, markup = await asyncio.to_thread(positions_view)
    await reply(update, text, reply_markup=markup)


async def cmd_orders(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text, markup = await asyncio.to_thread(orders_view)
    await reply(update, text, reply_markup=markup)


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/cancel -> all orders with buttons; /cancel ID -> that order; /cancel ETH -> that coin's orders."""
    symbol = None
    if context.args:
        if await by_order_id(update, context.args[0]):
            return
        symbol = parse_symbol(context.args[0])
        if symbol is None:
            await reply(update, f"❓ <code>{esc(context.args[0])}</code> is not an order ID or a coin I know. Send /orders.")
            return
    text, markup = await asyncio.to_thread(orders_view, symbol)
    await reply(update, text, reply_markup=markup)


async def cmd_cancelall(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        orders = await asyncio.to_thread(exchange_orders)
    except Exception as ex:
        await reply(update, f"❌ Could not read the orders: {esc(str(ex)[:120])}")
        return
    todo = [esc(describe_order(o)) for o in orders if order_role(o)[0] in ('yours', 'waiting', 'entry')]
    todo += [f"BUY {b['qty']:.6g} {esc(b['symbol'])} @ {price_fmt(b['price'])} (kept by the bot)" for _, b in virtual_buys()]
    if not todo:
        await reply(update, "📭 No orders to cancel. (The bot's stops are not touched by this command.)")
        return
    listing = '\n'.join(f"• {t}" for t in todo)
    await reply(update, f"❌ <b>Cancel these {len(todo)} order(s)?</b>\n{listing}\nThe bot's stops on your positions stay.",
                reply_markup=InlineKeyboardMarkup([_button("✅ Yes, cancel them", 'all', int(time.time())), KEEP]))


async def cmd_trades(update: Update, context: ContextTypes.DEFAULT_TYPE):
    n = 10
    if context.args:
        try:
            n = max(1, min(30, int(context.args[0])))
        except ValueError:
            pass
    await reply(update, await asyncio.to_thread(build_trades, n))


async def cmd_gate(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await reply(update, await asyncio.to_thread(build_gate))


async def cmd_breaker(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await reply(update, await asyncio.to_thread(build_breaker))


async def cmd_pause(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await asyncio.to_thread(engine.set_paused, True)
    await reply(update, "⏸️ <b>Paused.</b> No new automatic entries. Open positions, their stops and exits keep working.\n"
                        "/resume to continue.")


async def cmd_resume(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await asyncio.to_thread(engine.set_paused, False)
    note = ''
    if engine.circuit_breaker_triggered:
        note = "\n🚨 The circuit breaker is still tripped, so entries stay blocked until it resets (/breaker)."
    await reply(update, "▶️ <b>Resumed.</b> New entries are allowed again." + note)


async def cmd_close(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        _, markup = await asyncio.to_thread(positions_view)
        await reply(update, f"Usage: <code>/close SYMBOL</code> ({exit_style(False)})\n"
                            f"or <code>/close SYMBOL now</code> ({exit_style(True)})\n"
                            "or <code>/close ID</code> for one order from /orders", reply_markup=markup)
        return
    if await by_order_id(update, context.args[0]):
        return
    symbol = parse_symbol(context.args[0])
    urgent = len(context.args) > 1 and context.args[1].lower() in ('now', 'fast', 'urgent')
    if symbol is None:
        await reply(update, f"❓ Unknown symbol <code>{esc(context.args[0])}</code>.")
        return
    await reply(update, await asyncio.to_thread(do_close, symbol, urgent))


def _confirm_keyboard(action: str, label: str) -> InlineKeyboardMarkup:
    stamp = int(time.time())
    return InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=f"{action}:yes:{stamp}"),
                                  InlineKeyboardButton("❌ Cancel", callback_data=f"{action}:no:{stamp}")]])


async def cmd_sellall(update: Update, context: ContextTypes.DEFAULT_TYPE):
    n = len(engine.open_positions)
    await reply(update, f"🚨 <b>Sell ALL {n} position(s) now?</b>\nThis pauses trading, cancels working entry orders and "
                        f"exits everything ({exit_style(True)}).",
                reply_markup=_confirm_keyboard('sellall', '🚨 Yes, sell everything'))


async def cmd_closeall(update: Update, context: ContextTypes.DEFAULT_TYPE):
    n = len(engine.open_positions)
    await reply(update, f"Close <b>all {n}</b> position(s) in an orderly way?\nPauses trading, cancels working entry orders, "
                        f"sells ({exit_style(False)}).",
                reply_markup=_confirm_keyboard('closeall', '✅ Yes, close all'))


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kept = ("⚠️ Your stops are kept by the bot, so while it is stopped <b>nothing protects your positions</b>. "
            if virtual() else "Exchange-side stop orders stay on the exchange, but nothing will manage the positions "
                              "(no ratcheting, no market fallback). ")
    await reply(update, "🛑 <b>Stop the bot process?</b>\n" + kept + "That lasts until it is started again on the server. "
                        "If you only want to stop new trades, use /pause instead.",
                reply_markup=_confirm_keyboard('stop', '🛑 Yes, stop the bot'))


async def on_confirm(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    try:
        action, answer, stamp = q.data.split(':')
        fresh = time.time() - int(stamp) <= CONFIRM_TTL_SECONDS
    except ValueError:
        return
    if answer == 'no':
        _PENDING_BUYS.pop(stamp, None)
        await q.edit_message_text("Cancelled. Nothing was done.")
        return
    if not fresh:
        await q.edit_message_text(f"⌛ That confirmation expired (over {CONFIRM_TTL_SECONDS}s). Send the command again.")
        return
    if action == 'stop':
        await q.edit_message_text("🛑 Stopping the bot process now. " + ("Your positions have NO stop until it is back."
                                  if virtual() else "(Exchange-side stops stay in place.)"))
        import services.telegram_bot as tb
        if tb.stop_event:
            tb.stop_event.set()              # the main loop exits, then stops the scheduler and shuts down cleanly
        return
    if action == 'buy':
        spec = _PENDING_BUYS.pop(stamp, None)
        if not spec:
            await q.edit_message_text("That buy request is no longer available. Send /buy again.")
            return
        await q.edit_message_text("⏳ Placing the buy order...")
        try:
            text = await asyncio.to_thread(engine.place_buy, *spec)
        except Exception as ex:
            logger.error(f"❌ Buy {spec[0]}: {ex}")
            text = f"Something went wrong: {str(ex)[:120]}. Check /orders before trying again."
        await q.edit_message_text(esc(text))
        return
    await q.edit_message_text("⏳ Working...")
    text = await asyncio.to_thread(do_close_all, action == 'sellall')
    await q.edit_message_text(text, parse_mode=ParseMode.HTML)


# =====================================================================
# help + menu + registration
# =====================================================================
# ---------------------------------------------------------------------
# manual trading: the bot guards the trades YOU make
# ---------------------------------------------------------------------
_PENDING_BUYS: Dict[str, tuple] = {}


def _parse_stop(arg: str, ref_price: float) -> float:
    """'2500' -> price; '5%' -> that far below the reference price."""
    a = arg.strip().lower().replace('stop=', '')
    return ref_price * (1 - float(a[:-1]) / 100) if a.endswith('%') else float(a)


def _money(symbol: str, text: str) -> float:
    """'100' / '$100' -> dollars; '25%' -> that share of the free cash."""
    x = text.strip().lstrip('$')
    return engine.get_cash_balance(symbol.split('/')[1]) * float(x[:-1]) / 100 if x.endswith('%') else float(x)


def _price_at(symbol: str, text: str) -> Optional[float]:
    """'now' -> None; '-0.5' -> 0.5% under the bid; '=1469' -> that price."""
    if text == 'now':
        return None
    if text.startswith('='):
        return float(text[1:].strip().lstrip('$'))
    return engine.order_manager.book(symbol)[0] * (1 + float(text) / 100)


def buy_preview(symbol: str, usd: float, price: Optional[float], stop: Optional[str] = None,
                target: Optional[float] = None) -> tuple:
    """(text, confirm buttons), or (error, None). Nothing is placed until the button is pressed."""
    if not engine.order_manager:
        return "Manual buys need live/testnet mode with limit orders enabled.", None
    stop_price = _parse_stop(stop, price or engine.order_manager.book(symbol)[1]) if stop else None
    pv = engine.buy_plan(symbol, usd, price, stop_price, target)
    if 'error' in pv:
        return f"❌ {esc(pv['error'])}", None
    stamp = int(time.time())
    while str(stamp) in _PENDING_BUYS:                        # two previews in one second must not share a button
        stamp += 1
    # "now" is re-priced when confirmed, but may not cost over 1% more than shown here
    _PENDING_BUYS[str(stamp)] = (symbol, pv['usd'], pv['price'] if pv['waiting'] else None, stop_price, target,
                                 pv['price'] * 1.01)
    equity = engine._current_equity()
    share = f", {pv['loss'] / equity * 100:.1f}% of your account" if equity else ''
    if pv['waiting'] and virtual():
        when = (f"⏳ The bot buys with a limit order at the spread when the price reaches ${price_fmt(pv['price'])} "
                f"({(pv['price'] / pv['now'] - 1) * 100:+.1f}% from now). Nothing is placed on Binance until then")
    elif pv['waiting']:
        when = (f"⏳ Waits at ${price_fmt(pv['price'])} ({(pv['price'] / pv['now'] - 1) * 100:+.1f}% from now) until it fills "
                f"or you cancel it")
    else:
        when = f"⚡ Buys now, paying at most ${price_fmt(pv['price'])}"
    target_line = f"\n🎯 Target ${price_fmt(pv['target'])}" if pv['target'] else ''
    joins = "\n➕ Joins your open position and uses its stop" if pv['joins'] else ''
    return (f"🛒 <b>Buy ~${pv['usd']:,.0f} of {esc(symbol)}?</b>\n{pv['qty']:.6g} coins\n{when}\n"
            f"🛑 Stop ${price_fmt(pv['stop'])} ({pv['stop_pct']:+.1f}%){target_line}{joins}\n"
            f"💸 If the stop is hit: about <b>-${max(0.0, pv['loss']):,.2f}</b>{share}",
            InlineKeyboardMarkup([[InlineKeyboardButton("✅ Yes, buy", callback_data=f"buy:yes:{stamp}"),
                                   InlineKeyboardButton("❌ Cancel", callback_data=f"buy:no:{stamp}")]]))


async def cmd_buy(update: Update, context: ContextTypes.DEFAULT_TYPE):
    usage = ("Usage: <code>/buy SYMBOL USD [@PRICE] [STOP]</code>\n"
             "<code>/buy ETH 100</code> - now, stop chosen for you\n"
             "<code>/buy ETH 100 @1469</code> - wait for that price\n"
             "<code>/buy ETH 100 @1469 5%</code> - with your own stop (a price or a %)\n"
             "<code>/buy ETH 25%</code> - a quarter of your free cash\nOr tap your way through /trade")
    a = ' '.join(context.args or []).replace('@ ', '@').split()
    price = next((x[1:] for x in a if x.startswith('@')), None)
    a = [x for x in a if not x.startswith('@')]
    if not 2 <= len(a) <= 3:
        await reply(update, usage)
        return
    symbol = parse_symbol(a[0])
    if symbol is None:
        await reply(update, f"❓ Unknown symbol <code>{esc(a[0])}</code>.")
        return
    try:
        text, markup = await asyncio.to_thread(lambda: buy_preview(
            symbol, _money(symbol, a[1]), None if price is None else _price_at(symbol, '=' + price),
            a[2] if len(a) > 2 else None))
    except ValueError:
        await reply(update, usage)
        return
    await reply(update, text, reply_markup=markup)


async def cmd_limitbuy(update: Update, context: ContextTypes.DEFAULT_TYPE):
    a = context.args or []
    try:
        amount, price = float(a[1]), float(a[2])
        stop, target = (a[3] if len(a) > 3 else None), (float(a[4]) if len(a) > 4 else None)
    except (IndexError, ValueError):
        await reply(update, "Usage: <code>/limitbuy SYMBOL AMOUNT PRICE [STOP] [TARGET]</code> (AMOUNT in coins)\n"
                            "In dollars: <code>/buy ETH 100 @1469</code>")
        return
    symbol = parse_symbol(a[0])
    if symbol is None:
        await reply(update, f"❓ Unknown symbol <code>{esc(a[0])}</code>.")
        return
    try:
        text, markup = await asyncio.to_thread(buy_preview, symbol, amount * price, price, stop, target)
    except ValueError:
        text, markup = "Give the stop as a price or a percentage (<code>5%</code>).", None
    await reply(update, text, reply_markup=markup)


# ---------------------------------------------------------------------
# /trade: coin -> amount -> price -> confirm. The choices so far travel inside the buttons.
#   trd:coin | trd:usd:SYMBOL | trd:price:SYMBOL:AMOUNT | trd:ask:SYMBOL:AMOUNT:(now|-0.5|-1|type)
# ---------------------------------------------------------------------
TRADE_COINS = ('ETH', 'BTC')
TRADE_AMOUNTS = ('50', '100', '200', '25%')
TYPED_PRICE_SECONDS = 300
_AWAITING_PRICE: Dict[int, tuple] = {}


def _choices(*choices) -> List[InlineKeyboardButton]:
    return [InlineKeyboardButton(label, callback_data=f"trd:{data}") for label, data in choices]


def trade_coins() -> tuple:
    if not engine.order_manager:
        return "Manual buys need live/testnet mode with limit orders enabled.", None
    coins = [s for c in TRADE_COINS for s in engine.symbols if s.split('/')[0] == c]
    if not coins:
        return "ETH and BTC are not in the coin list. Use <code>/buy SYMBOL USD</code>.", None
    now = '\n'.join(f"{esc(s)}: ${price_fmt(engine.order_manager.last_price(s))}" for s in coins)
    cash = engine.get_cash_balance(coins[0].split('/')[1])
    return (f"🛒 <b>What do you want to buy?</b>\n{now}\nFree cash: ${cash:,.2f}",
            InlineKeyboardMarkup([_choices(*[(s.split('/')[0], f"usd:{s.replace('/', '')}") for s in coins])]))


def trade_screen(step: str, *a) -> tuple:
    if step == 'coin':
        return trade_coins()
    flat, symbol = a[0], pair_of(a[0])
    if step == 'usd':
        amounts = [(x if x.endswith('%') else f"${x}", f"price:{flat}:{x}") for x in TRADE_AMOUNTS]
        return (f"🛒 <b>{esc(symbol)}</b>: how much?\n25% means a quarter of your free cash.",
                InlineKeyboardMarkup([_choices(*amounts), _choices(("‹ Back", 'coin'))]))
    amount = a[1]
    if step == 'price':
        bid, ask = engine.order_manager.book(symbol)
        rows = [_choices((f"⚡ Now (~${price_fmt(ask)})", f"ask:{flat}:{amount}:now"))]
        rows += [_choices((f"{p}% lower (${price_fmt(bid * (1 - p / 100))})", f"ask:{flat}:{amount}:-{p}"))
                 for p in (0.5, 1)]
        rows += [_choices(("✏️ My price", f"ask:{flat}:{amount}:type")), _choices(("‹ Back", f"usd:{flat}"))]
        shown = amount if amount.endswith('%') else '$' + amount
        return f"🛒 <b>{esc(symbol)}</b>, {esc(shown)}: at what price?", InlineKeyboardMarkup(rows)
    return buy_preview(symbol, _money(symbol, amount), _price_at(symbol, a[2]))


async def cmd_trade(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text, markup = await asyncio.to_thread(trade_coins)
    await reply(update, text, reply_markup=markup)


async def on_trade_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    _, step, *a = q.data.split(':')
    chat = update.effective_chat.id
    _AWAITING_PRICE.pop(chat, None)
    if step == 'ask' and a[2] == 'type':
        _AWAITING_PRICE[chat] = (a[0], a[1], time.time() + TYPED_PRICE_SECONDS)
        await q.edit_message_text(f"✏️ Send me the price for {pair_of(a[0])}, for example 1469")
        return
    try:
        text, markup = await asyncio.to_thread(trade_screen, step, *a)
    except Exception as ex:
        logger.error(f"❌ Trade menu {q.data}: {ex}")
        text, markup = f"❌ {esc(str(ex)[:120])}\nNothing was bought. Try /trade again.", None
    await q.edit_message_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)


async def on_typed_price(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """A plain message only means something right after 'My price'."""
    chat = update.effective_chat.id
    flat, amount, until = _AWAITING_PRICE.pop(chat, (None, None, 0))
    if time.time() > until:
        return
    try:
        text, markup = await asyncio.to_thread(trade_screen, 'ask', flat, amount, '=' + update.effective_message.text)
    except ValueError:
        _AWAITING_PRICE[chat] = (flat, amount, until)
        text, markup = "That is not a price. Send just a number, for example <code>1469</code>.", None
    except Exception as ex:
        text, markup = f"❌ {esc(str(ex)[:120])}\nNothing was bought. Try /trade again.", None
    await reply(update, text, reply_markup=markup)


async def cmd_holdings(update: Update, context: ContextTypes.DEFAULT_TYPE):
    def work() -> str:
        rows = engine.holdings_report()
        if not rows:
            return "💼 No holdings in the coins I watch."
        lines = ["💼 <b>Holdings</b> (coins in your list)"]
        for symbol, held, tracked, ignored, value in rows:
            base = symbol.split('/')[0]
            if tracked > 0 and held - tracked <= max(ignored, 1e-12) + held * 0.02:
                tag = f"🛡️ managed ({tracked:.6g})"
            elif tracked > 0:
                tag = f"🛡️ managed {tracked:.6g} + {held - tracked:.6g} untracked"
            else:
                tag = f"⚪ not managed - left alone. <code>/adopt {esc(base)}</code> to protect it"
            lines.append(f"• <b>{esc(base)}</b> {held:.6g} (${value:,.0f}) {tag}")
        lines.append("\nNew manual buys are adopted automatically within ~2 minutes.")
        return '\n'.join(lines)
    await reply(update, await asyncio.to_thread(work))


def _symbol_command(fn):
    """Wrap 'one SYMBOL argument -> engine call -> text reply'."""
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not context.args:
            await reply(update, f"Usage: <code>/{fn.__name__[4:]} SYMBOL</code>")
            return
        symbol = parse_symbol(context.args[0])
        if symbol is None:
            await reply(update, f"❓ Unknown symbol <code>{esc(context.args[0])}</code>.")
            return
        await reply(update, esc(await asyncio.to_thread(fn, symbol)))
    handler.__name__ = fn.__name__
    return handler


@_symbol_command
def cmd_adopt(symbol):
    return engine.adopt_now(symbol)


@_symbol_command
def cmd_ignore(symbol):
    return engine.ignore_holding(symbol)


@_symbol_command
def cmd_release(symbol):
    return engine.release_position(symbol)


async def cmd_setstop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    a = context.args
    if len(a) < 2:
        await reply(update, "Usage: <code>/setstop SYMBOL PRICE</code> or <code>/setstop SYMBOL 5%</code> "
                            "(moves the stop up or down)")
        return
    symbol = parse_symbol(a[0])

    def work() -> str:
        if symbol is None:
            return f"Unknown symbol {a[0]}."
        pos = engine.open_positions.get(symbol)
        if not pos:
            return f"No managed position in {symbol}."
        ref = engine.order_manager.last_price(symbol) if engine.order_manager else pos['entry_price']
        return engine.set_stop(symbol, _parse_stop(a[1], ref))

    try:
        await reply(update, esc(await asyncio.to_thread(work)))
    except ValueError:
        await reply(update, "Give the stop as a price (<code>2450</code>) or a percentage below the price (<code>5%</code>).")


LIMITSELL_USAGE = ("Usage: <code>/limitsell SYMBOL AMOUNT PRICE</code>, <code>/limitsell SYMBOL all PRICE</code> "
                   "or <code>/limitsell SYMBOL PRICE</code> (all), and <code>/limitsell SYMBOL cancel</code>\n"
                   "Example: <code>/limitsell BTC/USDC all 52000</code>")


async def cmd_limitsell(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Sell when the price reaches a level. In virtual mode the bot keeps it and sells with a limit order at the spread;
    otherwise a limit sell is placed on Binance (capped at the free balance)."""
    a = context.args or []
    symbol = parse_symbol(a[0]) if a else None
    if not a or symbol is None:
        await reply(update, (f"Unknown symbol {esc(a[0])}.\n" if a else '') + LIMITSELL_USAGE)
        return
    if len(a) == 2 and a[1].lower() in ('cancel', 'off', 'remove'):
        await reply(update, esc(await asyncio.to_thread(engine.cancel_sell_target, symbol)))
        return
    try:
        if len(a) == 2:
            amount, price = None, float(a[1].replace(',', ''))
        elif len(a) >= 3:
            amount = None if a[1].lower() in ('all', 'max') else float(a[1].replace(',', ''))
            price = float(a[2].replace(',', ''))
        else:
            raise ValueError
        if not price > 0 or (amount is not None and not amount > 0):
            raise ValueError
    except ValueError:
        await reply(update, LIMITSELL_USAGE)
        return

    def work() -> str:
        if virtual():
            return engine.set_sell_target(symbol, price, amount)
        qty = amount if amount is not None else (engine.open_positions.get(symbol) or {}).get('amount', 0.0)
        if not qty:
            return f"No managed position in {symbol}: give the amount to sell."
        ok, msg = engine.place_manual_limit_order(symbol=symbol, side='sell', quantity=qty, price=price)
        return (f"Limit sell placed on Binance: {symbol} at ${price:,.4f}. {msg}" if ok else f"Failed: {msg}")

    await reply(update, esc(await asyncio.to_thread(work)))


# (command, description shown in Telegram's menu)
MENU_COMMANDS = [
    ('status', 'Dashboard: mode, gate, breaker, equity'),
    ('positions', 'Open positions with stops and P&L'),
    ('orders', 'All orders with IDs and cancel buttons'),
    ('cancel', 'Cancel an order: /cancel ID'),
    ('cancelall', 'Cancel all orders except the stops'),
    ('trades', 'Recent closed trades'),
    ('gate', 'BTC trend gate'),
    ('breaker', 'Circuit breaker'),
    ('pause', 'Pause new entries'),
    ('resume', 'Resume new entries'),
    ('trade', 'Buy ETH or BTC with a few taps'),
    ('buy', 'Buy by hand: /buy ETH 100 @1469'),
    ('holdings', 'Coins in the account: managed or not'),
    ('adopt', 'Protect coins you already hold'),
    ('setstop', 'Move a stop: /setstop SYMBOL PRICE'),
    ('limitsell', 'Sell when the price reaches: /limitsell SYMBOL all PRICE'),
    ('release', 'Stop managing a position'),
    ('close', 'Close a position or order: /close SYMBOL or ID'),
    ('closeall', 'Close everything (orderly)'),
    ('sellall', 'EMERGENCY: sell everything'),
    ('help', 'All commands'),
]

HELP_TEXT = """<b>🤖 Commands</b>

<b>Overview</b>
/status - mode, strategy, BTC gate, breaker, equity
/positions - each position: P&amp;L, stop distance, where the stop is kept
/orders - every order with its ID and a button to cancel it
/trades [N] - last closed trades and win rate
/gate - BTC trend gate details
/breaker - circuit breaker details

<b>Your manual trades</b> (the bot guards them)
Buy on the exchange as usual: within ~2 min the bot adopts new coins, works out your entry, puts a stop under them and trails it up once you are in profit. Coins already in the account are left alone until you /adopt them.
/trade - buy with buttons: coin, amount, price, confirm
/buy SYMBOL USD [@PRICE] [STOP] - the same in one line (<code>/buy ETH 100 @1469</code>)
/limitbuy SYMBOL AMOUNT PRICE [STOP] [TARGET] - amount in coins
/holdings - what is managed and what is not
/adopt SYMBOL - protect coins you already hold
/setstop SYMBOL PRICE|% - move the stop (up or down)
/limitsell SYMBOL AMOUNT|all PRICE - sell when the price reaches PRICE (/limitsell SYMBOL cancel)
/release SYMBOL - stop managing it (cancels its stop so you can sell by hand)
/ignore SYMBOL - never adopt what is in the account now

<b>Control</b>
/pause - no new automatic entries (positions and stops keep working)
/resume - allow new entries again
/close SYMBOL [now] - close one position (<code>/close BTC</code>), or tap Sell in /positions
/cancel ID - cancel one order (also <code>/close ID</code>); /cancel SYMBOL lists that coin's orders
/cancelall - cancel all orders except the bot's stops (asks first)
/closeall - close everything (orderly)
/sellall - EMERGENCY: pause and sell everything fast
/resetcircuitbreaker - reset the breaker manually
/stop - stop the bot process (asks first)

<b>Manual trading</b> (older commands, unchanged)
/scan  /execute SYMBOL  /executeall
/price SYMBOL  /balance  /summary  /syncpositions

Only this chat can use the bot. Dangerous commands ask for confirmation."""


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await reply(update, HELP_TEXT, reply_markup=KEYBOARD)


def menu() -> List[BotCommand]:
    return [BotCommand(c, d[:250]) for c, d in MENU_COMMANDS]


HANDLERS = [
    (['start'], cmd_start), (['help'], cmd_help),
    (['status'], cmd_status), (['positions'], cmd_positions),
    (['orders', 'openorders', 'pendingorders'], cmd_orders),          # old names now show the full picture
    (['cancel', 'cancelorder', 'cancelsymbol'], cmd_cancel), (['cancelall'], cmd_cancelall),
    (['trades'], cmd_trades), (['gate'], cmd_gate), (['breaker'], cmd_breaker),
    (['pause'], cmd_pause), (['resume'], cmd_resume),
    (['close'], cmd_close), (['closeall'], cmd_closeall),
    (['trade'], cmd_trade), (['buy'], cmd_buy), (['limitbuy'], cmd_limitbuy),
    (['holdings'], cmd_holdings), (['adopt'], cmd_adopt), (['ignore'], cmd_ignore),
    (['release'], cmd_release), (['setstop'], cmd_setstop), (['limitsell'], cmd_limitsell),
    (['sellall'], cmd_sellall), (['stop'], cmd_stop),
]


def register_commands(application):
    """Call BEFORE adding the older handlers: the first matching handler in a group wins."""
    application.add_handler(TypeHandler(Update, guard), group=-1)     # runs first, for every update
    for names, fn in HANDLERS:
        application.add_handler(CommandHandler(names, fn))
    application.add_handler(CallbackQueryHandler(on_confirm, pattern=r'^(sellall|closeall|stop|buy):(yes|no):\d+$'))
    application.add_handler(CallbackQueryHandler(on_order_button, pattern=r'^ord:'))
    application.add_handler(CallbackQueryHandler(on_trade_button, pattern=r'^trd:'))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_typed_price))
