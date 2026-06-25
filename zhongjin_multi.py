#encoding:gbk
"""
zhongjin_multi.py - Multi-Underlying LONG & SHORT-BOX arbitrage scanner + order placer.
Exchange: SHSE & SZSE  (ETF Options)
Platform: QMT (xtquant Python API)
Account are handled by xuntou QMT, do not modify

Strategy logic:
  1. init(): query all active ETF options via get_option_list/get_option_detail_data.
  2. handlebar(): update local bid/ask snapshot from get_full_tick, run evaluation.
  3. If return > MIN_RETURN and XGBoost prob >= XGB_THRESHOLD, compute dynamic
     contract_size, then place 4 limit orders via passorder().
  4. Track open positions; exit early if risk-free rate-adjusted close > payout.
  5. Shared capital pool across all underlyings with per-position sizing.

Multi-Underlying:
  Scans 510300, 510500, 588000 simultaneously in one process.
  Uses XGBoost-score-driven dynamic sizing (mirrors Rust backtest logic).

Long-Box construction (K1 < K2, same expiry, same underlying)
  Leg 1  Buy  Call K1  @ ask  (open)
  Leg 2  Sell Call K2  @ bid  (open)
  Leg 3  Buy  Put  K2  @ ask  (open)
  Leg 4  Sell Put  K1  @ bid  (open)

Short-Box construction (K1 < K2, same expiry, same underlying)
  Leg 1  Sell Call K1  @ bid  (open)
  Leg 2  Buy  Call K2  @ ask  (open)
  Leg 3  Sell Put  K2  @ bid  (open)
  Leg 4  Buy  Put  K1  @ ask  (open)
"""
import threading
import time
import numpy as np
import datetime
import math
from datetime import timezone, timedelta

CONTRACT_MULTIPLIER    = 10000
COMMISSION_PER_LEG_CNY = 1.0
COMMISSION_PER_LEG     = COMMISSION_PER_LEG_CNY / CONTRACT_MULTIPLIER
BOX_COMMISSION         = 4 * COMMISSION_PER_LEG

EVAL_INTERVAL_S    = 1  # Not used in LIVE MODE, live mode eval every price update
MAX_STALE_SECONDS  = 4  # Max acceptable quote age in seconds
MAX_STALE_SECONDS_EXIT = 3600  # Exit guard: last known price valid for up to 1 hour
MAX_EVAL_ORDER_GAP_S  = 4.0  # Skip box if time since evaluation start exceeds this
LATENCY_WARN_MEDIAN_S = 1.0  # Log warning if rolling median passorder() exceeds this
MIN_HOLDING_TIME   = 9  # Minimum holding time in seconds
MIN_VOL            = 4.0
MAX_EXP_DATE           = 100    

INITIAL_CASH       = 50000.0
MIN_CASH_THRESHOLD = 10000.0

TARGET_UNDERLYINGS  = [
    '510300.SH', '510500.SH', '588000.SH'
]


MIN_RETURN         = 0.006  # Baseline pre-filter, XGBOOST MODEL PRE_ASSUMPTION
XGB_THRESHOLD      = 0.65  # Raw utility threshold (new profit-maximizing model)
MIN_EXIT_RETURN    = 0.001  # From best_params.json
EARLY_EXIT_ADJUSTMENT = 0.02   # From src/lib.rs
ORDER_VOLUME       = 1  # Base order volume (used as default; overridden by dynamic sizing)

# Dynamic sizing constants (mirror Rust src/lib.rs)
MAX_ORDER              = 1     # 1 = disabled (regression-safe default); set higher to enable multi-lot
SCORE_BOOST_FACTOR     = 1.0   # multiplier on (prob - threshold) to bias sizing
MAX_POSITIONS_PER_UNDERLYING = 1  # max open positions per underlying

# Account defaults (options account); overridden by QMT framework if set before init()
DEFAULT_ACCT      = '210889000248'
DEFAULT_ACCT_TYPE = 3  # QMT account type: 3 = options


def compute_dynamic_size(min_leg_vol, avail_cash, cost_per_contract, prob, threshold):
    """Port of Rust compute_dynamic_size().
    size = min(floor(min_leg_vol/2), floor(avail_cash/(2*cost)), MAX_ORDER)
    then scale by quality: linearly interpolate 1..max based on (prob - threshold).
    """
    vol_cap = int(min_leg_vol / 2.0)
    capital_cap = int(avail_cash / (2.0 * cost_per_contract)) if cost_per_contract > 0 else 1
    max_by_constraints = max(min(vol_cap, capital_cap, MAX_ORDER), 1)
    quality_frac = max(0.0, min((prob - threshold) * SCORE_BOOST_FACTOR, 1.0))
    quality_size = 1 + int((max_by_constraints - 1) * quality_frac)
    return max(quality_size, 1)


import copy
import types

A = types.SimpleNamespace()  # Global strategy state bag (shared across all underlyings)


def evaluate_boxes(ca1, cb1, pa1, pb1, ks, dte, box_commission):
    N = len(ks)
    if N < 2:
        return -1, -1, 0.0, 0.0, 0.0, -999.0, -1, -1, 0.0, 0.0, 0.0, -999.0

    ann_factor = 365.0 / max(dte, 1.0)

    # Get indices for all pairs where j > i
    i_idx, j_idx = np.triu_indices(N, k=1)

    # Extract values for all pairs
    ks_i, ks_j = ks[i_idx], ks[j_idx]
    ca1_i, cb1_j = ca1[i_idx], cb1[j_idx]
    pa1_j, pb1_i = pa1[j_idx], pb1[i_idx]

    cb1_i, ca1_j = cb1[i_idx], cb1[j_idx]
    pb1_j, pa1_i = pb1[j_idx], pa1[i_idx]

    payout = (ks_j - ks_i).astype(np.float64)

    # --- Long Box ---
    long_cost = (ca1_i - cb1_j) + (pa1_j - pb1_i) + box_commission
    valid_long = (ca1_i > 0) & (cb1_j > 0) & (pa1_j > 0) & (pb1_i > 0)
    
    safe_long_cost = np.where(long_cost > 0, long_cost, 1.0)
    long_ret = np.where((long_cost > 0) & valid_long, (payout - long_cost) / safe_long_cost, -999.0)
    long_ann = long_ret * ann_factor
    long_ann = np.where(valid_long, long_ann, -999.0)

    # --- Short Box ---
    short_gain = (cb1_i - ca1_j) + (pb1_j - pa1_i) - box_commission
    short_profit = short_gain - payout
    margin = payout * 2.0
    valid_short = (cb1_i > 0) & (ca1_j > 0) & (pb1_j > 0) & (pa1_i > 0)
    
    safe_margin = np.where(margin > 0, margin, 1.0)
    short_ret = np.where((margin > 0) & valid_short, short_profit / safe_margin, -999.0)
    short_ann = short_ret * ann_factor
    short_ann = np.where(valid_short, short_ann, -999.0)

    # Find best
    best_long_idx = np.argmax(long_ann) if np.any(valid_long) else -1
    best_short_idx = np.argmax(short_ann) if np.any(valid_short) else -1

    # Extract results
    if best_long_idx >= 0 and long_ann[best_long_idx] > -999.0:
        l_i = int(i_idx[best_long_idx])
        l_j = int(j_idx[best_long_idx])
        l_cost = float(long_cost[best_long_idx])
        l_payout = float(payout[best_long_idx])
        l_ret = float(long_ret[best_long_idx])
        l_ann = float(long_ann[best_long_idx])
    else:
        l_i, l_j, l_cost, l_payout, l_ret, l_ann = -1, -1, 0.0, 0.0, 0.0, -999.0

    if best_short_idx >= 0 and short_ann[best_short_idx] > -999.0:
        s_i = int(i_idx[best_short_idx])
        s_j = int(j_idx[best_short_idx])
        s_cost = float(short_gain[best_short_idx])
        s_payout = float(payout[best_short_idx])
        s_ret = float(short_ret[best_short_idx])
        s_ann = float(short_ann[best_short_idx])
    else:
        s_i, s_j, s_cost, s_payout, s_ret, s_ann = -1, -1, 0.0, 0.0, 0.0, -999.0

    return (l_i, l_j, l_cost, l_payout, l_ret, l_ann,
            s_i, s_j, s_cost, s_payout, s_ret, s_ann)


def get_adj_suffix(opt_code, detail):
    # 1. Check if the code itself has a letter (useful for SZSE options or long codes)
    base = opt_code.split('.')[0]
    if base and base[-1].isalpha():
        return base[-1].upper()
        
    # 2. Check the contract name in detail (ends with 'A', 'B', etc. for adjusted options)
    name = detail.get('InstrumentName', detail.get('Name', '')).strip()
    if name and name[-1].isalpha():
        return name[-1].upper()
        
    # 3. Check contract unit / multiplier (standard options are 10000)
    opt_unit = detail.get('OptUnit', detail.get('VolumeMultiple', 10000))
    if opt_unit and int(opt_unit) != 10000:
        return "A"
        
    return ""


def _build_options_map(C):
    today = datetime.datetime.now().date()
    today_str = today.strftime('%Y%m%d')
    options_map = {}
    tick_data   = {}
    ctx_list = []
    oid_to_ctx_idx = {}

    print(f"=== _build_options_map start today={today_str} ===")

    for underlying in TARGET_UNDERLYINGS:
        print(f"Processing underlying: {underlying}")

        opt_list = None
        for date_param in [today_str, underlying]:
            for opttype in ['', 'CALL', 'PUT']:
                try:
                    result = C.get_option_list(underlying, date_param, opttype, True)
                    if result and len(result) > 0:
                        opt_list = result
                        print(f"  get_option_list OK: date={date_param}, type={opttype}, count={len(result)}")
                        break
                except Exception as e:
                    pass
            if opt_list:
                break

        if not opt_list:
            try:
                result = C.get_option_list(underlying, '', '', True)
                if result and len(result) > 0:
                    opt_list = result
                    print(f"  get_option_list OK (empty date): count={len(result)}")
            except Exception as e:
                print(f"  get_option_list error (empty date): {e}")

        if not opt_list:
            print(f"  [{underlying}] NO options returned by get_option_list")
            continue

        print(f"  Got {len(opt_list)} option codes")

        for opt_code in opt_list:
            try:
                detail = C.get_option_detail_data(opt_code)
            except Exception as e:
                print(f"  [{opt_code}] get_option_detail_data error: {e}")
                continue

            if not detail:
                print(f"  [{opt_code}] empty detail")
                continue

            expire_date_str = detail.get('ExpireDate', '')
            opt_type = detail.get('optType', '')
            strike_val = detail.get('OptExercisePrice', 0)
            undl_code = detail.get('OptUndlCode', '')
            undl_mkt = detail.get('OptUndlMarket', '')

            if not expire_date_str:
                print(f"  [{opt_code}] no ExpireDate in detail, keys={list(detail.keys())[:10]}")
                continue

            try:
                expire_date = datetime.datetime.strptime(str(expire_date_str)[:8], '%Y%m%d').date()
            except Exception:
                print(f"  [{opt_code}] bad ExpireDate format: {expire_date_str}")
                continue

            dte = (expire_date - today).days
            # Filter out expired options (dte < 0) and those beyond next quarter (dte > 100)
            if dte < 0 or dte > MAX_EXP_DATE:
                continue

            if not strike_val or not opt_type:
                continue

            undl_key = undl_code + '.' + undl_mkt if undl_code and undl_mkt else underlying
            suffix = get_adj_suffix(opt_code, detail)
            undl_key_adj = f"{undl_key}_{suffix}" if suffix else undl_key

            if undl_key_adj not in options_map:
                options_map[undl_key_adj] = {}
            if expire_date not in options_map[undl_key_adj]:
                options_map[undl_key_adj][expire_date] = {}

            strike_f = float(strike_val)
            if strike_f not in options_map[undl_key_adj][expire_date]:
                options_map[undl_key_adj][expire_date][strike_f] = {}

            opt_type_upper = opt_type.upper()
            if opt_type_upper in ('C', 'CALL'):
                options_map[undl_key_adj][expire_date][strike_f]['C'] = opt_code
            elif opt_type_upper in ('P', 'PUT'):
                options_map[undl_key_adj][expire_date][strike_f]['P'] = opt_code

            if opt_code not in tick_data:
                tick_data[opt_code] = {'a1': 0.0, 'b1': 0.0, 'a1_v': 0.0, 'b1_v': 0.0, 'time': 0}

    print(f"=== options_map underlyings: {list(options_map.keys())} ===")
    for undl in sorted(options_map.keys()):
        for exp in sorted(options_map[undl].keys()):
            n_strikes = len(options_map[undl][exp])
            n_contracts = sum(len(v) for v in options_map[undl][exp].values())
            dte = (exp - today).days
            print(f"  [{undl}] DTE={dte} strikes={n_strikes} contracts={n_contracts}")

    if not options_map:
        print("No contracts found for any target underlying.")
        return []

    A.options_map  = options_map
    A.tick_data    = tick_data
    A.placed_boxes = set()
    A.data_lock    = threading.Lock()
    A.order_box_map = {}
    A.box_orders = {}
    A.positions = []
    A.open_pos_set = set()  # (ctx_idx, pos_type) for O(1) already_in lookup
    A.available_cash = INITIAL_CASH
    A.locked_margin = 0.0
    A.last_long_box = {}
    A.last_short_box = {}
    A.oid_to_ctx_idx = {}
    A.ctx_list = []
    A.positions_per_underlying = {}  # underlying -> count of open positions (for limit)

    ctx_idx = 0
    for underlying in sorted(options_map.keys()):
        # Sort expiries chronologically to get the near_level (1 to 4)
        sorted_expiries = sorted(options_map[underlying].keys())
        for near_level, expiry in enumerate(sorted_expiries, start=1):
            strikes_dict = options_map[underlying][expiry]
            sorted_strikes = sorted(strikes_dict.keys())
            call_oids = []
            put_oids = []
            strike_vals = []
            for k in sorted_strikes:
                types = strikes_dict[k]
                if 'C' in types and 'P' in types:
                    call_oids.append(types['C'])
                    put_oids.append(types['P'])
                    strike_vals.append(k)
            if len(strike_vals) >= 2:
                dte_val = max((expiry - today).days, 1)
                ctx = {
                    'underlying': underlying,
                    'expiry': expiry,
                    'dte': dte_val,
                    'strikes': strike_vals,
                    'call_oids': call_oids,
                    'put_oids': put_oids,
                    'near_level': near_level,
                }
                A.ctx_list.append(ctx)
                for c_oid in call_oids:
                    if c_oid not in A.oid_to_ctx_idx:
                        A.oid_to_ctx_idx[c_oid] = []
                    A.oid_to_ctx_idx[c_oid].append(ctx_idx)
                for p_oid in put_oids:
                    if p_oid not in A.oid_to_ctx_idx:
                        A.oid_to_ctx_idx[p_oid] = []
                    A.oid_to_ctx_idx[p_oid].append(ctx_idx)
                ctx_idx += 1

    all_syms = list(tick_data.keys())
    print(f"Loaded {len(all_syms)} contracts across {len(options_map)} underlying(s), {len(A.ctx_list)} contexts")
    return all_syms


def _update_tick_data(C, symbols):
    if not symbols:
        return
    try:
        tick = C.get_full_tick(symbols)
    except Exception as e:
        if hasattr(A, 'log_queue'):
            A.log_queue.append(f"[get_full_tick error] {e}")
        return

    if not tick:
        return

    now_ts = int(datetime.datetime.now().timestamp())

    with A.data_lock:
        for sym, data in tick.items():
            if sym in A.tick_data and data:
                ask_list = data.get('askPrice', [])
                bid_list = data.get('bidPrice', [])
                ask_vol_list = data.get('askVol', [])
                bid_vol_list = data.get('bidVol', [])
                a1 = float(ask_list[0]) if ask_list and ask_list[0] else 0.0
                b1 = float(bid_list[0]) if bid_list and bid_list[0] else 0.0
                a1_v = float(ask_vol_list[0]) if ask_vol_list and ask_vol_list[0] else 0.0
                b1_v = float(bid_vol_list[0]) if bid_vol_list and bid_vol_list[0] else 0.0
                
                if a1_v < MIN_VOL and len(ask_list) > 1 and len(ask_vol_list) > 1:
                    l2_a = ask_list[1]
                    if l2_a:
                        a1 = float(l2_a)
                    a1_v += float(ask_vol_list[1]) if ask_vol_list[1] else 0.0
                if b1_v < MIN_VOL and len(bid_list) > 1 and len(bid_vol_list) > 1:
                    l2_b = bid_list[1]
                    if l2_b:
                        b1 = float(l2_b)
                    b1_v += float(bid_vol_list[1]) if bid_vol_list[1] else 0.0
                
                A.tick_data[sym]['a1']   = a1
                A.tick_data[sym]['b1']   = b1
                A.tick_data[sym]['a1_v'] = a1_v
                A.tick_data[sym]['b1_v'] = b1_v
                A.tick_data[sym]['time'] = now_ts


def _decrement_underlying_count(underlying):
    """Decrement open position count for an underlying after position close."""
    count = A.positions_per_underlying.get(underlying, 0)
    A.positions_per_underlying[underlying] = max(count - 1, 0)


def _prune_closed_positions():
    """Remove closed/errored positions from the list to prevent unbounded growth.
    Must be called with A.data_lock held."""
    if not A.positions:
        return
    keep = [p for p in A.positions if p.get('state', 'Open') == 'Open']
    removed = len(A.positions) - len(keep)
    if removed > 0:
        A.positions = keep
        ts_str = datetime.datetime.now().strftime('%H:%M:%S')
        A.log_queue.append(f"[{ts_str}] Pruned {removed} closed/errored positions, {len(keep)} remaining")


def _check_exits(snapshot, now_ts, C):
    with A.data_lock:
        for pi, pos in enumerate(A.positions):
            if pos.get('state', 'Open') != 'Open':
                continue
            if 'entry_time' in pos and (now_ts - pos['entry_time']) < MIN_HOLDING_TIME:
                continue
            ctx = A.ctx_list[pos['ctx_idx']]
            si = pos['strike_i']
            sj = pos['strike_j']
            contract_size = pos.get('contract_size', 1)
            c_lo = snapshot.get(ctx['call_oids'][si])
            c_hi = snapshot.get(ctx['call_oids'][sj])
            p_hi = snapshot.get(ctx['put_oids'][sj])
            p_lo = snapshot.get(ctx['put_oids'][si])
            quotes = [c_lo, c_hi, p_hi, p_lo]
            if not all(q is not None and (now_ts - q['time']) <= MAX_STALE_SECONDS_EXIT for q in quotes):
                continue
            c_lo, c_hi, p_hi, p_lo = quotes
            
            # Maturity Exit logic
            if ctx['dte'] == 0:
                pnl = 0.0
                if pos['pos_type'] == 'LongBox':
                    pnl = (pos['payout'] - pos['entry_cost'] - BOX_COMMISSION) * CONTRACT_MULTIPLIER * contract_size
                    A.sim_cash += (pos['payout'] - BOX_COMMISSION) * CONTRACT_MULTIPLIER * contract_size
                elif pos['pos_type'] == 'ShortBox':
                    pnl = (pos['entry_cost'] - pos['payout'] - BOX_COMMISSION) * CONTRACT_MULTIPLIER * contract_size
                    A.sim_cash += pos['margin_rmb'] - (pos['payout'] + BOX_COMMISSION) * CONTRACT_MULTIPLIER * contract_size
                
                pos['state'] = 'Closing'
                box_type = "LONG" if pos['pos_type'] == 'LongBox' else "SHORT"
                pos_key = (pos['ctx_idx'], pos['pos_type'])
                A.open_pos_set.discard(pos_key)
                _decrement_underlying_count(ctx['underlying'])
                box_key = (ctx['underlying'], ctx['expiry'], ctx['strikes'][si], ctx['strikes'][sj], box_type)
                if box_key in A.placed_boxes:
                    A.placed_boxes.remove(box_key)
                ts_str = datetime.datetime.now().strftime('%H:%M:%S')
                A.log_queue.append(f"[{ts_str}] *** MATURITY EXIT {pos['pos_type']} [{ctx['underlying']}] K{ctx['strikes'][si]:.2f}/{ctx['strikes'][sj]:.2f} "
                      f"size={contract_size} payout={pos['payout']:.4f} PnL={pnl:+.2f} RMB SimCash={A.sim_cash:.0f}")
                
                # Send closing orders for maturity if desired, or let it expire.
                remark = f"zj_exit_{now_ts}_{box_type}_{ctx['underlying']}_{ctx['strikes'][si]}_{ctx['strikes'][sj]}"
                if box_type == "LONG":
                    legs_to_close = [
                        (ctx['call_oids'][si], 51, c_lo['b1']),
                        (ctx['call_oids'][sj], 53, c_hi['a1']),
                        (ctx['put_oids'][sj], 51, p_hi['b1']),
                        (ctx['put_oids'][si], 53, p_lo['a1']),
                    ]
                else:
                    legs_to_close = [
                        (ctx['call_oids'][si], 53, c_lo['a1']),
                        (ctx['call_oids'][sj], 51, c_hi['b1']),
                        (ctx['put_oids'][sj], 53, p_hi['a1']),
                        (ctx['put_oids'][si], 51, p_lo['b1']),
                    ]
                for sym, op_type, price in legs_to_close:
                    try:
                        t0 = time.perf_counter()
                        passorder(op_type, 1101, A.acct, sym, 14, round(price, 4), contract_size, remark, 2, '', C)
                        dt = time.perf_counter() - t0
                        _append_latency(dt)
                    except Exception as e:
                        pass
                continue
    
            if pos['pos_type'] == 'LongBox':
                if c_lo['b1'] > 0 and c_hi['a1'] > 0 and p_hi['b1'] > 0 and p_lo['a1'] > 0:
                    close_value = (c_lo['b1'] - c_hi['a1']) + (p_hi['b1'] - p_lo['a1'])
                    close_net = close_value - BOX_COMMISSION
                    exit_threshold = MIN_EXIT_RETURN
                    if ctx['dte'] <= 4:
                        exit_threshold += EARLY_EXIT_ADJUSTMENT
                    if close_net * (1.0 + exit_threshold) > pos['payout']:
                        pnl = (close_net - pos['entry_cost']) * CONTRACT_MULTIPLIER * contract_size
                        A.sim_cash += close_net * CONTRACT_MULTIPLIER * contract_size
                        pos['state'] = 'Closing'
                        A.open_pos_set.discard((pos['ctx_idx'], 'LongBox'))
                        _decrement_underlying_count(ctx['underlying'])
                        box_key = (ctx['underlying'], ctx['expiry'], ctx['strikes'][si], ctx['strikes'][sj], "LONG")
                        if box_key in A.placed_boxes:
                            A.placed_boxes.remove(box_key)
    
                        ts_str = datetime.datetime.now().strftime('%H:%M:%S')
                        A.log_queue.append(f"[{ts_str}] *** EXIT LongBox [{ctx['underlying']}] K{ctx['strikes'][si]:.2f}/{ctx['strikes'][sj]:.2f} "
                              f"size={contract_size} close_net={close_net:.4f} payout={pos['payout']:.4f} PnL={pnl:+.2f} RMB SimCash={A.sim_cash:.0f}")
                              
                        remark = f"zj_exit_{now_ts}_LONG_{ctx['underlying']}_{ctx['strikes'][si]}_{ctx['strikes'][sj]}"
                        legs_to_close = [
                            (ctx['call_oids'][si], 51, c_lo['b1']),
                            (ctx['call_oids'][sj], 53, c_hi['a1']),
                            (ctx['put_oids'][sj], 51, p_hi['b1']),
                            (ctx['put_oids'][si], 53, p_lo['a1']),
                        ]
                        for sym, op_type, price in legs_to_close:
                            try:
                                t0 = time.perf_counter()
                                passorder(op_type, 1101, A.acct, sym, 14, round(price, 4), contract_size, remark, 2, '', C)
                                dt = time.perf_counter() - t0
                                _append_latency(dt)
                                if dt > LATENCY_WARN_MEDIAN_S:
                                    if hasattr(A, 'log_queue'):
                                        A.log_queue.append(f"[LATENCY] Exit leg {sym} took {dt*1000:.0f}ms")
                            except Exception as e:
                                if hasattr(A, 'log_queue'):
                                    A.log_queue.append(f"[passorder exit error] {sym} {e}")
                                        
            elif pos['pos_type'] == 'ShortBox':
                if c_lo['a1'] > 0 and c_hi['b1'] > 0 and p_hi['a1'] > 0 and p_lo['b1'] > 0:
                    buy_back = (c_lo['a1'] - c_hi['b1']) + (p_hi['a1'] - p_lo['b1']) + BOX_COMMISSION
                    exit_threshold = MIN_EXIT_RETURN
                    if ctx['dte'] <= 4:
                        exit_threshold = max(exit_threshold - EARLY_EXIT_ADJUSTMENT, 0.0)
                    if buy_back > 0 and buy_back * (1.0 + exit_threshold) < pos['payout']:
                        pnl = (pos['entry_cost'] - buy_back) * CONTRACT_MULTIPLIER * contract_size
                        A.sim_cash += pos['margin_rmb'] - buy_back * CONTRACT_MULTIPLIER * contract_size
                        pos['state'] = 'Closing'
                        A.open_pos_set.discard((pos['ctx_idx'], 'ShortBox'))
                        _decrement_underlying_count(ctx['underlying'])
                        box_key = (ctx['underlying'], ctx['expiry'], ctx['strikes'][si], ctx['strikes'][sj], "SHORT")
                        if box_key in A.placed_boxes:
                            A.placed_boxes.remove(box_key)
    
                        ts_str = datetime.datetime.now().strftime('%H:%M:%S')
                        A.log_queue.append(f"[{ts_str}] *** EXIT ShortBox [{ctx['underlying']}] K{ctx['strikes'][si]:.2f}/{ctx['strikes'][sj]:.2f} "
                              f"size={contract_size} buy_back={buy_back:.4f} payout={pos['payout']:.4f} PnL={pnl:+.2f} RMB SimCash={A.sim_cash:.0f}")
    
                        remark = f"zj_exit_{now_ts}_SHORT_{ctx['underlying']}_{ctx['strikes'][si]}_{ctx['strikes'][sj]}"
                        legs_to_close = [
                            (ctx['call_oids'][si], 53, c_lo['a1']),
                            (ctx['call_oids'][sj], 51, c_hi['b1']),
                            (ctx['put_oids'][sj], 53, p_hi['a1']),
                            (ctx['put_oids'][si], 51, p_lo['b1']),
                        ]
                        for sym, op_type, price in legs_to_close:
                            try:
                                t0 = time.perf_counter()
                                passorder(op_type, 1101, A.acct, sym, 14, round(price, 4), contract_size, remark, 2, '', C)
                                dt = time.perf_counter() - t0
                                _append_latency(dt)
                                if dt > LATENCY_WARN_MEDIAN_S:
                                    if hasattr(A, 'log_queue'):
                                        A.log_queue.append(f"[LATENCY] Exit leg {sym} took {dt*1000:.0f}ms")
                            except Exception as e:
                                if hasattr(A, 'log_queue'):
                                    A.log_queue.append(f"[passorder exit error] {sym} {e}")


def _append_latency(dt):
    """Record a passorder() round-trip sample; keep rolling window of 200."""
    if hasattr(A, 'latency_samples'):
        A.latency_samples.append(dt)
        if len(A.latency_samples) > 200:
            A.latency_samples = A.latency_samples[-100:]


def _place_box_orders(C, ctx, orig_i, orig_j, prices, cost_or_credit, payout, ret, ann, now, is_long=True, eval_start=0.0, contract_size=1):
    if getattr(A, 'stop_arbitrage', False):
        return

    if eval_start > 0:
        eval_gap = time.perf_counter() - eval_start
        if eval_gap > MAX_EVAL_ORDER_GAP_S:
            if hasattr(A, 'log_queue'):
                A.log_queue.append(f"[STALE EVAL] {eval_gap*1000:.0f}ms since evaluation start -- skipping box")
            return

    underlying = ctx['underlying']
    expiry = ctx['expiry']
    
    k1 = ctx['strikes'][orig_i]
    k2 = ctx['strikes'][orig_j]
    box_type = "LONG" if is_long else "SHORT"
    box_key = (underlying, expiry, k1, k2, box_type)

    with A.data_lock:
        if box_key in A.placed_boxes:
            return
        A.placed_boxes.add(box_key)

    c1_sym = ctx['call_oids'][orig_i]
    c2_sym = ctx['call_oids'][orig_j]
    p1_sym = ctx['put_oids'][orig_i]
    p2_sym = ctx['put_oids'][orig_j]

    if is_long:
        c1_ask = prices['c1_ask']
        c2_bid = prices['c2_bid']
        p2_ask = prices['p2_ask']
        p1_bid = prices['p1_bid']

        legs = [
            (c1_sym, 50, c1_ask),
            (c2_sym, 52, c2_bid),
            (p2_sym, 50, p2_ask),
            (p1_sym, 52, p1_bid),
        ]
        log_legs = f"BuyC({c1_sym})@{round(c1_ask, 4)} | SellC({c2_sym})@{round(c2_bid, 4)} | BuyP({p2_sym})@{round(p2_ask, 4)} | SellP({p1_sym})@{round(p1_bid, 4)}"
    else:
        c1_bid = prices['c1_bid']
        c2_ask = prices['c2_ask']
        p2_bid = prices['p2_bid']
        p1_ask = prices['p1_ask']

        legs = [
            (c1_sym, 52, c1_bid),
            (c2_sym, 50, c2_ask),
            (p2_sym, 52, p2_bid),
            (p1_sym, 50, p1_ask),
        ]
        log_legs = f"SellC({c1_sym})@{round(c1_bid, 4)} | BuyC({c2_sym})@{round(c2_ask, 4)} | SellP({p2_sym})@{round(p2_bid, 4)} | BuyP({p1_sym})@{round(p1_ask, 4)}"

    remark = f"zj_open_{int(now.timestamp())}_{box_type}_{underlying}_{k1}_{k2}"
    
    order_ids = []
    placed_legs = []  # Track successfully placed legs for rollback on partial failure
    any_leg_failed = False
    for leg_idx, (sym, op_type, price) in enumerate(legs):
        try:
            t0 = time.perf_counter()
            passorder(op_type, 1101, A.acct, sym, 14, round(price, 4), contract_size, remark, 2, '', C)
            dt = time.perf_counter() - t0
            _append_latency(dt)
            if dt > LATENCY_WARN_MEDIAN_S:
                if hasattr(A, 'log_queue'):
                    A.log_queue.append(f"[LATENCY] Leg{leg_idx} {sym} passorder took {dt*1000:.0f}ms")
            order_ids.append(sym)
            placed_legs.append((leg_idx, sym, op_type, price))
        except Exception as e:
            any_leg_failed = True
            if hasattr(A, 'log_queue'):
                A.log_queue.append(f"[passorder error] Leg{leg_idx} {sym} {e}")

    # Rollback: if any leg failed, close already-placed legs to avoid naked exposure
    if any_leg_failed and placed_legs:
        ts_str_r = now.strftime('%H:%M:%S')
        if hasattr(A, 'log_queue'):
            A.log_queue.append(
                f"[{ts_str_r}] PARTIAL FILL DETECTED for {box_type} box "
                f"[{underlying}] K{k1}/{k2} - rolling back {len(placed_legs)} placed leg(s)"
            )
        # Reverse op_type: Buy-Open(50)->Sell-Close(51), Sell-Open(52)->Buy-Close(53)
        _rollback_map = {50: 51, 52: 53}
        for leg_idx, sym, op_type, price in placed_legs:
            try:
                close_op = _rollback_map.get(op_type, op_type)
                passorder(close_op, 1101, A.acct, sym, 14,
                          round(price, 4), contract_size, remark + "_ROLLBACK", 2, '', C)
                if hasattr(A, 'log_queue'):
                    A.log_queue.append(
                        f"[{ts_str_r}] ROLLBACK: close leg{leg_idx} {sym} op={close_op} @ {price:.4f}"
                    )
            except Exception as e:
                if hasattr(A, 'log_queue'):
                    A.log_queue.append(
                        f"[{ts_str_r}] ROLLBACK FAILED: {sym} {e} -- MANUAL INTERVENTION REQUIRED"
                    )
        # Release the box key so the same box can be retried on a future tick
        with A.data_lock:
            A.placed_boxes.discard(box_key)
        return

    with A.data_lock:
        A.box_orders[box_key] = order_ids
        if not hasattr(A, 'order_remark_to_box'):
            A.order_remark_to_box = {}
        A.order_remark_to_box[remark] = box_key

    ts_str = now.strftime('%H:%M:%S')
    dte    = (expiry - now.date()).days
    lbl    = "Cost" if is_long else "Credit"
    A.log_queue.append(f"[{ts_str}] >>> PLACED {box_type} Box [{underlying}] "
          f"DTE={dte} K1={k1} K2={k2} size={contract_size} "
          f"{lbl}={cost_or_credit:.4f} Payout={payout:.4f} "
          f"Ret={ret*100:.2f}% Ann={ann*100:.2f}% SimCash={A.sim_cash:.0f}")
    A.log_queue.append(f"          Legs: {log_legs}")

    # Risk control is now performed before order placement via get_real_available_cash


def _evaluate_context(ctx_idx, snapshot, now_ts, now, C):
    ctx = A.ctx_list[ctx_idx]
    underlying = ctx['underlying']
    expiry = ctx['expiry']
    dte = max(ctx['dte'], 1)

    if dte <= 5 or ctx.get('near_level', 1) > 4:
        A.last_long_box.pop(ctx_idx, None)
        A.last_short_box.pop(ctx_idx, None)
        return None, None

    n_strikes = len(ctx['strikes'])
    ca1_arr = np.zeros(n_strikes, dtype=np.float32)
    cb1_arr = np.zeros(n_strikes, dtype=np.float32)
    pa1_arr = np.zeros(n_strikes, dtype=np.float32)
    pb1_arr = np.zeros(n_strikes, dtype=np.float32)
    ks_arr  = np.zeros(n_strikes, dtype=np.float32)
    orig_idx_arr = np.zeros(n_strikes, dtype=np.int32)

    count = 0
    for si in range(n_strikes):
        c_sym = ctx['call_oids'][si]
        p_sym = ctx['put_oids'][si]
        c_data = snapshot.get(c_sym)
        p_data = snapshot.get(p_sym)
        if not c_data or not p_data:
            continue
        if (now_ts - c_data['time']) > MAX_STALE_SECONDS:
            continue
        if (now_ts - p_data['time']) > MAX_STALE_SECONDS:
            continue
        ca1, cb1 = c_data['a1'], c_data['b1']
        pa1, pb1 = p_data['a1'], p_data['b1']
        if ca1 > 0 and cb1 > 0 and pa1 > 0 and pb1 > 0:
            c_liquid = c_data['a1_v'] >= MIN_VOL and c_data['b1_v'] >= MIN_VOL
            p_liquid = p_data['a1_v'] >= MIN_VOL and p_data['b1_v'] >= MIN_VOL
            if c_liquid and p_liquid:
                ca1_arr[count] = ca1
                cb1_arr[count] = cb1
                pa1_arr[count] = pa1
                pb1_arr[count] = pb1
                ks_arr[count]  = ctx['strikes'][si]
                orig_idx_arr[count] = si
                count += 1

    if count < 2:
        return None, None

    l_idx_i, l_idx_j, l_cost, l_payout, l_ret, l_ann, s_idx_i, s_idx_j, s_credit, s_payout, s_ret, s_ann = evaluate_boxes(
        ca1_arr[:count], cb1_arr[:count], pa1_arr[:count], pb1_arr[:count], ks_arr[:count], float(dte), BOX_COMMISSION
    )

    best_context_long = None
    if l_idx_i >= 0:
        orig_i = orig_idx_arr[l_idx_i]
        orig_j = orig_idx_arr[l_idx_j]
        best_context_long = {
            'type': 'Long', 'ctx_idx': ctx_idx, 'orig_i': orig_i, 'orig_j': orig_j,
            'cost': l_cost, 'payout': l_payout, 'ret': l_ret, 'ann': l_ann,
            'c1_ask': float(ca1_arr[l_idx_i]), 'c2_bid': float(cb1_arr[l_idx_j]),
            'p2_ask': float(pa1_arr[l_idx_j]), 'p1_bid': float(pb1_arr[l_idx_i]),
            'ctx': ctx
        }

    best_context_short = None
    if s_idx_i >= 0:
        orig_i = orig_idx_arr[s_idx_i]
        orig_j = orig_idx_arr[s_idx_j]
        best_context_short = {
            'type': 'Short', 'ctx_idx': ctx_idx, 'orig_i': orig_i, 'orig_j': orig_j,
            'cost': s_credit, 'payout': s_payout, 'ret': s_ret, 'ann': s_ann,
            'c1_bid': float(cb1_arr[s_idx_i]), 'c2_ask': float(ca1_arr[s_idx_j]),
            'p2_bid': float(pb1_arr[s_idx_j]), 'p1_ask': float(pa1_arr[s_idx_i]),
            'ctx': ctx
        }

    return best_context_long, best_context_short


def get_real_available_cash(C):
    now_ts = int(datetime.datetime.now().timestamp())
    if not hasattr(A, 'local_available_cash'):
        A.local_available_cash = -1.0
        A.last_cash_sync_time = 0

    if A.local_available_cash < 0 or (now_ts - getattr(A, 'last_cash_sync_time', 0)) > 60:
        try:
            acct_info = get_trade_detail_data(A.acct, str(A.acct_type), 'account')
            if acct_info:
                real_cash = getattr(acct_info[0], 'm_dAvailable', 0.0)
            else:
                real_cash = A.local_available_cash if A.local_available_cash > 0 else INITIAL_CASH
            
            if real_cash > 0:
                A.local_available_cash = real_cash
                A.last_cash_sync_time = now_ts
        except Exception as e:
            if hasattr(A, 'log_queue'):
                A.log_queue.append(f"[get_real_available_cash error] {e}")
            if A.local_available_cash < 0:
                A.local_available_cash = INITIAL_CASH
    
    return getattr(A, 'local_available_cash', INITIAL_CASH)


# Native Python inference for trained XGBoost model. Zero dependencies, microsecond latency.
def predict_xgboost_probability(features):
    # Feature indices map:
    # f0: underlying
    # f1: is_long_box
    # f2: dte
    # f3: strike_width
    # f4: moneyness_lo
    # f5: moneyness_hi
    # f6: entry_return
    # f7: spread_pct
    # f8: min_entry_vol
    # f9: min_bid_vol
    # f10: min_ask_vol
    # f11: mean_leg_volume
    # f12: time_of_day_seconds
    # f13: near_level
    # f14: entry_return_vs_session_mean
    # f15: strike_width_normalized
    # f16: time_to_close_seconds
    # f17: bid_ask_imbalance
    # f18: dte_bucket
    # f19: volume_to_spread_ratio
    # f20: day_of_week
    # f21: freshness_score
    val_sum = 0.0

    # Tree 0
    if features[13] < 2.00000000:
        if features[12] < -12242.00000000:
            if features[14] < 0.00335914:
                if features[12] < -28716.00000000:
                    if features[5] < 0.96829271:
                        if features[11] < 37.75000000:
                            val_sum += 0.13569500
                        else:
                            val_sum += -1.21241188
                    else:
                        if features[14] < -0.00803593:
                            val_sum += -0.58831900
                        else:
                            val_sum += 0.12321260
                else:
                    if features[14] < -0.00511295:
                        if features[2] < 13.00000000:
                            val_sum += 0.18700930
                        else:
                            val_sum += -0.29156169
                    else:
                        if features[5] < 1.04210532:
                            val_sum += 0.20201474
                        else:
                            val_sum += 0.00506088
            else:
                if features[10] < 21.00000000:
                    if features[6] < 0.03150054:
                        if features[5] < 1.06378376:
                            val_sum += 0.37565804
                        else:
                            val_sum += 0.11390635
                    else:
                        val_sum += 0.57109582
                else:
                    if features[19] < 425.53021200:
                        val_sum += -0.95400065
                    else:
                        if features[2] < 14.00000000:
                            val_sum += 0.40151009
                        else:
                            val_sum += 0.01658709
        else:
            if features[20] < 3.00000000:
                if features[14] < 0.00335914:
                    if features[2] < 15.00000000:
                        if features[8] < 66.00000000:
                            val_sum += 0.34363148
                        else:
                            val_sum += 0.82658213
                    else:
                        if features[5] < 0.95853663:
                            val_sum += -0.36946881
                        else:
                            val_sum += 0.23111337
                else:
                    if features[8] < 15.00000000:
                        if features[12] < -9083.00000000:
                            val_sum += 0.44180182
                        else:
                            val_sum += 0.30894056
                    else:
                        val_sum += 0.50968444
            else:
                if features[5] < 0.93380958:
                    if features[2] < 7.00000000:
                        if features[3] < 0.75000012:
                            val_sum += 0.47727555
                        else:
                            val_sum += 0.27822462
                    else:
                        if features[3] < 0.05000019:
                            val_sum += 0.71380687
                        else:
                            val_sum += -1.49272335
                else:
                    if features[6] < 0.02240002:
                        if features[16] < 23952.00000000:
                            val_sum += 0.41647005
                        else:
                            val_sum += 0.54239124
                    else:
                        val_sum += 0.76554179
    else:
        if features[5] < 1.08444452:
            if features[6] < 0.01078234:
                if features[20] < 4.00000000:
                    if features[1] < 1.00000000:
                        if features[11] < 41.25000000:
                            val_sum += 0.12413184
                        else:
                            val_sum += 0.37735292
                    else:
                        if features[5] < 1.00871789:
                            val_sum += -0.26059234
                        else:
                            val_sum += -0.35511678
                else:
                    if features[2] < 34.00000000:
                        if features[14] < -0.00348295:
                            val_sum += 0.06024973
                        else:
                            val_sum += -2.34993219
                    else:
                        if features[5] < 0.99538457:
                            val_sum += -0.07281259
                        else:
                            val_sum += -0.44590631
            else:
                if features[6] < 0.01419884:
                    if features[5] < 0.98299998:
                        if features[7] < 0.01400004:
                            val_sum += 0.15360414
                        else:
                            val_sum += 0.39514935
                    else:
                        if features[20] < 4.00000000:
                            val_sum += -0.01655663
                        else:
                            val_sum += -0.44283506
                else:
                    if features[3] < 0.65000009:
                        if features[6] < 0.03150054:
                            val_sum += 0.36427301
                        else:
                            val_sum += 0.66307563
                    else:
                        val_sum += -1.52659118
        else:
            if features[7] < 0.01799989:
                if features[3] < 0.20000005:
                    if features[12] < -10795.00000000:
                        if features[12] < -27618.00000000:
                            val_sum += 0.08790584
                        else:
                            val_sum += -0.41193747
                    else:
                        if features[5] < 1.15941167:
                            val_sum += 0.26932770
                        else:
                            val_sum += -0.31697300
                else:
                    if features[2] < 42.00000000:
                        if features[7] < 0.00822224:
                            val_sum += -0.30993786
                        else:
                            val_sum += -0.49844623
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -2.04057336
                        else:
                            val_sum += -0.32133603
            else:
                if features[5] < 1.12571430:
                    if features[12] < -10830.00000000:
                        if features[19] < 132.35287500:
                            val_sum += 0.20343338
                        else:
                            val_sum += -0.47063544
                    else:
                        if features[3] < 0.15000009:
                            val_sum += 0.63731450
                        else:
                            val_sum += 0.04436126
                else:
                    if features[20] < 4.00000000:
                        if features[14] < 0.00608387:
                            val_sum += -0.69732410
                        else:
                            val_sum += -0.36554763
                    else:
                        if features[2] < 34.00000000:
                            val_sum += -2.00365090
                        else:
                            val_sum += -0.79456001

    # Tree 1
    if features[4] < 1.10749996:
        if features[16] < 26699.00000000:
            if features[15] < 0.04007218:
                if features[20] < 3.00000000:
                    if features[5] < 0.92857152:
                        val_sum += -0.38068587
                    else:
                        if features[8] < 104.00000000:
                            val_sum += 0.28356662
                        else:
                            val_sum += 0.67757904
                else:
                    if features[15] < 0.02507526:
                        if features[4] < 1.03979170:
                            val_sum += 0.29390830
                        else:
                            val_sum += -0.19190730
                    else:
                        if features[8] < 56.00000000:
                            val_sum += 0.52638060
                        else:
                            val_sum += 0.09226809
            else:
                if features[12] < -10795.00000000:
                    if features[4] < 1.07243240:
                        if features[2] < 27.00000000:
                            val_sum += 0.23882183
                        else:
                            val_sum += -0.18767153
                    else:
                        if features[6] < 0.00502541:
                            val_sum += 0.01378824
                        else:
                            val_sum += 0.09104887
                else:
                    if features[15] < 0.09433961:
                        if features[4] < 1.04628575:
                            val_sum += 0.36087373
                        else:
                            val_sum += 0.25374255
                    else:
                        if features[6] < 0.03150054:
                            val_sum += 0.25558054
                        else:
                            val_sum += -0.99813771
        else:
            if features[14] < 0.01019933:
                if features[4] < 1.06449997:
                    if features[5] < 0.94428575:
                        if features[3] < 0.09999990:
                            val_sum += -0.18968959
                        else:
                            val_sum += 0.10818037
                    else:
                        if features[11] < 72.25000000:
                            val_sum += 0.15731497
                        else:
                            val_sum += 0.31977764
                else:
                    if features[3] < 0.20000029:
                        if features[14] < -0.00803593:
                            val_sum += -1.08816564
                        else:
                            val_sum += -0.01193519
                    else:
                        if features[2] < 35.00000000:
                            val_sum += 0.17879689
                        else:
                            val_sum += -0.06047858
            else:
                if features[14] < 0.02276702:
                    if features[5] < 1.06378376:
                        if features[5] < 0.96829271:
                            val_sum += 0.23221591
                        else:
                            val_sum += 0.36278903
                    else:
                        if features[2] < 7.00000000:
                            val_sum += -0.00814263
                        else:
                            val_sum += 0.10790875
                else:
                    if features[3] < 0.10000002:
                        if features[6] < 0.03150054:
                            val_sum += 0.18215240
                        else:
                            val_sum += 0.57184929
                    else:
                        val_sum += 0.41436720
    else:
        if features[5] < 1.08444452:
            if features[20] < 4.00000000:
                if features[6] < 0.00671151:
                    if features[4] < 1.25096774:
                        if features[12] < -10593.00000000:
                            val_sum += -0.20943968
                        else:
                            val_sum += 0.09036930
                    else:
                        if features[12] < -16109.00000000:
                            val_sum += -0.22835386
                        else:
                            val_sum += -0.31234267
                else:
                    if features[7] < 0.01480005:
                        if features[2] < 57.00000000:
                            val_sum += -0.09453388
                        else:
                            val_sum += -0.45370415
                    else:
                        if features[6] < 0.01010271:
                            val_sum += 0.08621431
                        else:
                            val_sum += 0.40713933
            else:
                if features[2] < 34.00000000:
                    if features[2] < 20.00000000:
                        if features[6] < 0.00519350:
                            val_sum += -0.02482231
                        else:
                            val_sum += 0.02632276
                    else:
                        val_sum += -1.79417920
                else:
                    if features[5] < 0.96088886:
                        if features[12] < -10795.00000000:
                            val_sum += -0.27902362
                        else:
                            val_sum += 0.41852313
                    else:
                        if features[6] < 0.01078234:
                            val_sum += -0.33385554
                        else:
                            val_sum += 0.03249668
        else:
            if features[16] < 25195.00000000:
                if features[4] < 1.26193547:
                    if features[5] < 1.16411757:
                        if features[5] < 1.11257148:
                            val_sum += 0.05539548
                        else:
                            val_sum += 0.45240301
                    else:
                        if features[3] < 0.05000007:
                            val_sum += 0.50635827
                        else:
                            val_sum += -0.56039709
                else:
                    if features[20] < 2.00000000:
                        if features[5] < 1.13235283:
                            val_sum += -0.15043522
                        else:
                            val_sum += -0.39417687
                    else:
                        if features[3] < 0.25000012:
                            val_sum += -0.56302494
                        else:
                            val_sum += -1.16022313
            else:
                if features[7] < 0.01650008:
                    if features[16] < 30214.00000000:
                        if features[2] < 42.00000000:
                            val_sum += -0.39724913
                        else:
                            val_sum += -0.97881889
                    else:
                        if features[4] < 1.45407414:
                            val_sum += -0.32936874
                        else:
                            val_sum += -0.12614128
                else:
                    if features[16] < 41980.00000000:
                        if features[5] < 1.12571430:
                            val_sum += -0.38729277
                        else:
                            val_sum += -0.55028451
                    else:
                        if features[4] < 1.24645174:
                            val_sum += -0.13919944
                        else:
                            val_sum += -0.35793972

    # Tree 2
    if features[4] < 1.10749996:
        if features[12] < -12349.00000000:
            if features[14] < 0.00471970:
                if features[11] < 36.50000000:
                    if features[3] < 0.15000009:
                        if features[14] < -0.00511295:
                            val_sum += -0.74860221
                        else:
                            val_sum += -0.04559909
                    else:
                        if features[20] < 4.00000000:
                            val_sum += 0.13424759
                        else:
                            val_sum += -0.13984410
                else:
                    if features[16] < 43116.00000000:
                        if features[20] < 1.00000000:
                            val_sum += 0.31282175
                        else:
                            val_sum += 0.11657026
                    else:
                        if features[0] < 3.00000000:
                            val_sum += 0.19141300
                        else:
                            val_sum += -0.53068715
            else:
                if features[10] < 22.00000000:
                    if features[14] < 0.02276702:
                        if features[2] < 55.00000000:
                            val_sum += 0.25062010
                        else:
                            val_sum += 0.06588182
                    else:
                        if features[2] < 40.00000000:
                            val_sum += 0.33263010
                        else:
                            val_sum += 0.50207132
                else:
                    if features[4] < 1.02249992:
                        val_sum += -0.77522767
                    else:
                        val_sum += 0.21873134
        else:
            if features[20] < 3.00000000:
                if features[6] < 0.01078234:
                    if features[2] < 8.00000000:
                        if features[12] < -9083.00000000:
                            val_sum += 0.07533663
                        else:
                            val_sum += 0.56079847
                    else:
                        if features[0] < 3.00000000:
                            val_sum += 0.09051601
                        else:
                            val_sum += 0.19362642
                else:
                    if features[14] < 0.02276702:
                        if features[9] < 37.00000000:
                            val_sum += 0.25650036
                        else:
                            val_sum += 0.09972079
                    else:
                        val_sum += 0.41011888
            else:
                if features[15] < 0.04007218:
                    if features[0] < 2.00000000:
                        if features[8] < 19.00000000:
                            val_sum += 0.28548592
                        else:
                            val_sum += 0.07338432
                    else:
                        if features[2] < 20.00000000:
                            val_sum += 0.36270329
                        else:
                            val_sum += 0.59531110
                else:
                    if features[15] < 0.09433961:
                        if features[4] < 1.06449997:
                            val_sum += 0.30122224
                        else:
                            val_sum += 0.13058457
                    else:
                        if features[6] < 0.03150054:
                            val_sum += 0.17138533
                        else:
                            val_sum += -0.93628085
    else:
        if features[7] < 0.00539997:
            if features[12] < -10593.00000000:
                if features[20] < 4.00000000:
                    if features[2] < 42.00000000:
                        if features[7] < 0.00353842:
                            val_sum += -0.01526600
                        else:
                            val_sum += -0.11601033
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -1.72228968
                        else:
                            val_sum += -0.10790831
                else:
                    if features[2] < 34.00000000:
                        if features[0] < 2.00000000:
                            val_sum += 0.01764382
                        else:
                            val_sum += -1.27505815
                    else:
                        if features[12] < -23646.00000000:
                            val_sum += 0.01448076
                        else:
                            val_sum += -0.20952952
            else:
                if features[4] < 1.19250000:
                    if features[4] < 1.13771427:
                        if features[17] < 0.12500000:
                            val_sum += 0.19829239
                        else:
                            val_sum += -0.11858438
                    else:
                        if features[14] < -0.00121763:
                            val_sum += 0.15687391
                        else:
                            val_sum += 0.58808774
                else:
                    if features[2] < 43.00000000:
                        if features[2] < 42.00000000:
                            val_sum += -0.01630339
                        else:
                            val_sum += -0.86231220
                    else:
                        if features[15] < 0.23207836:
                            val_sum += 0.32242820
                        else:
                            val_sum += 0.01980710
        else:
            if features[16] < 30301.00000000:
                if features[12] < -10830.00000000:
                    if features[2] < 33.00000000:
                        if features[7] < 0.01024997:
                            val_sum += -0.24444404
                        else:
                            val_sum += -0.32618976
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -0.92691100
                        else:
                            val_sum += -0.37622237
                else:
                    if features[4] < 1.26193547:
                        if features[4] < 1.24187493:
                            val_sum += -0.03745147
                        else:
                            val_sum += 0.29393172
                    else:
                        if features[7] < 0.01866675:
                            val_sum += -0.22553599
                        else:
                            val_sum += -0.43148333
            else:
                if features[16] < 37700.00000000:
                    if features[20] < 1.00000000:
                        if features[15] < 0.15105744:
                            val_sum += -0.04163518
                        else:
                            val_sum += 0.30937511
                    else:
                        if features[2] < 30.00000000:
                            val_sum += -0.22122596
                        else:
                            val_sum += -0.45427597
                else:
                    if features[16] < 41938.00000000:
                        if features[7] < 0.01085717:
                            val_sum += -0.22848892
                        else:
                            val_sum += -0.34103849
                    else:
                        if features[20] < 4.00000000:
                            val_sum += -0.12439183
                        else:
                            val_sum += -0.78833216

    # Tree 3
    if features[4] < 1.12742865:
        if features[6] < 0.01296601:
            if features[16] < 26801.00000000:
                if features[20] < 2.00000000:
                    if features[4] < 1.09611118:
                        if features[16] < 26238.00000000:
                            val_sum += 0.12032168
                        else:
                            val_sum += -0.18211812
                    else:
                        if features[16] < 24598.00000000:
                            val_sum += -0.04062157
                        else:
                            val_sum += -0.24349213
                else:
                    if features[16] < 25195.00000000:
                        if features[16] < 23844.00000000:
                            val_sum += 0.16559093
                        else:
                            val_sum += 0.29664373
                    else:
                        if features[2] < 7.00000000:
                            val_sum += 0.17087914
                        else:
                            val_sum += 0.02737709
            else:
                if features[15] < 0.02929802:
                    if features[20] < 1.00000000:
                        if features[2] < 33.00000000:
                            val_sum += 0.33742690
                        else:
                            val_sum += -0.26263288
                    else:
                        if features[15] < 0.02586657:
                            val_sum += -0.05216259
                        else:
                            val_sum += 0.16244203
                else:
                    if features[14] < -0.00511295:
                        if features[5] < 0.95599997:
                            val_sum += 0.11528110
                        else:
                            val_sum += -0.63623005
                    else:
                        if features[14] < -0.00348295:
                            val_sum += 0.18454725
                        else:
                            val_sum += -0.00975783
        else:
            if features[3] < 0.25000000:
                if features[2] < 49.00000000:
                    if features[15] < 0.10277495:
                        if features[16] < 42887.00000000:
                            val_sum += 0.22346202
                        else:
                            val_sum += 0.07395583
                    else:
                        if features[6] < 0.03150054:
                            val_sum += 0.16751347
                        else:
                            val_sum += -0.67577821
                else:
                    if features[2] < 55.00000000:
                        if features[16] < 42364.00000000:
                            val_sum += 0.18801473
                        else:
                            val_sum += 0.42802396
                    else:
                        if features[19] < 666.66680900:
                            val_sum += -0.00861331
                        else:
                            val_sum += 0.07567309
            else:
                if features[16] < 25666.00000000:
                    if features[20] < 3.00000000:
                        if features[2] < 19.00000000:
                            val_sum += 0.26961255
                        else:
                            val_sum += 0.15811318
                    else:
                        if features[9] < 24.00000000:
                            val_sum += 0.43609077
                        else:
                            val_sum += 0.28077406
                else:
                    if features[3] < 0.50000012:
                        if features[17] < 0.33333334:
                            val_sum += 0.24965592
                        else:
                            val_sum += 0.09785068
                    else:
                        val_sum += 0.08661538
    else:
        if features[5] < 1.05567563:
            if features[4] < 1.25096774:
                if features[20] < 4.00000000:
                    if features[2] < 56.00000000:
                        if features[16] < 25195.00000000:
                            val_sum += 0.10543903
                        else:
                            val_sum += -0.04902300
                    else:
                        if features[17] < 0.44827586:
                            val_sum += -0.30713576
                        else:
                            val_sum += 0.22744310
                else:
                    if features[4] < 1.15302324:
                        if features[2] < 13.00000000:
                            val_sum += 0.02632139
                        else:
                            val_sum += -1.22779644
                    else:
                        if features[15] < 0.23148145:
                            val_sum += -0.19988474
                        else:
                            val_sum += -0.02952487
            else:
                if features[4] < 1.43777776:
                    if features[5] < 0.97512197:
                        if features[2] < 33.00000000:
                            val_sum += -0.06865826
                        else:
                            val_sum += -0.29292488
                    else:
                        if features[16] < 30385.00000000:
                            val_sum += -0.19847062
                        else:
                            val_sum += -0.14330296
                else:
                    if features[20] < 4.00000000:
                        if features[16] < 29194.00000000:
                            val_sum += -0.14524832
                        else:
                            val_sum += -0.03723764
                    else:
                        if features[2] < 34.00000000:
                            val_sum += -1.01101708
                        else:
                            val_sum += -0.05304755
        else:
            if features[14] < 0.00693720:
                if features[5] < 1.12800002:
                    if features[2] < 42.00000000:
                        if features[15] < 0.10277495:
                            val_sum += -0.06285962
                        else:
                            val_sum += -0.18529361
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -1.26391077
                        else:
                            val_sum += -0.24436702
                else:
                    if features[7] < 0.01279996:
                        if features[5] < 1.21937501:
                            val_sum += -0.20211650
                        else:
                            val_sum += 0.14851278
                    else:
                        if features[4] < 1.21875000:
                            val_sum += -0.49560481
                        else:
                            val_sum += -0.30278704
            else:
                if features[4] < 1.57840002:
                    if features[6] < 0.03150054:
                        if features[7] < 0.01279996:
                            val_sum += 0.11677619
                        else:
                            val_sum += -0.08004022
                    else:
                        if features[4] < 1.27785718:
                            val_sum += 0.28985781
                        else:
                            val_sum += 0.69714415
                else:
                    if features[20] < 1.00000000:
                        if features[3] < 0.05000007:
                            val_sum += -0.28113934
                        else:
                            val_sum += 0.40165386
                    else:
                        val_sum += -0.92231691

    # Tree 4
    if features[4] < 1.12742865:
        if features[16] < 25230.00000000:
            if features[3] < 0.24300003:
                if features[3] < 0.19999993:
                    if features[7] < 0.01399998:
                        if features[3] < 0.05000019:
                            val_sum += 0.19725409
                        else:
                            val_sum += 0.10355298
                    else:
                        if features[13] < 2.00000000:
                            val_sum += 0.17433786
                        else:
                            val_sum += 0.39909771
                else:
                    if features[2] < 40.00000000:
                        if features[0] < 2.00000000:
                            val_sum += -0.00268619
                        else:
                            val_sum += -0.11020008
                    else:
                        val_sum += 0.49748412
            else:
                if features[9] < 7.00000000:
                    if features[11] < 120.00000000:
                        if features[15] < 0.05764353:
                            val_sum += 0.21827325
                        else:
                            val_sum += 0.03173928
                    else:
                        if features[1] < 1.00000000:
                            val_sum += -0.12227089
                        else:
                            val_sum += 0.13986310
                else:
                    if features[4] < 0.98922223:
                        if features[16] < 23618.00000000:
                            val_sum += 0.12293700
                        else:
                            val_sum += 0.39194599
                    else:
                        if features[15] < 0.09433961:
                            val_sum += 0.22016755
                        else:
                            val_sum += 0.06532368
        else:
            if features[4] < 1.06449997:
                if features[4] < 0.98922223:
                    if features[15] < 0.02788626:
                        if features[2] < 30.00000000:
                            val_sum += -0.24809569
                        else:
                            val_sum += 0.11489596
                    else:
                        if features[15] < 0.02929802:
                            val_sum += 0.17071061
                        else:
                            val_sum += -0.03209854
                else:
                    if features[2] < 47.00000000:
                        if features[15] < 0.04007218:
                            val_sum += 0.13387597
                        else:
                            val_sum += 0.05842981
                    else:
                        if features[16] < 41653.00000000:
                            val_sum += -0.05120562
                        else:
                            val_sum += 0.42236689
            else:
                if features[1] < 1.00000000:
                    if features[11] < 14.00000000:
                        if features[8] < 7.00000000:
                            val_sum += -0.73492670
                        else:
                            val_sum += 0.21502641
                    else:
                        if features[2] < 7.00000000:
                            val_sum += 0.02990426
                        else:
                            val_sum += 0.22308148
                else:
                    if features[20] < 1.00000000:
                        if features[2] < 33.00000000:
                            val_sum += 0.26331714
                        else:
                            val_sum += -0.14366350
                    else:
                        if features[0] < 3.00000000:
                            val_sum += 0.06510809
                        else:
                            val_sum += -0.10427754
    else:
        if features[7] < 0.00618182:
            if features[16] < 24784.00000000:
                if features[20] < 3.00000000:
                    if features[7] < 0.00416670:
                        if features[4] < 1.14285719:
                            val_sum += 0.38574484
                        else:
                            val_sum += 0.08938055
                    else:
                        if features[15] < 0.10060365:
                            val_sum += 0.28971612
                        else:
                            val_sum += -0.06421142
                else:
                    if features[15] < 0.23207836:
                        if features[17] < -0.23076923:
                            val_sum += 0.11865085
                        else:
                            val_sum += 0.42637172
                    else:
                        if features[16] < 23902.00000000:
                            val_sum += 0.33371600
                        else:
                            val_sum += -0.01225303
            else:
                if features[20] < 4.00000000:
                    if features[16] < 29194.00000000:
                        if features[2] < 42.00000000:
                            val_sum += -0.09820335
                        else:
                            val_sum += -0.35074684
                    else:
                        if features[1] < 1.00000000:
                            val_sum += 0.27014145
                        else:
                            val_sum += -0.05215339
                else:
                    if features[2] < 34.00000000:
                        if features[0] < 2.00000000:
                            val_sum += 0.03277159
                        else:
                            val_sum += -0.87813562
                    else:
                        if features[7] < 0.00440004:
                            val_sum += -0.04328368
                        else:
                            val_sum += -0.13998814
        else:
            if features[2] < 56.00000000:
                if features[4] < 1.24562502:
                    if features[15] < 0.05035248:
                        if features[4] < 1.13771427:
                            val_sum += 0.18326466
                        else:
                            val_sum += -0.31681547
                    else:
                        if features[1] < 1.00000000:
                            val_sum += 0.32368222
                        else:
                            val_sum += -0.05695632
                else:
                    if features[15] < 0.22796349:
                        if features[2] < 44.00000000:
                            val_sum += -0.17304389
                        else:
                            val_sum += -0.04144400
                    else:
                        if features[7] < 0.00960002:
                            val_sum += -0.11379826
                        else:
                            val_sum += -0.01819504
            else:
                if features[3] < 0.15000009:
                    if features[16] < 25103.00000000:
                        if features[4] < 1.16787887:
                            val_sum += 0.22824773
                        else:
                            val_sum += -0.46890092
                    else:
                        if features[3] < 0.10000014:
                            val_sum += -0.46094873
                        else:
                            val_sum += -0.34562483
                else:
                    if features[4] < 1.19250000:
                        if features[4] < 1.17777777:
                            val_sum += -0.23374951
                        else:
                            val_sum += -0.16023426
                    else:
                        if features[3] < 0.25000012:
                            val_sum += 0.04225436
                        else:
                            val_sum += -0.05652375

    # Tree 5
    if features[13] < 2.00000000:
        if features[5] < 0.98400003:
            if features[2] < 13.00000000:
                if features[10] < 40.00000000:
                    if features[14] < -0.00162741:
                        if features[2] < 7.00000000:
                            val_sum += 0.10990110
                        else:
                            val_sum += 0.02485183
                    else:
                        if features[9] < 7.00000000:
                            val_sum += 0.02529904
                        else:
                            val_sum += 0.13941519
                else:
                    if features[14] < -0.00370022:
                        val_sum += -0.26411396
                    else:
                        if features[9] < 45.00000000:
                            val_sum += -0.03062150
                        else:
                            val_sum += -0.10447644
            else:
                if features[2] < 19.00000000:
                    if features[12] < -28015.00000000:
                        if features[17] < 0.07692308:
                            val_sum += -1.28834999
                        else:
                            val_sum += 0.19252807
                    else:
                        if features[2] < 14.00000000:
                            val_sum += 0.02387435
                        else:
                            val_sum += -0.27526614
                else:
                    if features[0] < 3.00000000:
                        if features[9] < 9.00000000:
                            val_sum += 0.08479791
                        else:
                            val_sum += -0.03543775
                    else:
                        if features[12] < -27580.00000000:
                            val_sum += 0.26467833
                        else:
                            val_sum += 0.09105658
        else:
            if features[2] < 28.00000000:
                if features[2] < 16.00000000:
                    if features[2] < 14.00000000:
                        if features[4] < 1.06449997:
                            val_sum += 0.16400188
                        else:
                            val_sum += 0.06470160
                    else:
                        if features[9] < 104.00000000:
                            val_sum += -0.05154819
                        else:
                            val_sum += 0.44317269
                else:
                    if features[6] < 0.00502536:
                        if features[11] < 26.50000000:
                            val_sum += 0.27926919
                        else:
                            val_sum += -0.06327356
                    else:
                        if features[1] < 1.00000000:
                            val_sum += 0.14300641
                        else:
                            val_sum += 0.23743857
            else:
                if features[14] < 0.00088523:
                    if features[0] < 2.00000000:
                        if features[4] < 1.05388892:
                            val_sum += -0.13335046
                        else:
                            val_sum += 0.01191445
                    else:
                        if features[1] < 1.00000000:
                            val_sum += 0.07316343
                        else:
                            val_sum += -0.01038103
                else:
                    if features[17] < -0.16666667:
                        val_sum += 0.19232293
                    else:
                        if features[10] < 8.00000000:
                            val_sum += -0.01875141
                        else:
                            val_sum += 0.08539687
    else:
        if features[6] < 0.00612505:
            if features[5] < 1.02894735:
                if features[4] < 1.25096774:
                    if features[12] < -10795.00000000:
                        if features[20] < 3.00000000:
                            val_sum += -0.02600423
                        else:
                            val_sum += -0.18395452
                    else:
                        if features[2] < 30.00000000:
                            val_sum += -0.09597328
                        else:
                            val_sum += 0.16370927
                else:
                    if features[20] < 1.00000000:
                        if features[16] < 37635.00000000:
                            val_sum += 0.00200037
                        else:
                            val_sum += -0.15825947
                    else:
                        if features[20] < 4.00000000:
                            val_sum += -0.09304300
                        else:
                            val_sum += -0.35193020
            else:
                if features[4] < 1.43037033:
                    if features[1] < 1.00000000:
                        if features[4] < 1.23562503:
                            val_sum += 0.24859747
                        else:
                            val_sum += 0.44312987
                    else:
                        if features[5] < 1.13058817:
                            val_sum += -0.12868722
                        else:
                            val_sum += -0.19921225
                else:
                    if features[12] < -16034.00000000:
                        if features[2] < 49.00000000:
                            val_sum += -0.03544316
                        else:
                            val_sum += 0.22185102
                    else:
                        if features[2] < 29.00000000:
                            val_sum += 0.14044356
                        else:
                            val_sum += -0.11061954
        else:
            if features[6] < 0.01419884:
                if features[5] < 1.12800002:
                    if features[14] < -0.00121763:
                        if features[12] < -28203.00000000:
                            val_sum += 0.40729752
                        else:
                            val_sum += 0.09988746
                    else:
                        if features[2] < 33.00000000:
                            val_sum += -0.01054151
                        else:
                            val_sum += -0.14166479
                else:
                    if features[20] < 4.00000000:
                        if features[14] < 0.00002532:
                            val_sum += 0.21159714
                        else:
                            val_sum += -0.12920082
                    else:
                        val_sum += -1.21188354
            else:
                if features[4] < 1.51652169:
                    if features[5] < 1.12800002:
                        if features[12] < -15949.00000000:
                            val_sum += 0.24005026
                        else:
                            val_sum += 0.10547953
                    else:
                        if features[6] < 0.03150054:
                            val_sum += 0.00224500
                        else:
                            val_sum += 0.44272000
                else:
                    if features[12] < -28716.00000000:
                        val_sum += -0.91610277
                    else:
                        if features[16] < 41980.00000000:
                            val_sum += -0.30736485
                        else:
                            val_sum += 0.27130273

    # Tree 6
    if features[13] < 2.00000000:
        if features[5] < 0.99897432:
            if features[0] < 3.00000000:
                if features[6] < 0.01010086:
                    if features[12] < -9329.00000000:
                        if features[12] < -10830.00000000:
                            val_sum += 0.04342641
                        else:
                            val_sum += 0.13891366
                    else:
                        if features[14] < 0.00078410:
                            val_sum += 0.02531962
                        else:
                            val_sum += -0.35568792
                else:
                    if features[0] < 2.00000000:
                        if features[11] < 21.00000000:
                            val_sum += 0.24242429
                        else:
                            val_sum += 0.04736966
                    else:
                        if features[5] < 0.99076921:
                            val_sum += 0.15325721
                        else:
                            val_sum += 0.35690692
            else:
                if features[12] < -28716.00000000:
                    if features[5] < 0.98769230:
                        if features[9] < 9.00000000:
                            val_sum += 0.10600949
                        else:
                            val_sum += -0.55366319
                    else:
                        val_sum += -1.55510628
                else:
                    if features[12] < -28083.00000000:
                        if features[18] < 2.00000000:
                            val_sum += -0.20060921
                        else:
                            val_sum += 0.27519143
                    else:
                        if features[11] < 36.25000000:
                            val_sum += -0.16771689
                        else:
                            val_sum += -0.00188899
        else:
            if features[6] < 0.00751042:
                if features[3] < 0.05000007:
                    if features[1] < 1.00000000:
                        if features[7] < 0.02266681:
                            val_sum += 0.15232526
                        else:
                            val_sum += -0.09810558
                    else:
                        if features[5] < 1.00666666:
                            val_sum += 0.16231921
                        else:
                            val_sum += 0.35106045
                else:
                    if features[5] < 1.01179492:
                        if features[3] < 0.15000009:
                            val_sum += 0.17427656
                        else:
                            val_sum += 0.06518208
                    else:
                        if features[12] < -27063.00000000:
                            val_sum += 0.11557218
                        else:
                            val_sum += -0.04540927
            else:
                if features[15] < 0.02586657:
                    if features[6] < 0.01010271:
                        if features[5] < 1.04378378:
                            val_sum += -0.00588125
                        else:
                            val_sum += -0.47997591
                    else:
                        if features[11] < 110.75000000:
                            val_sum += 0.09140347
                        else:
                            val_sum += 0.26157913
                else:
                    if features[5] < 1.07833338:
                        if features[14] < -0.00136137:
                            val_sum += 0.22503483
                        else:
                            val_sum += 0.14205355
                    else:
                        if features[7] < 0.00472728:
                            val_sum += 0.16832377
                        else:
                            val_sum += 0.46168241
    else:
        if features[5] < 0.97609752:
            if features[15] < 0.25733402:
                if features[16] < 25103.00000000:
                    if features[15] < 0.25201613:
                        if features[15] < 0.22959180:
                            val_sum += 0.12341894
                        else:
                            val_sum += 0.34184131
                    else:
                        if features[3] < 0.50000000:
                            val_sum += 0.22811469
                        else:
                            val_sum += -0.12478350
                else:
                    if features[12] < -14201.00000000:
                        if features[12] < -23300.00000000:
                            val_sum += 0.03352121
                        else:
                            val_sum += 0.13767786
                    else:
                        if features[3] < 0.10000002:
                            val_sum += -0.42629546
                        else:
                            val_sum += -0.05798012
            else:
                if features[14] < -0.00147092:
                    if features[14] < -0.00317945:
                        if features[18] < 3.00000000:
                            val_sum += 0.05853679
                        else:
                            val_sum += 0.20145218
                    else:
                        if features[12] < -22022.00000000:
                            val_sum += -0.13861907
                        else:
                            val_sum += -1.02862036
                else:
                    if features[15] < 0.27513754:
                        if features[7] < 0.01733346:
                            val_sum += -0.09742087
                        else:
                            val_sum += -1.28746128
                    else:
                        if features[12] < -23443.00000000:
                            val_sum += -0.04696568
                        else:
                            val_sum += 0.02074630
        else:
            if features[6] < 0.00857313:
                if features[1] < 1.00000000:
                    if features[5] < 1.28258073:
                        if features[5] < 1.07405400:
                            val_sum += 0.19895768
                        else:
                            val_sum += 0.33835164
                    else:
                        if features[15] < 0.02531649:
                            val_sum += 0.52858186
                        else:
                            val_sum += -0.15922840
                else:
                    if features[3] < 0.19999993:
                        if features[12] < -10795.00000000:
                            val_sum += -0.18521072
                        else:
                            val_sum += 0.01808373
                    else:
                        if features[7] < 0.03700014:
                            val_sum += -0.07394389
                        else:
                            val_sum += 0.27238613
            else:
                if features[5] < 1.13588226:
                    if features[6] < 0.01584723:
                        if features[14] < 0.00104022:
                            val_sum += 0.22075692
                        else:
                            val_sum += 0.02426569
                    else:
                        if features[3] < 0.48699999:
                            val_sum += 0.19162340
                        else:
                            val_sum += -0.59090632
                else:
                    if features[19] < 999.99908400:
                        if features[7] < 0.04200001:
                            val_sum += -0.06941011
                        else:
                            val_sum += -0.22184911
                    else:
                        if features[12] < -25093.00000000:
                            val_sum += 0.29510954
                        else:
                            val_sum += 0.06442311

    # Tree 7
    if features[2] < 28.00000000:
        if features[2] < 20.00000000:
            if features[2] < 13.00000000:
                if features[6] < 0.00654271:
                    if features[15] < 0.02586657:
                        if features[7] < 0.01500003:
                            val_sum += 0.04725929
                        else:
                            val_sum += -0.25216791
                    else:
                        if features[15] < 0.02788626:
                            val_sum += 0.15047614
                        else:
                            val_sum += 0.03180729
                else:
                    if features[5] < 1.04432428:
                        if features[7] < 0.01533327:
                            val_sum += 0.07845300
                        else:
                            val_sum += 0.13965195
                    else:
                        if features[15] < 0.02586657:
                            val_sum += -0.18326518
                        else:
                            val_sum += 0.04722311
            else:
                if features[12] < -27896.00000000:
                    if features[5] < 0.99349999:
                        if features[2] < 14.00000000:
                            val_sum += -1.14142597
                        else:
                            val_sum += -0.14566511
                    else:
                        if features[2] < 14.00000000:
                            val_sum += 0.22551268
                        else:
                            val_sum += 0.04645832
                else:
                    if features[14] < -0.00803593:
                        if features[0] < 3.00000000:
                            val_sum += 0.10282344
                        else:
                            val_sum += 0.72290015
                    else:
                        if features[0] < 3.00000000:
                            val_sum += 0.07170837
                        else:
                            val_sum += -0.16291203
        else:
            if features[0] < 3.00000000:
                if features[6] < 0.00704927:
                    if features[1] < 1.00000000:
                        if features[2] < 27.00000000:
                            val_sum += -0.01153054
                        else:
                            val_sum += 0.26363066
                    else:
                        if features[5] < 0.94780487:
                            val_sum += 0.02671091
                        else:
                            val_sum += -0.06431026
                else:
                    if features[8] < 22.00000000:
                        if features[6] < 0.03150054:
                            val_sum += 0.06946151
                        else:
                            val_sum += 0.17455591
                    else:
                        if features[2] < 27.00000000:
                            val_sum += 0.07750493
                        else:
                            val_sum += 0.29320806
            else:
                if features[12] < -27580.00000000:
                    if features[6] < 0.00552999:
                        if features[5] < 0.98666668:
                            val_sum += 0.09570924
                        else:
                            val_sum += 0.27967188
                    else:
                        if features[15] < 0.38719669:
                            val_sum += 0.27834779
                        else:
                            val_sum += 0.06419529
                else:
                    if features[7] < 0.01866675:
                        if features[11] < 31.50000000:
                            val_sum += 0.28095692
                        else:
                            val_sum += 0.07507265
                    else:
                        if features[5] < 0.96829271:
                            val_sum += -0.17216773
                        else:
                            val_sum += 0.06417973
    else:
        if features[16] < 30349.00000000:
            if features[16] < 25045.00000000:
                if features[5] < 0.98049998:
                    if features[5] < 0.95599997:
                        if features[14] < -0.00193449:
                            val_sum += 0.20022722
                        else:
                            val_sum += -0.03130396
                    else:
                        if features[2] < 30.00000000:
                            val_sum += -0.00221566
                        else:
                            val_sum += 0.26969019
                else:
                    if features[15] < 0.10235411:
                        if features[5] < 1.15941167:
                            val_sum += 0.13867505
                        else:
                            val_sum += -0.11290980
                    else:
                        if features[2] < 48.00000000:
                            val_sum += -0.03793657
                        else:
                            val_sum += 0.16212088
            else:
                if features[2] < 33.00000000:
                    if features[2] < 29.00000000:
                        if features[15] < 0.25759918:
                            val_sum += -0.02082249
                        else:
                            val_sum += 0.05905699
                    else:
                        if features[5] < 1.21937501:
                            val_sum += -0.09141162
                        else:
                            val_sum += 0.25934893
                else:
                    if features[2] < 43.00000000:
                        if features[2] < 42.00000000:
                            val_sum += -0.14457971
                        else:
                            val_sum += -0.93644136
                    else:
                        if features[15] < 0.12512513:
                            val_sum += -0.21655589
                        else:
                            val_sum += -0.04197353
        else:
            if features[12] < -23300.00000000:
                if features[14] < -0.00282213:
                    if features[12] < -28015.00000000:
                        if features[14] < -0.00511295:
                            val_sum += -0.01188463
                        else:
                            val_sum += 0.37199706
                    else:
                        if features[15] < 0.20020019:
                            val_sum += -0.00067120
                        else:
                            val_sum += 0.11372954
                else:
                    if features[2] < 30.00000000:
                        if features[2] < 29.00000000:
                            val_sum += -0.06787864
                        else:
                            val_sum += 0.00229028
                    else:
                        if features[12] < -27063.00000000:
                            val_sum += -0.03509951
                        else:
                            val_sum += -0.13598584
            else:
                if features[2] < 30.00000000:
                    if features[12] < -22456.00000000:
                        if features[2] < 29.00000000:
                            val_sum += 0.01039978
                        else:
                            val_sum += -0.08003768
                    else:
                        if features[14] < 0.00834292:
                            val_sum += -0.09541695
                        else:
                            val_sum += 0.14104812
                else:
                    if features[2] < 33.00000000:
                        if features[5] < 1.10500002:
                            val_sum += 0.37207124
                        else:
                            val_sum += -0.10888138
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -0.59678316
                        else:
                            val_sum += -0.05887139

    # Tree 8
    if features[6] < 0.00558669:
        if features[5] < 1.03157902:
            if features[14] < -0.00317945:
                if features[12] < -27157.00000000:
                    if features[2] < 42.00000000:
                        if features[7] < 0.04800019:
                            val_sum += 0.09432298
                        else:
                            val_sum += -0.43455327
                    else:
                        if features[15] < 0.20020019:
                            val_sum += 0.10821375
                        else:
                            val_sum += 0.38410553
                else:
                    if features[3] < 0.44999981:
                        if features[12] < -25936.00000000:
                            val_sum += -0.09299687
                        else:
                            val_sum += -0.00259399
                    else:
                        if features[19] < 6190.41748000:
                            val_sum += 0.07124249
                        else:
                            val_sum += -0.06411072
            else:
                if features[14] < -0.00147092:
                    if features[15] < 0.25303644:
                        if features[3] < 0.35000014:
                            val_sum += -0.07106671
                        else:
                            val_sum += 0.02890586
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -0.67111009
                        else:
                            val_sum += 0.06271093
                else:
                    if features[5] < 0.97945947:
                        if features[16] < 25230.00000000:
                            val_sum += 0.06097199
                        else:
                            val_sum += -0.01311225
                    else:
                        if features[3] < 0.69999981:
                            val_sum += -0.04380845
                        else:
                            val_sum += 0.10914382
        else:
            if features[2] < 55.00000000:
                if features[15] < 0.30015010:
                    if features[5] < 1.12800002:
                        if features[12] < -23943.00000000:
                            val_sum += -0.08750768
                        else:
                            val_sum += -0.04333409
                    else:
                        if features[2] < 42.00000000:
                            val_sum += -0.10708949
                        else:
                            val_sum += 0.17760588
                else:
                    if features[16] < 24522.00000000:
                        if features[17] < -0.23076923:
                            val_sum += 0.10857859
                        else:
                            val_sum += 0.39412347
                    else:
                        if features[12] < -22550.00000000:
                            val_sum += 0.01842183
                        else:
                            val_sum += 0.11896659
            else:
                if features[5] < 1.07032263:
                    if features[6] < 0.00502475:
                        if features[12] < -22863.00000000:
                            val_sum += 0.23321553
                        else:
                            val_sum += -0.12382287
                    else:
                        if features[14] < -0.00070027:
                            val_sum += -0.18507855
                        else:
                            val_sum += -0.06768894
                else:
                    if features[12] < -10645.00000000:
                        if features[5] < 1.09500003:
                            val_sum += -0.24519923
                        else:
                            val_sum += -0.13535829
                    else:
                        if features[12] < -9718.00000000:
                            val_sum += -0.47355536
                        else:
                            val_sum += -0.14601082
    else:
        if features[6] < 0.00874317:
            if features[5] < 1.06864858:
                if features[3] < 0.64999998:
                    if features[12] < -28015.00000000:
                        if features[2] < 34.00000000:
                            val_sum += 0.03260475
                        else:
                            val_sum += 0.18556501
                    else:
                        if features[12] < -23943.00000000:
                            val_sum += -0.04682725
                        else:
                            val_sum += 0.00846976
                else:
                    if features[5] < 0.99800003:
                        if features[6] < 0.00600047:
                            val_sum += 0.00374974
                        else:
                            val_sum += 0.06989441
                    else:
                        if features[11] < 84.75000000:
                            val_sum += 0.17052069
                        else:
                            val_sum += -0.05403749
            else:
                if features[7] < 0.02040009:
                    if features[3] < 0.15000009:
                        if features[5] < 1.11257148:
                            val_sum += -0.06226228
                        else:
                            val_sum += 0.19174725
                    else:
                        if features[15] < 0.17848039:
                            val_sum += -0.05945412
                        else:
                            val_sum += -0.00837421
                else:
                    if features[5] < 1.10228574:
                        if features[7] < 0.02720004:
                            val_sum += -0.04634331
                        else:
                            val_sum += 0.16759414
                    else:
                        if features[16] < 25325.00000000:
                            val_sum += 0.01128237
                        else:
                            val_sum += -0.15904404
        else:
            if features[2] < 49.00000000:
                if features[2] < 33.00000000:
                    if features[5] < 1.13588226:
                        if features[19] < 132.35287500:
                            val_sum += 0.14546789
                        else:
                            val_sum += 0.06206589
                    else:
                        if features[5] < 1.21937501:
                            val_sum += -0.03109889
                        else:
                            val_sum += 0.13491781
                else:
                    if features[2] < 34.00000000:
                        if features[0] < 3.00000000:
                            val_sum += 0.03747279
                        else:
                            val_sum += -0.87589174
                    else:
                        if features[7] < 0.02119974:
                            val_sum += 0.07126708
                        else:
                            val_sum += -0.16470027
            else:
                if features[2] < 55.00000000:
                    if features[11] < 30.75000000:
                        if features[5] < 1.10666668:
                            val_sum += 0.31552890
                        else:
                            val_sum += 0.54160225
                    else:
                        if features[12] < -27896.00000000:
                            val_sum += 0.21228083
                        else:
                            val_sum += 0.06599931
                else:
                    if features[3] < 0.15000009:
                        if features[17] < -0.16666667:
                            val_sum += -0.23862834
                        else:
                            val_sum += -0.09489604
                    else:
                        if features[5] < 0.97250003:
                            val_sum += 0.10479987
                        else:
                            val_sum += -0.00548372

    # Tree 9
    if features[4] < 1.24562502:
        if features[16] < 25195.00000000:
            if features[5] < 1.11257148:
                if features[4] < 1.24187493:
                    if features[5] < 1.00871789:
                        if features[18] < 3.00000000:
                            val_sum += 0.04632612
                        else:
                            val_sum += 0.26500741
                    else:
                        if features[4] < 1.17393947:
                            val_sum += 0.09917189
                        else:
                            val_sum += -0.08830255
                else:
                    if features[3] < 0.35000014:
                        if features[3] < 0.30000007:
                            val_sum += 0.37800378
                        else:
                            val_sum += 0.22519237
                    else:
                        if features[6] < 0.00502493:
                            val_sum += -0.04017341
                        else:
                            val_sum += 0.08382755
            else:
                if features[20] < 1.00000000:
                    if features[5] < 1.14411759:
                        if features[7] < 0.01600017:
                            val_sum += 0.04328028
                        else:
                            val_sum += 0.26659396
                    else:
                        if features[3] < 0.05000019:
                            val_sum += -0.35214335
                        else:
                            val_sum += -0.15310115
                else:
                    if features[8] < 17.00000000:
                        if features[6] < 0.01584723:
                            val_sum += 0.50576359
                        else:
                            val_sum += 0.26458460
                    else:
                        val_sum += -0.05361765
        else:
            if features[18] < 3.00000000:
                if features[5] < 1.13714290:
                    if features[20] < 4.00000000:
                        if features[6] < 0.00612505:
                            val_sum += 0.00908430
                        else:
                            val_sum += 0.05592122
                    else:
                        if features[13] < 2.00000000:
                            val_sum += 0.01680700
                        else:
                            val_sum += -0.57827228
                else:
                    if features[20] < 1.00000000:
                        if features[12] < -14140.00000000:
                            val_sum += -0.31063431
                        else:
                            val_sum += 0.19190723
                    else:
                        if features[4] < 1.20848489:
                            val_sum += -0.30488646
                        else:
                            val_sum += 0.03186197
            else:
                if features[4] < 1.08036363:
                    if features[20] < 2.00000000:
                        if features[4] < 1.07243240:
                            val_sum += -0.14689416
                        else:
                            val_sum += 0.07072745
                    else:
                        if features[12] < -28139.00000000:
                            val_sum += 0.21415691
                        else:
                            val_sum += 0.05700006
                else:
                    if features[3] < 0.59999991:
                        if features[15] < 0.07503757:
                            val_sum += -0.19836880
                        else:
                            val_sum += -0.08166022
                    else:
                        if features[12] < -23910.00000000:
                            val_sum += 0.17422529
                        else:
                            val_sum += 0.37045422
    else:
        if features[4] < 1.43037033:
            if features[12] < -16109.00000000:
                if features[16] < 37635.00000000:
                    if features[20] < 1.00000000:
                        if features[5] < 1.09833336:
                            val_sum += 0.31629139
                        else:
                            val_sum += 0.00110497
                    else:
                        if features[12] < -22503.00000000:
                            val_sum += -0.01455223
                        else:
                            val_sum += -0.07856012
                else:
                    if features[18] < 3.00000000:
                        if features[20] < 1.00000000:
                            val_sum += -0.10296600
                        else:
                            val_sum += -0.03966990
                    else:
                        if features[6] < 0.00806561:
                            val_sum += 0.04452607
                        else:
                            val_sum += 0.20930861
            else:
                if features[5] < 1.21937501:
                    if features[16] < 24598.00000000:
                        if features[4] < 1.26387095:
                            val_sum += 0.25711203
                        else:
                            val_sum += -0.02636144
                    else:
                        if features[15] < 0.16722412:
                            val_sum += -0.10787815
                        else:
                            val_sum += -0.06043171
                else:
                    if features[19] < 174.99948100:
                        if features[11] < 35.50000000:
                            val_sum += -0.05117988
                        else:
                            val_sum += -0.38371846
                    else:
                        if features[12] < -11901.00000000:
                            val_sum += 0.11960155
                        else:
                            val_sum += 0.39580423
        else:
            if features[20] < 4.00000000:
                if features[15] < 0.05764353:
                    if features[11] < 31.00000000:
                        if features[12] < -13966.00000000:
                            val_sum += -0.14690694
                        else:
                            val_sum += 0.53757691
                    else:
                        if features[4] < 1.53923082:
                            val_sum += -0.03741051
                        else:
                            val_sum += -0.41522530
                else:
                    if features[6] < 0.00699928:
                        if features[4] < 1.63000000:
                            val_sum += -0.00459993
                        else:
                            val_sum += 0.09388488
                    else:
                        if features[5] < 1.21937501:
                            val_sum += 0.11246066
                        else:
                            val_sum += 0.34542456
            else:
                if features[7] < 0.01199996:
                    if features[3] < 0.55000019:
                        if features[12] < -16034.00000000:
                            val_sum += -0.03356953
                        else:
                            val_sum += 0.04987206
                    else:
                        if features[6] < 0.00536199:
                            val_sum += -0.29898745
                        else:
                            val_sum += -0.51430953
                else:
                    if features[3] < 0.60000014:
                        val_sum += -0.79552525
                    else:
                        val_sum += -0.44550422

    # Tree 10
    if features[6] < 0.00772615:
        if features[14] < -0.00282213:
            if features[12] < -28139.00000000:
                if features[2] < 42.00000000:
                    if features[4] < 1.32799995:
                        if features[4] < 1.10749996:
                            val_sum += 0.03216228
                        else:
                            val_sum += 0.31100214
                    else:
                        if features[7] < 0.08800029:
                            val_sum += -0.04281754
                        else:
                            val_sum += -0.45092708
                else:
                    if features[1] < 1.00000000:
                        if features[4] < 1.13771427:
                            val_sum += 0.13862528
                        else:
                            val_sum += -0.02602363
                    else:
                        if features[3] < 0.48699999:
                            val_sum += 0.48268300
                        else:
                            val_sum += 0.24873623
            else:
                if features[7] < 0.03050002:
                    if features[4] < 1.29400003:
                        if features[12] < -27896.00000000:
                            val_sum += -0.13251731
                        else:
                            val_sum += 0.01789840
                    else:
                        if features[4] < 1.30666673:
                            val_sum += 0.49452144
                        else:
                            val_sum += 0.07647906
                else:
                    if features[6] < 0.00600047:
                        if features[2] < 34.00000000:
                            val_sum += 0.00027780
                        else:
                            val_sum += -0.50310713
                    else:
                        if features[17] < 0.04761905:
                            val_sum += 0.21797602
                        else:
                            val_sum += -0.04232331
        else:
            if features[2] < 33.00000000:
                if features[4] < 1.24064517:
                    if features[4] < 1.21375000:
                        if features[4] < 1.19696975:
                            val_sum += 0.00806965
                        else:
                            val_sum += -0.04861819
                    else:
                        if features[4] < 1.22437501:
                            val_sum += 0.14501010
                        else:
                            val_sum += 0.02173246
                else:
                    if features[4] < 1.43037033:
                        if features[16] < 38567.00000000:
                            val_sum += -0.02303157
                        else:
                            val_sum += -0.05452540
                    else:
                        if features[12] < -16034.00000000:
                            val_sum += 0.02561377
                        else:
                            val_sum += -0.01687463
            else:
                if features[2] < 43.00000000:
                    if features[2] < 42.00000000:
                        if features[2] < 34.00000000:
                            val_sum += -0.54880661
                        else:
                            val_sum += 0.04601490
                    else:
                        if features[3] < 0.25000012:
                            val_sum += 0.23383929
                        else:
                            val_sum += -0.78616053
                else:
                    if features[4] < 1.22437501:
                        if features[3] < 0.15000009:
                            val_sum += -0.13495104
                        else:
                            val_sum += -0.05793743
                    else:
                        if features[12] < -9502.00000000:
                            val_sum += 0.00670390
                        else:
                            val_sum += 0.17409797
    else:
        if features[7] < 0.04800019:
            if features[11] < 15.75000000:
                if features[10] < 7.00000000:
                    if features[4] < 1.14285719:
                        if features[6] < 0.00857313:
                            val_sum += -0.27253297
                        else:
                            val_sum += 0.03573808
                    else:
                        if features[4] < 1.31200004:
                            val_sum += 0.22019561
                        else:
                            val_sum += -0.04654165
                else:
                    if features[10] < 19.00000000:
                        if features[14] < -0.00162741:
                            val_sum += -0.31246287
                        else:
                            val_sum += -0.04228781
                    else:
                        val_sum += -0.49187875
            else:
                if features[6] < 0.01137791:
                    if features[11] < 23.25000000:
                        if features[4] < 1.25225806:
                            val_sum += 0.02908885
                        else:
                            val_sum += -0.04999506
                    else:
                        if features[4] < 1.47407401:
                            val_sum += 0.03029970
                        else:
                            val_sum += 0.10678762
                else:
                    if features[4] < 1.10749996:
                        if features[12] < -28487.00000000:
                            val_sum += -0.08229847
                        else:
                            val_sum += 0.03816536
                    else:
                        if features[3] < 0.05000007:
                            val_sum += 0.32146707
                        else:
                            val_sum += 0.07423879
        else:
            if features[8] < 10.00000000:
                if features[12] < -16034.00000000:
                    if features[4] < 1.22888887:
                        if features[17] < -0.13043478:
                            val_sum += -0.03153367
                        else:
                            val_sum += 0.10685772
                    else:
                        if features[6] < 0.01010271:
                            val_sum += 0.11629760
                        else:
                            val_sum += 0.35953152
                else:
                    val_sum += -0.26095131
            else:
                if features[11] < 44.00000000:
                    if features[14] < 0.02276702:
                        if features[2] < 14.00000000:
                            val_sum += -0.95527911
                        else:
                            val_sum += -0.23983432
                    else:
                        if features[11] < 28.25000000:
                            val_sum += 0.26055139
                        else:
                            val_sum += -0.04044383
                else:
                    if features[4] < 1.24064517:
                        if features[11] < 48.25000000:
                            val_sum += 0.45047191
                        else:
                            val_sum += 0.05732622
                    else:
                        if features[7] < 0.08800029:
                            val_sum += -0.00017385
                        else:
                            val_sum += -0.31416696

    # Tree 11
    if features[6] < 0.00548438:
        if features[5] < 1.01384616:
            if features[12] < -16109.00000000:
                if features[12] < -23443.00000000:
                    if features[20] < 1.00000000:
                        if features[12] < -25093.00000000:
                            val_sum += -0.00925349
                        else:
                            val_sum += -0.08217663
                    else:
                        if features[14] < -0.00803593:
                            val_sum += -0.25370207
                        else:
                            val_sum += 0.00572561
                else:
                    if features[20] < 1.00000000:
                        if features[5] < 0.92139530:
                            val_sum += -0.04396490
                        else:
                            val_sum += 0.18263636
                    else:
                        if features[16] < 36856.00000000:
                            val_sum += -0.04594950
                        else:
                            val_sum += 0.02441284
            else:
                if features[16] < 24849.00000000:
                    if features[2] < 47.00000000:
                        if features[2] < 42.00000000:
                            val_sum += 0.00166539
                        else:
                            val_sum += -0.45904541
                    else:
                        if features[5] < 0.99388891:
                            val_sum += 0.08354541
                        else:
                            val_sum += 0.25678295
                else:
                    if features[2] < 42.00000000:
                        if features[20] < 2.00000000:
                            val_sum += -0.03925488
                        else:
                            val_sum += 0.00919827
                    else:
                        if features[2] < 43.00000000:
                            val_sum += -0.58287168
                        else:
                            val_sum += -0.03389717
        else:
            if features[4] < 1.43037033:
                if features[1] < 1.00000000:
                    if features[5] < 1.04606056:
                        if features[2] < 7.00000000:
                            val_sum += -0.06567972
                        else:
                            val_sum += 0.09946796
                    else:
                        if features[11] < 49.50000000:
                            val_sum += 0.18276975
                        else:
                            val_sum += 0.34829941
                else:
                    if features[19] < 512.82049600:
                        if features[5] < 1.21937501:
                            val_sum += -0.08191887
                        else:
                            val_sum += 0.28816771
                    else:
                        if features[20] < 2.00000000:
                            val_sum += -0.02762696
                        else:
                            val_sum += -0.05605685
            else:
                if features[19] < 3235.26831000:
                    if features[5] < 1.28258073:
                        if features[4] < 1.48000002:
                            val_sum += -0.01571091
                        else:
                            val_sum += 0.02674254
                    else:
                        if features[6] < 0.00536175:
                            val_sum += -0.25378013
                        else:
                            val_sum += 0.27337944
                else:
                    if features[12] < -10988.00000000:
                        if features[12] < -26932.00000000:
                            val_sum += 0.22734101
                        else:
                            val_sum += 0.05875267
                    else:
                        val_sum += 0.29329711
    else:
        if features[14] < 0.01351389:
            if features[5] < 1.12800002:
                if features[16] < 30385.00000000:
                    if features[12] < -10795.00000000:
                        if features[2] < 29.00000000:
                            val_sum += 0.02078270
                        else:
                            val_sum += -0.04344792
                    else:
                        if features[5] < 1.11257148:
                            val_sum += 0.01871736
                        else:
                            val_sum += 0.51449847
                else:
                    if features[16] < 37888.00000000:
                        if features[20] < 1.00000000:
                            val_sum += 0.20131864
                        else:
                            val_sum += -0.01455369
                    else:
                        if features[12] < -27343.00000000:
                            val_sum += 0.02453320
                        else:
                            val_sum += -0.02014813
            else:
                if features[5] < 1.21937501:
                    if features[4] < 1.21875000:
                        if features[19] < 338.98358200:
                            val_sum += -0.21927886
                        else:
                            val_sum += -0.02201833
                    else:
                        if features[2] < 42.00000000:
                            val_sum += -0.04723259
                        else:
                            val_sum += 0.15070882
                else:
                    if features[4] < 1.47851849:
                        if features[4] < 1.27096784:
                            val_sum += -0.19857611
                        else:
                            val_sum += 0.19806278
                    else:
                        if features[19] < 465.11514300:
                            val_sum += -0.14479129
                        else:
                            val_sum += 0.30445665
        else:
            if features[4] < 1.63000000:
                if features[4] < 1.10749996:
                    if features[11] < 100.25000000:
                        if features[11] < 47.00000000:
                            val_sum += 0.06091707
                        else:
                            val_sum += -0.00793740
                    else:
                        if features[5] < 0.93380958:
                            val_sum += 0.33623892
                        else:
                            val_sum += 0.08564122
                else:
                    if features[4] < 1.57840002:
                        if features[4] < 1.24187493:
                            val_sum += 0.14462200
                        else:
                            val_sum += 0.29101181
                    else:
                        if features[11] < 35.50000000:
                            val_sum += 0.04683542
                        else:
                            val_sum += -0.22611179
            else:
                if features[5] < 0.99641019:
                    val_sum += -0.15735574
                else:
                    val_sum += -0.42418385

    # Tree 12
    if features[12] < -15949.00000000:
        if features[12] < -23300.00000000:
            if features[20] < 1.00000000:
                if features[16] < 39348.00000000:
                    if features[4] < 1.24322593:
                        if features[4] < 1.17090917:
                            val_sum += -0.00724530
                        else:
                            val_sum += -0.21454671
                    else:
                        if features[15] < 0.28810897:
                            val_sum += -0.08534510
                        else:
                            val_sum += -0.01225926
                else:
                    if features[4] < 1.23687494:
                        if features[4] < 1.19696975:
                            val_sum += -0.02385505
                        else:
                            val_sum += 0.10166565
                    else:
                        if features[4] < 1.38142860:
                            val_sum += -0.05891930
                        else:
                            val_sum += 0.02961978
            else:
                if features[4] < 1.27290332:
                    if features[4] < 1.21187496:
                        if features[20] < 4.00000000:
                            val_sum += 0.00776273
                        else:
                            val_sum += -0.20155342
                    else:
                        if features[12] < -27834.00000000:
                            val_sum += 0.20867714
                        else:
                            val_sum += 0.05619905
                else:
                    if features[20] < 2.00000000:
                        if features[16] < 39275.00000000:
                            val_sum += -0.02125494
                        else:
                            val_sum += 0.05364212
                    else:
                        if features[12] < -24206.00000000:
                            val_sum += -0.04899077
                        else:
                            val_sum += 0.03504575
        else:
            if features[20] < 1.00000000:
                if features[15] < 0.10090820:
                    if features[12] < -16190.00000000:
                        if features[4] < 1.22187495:
                            val_sum += -0.24809237
                        else:
                            val_sum += 0.01914641
                    else:
                        if features[16] < 30434.00000000:
                            val_sum += 0.02221749
                        else:
                            val_sum += 0.20761153
                else:
                    if features[18] < 3.00000000:
                        if features[12] < -23190.00000000:
                            val_sum += -0.09719861
                        else:
                            val_sum += 0.18357189
                    else:
                        if features[4] < 1.39642859:
                            val_sum += -0.23536027
                        else:
                            val_sum += 0.03454527
            else:
                if features[12] < -22550.00000000:
                    if features[4] < 1.32400000:
                        if features[15] < 0.02788626:
                            val_sum += 0.34439856
                        else:
                            val_sum += 0.06538723
                    else:
                        if features[4] < 1.44148147:
                            val_sum += -0.05353177
                        else:
                            val_sum += 0.03801038
                else:
                    if features[4] < 1.57840002:
                        if features[4] < 0.97444451:
                            val_sum += -0.44643480
                        else:
                            val_sum += -0.04423601
                    else:
                        if features[3] < 0.25000012:
                            val_sum += 0.00642502
                        else:
                            val_sum += -0.74289030
    else:
        if features[16] < 25325.00000000:
            if features[4] < 1.26193547:
                if features[4] < 1.24187493:
                    if features[3] < 0.30000007:
                        if features[15] < 0.16087516:
                            val_sum += 0.03699006
                        else:
                            val_sum += 0.18801583
                    else:
                        if features[4] < 1.01176476:
                            val_sum += 0.09999482
                        else:
                            val_sum += -0.02979660
                else:
                    if features[14] < -0.00494365:
                        val_sum += -0.40208662
                    else:
                        if features[3] < 0.35000014:
                            val_sum += 0.23868699
                        else:
                            val_sum += 0.03845405
            else:
                if features[4] < 1.27866662:
                    if features[3] < 0.20000029:
                        if features[3] < 0.19500017:
                            val_sum += -0.16929036
                        else:
                            val_sum += 0.32903343
                    else:
                        if features[3] < 0.44999981:
                            val_sum += -0.16196482
                        else:
                            val_sum += -0.05069962
                else:
                    if features[14] < -0.00511295:
                        val_sum += 0.56460130
                    else:
                        if features[4] < 1.35724139:
                            val_sum += 0.03431349
                        else:
                            val_sum += -0.02071215
        else:
            if features[3] < 0.35000002:
                if features[18] < 1.00000000:
                    if features[15] < 0.05612932:
                        if features[4] < 1.07243240:
                            val_sum += 0.04154446
                        else:
                            val_sum += -0.06284229
                    else:
                        if features[21] < 0.60653067:
                            val_sum += 0.01435613
                        else:
                            val_sum += -0.09534388
                else:
                    if features[20] < 3.00000000:
                        if features[4] < 1.24064517:
                            val_sum += -0.02083530
                        else:
                            val_sum += -0.06417799
                    else:
                        if features[4] < 1.26516128:
                            val_sum += -0.11061641
                        else:
                            val_sum += 0.24115893
            else:
                if features[20] < 1.00000000:
                    if features[4] < 1.47407401:
                        if features[16] < 27218.00000000:
                            val_sum += -0.01800199
                        else:
                            val_sum += -0.05967927
                    else:
                        if features[6] < 0.00581117:
                            val_sum += 0.04424078
                        else:
                            val_sum += 0.15728600
                else:
                    if features[4] < 1.33793104:
                        if features[4] < 1.22888887:
                            val_sum += 0.04782434
                        else:
                            val_sum += -0.04671921
                    else:
                        if features[20] < 2.00000000:
                            val_sum += -0.00446083
                        else:
                            val_sum += 0.03520603

    # Tree 13
    if features[7] < 0.00449999:
        if features[12] < -26932.00000000:
            if features[4] < 1.53923082:
                if features[12] < -28571.00000000:
                    if features[17] < 0.04761905:
                        if features[15] < 0.05136108:
                            val_sum += 0.05520725
                        else:
                            val_sum += 0.23017295
                    else:
                        if features[7] < -0.00075000:
                            val_sum += -0.02713075
                        else:
                            val_sum += 0.08590519
                else:
                    if features[4] < 1.41857135:
                        if features[2] < 8.00000000:
                            val_sum += -0.03828858
                        else:
                            val_sum += 0.05998067
                    else:
                        if features[20] < 3.00000000:
                            val_sum += 0.01802562
                        else:
                            val_sum += -0.18036041
            else:
                if features[20] < 3.00000000:
                    if features[2] < 47.00000000:
                        val_sum += 0.15194888
                    else:
                        val_sum += 0.29903784
                else:
                    if features[5] < 0.98449999:
                        val_sum += 0.05693419
                    else:
                        if features[7] < 0.00339998:
                            val_sum += 0.01201805
                        else:
                            val_sum += -0.03524601
        else:
            if features[2] < 33.00000000:
                if features[4] < 1.53923082:
                    if features[20] < 4.00000000:
                        if features[4] < 1.08036363:
                            val_sum += 0.00160523
                        else:
                            val_sum += 0.02763940
                    else:
                        if features[17] < -0.16666667:
                            val_sum += -0.06809106
                        else:
                            val_sum += 0.13023529
                else:
                    if features[16] < 24522.00000000:
                        if features[4] < 1.68782616:
                            val_sum += 0.25063261
                        else:
                            val_sum += 0.02021125
                    else:
                        if features[12] < -22550.00000000:
                            val_sum += 0.00573782
                        else:
                            val_sum += 0.08473872
            else:
                if features[4] < 1.57840002:
                    if features[20] < 4.00000000:
                        if features[7] < 0.00366664:
                            val_sum += 0.05972310
                        else:
                            val_sum += -0.00244120
                    else:
                        if features[3] < 0.50000012:
                            val_sum += -0.03829115
                        else:
                            val_sum += -0.23159225
                else:
                    if features[4] < 1.63000000:
                        if features[6] < 0.00536196:
                            val_sum += -0.17314962
                        else:
                            val_sum += -0.50488460
                    else:
                        if features[6] < 0.00509248:
                            val_sum += 0.20482477
                        else:
                            val_sum += -0.01887236
    else:
        if features[12] < -16034.00000000:
            if features[12] < -23300.00000000:
                if features[20] < 1.00000000:
                    if features[16] < 39348.00000000:
                        if features[4] < 1.24774194:
                            val_sum += -0.15408748
                        else:
                            val_sum += -0.05561078
                    else:
                        if features[4] < 1.23687494:
                            val_sum += 0.01719961
                        else:
                            val_sum += -0.03096606
                else:
                    if features[2] < 29.00000000:
                        if features[12] < -25581.00000000:
                            val_sum += -0.04624784
                        else:
                            val_sum += 0.01214831
                    else:
                        if features[20] < 4.00000000:
                            val_sum += 0.02423008
                        else:
                            val_sum += -0.17822792
            else:
                if features[20] < 1.00000000:
                    if features[5] < 1.10333335:
                        if features[5] < 1.02410257:
                            val_sum += 0.11566200
                        else:
                            val_sum += 0.25083649
                    else:
                        if features[4] < 1.24064517:
                            val_sum += -0.27471617
                        else:
                            val_sum += -0.06689404
                else:
                    if features[12] < -22022.00000000:
                        if features[2] < 14.00000000:
                            val_sum += 0.17386194
                        else:
                            val_sum += -0.00625361
                    else:
                        if features[2] < 30.00000000:
                            val_sum += -0.05226994
                        else:
                            val_sum += -0.26565129
        else:
            if features[2] < 29.00000000:
                if features[4] < 1.40071428:
                    if features[4] < 1.23214293:
                        if features[4] < 1.21875000:
                            val_sum += 0.01116574
                        else:
                            val_sum += 0.18939923
                    else:
                        if features[4] < 1.30533326:
                            val_sum += -0.03276229
                        else:
                            val_sum += 0.00721741
                else:
                    if features[4] < 1.45185184:
                        if features[6] < 0.00603613:
                            val_sum += 0.13073337
                        else:
                            val_sum += 0.20642252
                    else:
                        val_sum += -0.10287225
            else:
                if features[12] < -10795.00000000:
                    if features[7] < 0.03700014:
                        if features[20] < 2.00000000:
                            val_sum += -0.03138999
                        else:
                            val_sum += -0.08531827
                    else:
                        if features[5] < 0.89674413:
                            val_sum += -0.65274501
                        else:
                            val_sum += -0.18507427
                else:
                    if features[3] < 0.05000007:
                        if features[4] < 1.06449997:
                            val_sum += 0.08996056
                        else:
                            val_sum += 0.47264797
                    else:
                        if features[5] < 1.16666663:
                            val_sum += 0.00876179
                        else:
                            val_sum += -0.09932520

    # Tree 14
    if features[12] < -28571.00000000:
        if features[11] < 17.00000000:
            if features[19] < 1200.00000000:
                if features[17] < -0.04761905:
                    if features[14] < -0.00095946:
                        if features[12] < -28716.00000000:
                            val_sum += 0.10795413
                        else:
                            val_sum += 0.33072746
                    else:
                        if features[8] < 9.00000000:
                            val_sum += -0.01360728
                        else:
                            val_sum += 0.16047896
                else:
                    if features[17] < -0.04000000:
                        val_sum += -0.51082331
                    else:
                        if features[14] < -0.00162741:
                            val_sum += -0.13543977
                        else:
                            val_sum += 0.00159285
            else:
                if features[15] < 0.10167771:
                    if features[11] < 10.75000000:
                        val_sum += 0.12154572
                    else:
                        if features[2] < 30.00000000:
                            val_sum += 0.04130947
                        else:
                            val_sum += -0.04669801
                else:
                    if features[2] < 29.00000000:
                        val_sum += 0.09085032
                    else:
                        val_sum += 0.35035995
        else:
            if features[5] < 1.04324317:
                if features[2] < 34.00000000:
                    if features[2] < 33.00000000:
                        if features[14] < -0.00134462:
                            val_sum += -0.02019745
                        else:
                            val_sum += 0.08192979
                    else:
                        if features[6] < 0.01078234:
                            val_sum += -0.32226327
                        else:
                            val_sum += -0.10879212
                else:
                    if features[7] < 0.01500003:
                        if features[6] < 0.00603624:
                            val_sum += -0.06850445
                        else:
                            val_sum += 0.17423895
                    else:
                        if features[2] < 35.00000000:
                            val_sum += 0.38140324
                        else:
                            val_sum += 0.18601067
            else:
                if features[7] < 0.04800019:
                    if features[7] < 0.02866661:
                        if features[19] < 583.32910200:
                            val_sum += 0.09665628
                        else:
                            val_sum += 0.26149288
                    else:
                        if features[6] < 0.00738772:
                            val_sum += 0.45135662
                        else:
                            val_sum += 0.09897245
                else:
                    if features[15] < 0.02673794:
                        if features[11] < 17.50000000:
                            val_sum += -0.04938300
                        else:
                            val_sum += 0.21274309
                    else:
                        if features[5] < 1.13428569:
                            val_sum += 0.12066382
                        else:
                            val_sum += -0.17279764
    else:
        if features[2] < 57.00000000:
            if features[2] < 43.00000000:
                if features[2] < 42.00000000:
                    if features[7] < 0.02040009:
                        if features[6] < 0.00574727:
                            val_sum += -0.00865716
                        else:
                            val_sum += 0.00906303
                    else:
                        if features[5] < 1.10228574:
                            val_sum += 0.01242608
                        else:
                            val_sum += -0.06312770
                else:
                    if features[15] < 0.14409222:
                        if features[11] < 35.50000000:
                            val_sum += 0.38350293
                        else:
                            val_sum += -0.00946277
                    else:
                        if features[3] < 0.50000012:
                            val_sum += -0.66807610
                        else:
                            val_sum += -0.19121449
            else:
                if features[6] < 0.00699928:
                    if features[12] < -9552.00000000:
                        if features[15] < 0.19553074:
                            val_sum += -0.01422760
                        else:
                            val_sum += 0.03965194
                    else:
                        if features[5] < 1.04736841:
                            val_sum += 0.07356123
                        else:
                            val_sum += 0.35259840
                else:
                    if features[5] < 1.28258073:
                        if features[20] < 3.00000000:
                            val_sum += 0.12830107
                        else:
                            val_sum += 0.02980582
                    else:
                        val_sum += -0.27902141
        else:
            if features[12] < -10384.00000000:
                if features[7] < 0.01066664:
                    if features[14] < -0.00065586:
                        if features[15] < 0.19553074:
                            val_sum += -0.06717031
                        else:
                            val_sum += 0.02937133
                    else:
                        if features[7] < 0.00479998:
                            val_sum += 0.09863139
                        else:
                            val_sum += -0.00900143
                else:
                    if features[12] < -15628.00000000:
                        if features[3] < 0.10000014:
                            val_sum += -0.16012832
                        else:
                            val_sum += -0.08012266
                    else:
                        if features[12] < -13427.00000000:
                            val_sum += -0.01022607
                        else:
                            val_sum += -0.10840660
            else:
                if features[3] < 0.10000014:
                    if features[11] < 38.25000000:
                        val_sum += 0.19717172
                    else:
                        val_sum += -0.33250880
                else:
                    if features[5] < 1.06162155:
                        if features[6] < 0.00738772:
                            val_sum += -0.33403781
                        else:
                            val_sum += -0.11386428
                    else:
                        val_sum += 0.10677919

    # Tree 15
    if features[5] < 1.01230764:
        if features[14] < -0.00026317:
            if features[5] < 0.96088886:
                if features[15] < 0.02788626:
                    if features[20] < 4.00000000:
                        if features[12] < -12349.00000000:
                            val_sum += -0.55777872
                        else:
                            val_sum += -0.02898632
                    else:
                        if features[5] < 0.94428575:
                            val_sum += 0.02194603
                        else:
                            val_sum += 0.19276337
                else:
                    if features[3] < 0.19999993:
                        if features[12] < -26800.00000000:
                            val_sum += 0.19526386
                        else:
                            val_sum += 0.03304261
                    else:
                        if features[5] < 0.92511624:
                            val_sum += -0.00403492
                        else:
                            val_sum += 0.02802745
            else:
                if features[20] < 4.00000000:
                    if features[14] < -0.00511295:
                        if features[7] < 0.00854540:
                            val_sum += 0.05734067
                        else:
                            val_sum += -0.51896632
                    else:
                        if features[16] < 30554.00000000:
                            val_sum += -0.01358765
                        else:
                            val_sum += 0.00844647
                else:
                    if features[14] < -0.00036316:
                        if features[4] < 1.11812496:
                            val_sum += 0.05953130
                        else:
                            val_sum += -0.19923048
                    else:
                        val_sum += -1.00117517
        else:
            if features[15] < 0.13789299:
                if features[15] < 0.13102725:
                    if features[5] < 0.89674413:
                        if features[6] < 0.00800047:
                            val_sum += -0.54593450
                        else:
                            val_sum += -0.05464492
                    else:
                        if features[12] < -9329.00000000:
                            val_sum += 0.01857626
                        else:
                            val_sum += -0.04564383
                else:
                    if features[20] < 4.00000000:
                        if features[11] < 24.75000000:
                            val_sum += -0.14221774
                        else:
                            val_sum += -0.02386736
                    else:
                        if features[7] < 0.00299996:
                            val_sum += -0.20592892
                        else:
                            val_sum += -0.49248016
            else:
                if features[4] < 1.24322593:
                    if features[15] < 0.15082960:
                        if features[12] < -10876.00000000:
                            val_sum += 0.11902435
                        else:
                            val_sum += 0.52138650
                    else:
                        if features[14] < 0.00122134:
                            val_sum += 0.05145663
                        else:
                            val_sum += 0.12101123
                else:
                    if features[7] < 0.00230770:
                        if features[4] < 1.24774194:
                            val_sum += -0.00176040
                        else:
                            val_sum += 0.09562159
                    else:
                        if features[12] < -21913.00000000:
                            val_sum += 0.03056066
                        else:
                            val_sum += -0.00240887
    else:
        if features[6] < 0.00751042:
            if features[12] < -23190.00000000:
                if features[20] < 1.00000000:
                    if features[12] < -24904.00000000:
                        if features[15] < 0.02673794:
                            val_sum += -0.28264114
                        else:
                            val_sum += -0.02817859
                    else:
                        if features[4] < 1.29733336:
                            val_sum += -0.11373288
                        else:
                            val_sum += -0.04593704
                else:
                    if features[12] < -28316.00000000:
                        if features[4] < 1.10749996:
                            val_sum += -0.05899175
                        else:
                            val_sum += 0.09587616
                    else:
                        if features[12] < -26002.00000000:
                            val_sum += -0.03593957
                        else:
                            val_sum += 0.00138849
            else:
                if features[12] < -16034.00000000:
                    if features[20] < 1.00000000:
                        if features[5] < 1.10228574:
                            val_sum += 0.19862901
                        else:
                            val_sum += -0.07577146
                    else:
                        if features[14] < -0.00147092:
                            val_sum += -0.12321170
                        else:
                            val_sum += -0.02370394
                else:
                    if features[12] < -10122.00000000:
                        if features[14] < -0.00074813:
                            val_sum += -0.03333743
                        else:
                            val_sum += -0.01391456
                    else:
                        if features[4] < 1.33379304:
                            val_sum += 0.05464256
                        else:
                            val_sum += -0.01875360
        else:
            if features[6] < 0.02240002:
                if features[15] < 0.05007512:
                    if features[4] < 1.36896551:
                        if features[4] < 1.30066669:
                            val_sum += -0.03769655
                        else:
                            val_sum += 0.36833116
                    else:
                        if features[17] < 0.10000000:
                            val_sum += -0.28814781
                        else:
                            val_sum += -0.05470407
                else:
                    if features[5] < 1.21937501:
                        if features[14] < -0.00483268:
                            val_sum += 0.31670499
                        else:
                            val_sum += 0.01507064
                    else:
                        if features[14] < 0.00193670:
                            val_sum += -0.09789452
                        else:
                            val_sum += 0.18592843
            else:
                if features[15] < 0.05035248:
                    if features[17] < 0.10000000:
                        if features[8] < 11.00000000:
                            val_sum += 0.02951249
                        else:
                            val_sum += 0.16059032
                    else:
                        if features[10] < 17.00000000:
                            val_sum += -0.13669899
                        else:
                            val_sum += 0.06438741
                else:
                    if features[4] < 1.12742865:
                        if features[7] < 0.00160001:
                            val_sum += 0.09380458
                        else:
                            val_sum += -0.04872536
                    else:
                        if features[12] < -27618.00000000:
                            val_sum += 0.17624787
                        else:
                            val_sum += 0.30363351

    # Tree 16
    if features[4] < 1.24562502:
        if features[2] < 56.00000000:
            if features[5] < 1.16666663:
                if features[5] < 1.14999998:
                    if features[3] < 0.10000038:
                        if features[2] < 13.00000000:
                            val_sum += 0.02978295
                        else:
                            val_sum += -0.04026206
                    else:
                        if features[12] < -27253.00000000:
                            val_sum += 0.04883768
                        else:
                            val_sum += 0.01320415
                else:
                    if features[12] < -10703.00000000:
                        if features[5] < 1.15470588:
                            val_sum += 0.20447803
                        else:
                            val_sum += 0.00321854
                    else:
                        if features[6] < 0.01419884:
                            val_sum += 0.38488683
                        else:
                            val_sum += 0.13694730
            else:
                if features[12] < -25015.00000000:
                    if features[3] < 0.05000007:
                        if features[14] < 0.00834292:
                            val_sum += 0.07126411
                        else:
                            val_sum += 0.24638660
                    else:
                        if features[12] < -26358.00000000:
                            val_sum += -0.13651197
                        else:
                            val_sum += 0.04663860
                else:
                    if features[4] < 1.22888887:
                        if features[15] < 0.02586657:
                            val_sum += -0.21911869
                        else:
                            val_sum += -0.07397003
                    else:
                        if features[4] < 1.23874998:
                            val_sum += 0.12926512
                        else:
                            val_sum += -0.16099344
        else:
            if features[17] < 0.10000000:
                if features[12] < -10593.00000000:
                    if features[4] < 1.16148138:
                        if features[12] < -11215.00000000:
                            val_sum += -0.11904503
                        else:
                            val_sum += 0.12831861
                    else:
                        if features[4] < 1.17777777:
                            val_sum += -0.04664343
                        else:
                            val_sum += 0.02310522
                else:
                    if features[3] < 0.10000014:
                        val_sum += 0.09471125
                    else:
                        if features[6] < 0.00671151:
                            val_sum += -0.28864238
                        else:
                            val_sum += -0.14101696
            else:
                if features[12] < -9830.00000000:
                    if features[11] < 37.75000000:
                        if features[12] < -10086.00000000:
                            val_sum += -0.03541764
                        else:
                            val_sum += 0.18904479
                    else:
                        if features[12] < -10925.00000000:
                            val_sum += -0.04532732
                        else:
                            val_sum += -0.26120138
                else:
                    if features[11] < 30.75000000:
                        val_sum += 0.11056104
                    else:
                        val_sum += 0.49737203
    else:
        if features[2] < 43.00000000:
            if features[2] < 42.00000000:
                if features[4] < 1.29400003:
                    if features[12] < -25721.00000000:
                        if features[13] < 2.00000000:
                            val_sum += 0.12158766
                        else:
                            val_sum += -0.08180622
                    else:
                        if features[12] < -13486.00000000:
                            val_sum += 0.01329709
                        else:
                            val_sum += -0.04472614
                else:
                    if features[4] < 1.35034478:
                        if features[12] < -10198.00000000:
                            val_sum += 0.00597163
                        else:
                            val_sum += 0.20956154
                    else:
                        if features[4] < 1.38000000:
                            val_sum += -0.03042769
                        else:
                            val_sum += -0.00064281
            else:
                if features[5] < 1.08444452:
                    if features[3] < 0.55000019:
                        if features[5] < 0.97846150:
                            val_sum += -0.64597827
                        else:
                            val_sum += -1.00831819
                    else:
                        if features[6] < 0.00552999:
                            val_sum += -0.11918428
                        else:
                            val_sum += -0.60160184
                else:
                    if features[5] < 1.09388888:
                        if features[12] < -10830.00000000:
                            val_sum += -0.20894833
                        else:
                            val_sum += -0.04159704
                    else:
                        if features[7] < 0.04800019:
                            val_sum += 0.06680817
                        else:
                            val_sum += -0.22549161
        else:
            if features[12] < -24595.00000000:
                if features[12] < -25858.00000000:
                    if features[15] < 0.20020019:
                        if features[5] < 1.09833336:
                            val_sum += -0.05318373
                        else:
                            val_sum += 0.11397005
                    else:
                        if features[14] < -0.00193449:
                            val_sum += 0.15523742
                        else:
                            val_sum += 0.05771028
                else:
                    if features[4] < 1.28774202:
                        if features[14] < -0.00282213:
                            val_sum += 0.11632199
                        else:
                            val_sum += 0.26407096
                    else:
                        if features[2] < 44.00000000:
                            val_sum += 0.06969132
                        else:
                            val_sum += -0.00595221
            else:
                if features[12] < -16190.00000000:
                    if features[12] < -24106.00000000:
                        if features[4] < 1.29096770:
                            val_sum += 0.19632663
                        else:
                            val_sum += -0.04364479
                    else:
                        if features[2] < 44.00000000:
                            val_sum += 0.10832518
                        else:
                            val_sum += -0.07422255
                else:
                    if features[12] < -16154.00000000:
                        val_sum += 0.38461167
                    else:
                        if features[15] < 0.24916947:
                            val_sum += 0.02704769
                        else:
                            val_sum += 0.10140794

    # Tree 17
    if features[14] < -0.00317945:
        if features[12] < -27253.00000000:
            if features[6] < 0.00806439:
                if features[12] < -27298.00000000:
                    if features[14] < -0.00803593:
                        if features[3] < 0.20000029:
                            val_sum += -0.95666695
                        else:
                            val_sum += 0.00578168
                    else:
                        if features[5] < 0.95238102:
                            val_sum += -0.03404902
                        else:
                            val_sum += 0.10361242
                else:
                    if features[14] < -0.00511295:
                        val_sum += 0.53446734
                    else:
                        if features[3] < 0.60000014:
                            val_sum += -0.08767710
                        else:
                            val_sum += 0.07214943
            else:
                if features[3] < 0.19500017:
                    val_sum += -0.58226669
                else:
                    if features[9] < 9.00000000:
                        if features[4] < 1.09611118:
                            val_sum += 0.06323977
                        else:
                            val_sum += 0.01759872
                    else:
                        val_sum += -0.14778304
        else:
            if features[12] < -27220.00000000:
                if features[3] < 0.10000014:
                    val_sum += -0.89465159
                else:
                    if features[5] < 0.96950000:
                        val_sum += 0.19470479
                    else:
                        if features[6] < 0.00536165:
                            val_sum += -0.04738881
                        else:
                            val_sum += 0.02460787
            else:
                if features[20] < 3.00000000:
                    if features[6] < 0.00502541:
                        if features[4] < 1.24774194:
                            val_sum += -0.17129257
                        else:
                            val_sum += -0.02250302
                    else:
                        if features[12] < -15985.00000000:
                            val_sum += -0.00654489
                        else:
                            val_sum += 0.04289761
                else:
                    if features[2] < 35.00000000:
                        if features[12] < -27157.00000000:
                            val_sum += 0.40331245
                        else:
                            val_sum += 0.03425391
                    else:
                        if features[12] < -13281.00000000:
                            val_sum += 0.11712595
                        else:
                            val_sum += 0.36133272
    else:
        if features[2] < 33.00000000:
            if features[4] < 1.24322593:
                if features[4] < 1.21687496:
                    if features[7] < 0.03300020:
                        if features[4] < 1.11812496:
                            val_sum += -0.00784876
                        else:
                            val_sum += 0.01729089
                    else:
                        if features[16] < 30590.00000000:
                            val_sum += 0.03671271
                        else:
                            val_sum += -0.09772387
                else:
                    if features[12] < -26714.00000000:
                        if features[5] < 1.12235296:
                            val_sum += 0.11072759
                        else:
                            val_sum += 0.23034544
                    else:
                        if features[4] < 1.22437501:
                            val_sum += 0.10584424
                        else:
                            val_sum += 0.00365153
            else:
                if features[4] < 1.47851849:
                    if features[1] < 1.00000000:
                        if features[6] < 0.00509248:
                            val_sum += 0.03383690
                        else:
                            val_sum += 0.33937213
                    else:
                        if features[5] < 0.98666668:
                            val_sum += 0.01000712
                        else:
                            val_sum += -0.00962135
                else:
                    if features[15] < 0.05189415:
                        if features[11] < 28.75000000:
                            val_sum += 0.15146385
                        else:
                            val_sum += -0.23486351
                    else:
                        if features[12] < -26800.00000000:
                            val_sum += 0.15285350
                        else:
                            val_sum += 0.03383669
        else:
            if features[2] < 34.00000000:
                if features[7] < 0.00533326:
                    if features[6] < 0.00574720:
                        if features[4] < 1.43777776:
                            val_sum += -0.08988892
                        else:
                            val_sum += 0.09838504
                    else:
                        if features[15] < 0.05930495:
                            val_sum += -0.00129912
                        else:
                            val_sum += -0.35263529
                else:
                    if features[13] < 2.00000000:
                        val_sum += 0.27941260
                    else:
                        if features[3] < 0.35000014:
                            val_sum += -0.65380794
                        else:
                            val_sum += -0.25566995
            else:
                if features[2] < 43.00000000:
                    if features[2] < 42.00000000:
                        if features[5] < 1.05783784:
                            val_sum += 0.06034587
                        else:
                            val_sum += -0.20498460
                    else:
                        if features[5] < 1.08444452:
                            val_sum += -0.44161776
                        else:
                            val_sum += -0.09273475
                else:
                    if features[4] < 1.26064515:
                        if features[6] < 0.00671151:
                            val_sum += -0.03532508
                        else:
                            val_sum += 0.02390681
                    else:
                        if features[5] < 1.28258073:
                            val_sum += 0.04276566
                        else:
                            val_sum += -0.26007095

    # Tree 18
    if features[14] < 0.00173366:
        if features[5] < 1.01589739:
            if features[20] < 4.00000000:
                if features[14] < -0.00042092:
                    if features[2] < 43.00000000:
                        if features[2] < 42.00000000:
                            val_sum += -0.00159603
                        else:
                            val_sum += -0.21544622
                    else:
                        if features[16] < 25195.00000000:
                            val_sum += 0.14121226
                        else:
                            val_sum += 0.01032144
                else:
                    if features[15] < 0.05764353:
                        if features[15] < 0.05612932:
                            val_sum += -0.02552216
                        else:
                            val_sum += -0.39835632
                    else:
                        if features[16] < 30434.00000000:
                            val_sum += 0.00375452
                        else:
                            val_sum += 0.02660416
            else:
                if features[0] < 2.00000000:
                    if features[7] < 0.01000009:
                        if features[11] < 42.25000000:
                            val_sum += 0.07856493
                        else:
                            val_sum += 0.03209346
                    else:
                        val_sum += 0.22457263
                else:
                    if features[2] < 34.00000000:
                        if features[14] < -0.00213673:
                            val_sum += -0.05552707
                        else:
                            val_sum += -0.27236614
                    else:
                        if features[5] < 0.93380958:
                            val_sum += -0.11763781
                        else:
                            val_sum += 0.02481289
        else:
            if features[5] < 1.21937501:
                if features[5] < 1.16411757:
                    if features[3] < 0.05000007:
                        if features[17] < -0.04761905:
                            val_sum += -0.02423018
                        else:
                            val_sum += 0.23416974
                    else:
                        if features[16] < 24486.00000000:
                            val_sum += 0.02424897
                        else:
                            val_sum += -0.00787827
                else:
                    if features[15] < 0.07591092:
                        if features[16] < 24059.00000000:
                            val_sum += -0.21132599
                        else:
                            val_sum += -0.07041986
                    else:
                        if features[7] < 0.01650008:
                            val_sum += -0.02833999
                        else:
                            val_sum += 0.02258226
            else:
                if features[17] < -0.17647059:
                    if features[2] < 29.00000000:
                        val_sum += 0.17606689
                    else:
                        if features[16] < 37843.00000000:
                            val_sum += -0.09367345
                        else:
                            val_sum += -0.29332402
                else:
                    if features[8] < 12.00000000:
                        if features[16] < 42483.00000000:
                            val_sum += 0.16687872
                        else:
                            val_sum += -0.11996386
                    else:
                        if features[7] < 0.02466675:
                            val_sum += 0.03673941
                        else:
                            val_sum += -0.11183323
    else:
        if features[9] < 41.00000000:
            if features[15] < 0.02586657:
                if features[20] < 1.00000000:
                    if features[7] < 0.03700014:
                        if features[3] < 0.05000019:
                            val_sum += 0.20174491
                        else:
                            val_sum += -0.13160902
                    else:
                        if features[5] < 1.13714290:
                            val_sum += 0.16706070
                        else:
                            val_sum += -0.10770167
                else:
                    if features[16] < 25276.00000000:
                        if features[3] < 0.05000007:
                            val_sum += 0.35041699
                        else:
                            val_sum += 0.03886441
                    else:
                        if features[2] < 29.00000000:
                            val_sum += -0.03394111
                        else:
                            val_sum += -0.18224868
            else:
                if features[2] < 30.00000000:
                    if features[5] < 0.93809527:
                        if features[9] < 11.00000000:
                            val_sum += 0.01405641
                        else:
                            val_sum += -0.38224021
                    else:
                        if features[3] < 0.15000009:
                            val_sum += 0.07843151
                        else:
                            val_sum += 0.03274330
                else:
                    if features[14] < 0.00834292:
                        if features[5] < 1.10666668:
                            val_sum += 0.01247183
                        else:
                            val_sum += -0.02910550
                    else:
                        if features[11] < 70.00000000:
                            val_sum += 0.06021443
                        else:
                            val_sum += -0.07443357
        else:
            if features[14] < 0.01351389:
                if features[2] < 9.00000000:
                    val_sum += -0.12240358
                else:
                    val_sum += -0.22718363
            else:
                if features[21] < 0.36787945:
                    val_sum += -0.06287612
                else:
                    val_sum += -0.00304820

    # Tree 19
    if features[6] < 0.00522719:
        if features[16] < 38343.00000000:
            if features[16] < 30554.00000000:
                if features[15] < 0.10235411:
                    if features[5] < 1.19090915:
                        if features[4] < 1.13357151:
                            val_sum += -0.02052388
                        else:
                            val_sum += 0.07314240
                    else:
                        if features[4] < 1.28933334:
                            val_sum += -0.16052163
                        else:
                            val_sum += 0.00010289
                else:
                    if features[15] < 0.12101652:
                        if features[4] < 1.22888887:
                            val_sum += 0.00760612
                        else:
                            val_sum += -0.12189548
                    else:
                        if features[4] < 1.53923082:
                            val_sum += -0.01136056
                        else:
                            val_sum += 0.05523491
            else:
                if features[20] < 1.00000000:
                    if features[12] < -23190.00000000:
                        if features[15] < 0.25826445:
                            val_sum += -0.05832953
                        else:
                            val_sum += -0.00415679
                    else:
                        if features[5] < 1.09657145:
                            val_sum += 0.11150030
                        else:
                            val_sum += -0.02098866
                else:
                    if features[6] < 0.00502484:
                        if features[2] < 30.00000000:
                            val_sum += 0.09044499
                        else:
                            val_sum += 0.42430621
                    else:
                        if features[4] < 1.38142860:
                            val_sum += 0.01304279
                        else:
                            val_sum += -0.03395843
        else:
            if features[4] < 1.45407414:
                if features[5] < 1.01179492:
                    if features[3] < 0.15000009:
                        if features[19] < 80.35705570:
                            val_sum += 0.27062765
                        else:
                            val_sum += 0.04390795
                    else:
                        if features[5] < 0.95599997:
                            val_sum += 0.01074581
                        else:
                            val_sum += -0.01692731
                else:
                    if features[11] < 61.75000000:
                        if features[20] < 4.00000000:
                            val_sum += -0.02972424
                        else:
                            val_sum += -0.17939332
                    else:
                        if features[12] < -25131.00000000:
                            val_sum += 0.04907463
                        else:
                            val_sum += -0.06085639
            else:
                if features[12] < -26179.00000000:
                    if features[2] < 49.00000000:
                        if features[20] < 1.00000000:
                            val_sum += 0.03482537
                        else:
                            val_sum += -0.04338421
                    else:
                        if features[7] < 0.02266681:
                            val_sum += 0.20980567
                        else:
                            val_sum += 0.03792052
                else:
                    if features[4] < 1.48296297:
                        if features[4] < 1.46592593:
                            val_sum += 0.02118372
                        else:
                            val_sum += 0.06700379
                    else:
                        if features[5] < 1.13714290:
                            val_sum += -0.00069173
                        else:
                            val_sum += -0.12576634
    else:
        if features[5] < 1.19090915:
            if features[5] < 1.16411757:
                if features[2] < 58.00000000:
                    if features[15] < 0.02673794:
                        if features[3] < 0.05000007:
                            val_sum += 0.04611608
                        else:
                            val_sum += -0.07090096
                    else:
                        if features[15] < 0.07637479:
                            val_sum += 0.02102037
                        else:
                            val_sum += 0.00249682
                else:
                    if features[12] < -10593.00000000:
                        if features[7] < 0.01733346:
                            val_sum += -0.02883411
                        else:
                            val_sum += -0.16167530
                    else:
                        if features[3] < 0.10000014:
                            val_sum += 0.18087216
                        else:
                            val_sum += -0.19172868
            else:
                if features[15] < 0.12774655:
                    if features[10] < 21.00000000:
                        if features[12] < -10925.00000000:
                            val_sum += -0.05335826
                        else:
                            val_sum += -0.14288846
                    else:
                        val_sum += 0.28086859
                else:
                    if features[4] < 1.47407401:
                        if features[15] < 0.13102725:
                            val_sum += 0.04422645
                        else:
                            val_sum += -0.03035391
                    else:
                        if features[12] < -25244.00000000:
                            val_sum += 0.17741717
                        else:
                            val_sum += 0.00430253
        else:
            if features[19] < 132.35287500:
                if features[11] < 66.25000000:
                    if features[6] < 0.03150054:
                        if features[12] < -12299.00000000:
                            val_sum += -0.14716634
                        else:
                            val_sum += 0.07892440
                    else:
                        val_sum += 0.23805328
                else:
                    val_sum += 0.28375021
            else:
                if features[3] < 0.05000007:
                    if features[12] < -14893.00000000:
                        if features[4] < 1.37172401:
                            val_sum += 0.13477437
                        else:
                            val_sum += -0.19528124
                    else:
                        if features[7] < 0.02720004:
                            val_sum += 0.09706544
                        else:
                            val_sum += 0.44137225
                else:
                    if features[4] < 1.30533326:
                        if features[4] < 1.24562502:
                            val_sum += 0.47425023
                        else:
                            val_sum += -0.03737476
                    else:
                        if features[4] < 1.41071427:
                            val_sum += 0.12880248
                        else:
                            val_sum += 0.03269217

    # Tree 20
    if features[5] < 0.96088886:
        if features[5] < 0.93380958:
            if features[12] < -23087.00000000:
                if features[15] < 0.05007512:
                    if features[5] < 0.90684205:
                        val_sum += -0.34537750
                    else:
                        val_sum += -0.04608658
                else:
                    if features[7] < 0.00699995:
                        if features[12] < -23443.00000000:
                            val_sum += 0.01043282
                        else:
                            val_sum += 0.10759093
                    else:
                        if features[18] < 1.00000000:
                            val_sum += -0.04288857
                        else:
                            val_sum += 0.11519998
            else:
                if features[12] < -15597.00000000:
                    if features[12] < -15628.00000000:
                        if features[15] < 0.04007218:
                            val_sum += -0.28828955
                        else:
                            val_sum += -0.04157739
                    else:
                        val_sum += -0.63780534
                else:
                    if features[15] < 0.08064515:
                        if features[12] < -9899.00000000:
                            val_sum += -0.03205811
                        else:
                            val_sum += 0.22678246
                    else:
                        if features[12] < -9218.00000000:
                            val_sum += -0.01224863
                        else:
                            val_sum += -0.58219093
        else:
            if features[7] < 0.00866671:
                if features[19] < 1153.84814000:
                    if features[19] < 1153.83997000:
                        if features[5] < 0.93809527:
                            val_sum += 0.17425039
                        else:
                            val_sum += 0.04632983
                    else:
                        val_sum += 0.30614692
                else:
                    if features[1] < 1.00000000:
                        if features[5] < 0.94619054:
                            val_sum += -0.10606344
                        else:
                            val_sum += 0.03245297
                    else:
                        if features[4] < 1.01176476:
                            val_sum += 0.09498014
                        else:
                            val_sum += 0.03063745
            else:
                if features[9] < 12.00000000:
                    if features[13] < 2.00000000:
                        if features[6] < 0.00522716:
                            val_sum += -0.09851413
                        else:
                            val_sum += 0.10785443
                    else:
                        if features[5] < 0.95853663:
                            val_sum += 0.00828670
                        else:
                            val_sum += -0.08746758
                else:
                    if features[9] < 13.00000000:
                        if features[12] < -28015.00000000:
                            val_sum += -0.91747421
                        else:
                            val_sum += -0.26807022
                    else:
                        if features[9] < 26.00000000:
                            val_sum += 0.00232357
                        else:
                            val_sum += -0.18280138
    else:
        if features[12] < -24206.00000000:
            if features[4] < 1.38142860:
                if features[4] < 1.26709676:
                    if features[11] < 33.50000000:
                        if features[19] < 7777.79443000:
                            val_sum += -0.00961010
                        else:
                            val_sum += -0.48906693
                    else:
                        if features[12] < -27580.00000000:
                            val_sum += 0.05707679
                        else:
                            val_sum += 0.00818503
                else:
                    if features[18] < 3.00000000:
                        if features[4] < 1.28774202:
                            val_sum += -0.05821129
                        else:
                            val_sum += -0.01657648
                    else:
                        if features[12] < -26002.00000000:
                            val_sum += -0.01251520
                        else:
                            val_sum += 0.08032101
            else:
                if features[4] < 1.41071427:
                    if features[12] < -25179.00000000:
                        if features[12] < -27618.00000000:
                            val_sum += 0.01384643
                        else:
                            val_sum += 0.08414406
                    else:
                        if features[4] < 1.40571439:
                            val_sum += -0.07218412
                        else:
                            val_sum += 0.00868920
                else:
                    if features[4] < 1.45407414:
                        if features[5] < 1.05666673:
                            val_sum += -0.03121654
                        else:
                            val_sum += 0.00453879
                    else:
                        if features[12] < -26112.00000000:
                            val_sum += -0.00925107
                        else:
                            val_sum += 0.05499026
        else:
            if features[16] < 30434.00000000:
                if features[16] < 25195.00000000:
                    if features[5] < 1.11257148:
                        if features[5] < 0.97729725:
                            val_sum += 0.07203195
                        else:
                            val_sum += -0.00692836
                    else:
                        if features[5] < 1.13235283:
                            val_sum += 0.45692679
                        else:
                            val_sum += -0.01074949
                else:
                    if features[4] < 1.31866670:
                        if features[4] < 1.24064517:
                            val_sum += -0.00717168
                        else:
                            val_sum += -0.03080146
                    else:
                        if features[4] < 1.32400000:
                            val_sum += 0.05592662
                        else:
                            val_sum += -0.00454683
            else:
                if features[4] < 1.34482753:
                    if features[5] < 1.10166669:
                        if features[18] < 3.00000000:
                            val_sum += 0.05922642
                        else:
                            val_sum += -0.03123594
                    else:
                        if features[5] < 1.11470580:
                            val_sum += -0.10933647
                        else:
                            val_sum += 0.00188228
                else:
                    if features[5] < 1.11470580:
                        if features[15] < 0.18144117:
                            val_sum += 0.11821194
                        else:
                            val_sum += -0.00413263
                    else:
                        if features[5] < 1.16411757:
                            val_sum += -0.07818270
                        else:
                            val_sum += 0.02426093

    # Tree 21
    if features[12] < -28571.00000000:
        if features[4] < 1.10749996:
            if features[15] < 0.02053386:
                if features[5] < 1.02461541:
                    if features[2] < 19.00000000:
                        val_sum += 0.26749292
                    else:
                        val_sum += 0.12202833
                else:
                    val_sum += 0.00331631
            else:
                if features[15] < 0.02673794:
                    if features[14] < -0.00282213:
                        val_sum += 0.31567001
                    else:
                        if features[5] < 0.96829271:
                            val_sum += -0.38874498
                        else:
                            val_sum += -0.09770855
                else:
                    if features[19] < 208.33555600:
                        if features[11] < 45.50000000:
                            val_sum += 0.02569235
                        else:
                            val_sum += 0.16870055
                    else:
                        if features[19] < 238.09524500:
                            val_sum += -0.61116302
                        else:
                            val_sum += -0.02246482
        else:
            if features[4] < 1.33517241:
                if features[20] < 1.00000000:
                    if features[12] < -28775.00000000:
                        if features[6] < 0.00603647:
                            val_sum += 0.14630859
                        else:
                            val_sum += -0.00277101
                    else:
                        if features[5] < 1.02157891:
                            val_sum += 0.01290300
                        else:
                            val_sum += -0.14374514
                else:
                    if features[2] < 55.00000000:
                        if features[20] < 4.00000000:
                            val_sum += 0.14982900
                        else:
                            val_sum += 0.02235136
                    else:
                        val_sum += -0.15234272
            else:
                if features[2] < 42.00000000:
                    if features[7] < 0.08800029:
                        if features[5] < 1.04324317:
                            val_sum += -0.06514375
                        else:
                            val_sum += 0.06873839
                    else:
                        if features[11] < 9.50000000:
                            val_sum += 0.14256075
                        else:
                            val_sum += -0.27413812
                else:
                    if features[6] < 0.00530080:
                        if features[6] < 0.00522721:
                            val_sum += 0.04481682
                        else:
                            val_sum += -0.04907935
                    else:
                        if features[5] < 1.14647055:
                            val_sum += 0.12310315
                        else:
                            val_sum += -0.00765073
    else:
        if features[14] < 0.00173366:
            if features[7] < 0.02720004:
                if features[4] < 1.51652169:
                    if features[8] < 95.00000000:
                        if features[5] < 1.28258073:
                            val_sum += -0.00191217
                        else:
                            val_sum += 0.15513377
                    else:
                        val_sum += 0.33598313
                else:
                    if features[12] < -9502.00000000:
                        if features[12] < -26800.00000000:
                            val_sum += 0.08509781
                        else:
                            val_sum += 0.01280597
                    else:
                        if features[12] < -9329.00000000:
                            val_sum += 0.19599704
                        else:
                            val_sum += -0.27181953
            else:
                if features[4] < 1.63000000:
                    if features[12] < -16190.00000000:
                        if features[15] < 0.02788626:
                            val_sum += -0.13445503
                        else:
                            val_sum += -0.03444069
                    else:
                        if features[3] < 0.05000007:
                            val_sum += 0.16360365
                        else:
                            val_sum += -0.00827147
                else:
                    if features[3] < 0.15000009:
                        if features[14] < 0.00140324:
                            val_sum += -0.25998750
                        else:
                            val_sum += -0.06564055
                    else:
                        if features[6] < 0.00630602:
                            val_sum += -0.06968688
                        else:
                            val_sum += 0.00471915
        else:
            if features[4] < 1.17629635:
                if features[5] < 1.11085713:
                    if features[5] < 1.08944440:
                        if features[11] < 12.25000000:
                            val_sum += -0.14028981
                        else:
                            val_sum += -0.00277418
                    else:
                        if features[3] < 0.05000007:
                            val_sum += 0.27247283
                        else:
                            val_sum += 0.08501275
                else:
                    if features[3] < 0.05000007:
                        if features[8] < 11.00000000:
                            val_sum += 0.02717955
                        else:
                            val_sum += 0.26445037
                    else:
                        if features[4] < 1.17393947:
                            val_sum += -0.33363402
                        else:
                            val_sum += -0.12176115
            else:
                if features[6] < 0.02240002:
                    if features[11] < 26.25000000:
                        if features[5] < 1.21937501:
                            val_sum += -0.00949505
                        else:
                            val_sum += 0.10453129
                    else:
                        if features[4] < 1.23312497:
                            val_sum += 0.08394803
                        else:
                            val_sum += 0.01953262
                else:
                    if features[5] < 1.21937501:
                        if features[19] < 238.09524500:
                            val_sum += 0.44528672
                        else:
                            val_sum += 0.18423429
                    else:
                        if features[7] < 0.03300020:
                            val_sum += 0.20611514
                        else:
                            val_sum += -0.23246214

    # Tree 22
    if features[20] < 4.00000000:
        if features[4] < 1.47851849:
            if features[4] < 1.35310340:
                if features[16] < 25195.00000000:
                    if features[2] < 30.00000000:
                        if features[7] < 0.01440004:
                            val_sum += -0.01200222
                        else:
                            val_sum += 0.07838924
                    else:
                        if features[15] < 0.12550200:
                            val_sum += 0.00317352
                        else:
                            val_sum += 0.08519660
                else:
                    if features[16] < 30509.00000000:
                        if features[4] < 1.31866670:
                            val_sum += -0.01356044
                        else:
                            val_sum += 0.00765718
                    else:
                        if features[16] < 38606.00000000:
                            val_sum += 0.02377999
                        else:
                            val_sum += -0.00577421
            else:
                if features[4] < 1.38000000:
                    if features[7] < 0.01799989:
                        if features[2] < 47.00000000:
                            val_sum += -0.02178056
                        else:
                            val_sum += 0.09490788
                    else:
                        if features[12] < -28203.00000000:
                            val_sum += -0.07536095
                        else:
                            val_sum += 0.10800178
                else:
                    if features[12] < -28716.00000000:
                        if features[3] < 0.48699999:
                            val_sum += 0.01491846
                        else:
                            val_sum += -0.59587246
                    else:
                        if features[4] < 1.40214288:
                            val_sum += 0.01059177
                        else:
                            val_sum += -0.00520727
        else:
            if features[11] < 277.50000000:
                if features[12] < -9502.00000000:
                    if features[3] < 0.10000014:
                        if features[11] < 30.00000000:
                            val_sum += 0.15806140
                        else:
                            val_sum += -0.09131335
                    else:
                        if features[15] < 0.20544426:
                            val_sum += 0.08581632
                        else:
                            val_sum += 0.02055365
                else:
                    if features[4] < 1.63000000:
                        if features[6] < 0.00586764:
                            val_sum += -0.00361793
                        else:
                            val_sum += 0.09901807
                    else:
                        if features[6] < 0.00574717:
                            val_sum += 0.12240780
                        else:
                            val_sum += 0.20793450
            else:
                if features[3] < 0.65000009:
                    if features[7] < 0.00514287:
                        if features[3] < 0.50000012:
                            val_sum += -0.03560064
                        else:
                            val_sum += -0.09691049
                    else:
                        if features[6] < 0.00502514:
                            val_sum += -0.00765950
                        else:
                            val_sum += -0.03897174
                else:
                    if features[3] < 0.70000005:
                        val_sum += 0.15820064
                    else:
                        val_sum += -0.04635616
    else:
        if features[15] < 0.10362697:
            if features[11] < 20.50000000:
                if features[11] < 18.00000000:
                    if features[11] < 17.75000000:
                        if features[21] < 1.00000000:
                            val_sum += 0.20480691
                        else:
                            val_sum += 0.08465499
                    else:
                        val_sum += -0.14362670
                else:
                    val_sum += 0.20247111
            else:
                if features[12] < -10542.00000000:
                    if features[12] < -12536.00000000:
                        if features[2] < 13.00000000:
                            val_sum += 0.04077769
                        else:
                            val_sum += -0.06914367
                    else:
                        if features[3] < 0.10000002:
                            val_sum += -0.37364066
                        else:
                            val_sum += 0.00757764
                else:
                    if features[15] < 0.05007512:
                        if features[6] < 0.01296601:
                            val_sum += -0.00517716
                        else:
                            val_sum += 0.10649572
                    else:
                        if features[11] < 25.25000000:
                            val_sum += 0.03750628
                        else:
                            val_sum += 0.18638353
        else:
            if features[2] < 34.00000000:
                if features[3] < 0.35000014:
                    if features[4] < 1.15302324:
                        if features[19] < 1571.42346000:
                            val_sum += -0.31164393
                        else:
                            val_sum += -0.06023263
                    else:
                        val_sum += -0.86036181
                else:
                    if features[6] < 0.00654220:
                        if features[4] < 1.43777776:
                            val_sum += -0.04939996
                        else:
                            val_sum += 0.06895696
                    else:
                        if features[12] < -21961.00000000:
                            val_sum += -0.12528838
                        else:
                            val_sum += -0.32452866
            else:
                if features[12] < -14025.00000000:
                    if features[6] < 0.00502509:
                        if features[11] < 30.75000000:
                            val_sum += -0.10946791
                        else:
                            val_sum += -0.04481030
                    else:
                        if features[3] < 0.25000012:
                            val_sum += -0.00803114
                        else:
                            val_sum += 0.07267181
                else:
                    if features[15] < 0.23148145:
                        if features[6] < 0.00772615:
                            val_sum += -0.10549144
                        else:
                            val_sum += -0.01978505
                    else:
                        if features[19] < 1481.47961000:
                            val_sum += 0.17645770
                        else:
                            val_sum += -0.06118563

    # Tree 23
    if features[6] < 0.00751042:
        if features[4] < 1.43037033:
            if features[4] < 1.40571439:
                if features[5] < 1.21937501:
                    if features[5] < 1.13714290:
                        if features[5] < 1.11470580:
                            val_sum += -0.00085503
                        else:
                            val_sum += 0.02636842
                    else:
                        if features[3] < 0.15000009:
                            val_sum += 0.00960307
                        else:
                            val_sum += -0.02907909
                else:
                    if features[4] < 1.26999998:
                        if features[2] < 29.00000000:
                            val_sum += -0.05986795
                        else:
                            val_sum += -0.19500549
                    else:
                        if features[7] < 0.05960005:
                            val_sum += 0.07148843
                        else:
                            val_sum += 0.44043302
            else:
                if features[2] < 33.00000000:
                    if features[3] < 0.15000009:
                        if features[4] < 1.42000008:
                            val_sum += 0.42941874
                        else:
                            val_sum += -0.06406946
                    else:
                        if features[16] < 24439.00000000:
                            val_sum += -0.05223209
                        else:
                            val_sum += -0.01579792
                else:
                    if features[5] < 1.08054054:
                        if features[4] < 1.41928577:
                            val_sum += 0.01016462
                        else:
                            val_sum += -0.12592004
                    else:
                        if features[2] < 34.00000000:
                            val_sum += -0.79569167
                        else:
                            val_sum += -0.09533341
        else:
            if features[2] < 29.00000000:
                if features[16] < 30509.00000000:
                    if features[4] < 1.45185184:
                        if features[5] < 1.05333340:
                            val_sum += 0.10805568
                        else:
                            val_sum += 0.15555365
                    else:
                        val_sum += -0.08609544
                else:
                    if features[16] < 36793.00000000:
                        if features[6] < 0.00502507:
                            val_sum += 0.01676614
                        else:
                            val_sum += -0.07237168
                    else:
                        if features[16] < 40579.00000000:
                            val_sum += 0.04544767
                        else:
                            val_sum += -0.02985338
            else:
                if features[3] < 0.40000009:
                    if features[19] < 80.35705570:
                        val_sum += -0.33527055
                    else:
                        if features[2] < 42.00000000:
                            val_sum += -0.05317923
                        else:
                            val_sum += 0.06125087
                else:
                    if features[16] < 24059.00000000:
                        if features[11] < 72.25000000:
                            val_sum += 0.09132559
                        else:
                            val_sum += -0.03425376
                    else:
                        if features[4] < 1.44518518:
                            val_sum += 0.01583339
                        else:
                            val_sum += -0.00639657
    else:
        if features[16] < 41882.00000000:
            if features[16] < 40512.00000000:
                if features[11] < 15.75000000:
                    if features[2] < 36.00000000:
                        if features[16] < 37774.00000000:
                            val_sum += 0.00789260
                        else:
                            val_sum += -0.06736918
                    else:
                        if features[17] < 0.04761905:
                            val_sum += -0.06970606
                        else:
                            val_sum += -0.59662628
                else:
                    if features[19] < 1666.67505000:
                        if features[5] < 1.13058817:
                            val_sum += 0.03473218
                        else:
                            val_sum += 0.00538470
                    else:
                        if features[5] < 0.93380958:
                            val_sum += -0.17617203
                        else:
                            val_sum += 0.00210788
            else:
                if features[3] < 0.15000009:
                    if features[10] < 7.00000000:
                        if features[2] < 30.00000000:
                            val_sum += -0.51979983
                        else:
                            val_sum += 0.00039971
                    else:
                        if features[16] < 40903.00000000:
                            val_sum += -0.19013064
                        else:
                            val_sum += -0.04635167
                else:
                    if features[4] < 1.33379304:
                        if features[4] < 1.26193547:
                            val_sum += 0.01346237
                        else:
                            val_sum += -0.05717353
                    else:
                        if features[16] < 40984.00000000:
                            val_sum += -0.03813180
                        else:
                            val_sum += 0.06873488
        else:
            if features[4] < 1.10749996:
                if features[16] < 42787.00000000:
                    if features[5] < 1.03947365:
                        if features[0] < 3.00000000:
                            val_sum += -0.00555823
                        else:
                            val_sum += 0.08939635
                    else:
                        if features[1] < 1.00000000:
                            val_sum += -0.02239672
                        else:
                            val_sum += -0.24427971
                else:
                    if features[19] < 174.99948100:
                        if features[8] < 10.00000000:
                            val_sum += -0.00711528
                        else:
                            val_sum += 0.16804232
                    else:
                        if features[7] < 0.02720004:
                            val_sum += 0.00827540
                        else:
                            val_sum += -0.20720142
            else:
                if features[2] < 47.00000000:
                    if features[3] < 0.05000007:
                        if features[11] < 27.50000000:
                            val_sum += 0.29150793
                        else:
                            val_sum += 0.07111361
                    else:
                        if features[3] < 0.05000019:
                            val_sum += -0.14873254
                        else:
                            val_sum += 0.03994196
                else:
                    if features[2] < 55.00000000:
                        if features[6] < 0.01419884:
                            val_sum += 0.23179004
                        else:
                            val_sum += 0.10516245
                    else:
                        if features[6] < 0.00806439:
                            val_sum += 0.02049593
                        else:
                            val_sum += -0.11418463

    # Tree 24
    if features[5] < 1.21937501:
        if features[15] < 0.08064515:
            if features[15] < 0.07637479:
                if features[4] < 1.27096784:
                    if features[4] < 1.22187495:
                        if features[4] < 1.20624995:
                            val_sum += -0.00291775
                        else:
                            val_sum += -0.06518032
                    else:
                        if features[5] < 1.15470588:
                            val_sum += 0.13737313
                        else:
                            val_sum += 0.01908411
                else:
                    if features[12] < -10876.00000000:
                        if features[7] < 0.01600017:
                            val_sum += -0.12026877
                        else:
                            val_sum += -0.02424627
                    else:
                        if features[4] < 1.29096770:
                            val_sum += -0.13543683
                        else:
                            val_sum += 0.03179129
            else:
                if features[20] < 3.00000000:
                    if features[12] < -24904.00000000:
                        if features[12] < -26714.00000000:
                            val_sum += -0.02742358
                        else:
                            val_sum += 0.11743942
                    else:
                        if features[4] < 1.09611118:
                            val_sum += 0.15318869
                        else:
                            val_sum += -0.07157666
                else:
                    if features[7] < 0.00800004:
                        if features[7] < 0.00000000:
                            val_sum += 0.07160350
                        else:
                            val_sum += -0.06270775
                    else:
                        if features[9] < 15.00000000:
                            val_sum += -0.81735402
                        else:
                            val_sum += -0.18483478
        else:
            if features[15] < 0.10277495:
                if features[2] < 55.00000000:
                    if features[3] < 0.20000005:
                        if features[4] < 1.02249992:
                            val_sum += -0.11322536
                        else:
                            val_sum += 0.08488591
                    else:
                        if features[12] < -10703.00000000:
                            val_sum += 0.00392962
                        else:
                            val_sum += 0.07099407
                else:
                    if features[12] < -10876.00000000:
                        if features[12] < -15597.00000000:
                            val_sum += -0.03409805
                        else:
                            val_sum += 0.00073486
                    else:
                        if features[12] < -9605.00000000:
                            val_sum += -0.18107831
                        else:
                            val_sum += 0.01644729
            else:
                if features[15] < 0.12101652:
                    if features[4] < 1.22888887:
                        if features[5] < 0.97450000:
                            val_sum += -0.07204924
                        else:
                            val_sum += 0.02689516
                    else:
                        if features[12] < -10703.00000000:
                            val_sum += -0.04813737
                        else:
                            val_sum += -0.31215289
                else:
                    if features[20] < 4.00000000:
                        if features[20] < 3.00000000:
                            val_sum += -0.00030802
                        else:
                            val_sum += 0.02846707
                    else:
                        if features[5] < 1.11885715:
                            val_sum += -0.02861285
                        else:
                            val_sum += -0.46165773
    else:
        if features[4] < 1.27866662:
            if features[15] < 0.02531649:
                val_sum += -0.40265423
            else:
                if features[12] < -23856.00000000:
                    if features[12] < -24206.00000000:
                        val_sum += -0.20735130
                    else:
                        val_sum += -0.07286540
                else:
                    if features[10] < 11.00000000:
                        val_sum += 0.34729168
                    else:
                        val_sum += -0.09876677
        else:
            if features[4] < 1.33066666:
                if features[12] < -27674.00000000:
                    if features[4] < 1.28451622:
                        val_sum += -0.07055122
                    else:
                        if features[2] < 29.00000000:
                            val_sum += 0.49921107
                        else:
                            val_sum += 0.19573401
                else:
                    if features[12] < -12299.00000000:
                        if features[4] < 1.30533326:
                            val_sum += -0.05193789
                        else:
                            val_sum += 0.11880454
                    else:
                        if features[4] < 1.28064525:
                            val_sum += 0.39480016
                        else:
                            val_sum += 0.16900462
            else:
                if features[15] < 0.05007512:
                    if features[19] < 80.35705570:
                        if features[4] < 1.33379304:
                            val_sum += -0.07921778
                        else:
                            val_sum += -0.32433838
                    else:
                        if features[12] < -15702.00000000:
                            val_sum += -0.00189659
                        else:
                            val_sum += -0.20106523
                else:
                    if features[15] < 0.05068425:
                        if features[12] < -14893.00000000:
                            val_sum += 0.02791419
                        else:
                            val_sum += 0.48725620
                    else:
                        if features[15] < 0.10314597:
                            val_sum += 0.00170945
                        else:
                            val_sum += 0.14072922

    # Return raw regression sum
    return val_sum
def construct_features(cand, snapshot, now, session_mean_return=0.0):
    ctx = cand['ctx']
    si, sj = cand['orig_i'], cand['orig_j']
    c1, c2 = ctx['call_oids'][si], ctx['call_oids'][sj]
    p1, p2 = ctx['put_oids'][si], ctx['put_oids'][sj]
    
    c1_t, c2_t = snapshot[c1], snapshot[c2]
    p1_t, p2_t = snapshot[p1], snapshot[p2]
    
    # 2. Extract underlying price (S_t) - mid price of strikes as proxy
    underlying_price = (ctx['strikes'][si] + ctx['strikes'][sj]) / 2.0
    
    # 3. Spreads
    c1_spread = c1_t['a1'] - c1_t['b1']
    c2_spread = c2_t['a1'] - c2_t['b1']
    p1_spread = p1_t['a1'] - p1_t['b1']
    p2_spread = p2_t['a1'] - p2_t['b1']
    spread_pct = (c1_spread + c2_spread + p1_spread + p2_spread) / cand['payout']
    
    # 4. Volumes
    vol_c1 = c1_t['a1_v'] if cand['type'] == 'Long' else c1_t['b1_v']
    vol_c2 = c2_t['b1_v'] if cand['type'] == 'Long' else c2_t['a1_v']
    vol_p2 = p2_t['a1_v'] if cand['type'] == 'Long' else p2_t['b1_v']
    vol_p1 = p1_t['b1_v'] if cand['type'] == 'Long' else p1_t['a1_v']
    
    min_entry_vol = min(vol_c1, vol_c2, vol_p2, vol_p1)
    mean_leg_volume = (vol_c1 + vol_c2 + vol_p2 + vol_p1) / 4.0
    
    min_bid_vol = min(c1_t['b1_v'], c2_t['b1_v'], p1_t['b1_v'], p2_t['b1_v'])
    min_ask_vol = min(c1_t['a1_v'], c2_t['a1_v'], p1_t['a1_v'], p2_t['a1_v'])
    
    # 5. Time elements
    time_of_day = (now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6) - 34200.0
    now_ts = int(now.timestamp())
    t1, t2, t3, t4 = c1_t['time'], c2_t['time'], p1_t['time'], p2_t['time']
    max_leg_age = float(max(t1, t2, t3, t4) - min(t1, t2, t3, t4))

    und = ctx['underlying']
    underlying_val = 1.0 if "510300" in und else (2.0 if "510500" in und else 3.0)

    entry_return_vs_session_mean = float(cand['ret'] - session_mean_return)
    strike_width_normalized = float(cand['payout'] / underlying_price)
    time_to_close_seconds = 14400.0 - float(time_of_day)
    bid_ask_imbalance = float((min_ask_vol - min_bid_vol) / (min_ask_vol + min_bid_vol + 1e-8))
    
    dte = float(ctx['dte'])
    dte_bucket = 0.0 if dte <= 10.0 else (1.0 if dte <= 20.0 else (2.0 if dte <= 40.0 else 3.0))
    volume_to_spread_ratio = float(min_entry_vol / (spread_pct + 1e-8))
    day_of_week = float(now.weekday())
    freshness_score = float(math.exp(-max_leg_age / 2.0))

    features = [
        underlying_val,                               # f0: underlying
        1.0 if cand['type'] == 'Long' else 0.0,       # f1: is_long_box
        float(ctx['dte']),                            # f2: dte
        float(cand['payout']),                         # f3: strike_width
        float(underlying_price / ctx['strikes'][si]), # f4: moneyness_lo
        float(underlying_price / ctx['strikes'][sj]), # f5: moneyness_hi
        float(cand['ret']),                           # f6: entry_return
        float(spread_pct),                            # f7: spread_pct
        float(min_entry_vol),                         # f8: min_entry_vol
        float(min_bid_vol),                           # f9: min_bid_vol
        float(min_ask_vol),                           # f10: min_ask_vol
        float(mean_leg_volume),                       # f11: mean_leg_volume
        float(time_of_day),                           # f12: time_of_day_seconds
        float(ctx.get('near_level', 1)),              # f13: near_level
        entry_return_vs_session_mean,                 # f14: entry_return_vs_session_mean
        strike_width_normalized,                       # f15: strike_width_normalized
        time_to_close_seconds,                        # f16: time_to_close_seconds
        bid_ask_imbalance,                            # f17: bid_ask_imbalance
        dte_bucket,                                   # f18: dte_bucket
        volume_to_spread_ratio,                       # f19: volume_to_spread_ratio
        day_of_week,                                  # f20: day_of_week
        freshness_score                               # f21: freshness_score
    ]
    return features


_CST = timezone(timedelta(hours=8))

def _evaluate_boxes_inner(C):
    eval_start = time.perf_counter()
    now = datetime.datetime.now(tz=_CST)
    now_ts = int(now.timestamp())

    A._eval_count = getattr(A, '_eval_count', 0) + 1

    # Thread-safe deep copy of tick data snapshot to avoid races with _update_tick_data
    with A.data_lock:
        snapshot = {sym: dict(td) for sym, td in A.tick_data.items()}
        _prune_closed_positions()  # Remove closed/errored positions under the same lock
    _check_exits(snapshot, now_ts, C)

    trade_candidates = []
    global_best_cand = None

    for ctx_idx in range(len(A.ctx_list)):
        l_cand, s_cand = _evaluate_context(ctx_idx, snapshot, now_ts, now, C)
        for cand in [l_cand, s_cand]:
            if cand:
                if global_best_cand is None or cand['ret'] > global_best_cand['ret']:
                    global_best_cand = cand
                if cand['ret'] >= MIN_RETURN:
                    # Construct features and evaluate via compiled XGBoost model
                    feats = construct_features(cand, snapshot, now,
                                                 getattr(A, 'session_mean_return', 0.0) or 0.0)
                    prob = predict_xgboost_probability(feats)
                    # Update rolling session mean (EMA) with all qualifying returns
                    sess = getattr(A, 'session_mean_return', None)
                    if sess is None:
                        A.session_mean_return = cand['ret']
                    else:
                        A.session_mean_return = 0.9 * sess + 0.1 * cand['ret']
                    if prob >= XGB_THRESHOLD:
                        cand['utility'] = prob
                        # Store min_entry_vol for dynamic sizing (same as in construct_features)
                        si, sj = cand['orig_i'], cand['orig_j']
                        cand_ctx = cand['ctx']
                        c1_t, c2_t = snapshot[cand_ctx['call_oids'][si]], snapshot[cand_ctx['call_oids'][sj]]
                        p1_t, p2_t = snapshot[cand_ctx['put_oids'][si]], snapshot[cand_ctx['put_oids'][sj]]
                        if cand['type'] == 'Long':
                            vols = [c1_t['a1_v'], c2_t['b1_v'], p2_t['a1_v'], p1_t['b1_v']]
                        else:
                            vols = [c1_t['b1_v'], c2_t['a1_v'], p2_t['b1_v'], p1_t['a1_v']]
                        cand['min_entry_vol'] = min(vols)
                        trade_candidates.append(cand)

    # Logging best trade of the second
    if global_best_cand and now_ts > A.last_log_ts:
        hz = getattr(A, '_eval_count', 0)
        A._eval_count = 0
        A.last_log_ts = now_ts
        ctx = global_best_cand['ctx']
        dte = max(ctx['dte'], 1)
        ts_str = now.strftime('%H:%M:%S')
        lbl = "Cost" if global_best_cand['type'] == 'Long' else "Credit"
        val = global_best_cand['cost']
        latency_ms = ""
        if A.latency_samples:
            recent = sorted(A.latency_samples[-100:])
            median_ms = recent[len(recent) // 2] * 1000
            latency_ms = f" Latency={median_ms:.0f}ms"
        A.log_queue.append(f"[{ts_str}] Best {global_best_cand['type']} [{ctx['underlying']}] "
                           f"DTE={dte} K{ctx['strikes'][global_best_cand['orig_i']]:.2f}/{ctx['strikes'][global_best_cand['orig_j']]:.2f} "
                           f"{lbl}={val:.4f} Ret={global_best_cand['ret']*100:.2f}% SimCash={A.sim_cash:.0f} Hz={hz}{latency_ms}")

    if not trade_candidates:
        return

    # Sort by predicted utility descending to prioritize lower-risk, faster realizers
    trade_candidates.sort(key=lambda x: x['utility'], reverse=True)
    
    # Try to place order on the best one
    ts_str = now.strftime('%H:%M:%S')
    
    for best_cand in trade_candidates:
        ctx_idx = best_cand['ctx_idx']
        ctx = best_cand['ctx']
        orig_i = best_cand['orig_i']
        orig_j = best_cand['orig_j']
        dte = max(ctx['dte'], 1)
        underlying = ctx['underlying']

        # Per-underlying position limit check
        undl_count = A.positions_per_underlying.get(underlying, 0)
        if undl_count >= MAX_POSITIONS_PER_UNDERLYING:
            continue

        if best_cand['type'] == 'Long':
            l_cost = best_cand['cost']
            l_payout = best_cand['payout']
            l_ret = best_cand['ret']
            l_ann = best_cand['ann']

            already_in = (ctx_idx, 'LongBox') in A.open_pos_set
            cost_rmb_per = l_cost * CONTRACT_MULTIPLIER
            real_cash = get_real_available_cash(C)
            min_leg_vol = best_cand.get('min_entry_vol', MIN_VOL)
            contract_size = compute_dynamic_size(min_leg_vol, real_cash, cost_rmb_per, best_cand['utility'], XGB_THRESHOLD)
            cost_rmb = cost_rmb_per * contract_size
            
            if not already_in and real_cash - cost_rmb >= MIN_CASH_THRESHOLD:
                with A.data_lock:
                    A.local_available_cash -= cost_rmb
                    A.sim_cash -= cost_rmb
                    A.positions_per_underlying[underlying] = undl_count + 1
                    A.open_pos_set.add((ctx_idx, 'LongBox'))
                    A.positions.append({
                        'pos_type': 'LongBox',
                        'ctx_idx': ctx_idx,
                        'strike_i': orig_i,
                        'strike_j': orig_j,
                        'entry_cost': l_cost,
                        'payout': l_payout,
                        'margin_rmb': 0.0,
                        'dte_at_entry': dte,
                        'entry_time': now_ts,
                        'state': 'Open',
                        'contract_size': contract_size,
                    })
                A.log_queue.append(f"[{ts_str}] >>> ENTER LongBox [{underlying}] K{ctx['strikes'][orig_i]:.2f}/{ctx['strikes'][orig_j]:.2f} "
                      f"size={contract_size} cost={l_cost:.4f} payout={l_payout:.4f} ann={l_ann*100:.2f}%  "
                      f"Cash={real_cash:.0f} SimCash={A.sim_cash:.0f} Pos={len(A.positions)}")
                
                prices = {
                    'c1_ask': best_cand['c1_ask'],
                    'c2_bid': best_cand['c2_bid'],
                    'p2_ask': best_cand['p2_ask'],
                    'p1_bid': best_cand['p1_bid']
                }
                _place_box_orders(C, ctx, orig_i, orig_j, prices, l_cost, l_payout, l_ret, l_ann, now, is_long=True, eval_start=eval_start, contract_size=contract_size)
                break # Hit and run: take the best one and stop searching this tick
                
        elif best_cand['type'] == 'Short':
            s_credit = best_cand['cost']
            s_payout = best_cand['payout']
            s_ret = best_cand['ret']
            s_ann = best_cand['ann']

            already_in = (ctx_idx, 'ShortBox') in A.open_pos_set
            margin_rmb_per = 2.0 * s_payout * CONTRACT_MULTIPLIER
            real_cash = get_real_available_cash(C)
            min_leg_vol = best_cand.get('min_entry_vol', MIN_VOL)
            contract_size = compute_dynamic_size(min_leg_vol, real_cash, margin_rmb_per, best_cand['utility'], XGB_THRESHOLD)
            margin_rmb = margin_rmb_per * contract_size
            
            if not already_in and real_cash - margin_rmb >= MIN_CASH_THRESHOLD:
                with A.data_lock:
                    A.local_available_cash -= margin_rmb
                    gain_rmb = s_credit * CONTRACT_MULTIPLIER * contract_size
                    A.sim_cash -= (margin_rmb - gain_rmb)
                    A.positions_per_underlying[underlying] = undl_count + 1
                    A.open_pos_set.add((ctx_idx, 'ShortBox'))
                    A.positions.append({
                        'pos_type': 'ShortBox',
                        'ctx_idx': ctx_idx,
                        'strike_i': orig_i,
                        'strike_j': orig_j,
                        'entry_cost': s_credit,
                        'payout': s_payout,
                        'margin_rmb': margin_rmb,
                        'dte_at_entry': dte,
                        'entry_time': now_ts,
                        'state': 'Open',
                        'contract_size': contract_size,
                    })
                A.log_queue.append(f"[{ts_str}] >>> ENTER ShortBox [{underlying}] K{ctx['strikes'][orig_i]:.2f}/{ctx['strikes'][orig_j]:.2f} "
                      f"size={contract_size} gain={s_credit:.4f} payout={s_payout:.4f} ann={s_ann*100:.2f}%  "
                      f"Cash={real_cash:.0f} SimCash={A.sim_cash:.0f} Pos={len(A.positions)}")
                
                prices = {
                    'c1_bid': best_cand['c1_bid'],
                    'c2_ask': best_cand['c2_ask'],
                    'p2_bid': best_cand['p2_bid'],
                    'p1_ask': best_cand['p1_ask']
                }
                _place_box_orders(C, ctx, orig_i, orig_j, prices, s_credit, s_payout, s_ret, s_ann, now, is_long=False, eval_start=eval_start, contract_size=contract_size)
                break # Hit and run: take the best one and stop searching this tick


def _evaluate_boxes(C):
    try:
        _evaluate_boxes_inner(C)
    except Exception as e:
        import traceback
        A.log_queue.append(f"[_evaluate_boxes CRASH] {e}")
        # We still want to see the traceback in the console immediately for crashes
        traceback.print_exc()
    finally:
        if hasattr(A, 'log_queue') and A.log_queue:
            for msg in A.log_queue:
                print(msg)
            A.log_queue.clear()


def init(C):
    print(f"zhongjin_multi init stockcode={C.stockcode}  market={C.market}")

    # Set account if QMT framework hasn't already injected it
    if not getattr(A, 'acct', None):
        A.acct = DEFAULT_ACCT
    if not getattr(A, 'acct_type', None):
        A.acct_type = DEFAULT_ACCT_TYPE
    print(f"Using account: {A.acct} (type={A.acct_type})")

    symbols = _build_options_map(C)

    if not symbols:
        print("WARNING: No option contracts loaded. Strategy will not trade.")
        A.symbols = []
        return

    A.symbols = symbols
    A.sim_cash = INITIAL_CASH
    A.log_queue = []
    A.last_log_ts = 0
    A.latency_samples = []
    A.session_mean_return = None  # Rolling EMA of observed qualifying returns for XGB feature f14
    print(f"Ready {len(symbols)} contracts across {len(TARGET_UNDERLYINGS)} underlyings. "
          f"min_ret={MIN_RETURN*100:.2f}% xgb_thr={XGB_THRESHOLD} "
          f"MAX_ORDER={MAX_ORDER} SCORE_BOOST={SCORE_BOOST_FACTOR} "
          f"MAX_POS_PER_UNDERLYING={MAX_POSITIONS_PER_UNDERLYING} SimCash={A.sim_cash:.0f}")


def handlebar(C):
    if not hasattr(A, 'symbols') or not A.symbols:
        return

    if not C.is_last_bar():
        return

    CST = timezone(timedelta(hours=8))
    now = datetime.datetime.now(tz=CST)
    hm = int(now.strftime('%H%M%S'))
    
    # ETF Options trading hours: 09:30-11:29 and 13:00-14:59 (No placing Order At the last minute)
    if not (93000 <= hm <= 112900 or 130000 <= hm <= 145900):
        return

    _update_tick_data(C, A.symbols)
    _evaluate_boxes(C)

    if hasattr(A, 'latency_samples') and A.latency_samples:
        recent = sorted(A.latency_samples[-100:])
        median_ms = recent[len(recent) // 2] * 1000
        if median_ms > LATENCY_WARN_MEDIAN_S * 1000:
            now_str = now.strftime('%H:%M:%S')
            mn = recent[0] * 1000
            mx = recent[-1] * 1000
            print(f"[{now_str}] LATENCY WARNING median={median_ms:.0f}ms min={mn:.0f}ms max={mx:.0f}ms (n={len(recent)})")

def order_callback(C, orderInfo):
    status = getattr(orderInfo, 'm_nOrderStatus', 0)
    symbol = getattr(orderInfo, 'm_strInstrumentID', '')
    volume = getattr(orderInfo, 'm_nVolume', 0)
    price = getattr(orderInfo, 'm_dPrice', 0)
    remark = getattr(orderInfo, 'm_strRemark', '')

    now_str = datetime.datetime.now().strftime('%H:%M:%S')

    if status == 54 or status == 57:
        action = "CANCELED" if status == 54 else f"REJECTED: {getattr(orderInfo, 'm_strRejectReason', 'Unknown')}"
        print(f"[{now_str}] {action}: {symbol} {volume}@{price} (remark: {remark})")
        
        if remark.startswith("zj_open_") and hasattr(A, 'order_remark_to_box'):
            box_key = A.order_remark_to_box.get(remark)
            if box_key:
                with A.data_lock:
                    # Update virtual position state instead of removing
                    for p in A.positions:
                        ptype = "LONG" if p['pos_type'] == 'LongBox' else "SHORT"
                        ctx = A.ctx_list[p['ctx_idx']]
                        pk = (ctx['underlying'], ctx['expiry'], ctx['strikes'][p['strike_i']], ctx['strikes'][p['strike_j']], ptype)
                        if pk == box_key:
                            if p.get('state') != 'Errored':
                                p['state'] = 'Errored'
                                if box_key in A.placed_boxes:
                                    A.placed_boxes.remove(box_key)
                                # Restore virtual cash reserves freed by the failed position
                                cs = p.get('contract_size', 1)
                                if p['pos_type'] == 'LongBox':
                                    restore = p['entry_cost'] * CONTRACT_MULTIPLIER * cs
                                else:
                                    restore = p.get('margin_rmb', 0.0)
                                A.sim_cash += restore
                                A.local_available_cash += restore
                                # Free the per-underlying slot so new positions can be opened
                                _decrement_underlying_count(ctx['underlying'])
                                print(f"[{now_str}] STATE UPDATE: Marked position for {box_key} as 'Errored' due to leg failure. Restored {restore:.0f} RMB.")
                            break


def deal_callback(C, dealInfo):
    symbol = getattr(dealInfo, 'm_strInstrumentID', '')
    volume = getattr(dealInfo, 'm_nVolume', 0)
    price = getattr(dealInfo, 'm_dPrice', 0)
    now_str = datetime.datetime.now().strftime('%H:%M:%S')
    print(f"[{now_str}] DEAL: {symbol} {volume}@{price}")


def stop(C):
    print('strategy stopped')

