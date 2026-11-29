#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
均線壓縮一陽穿多線（v11）多情境／多排列組合單一 XLSX 分頁匯出腳本
==================================================================
功能重點：
  1. 只下載一次台股普通股日線與加權指數 (^TWII) 暖機＋回測區間資料，所有組合與區間共用快取。
  2. 透過預設內建或外部 YAML / JSON 設定檔，一次跑完多組條件排列組合（或多個時間區間），
     全部寫入「同一個 .xlsx 檔案的不同 Sheet（工作表）」：
     - Sheet 1: `總覽比較表`（彙整所有組合在各區間的勝率、平均淨報酬、盈虧比、獲利因子、MDD 等指標）
     - Sheet 2..N: `C01_xxx`、`C02_xxx`...（每組條件獨立一張工作表，包含該組完整逐筆交易明細）
  3. 支援 GitHub Actions Workflow（.github/workflows/ma_squeeze_grid_sheets.yml）直接手動觸發或讀取預設組合。
"""

import argparse
import datetime
import itertools
import json
import os
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

import strategy_core as core
import ma_squeeze_strategy as msq

warnings.filterwarnings("ignore")

try:
    import yaml  # PyYAML (選用，若未安裝會自動降級支援內建預設或簡易解析)
except ImportError:
    yaml = None


def normalize_ohlcv(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """標準化 yfinance 日線 OHLCV 並移除時區。"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lv0 = out.columns.get_level_values(0)
        lv1 = out.columns.get_level_values(1)
        if "Close" in lv0:
            out.columns = lv0
        elif "Close" in lv1:
            out.columns = lv1
        else:
            return pd.DataFrame()

    out = out.loc[:, ~pd.Index(out.columns).duplicated()]
    req = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in out.columns for c in req):
        return pd.DataFrame()

    keep = req + (["Adj Close"] if "Adj Close" in out.columns else [])
    out = out[keep].copy()
    for c in keep:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=req)
    out = out[(out["Close"] > 0) & (out["Open"] > 0) & (out["Low"] > 0) & (out["High"] >= out["Low"])]
    if out.empty:
        return pd.DataFrame()

    idx = pd.to_datetime(out.index)
    try:
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Taipei").tz_localize(None)
    except Exception:
        if idx.tz is not None:
            idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_twii_regime_map(start_dt: str, end_dt: str, session) -> Dict[pd.Timestamp, bool]:
    """下載加權指數 (^TWII) 並回傳每日是否站上 20MA 的布林字典。"""
    try:
        raw = yf.download("^TWII", start=start_dt, end=end_dt, progress=False, threads=False, session=session)
        twii = normalize_ohlcv(raw)
        if twii.empty or len(twii) < 25:
            return {}
        twii["MA20"] = twii["Close"].rolling(20).mean()
        twii["Bull"] = twii["Close"] >= twii["MA20"]
        return twii["Bull"].to_dict()
    except Exception:
        return {}


def prepare_stock_signal_frame(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """預先計算單一標的之均線壓縮指標與過熱標記（所有排列組合共用，只算一次）。"""
    if df is None or df.empty or len(df) < 130:
        return None
    work = df.copy()
    work["Volume_Lots"] = work["Volume"] / 1000.0
    work["MA20"] = work["Close"].rolling(20).mean()
    sq_res = msq.MASqueezeBreakoutStrategy.evaluate(work)
    for col in sq_res.columns:
        work[col] = sq_res[col]
    return work


def simulate_combo_on_stock(
    ticker: str,
    stock_name: str,
    work: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    twii_bull_map: Dict[pd.Timestamp, bool],
    max_price: float = 150.0,
    max_hold_days: int = 60,
    round_trip_cost: float = 0.00585,
    ma20_confirm_days: int = 2,
    exclude_overheat: bool = True,
    max_vol_mult: float = 4.0,
    bull_only: bool = False,
    breakeven_trigger_pct: float = 6.0,
    breakeven_mode: str = "intraday"
) -> List[Dict]:
    """針對單一標的與單一參數組合執行逐日無未來函數回測模擬。"""
    dates = work.index
    opens = work["Open"].values
    highs = work["High"].values
    lows = work["Low"].values
    closes = work["Close"].values
    ma20s = work["MA20"].values

    pass_flags = work["MA_Squeeze_Pass"].fillna(False).astype(bool).values
    ign_scores = work["MA_Squeeze_Ignition_Score"].fillna(0).astype(int).values
    ign_labels = work["MA_Squeeze_Ignition_Label"].astype(str).values
    spreads = work["MA_Squeeze_Spread_Pct"].values
    vol_mults = work["MA_Squeeze_Vol_Mult5"].values

    if "MA_Squeeze_Overheat_Flag" in work.columns:
        oh_flags = work["MA_Squeeze_Overheat_Flag"].fillna(False).astype(bool).values
    else:
        oh_flags = ((pd.Series(vol_mults).fillna(0.0).values >= 4.5) | (ign_scores >= 2))

    trades: List[Dict] = []
    n = len(work)
    i = 0

    while i < n - 1:
        sig_dt = dates[i]
        if sig_dt < start_ts:
            i += 1
            continue
        if sig_dt > end_ts:
            break

        if not pass_flags[i]:
            i += 1
            continue

        sig_close = float(closes[i])
        if max_price > 0 and sig_close > max_price:
            i += 1
            continue

        vm_val = float(vol_mults[i]) if pd.notna(vol_mults[i]) else np.nan
        if max_vol_mult > 0 and pd.notna(vm_val) and vm_val > max_vol_mult:
            i += 1
            continue

        if exclude_overheat and bool(oh_flags[i]):
            i += 1
            continue

        twii_bull = twii_bull_map.get(sig_dt, None)
        if bull_only and (twii_bull is not True):
            i += 1
            continue

        entry_idx = i + 1
        entry_open = float(opens[entry_idx])
        entry_high = float(highs[entry_idx])
        entry_low = float(lows[entry_idx])

        # 排除隔日一字漲停鎖死無法買進
        open_gap_pct = (entry_open / sig_close - 1.0) * 100.0
        if (entry_open == entry_high == entry_low) and (open_gap_pct >= 9.5):
            i += 1
            continue

        hard_stop = float(lows[i])
        breakeven_price = entry_open * (1.0 + max(0.0, float(round_trip_cost)) + 0.0020)
        breakeven_active = False
        consec_below_ma20 = 0
        exit_idx = min(n - 1, entry_idx + max_hold_days)
        exit_price = float(closes[exit_idx])
        exit_reason = "到期平倉"

        max_high_seen = entry_high
        min_low_seen = entry_low

        for j in range(entry_idx, min(n, entry_idx + max_hold_days + 1)):
            o_j = float(opens[j])
            h_j = float(highs[j])
            l_j = float(lows[j])
            c_j = float(closes[j])
            ma20_j = float(ma20s[j]) if pd.notna(ma20s[j]) else np.nan

            if h_j > max_high_seen:
                max_high_seen = h_j
            if l_j < min_low_seen:
                min_low_seen = l_j

            # 1. 保本停損檢查
            if breakeven_active:
                if breakeven_mode == "intraday":
                    if o_j <= breakeven_price:
                        exit_idx = j
                        exit_price = o_j
                        exit_reason = f"保本停損-盤中跳空(曾達+{breakeven_trigger_pct:.0f}%)"
                        break
                    elif l_j <= breakeven_price:
                        exit_idx = j
                        exit_price = breakeven_price
                        exit_reason = f"保本停損-盤中觸價(曾達+{breakeven_trigger_pct:.0f}%)"
                        break
                else:
                    if c_j < breakeven_price:
                        exit_idx = j
                        exit_price = c_j
                        exit_reason = f"保本停損-收盤破(曾達+{breakeven_trigger_pct:.0f}%)"
                        break

            # 2. 硬停損（收盤跌破起漲低點）
            if c_j < hard_stop:
                exit_idx = j
                exit_price = c_j
                exit_reason = "硬停損(破起漲低點)"
                break

            # 3. 波段移動停利（進場次日起，連續 ma20_confirm_days 日收盤跌破 20MA）
            if j > entry_idx and pd.notna(ma20_j) and c_j < ma20_j:
                consec_below_ma20 += 1
                if consec_below_ma20 >= ma20_confirm_days:
                    exit_idx = j
                    exit_price = c_j
                    exit_reason = f"波段停利(連{ma20_confirm_days}日破20MA)"
                    break
            else:
                consec_below_ma20 = 0

            # 4. 檢查今日是否首度達到保本啟動門檻
            if breakeven_trigger_pct > 0 and not breakeven_active:
                if ((max_high_seen / entry_open - 1.0) * 100.0) >= breakeven_trigger_pct:
                    breakeven_active = True
                    if breakeven_mode == "close" and c_j < breakeven_price:
                        exit_idx = j
                        exit_price = c_j
                        exit_reason = f"保本停損-收盤破(曾達+{breakeven_trigger_pct:.0f}%)"
                        break

            if j == exit_idx:
                exit_price = c_j

        net_ret = ((exit_price / entry_open) * (1.0 - round_trip_cost) - 1.0) * 100.0
        mfe_pct = (max_high_seen / entry_open - 1.0) * 100.0
        mae_pct = (min_low_seen / entry_open - 1.0) * 100.0
        hold_days = int(exit_idx - entry_idx + 1)

        trades.append({
            "股票代號": ticker.split(".")[0],
            "股票名稱": stock_name,
            "訊號年份": sig_dt.year,
            "訊號日期": sig_dt.strftime("%Y-%m-%d"),
            "進場日期": dates[entry_idx].strftime("%Y-%m-%d"),
            "出場日期": dates[exit_idx].strftime("%Y-%m-%d"),
            "持有天數": hold_days,
            "訊號收盤價": round(sig_close, 2),
            "硬停損價": round(hard_stop, 2),
            "進場開盤價": round(entry_open, 2),
            "出場價格": round(exit_price, 2),
            "淨報酬(%)": round(net_ret, 2),
            "最大有利MFE(%)": round(mfe_pct, 2),
            "最大不利MAE(%)": round(mae_pct, 2),
            "出場原因": exit_reason,
            "點火分數": int(ign_scores[i]),
            "點火標籤": ign_labels[i],
            "均線極差(%)": round(float(spreads[i]), 2) if pd.notna(spreads[i]) else np.nan,
            "突破量比(5MA)": round(vm_val, 2) if pd.notna(vm_val) else np.nan,
            "大盤多頭": "是" if twii_bull is True else ("否" if twii_bull is False else "未知")
        })

        i = exit_idx + 1

    return trades


def sanitize_sheet_name(raw_name: str, existing: set) -> str:
    """確保 Excel Sheet 名稱符合 <= 31 字元、無非法符號且不重複。"""
    cleaned = re.sub(r'[\\/*?:\[\]]', "_", str(raw_name)).strip()
    if not cleaned:
        cleaned = "Sheet"
    base = cleaned[:31]
    name = base
    seq = 2
    while name in existing:
        suffix = f"_{seq}"
        name = f"{base[:31 - len(suffix)]}{suffix}"
        seq += 1
    existing.add(name)
    return name


def summarize_scenario(sheet_name: str, scenario: Dict, trades: List[Dict]) -> Dict:
    """計算單一情境工作表之總覽績效指標。"""
    base_meta = {
        "工作表名稱": sheet_name,
        "情境說明": scenario["label"],
        "回測區間": f"{scenario['start']} ~ {scenario['end']}",
        "股價上限": scenario["max_price"] if scenario["max_price"] > 0 else "不限",
        "排除過熱": "是" if scenario["exclude_overheat"] else "否",
        "量比上限": f"<={scenario['max_vol_mult']:.1f}x" if scenario["max_vol_mult"] > 0 else "不限",
        "僅大盤多頭": "是" if scenario["bull_only"] else "否",
        "保本觸發": f"+{scenario['breakeven_trigger_pct']:.0f}%" if scenario["breakeven_trigger_pct"] > 0 else "關閉",
        "保本方式": {"intraday": "盤中觸價", "close": "收盤確認", "none": "-"}.get(scenario["breakeven_mode"], "-")
    }

    if not trades:
        return {
            **base_meta,
            "交易筆數": 0,
            "勝率(%)": 0.0,
            "平均淨報酬(%)": 0.0,
            "中位數淨報酬(%)": 0.0,
            "平均獲利(%)": 0.0,
            "平均虧損(%)": 0.0,
            "盈虧比": 0.0,
            "獲利因子": 0.0,
            "單筆期望值(%)": 0.0,
            "逐筆等權MDD(%)": 0.0,
            "2024~2025平均報酬(%)": 0.0,
            "2026平均報酬(%)": 0.0,
            "平均持有天數": 0.0
        }

    df = pd.DataFrame(trades).sort_values(by=["進場日期", "股票代號"]).reset_index(drop=True)
    rets = df["淨報酬(%)"].astype(float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]

    total = len(rets)
    win_rate = len(wins) / total * 100.0
    avg_ret = float(rets.mean())
    med_ret = float(rets.median())
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss < 0 else (99.99 if avg_win > 0 else 0.0)

    sum_win = float(wins.sum()) if len(wins) > 0 else 0.0
    sum_loss = abs(float(losses.sum())) if len(losses) > 0 else 0.0
    profit_factor = (sum_win / sum_loss) if sum_loss > 0 else (99.99 if sum_win > 0 else 0.0)
    expectancy = (win_rate / 100.0) * avg_win + (1.0 - win_rate / 100.0) * avg_loss

    equity = (1.0 + (rets / 100.0) * 0.10).cumprod()
    peak = equity.cummax()
    mdd = float(((equity / peak - 1.0) * 100.0).min())

    sub_2425 = df[df["訊號年份"].isin([2024, 2025])]
    sub_26 = df[df["訊號年份"] >= 2026]
    ret_2425 = float(sub_2425["淨報酬(%)"].mean()) if not sub_2425.empty else 0.0
    ret_26 = float(sub_26["淨報酬(%)"].mean()) if not sub_26.empty else 0.0

    return {
        **base_meta,
        "交易筆數": int(total),
        "勝率(%)": round(win_rate, 2),
        "平均淨報酬(%)": round(avg_ret, 2),
        "中位數淨報酬(%)": round(med_ret, 2),
        "平均獲利(%)": round(avg_win, 2),
        "平均虧損(%)": round(avg_loss, 2),
        "盈虧比": round(min(payoff, 99.99), 2),
        "獲利因子": round(min(profit_factor, 99.99), 2),
        "單筆期望值(%)": round(expectancy, 2),
        "逐筆等權MDD(%)": round(mdd, 2),
        "2024~2025平均報酬(%)": round(ret_2425, 2),
        "2026平均報酬(%)": round(ret_26, 2),
        "平均持有天數": round(float(df["持有天數"].mean()), 1)
    }


def load_scenarios(args) -> List[Dict]:
    """從外部設定檔（YAML/JSON）或命令列網格參數建立所有情境清單。"""
    scenarios: List[Dict] = []

    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            raw_text = f.read()
        if args.config.lower().endswith(".json"):
            cfg_data = json.loads(raw_text)
        elif yaml is not None:
            cfg_data = yaml.safe_load(raw_text)
        else:
            raise RuntimeError("請安裝 PyYAML 或改用內建網格模式執行。")

        defaults = cfg_data.get("defaults", {})
        for idx, item in enumerate(cfg_data.get("scenarios", []), 1):
            be_trig = float(item.get("breakeven_trigger_pct", defaults.get("breakeven_trigger_pct", 6.0)))
            be_mode = str(item.get("breakeven_mode", defaults.get("breakeven_mode", "intraday")))
            if be_trig <= 0:
                be_mode = "none"
            scenarios.append({
                "sheet": str(item.get("sheet", f"S{idx:02d}")),
                "label": str(item.get("label", f"情境{idx}")),
                "start": str(item.get("start", defaults.get("start", args.start))),
                "end": str(item.get("end", defaults.get("end", args.end))),
                "max_price": float(item.get("max_price", defaults.get("max_price", args.max_price))),
                "exclude_overheat": bool(item.get("exclude_overheat", defaults.get("exclude_overheat", True))),
                "max_vol_mult": float(item.get("max_vol_mult", defaults.get("max_vol_mult", 4.0))),
                "bull_only": bool(item.get("bull_only", defaults.get("bull_only", False))),
                "breakeven_trigger_pct": be_trig,
                "breakeven_mode": be_mode,
                "ma20_confirm_days": int(item.get("ma20_confirm_days", defaults.get("ma20_confirm_days", args.ma20_confirm_days))),
                "max_hold_days": int(item.get("max_hold_days", defaults.get("max_hold_days", args.max_hold))),
                "round_trip_cost": float(item.get("round_trip_cost", defaults.get("round_trip_cost", args.fee_pct)))
            })
        return scenarios

    # 命令列排列組合網格模式
    oh_opts = [True, False] if args.grid_overheat == "both" else ([True] if args.grid_overheat == "on" else [False])
    vol_opts = [float(x) for x in args.grid_vol_mults.split(",") if x.strip()]
    bull_opts = [False, True] if args.grid_bull == "both" else ([True] if args.grid_bull == "on" else [False])
    be_trig_opts = [float(x) for x in args.grid_be_triggers.split(",") if x.strip()]
    be_mode_opts = [x.strip() for x in args.grid_be_modes.split(",") if x.strip()]

    seen = set()
    idx = 1
    for oh, vm, bull, be_trig, be_mode in itertools.product(oh_opts, vol_opts, bull_opts, be_trig_opts, be_mode_opts):
        eff_mode = "none" if be_trig <= 0 else be_mode
        key = (oh, vm, bull, be_trig, eff_mode)
        if key in seen:
            continue
        seen.add(key)

        oh_tag = "濾熱" if oh else "不過熱"
        vm_tag = f"量{vm:.0f}x" if vm > 0 else "量不限"
        bull_tag = "多頭" if bull else "多空"
        if be_trig <= 0:
            be_tag = "無保本"
        else:
            be_tag = f"保{be_trig:.0f}%{'盤中' if eff_mode == 'intraday' else '收盤'}"

        sheet_title = f"C{idx:02d}_{oh_tag}_{vm_tag}_{bull_tag}_{be_tag}"
        label = f"排除過熱:{'是' if oh else '否'} | 量比:{vm_tag} | {bull_tag} | {be_tag}"
        idx += 1

        scenarios.append({
            "sheet": sheet_title,
            "label": label,
            "start": args.start,
            "end": args.end,
            "max_price": float(args.max_price),
            "exclude_overheat": oh,
            "max_vol_mult": vm,
            "bull_only": bull,
            "breakeven_trigger_pct": be_trig,
            "breakeven_mode": eff_mode,
            "ma20_confirm_days": int(args.ma20_confirm_days),
            "max_hold_days": int(args.max_hold),
            "round_trip_cost": float(args.fee_pct)
        })

    return scenarios


def run_multi_sheet_backtest(args):
    scenarios = load_scenarios(args)
    if not scenarios:
        raise ValueError("未設定任何回測情境。")

    min_start = min(pd.to_datetime(s["start"]).normalize() for s in scenarios)
    max_end = max(pd.to_datetime(s["end"]).normalize() for s in scenarios)
    dl_start = (min_start - datetime.timedelta(days=730)).strftime("%Y-%m-%d")
    dl_end = (max_end + datetime.timedelta(days=120)).strftime("%Y-%m-%d")

    session = core.get_yf_session()
    print(f"🚀 啟動單一 XLSX 多分頁排列組合回測（共 {len(scenarios)} 組獨立工作表）")
    print(f"📅 總下載涵蓋區間：{dl_start} ~ {dl_end}")

    stock_dict = core.fetch_all_tw_stocks()
    if args.tickers:
        raw_codes = [c.strip() for c in args.tickers.split(",") if c.strip()]
        target_map = {}
        for code in raw_codes:
            full_t = core.resolve_ticker(code, stock_dict)
            target_map[full_t] = stock_dict.get(full_t, code)
    else:
        target_map = core.BearMarketSafeHavenStrategy.filter_common_stocks(stock_dict)

    tickers = list(target_map.keys())
    twii_bull_map = fetch_twii_regime_map(dl_start, dl_end, session)

    prepared_stocks: List[Tuple[str, str, pd.DataFrame]] = []
    chunk_size = max(1, int(args.chunk_size))

    for idx in range(0, len(tickers), chunk_size):
        chunk = tickers[idx:idx + chunk_size]
        done = min(idx + chunk_size, len(tickers))
        print(f"⏳ 下載與指標預計算進度：{done} / {len(tickers)} 檔...")
        try:
            raw = yf.download(chunk, start=dl_start, end=dl_end, progress=False, threads=False, session=session)
            for t in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if t in raw.columns.get_level_values(0):
                            sub = raw.xs(t, axis=1, level=0)
                        elif t in raw.columns.get_level_values(1):
                            sub = raw.xs(t, axis=1, level=1)
                        else:
                            sub = pd.DataFrame()
                    else:
                        sub = raw if len(chunk) == 1 else pd.DataFrame()

                    df_t = normalize_ohlcv(sub)
                    work_t = prepare_stock_signal_frame(df_t)
                    if work_t is not None:
                        prepared_stocks.append((t, target_map[t], work_t))
                except Exception:
                    continue
        except Exception:
            pass
        if done < len(tickers):
            time.sleep(float(args.delay))

    print(f"✅ 有效標的預計算完成（{len(prepared_stocks)} 檔），開始寫入各情境工作表...")

    existing_sheets = {"總覽比較表"}
    summary_rows: List[Dict] = []
    sheet_tables: List[Tuple[str, pd.DataFrame]] = []

    for sc in scenarios:
        s_name = sanitize_sheet_name(sc["sheet"], existing_sheets)
        s_ts = pd.to_datetime(sc["start"]).normalize()
        e_ts = pd.to_datetime(sc["end"]).normalize()

        sc_trades: List[Dict] = []
        for t, sname, work_t in prepared_stocks:
            t_list = simulate_combo_on_stock(
                ticker=t,
                stock_name=sname,
                work=work_t,
                start_ts=s_ts,
                end_ts=e_ts,
                twii_bull_map=twii_bull_map,
                max_price=sc["max_price"],
                max_hold_days=sc["max_hold_days"],
                round_trip_cost=sc["round_trip_cost"],
                ma20_confirm_days=sc["ma20_confirm_days"],
                exclude_overheat=sc["exclude_overheat"],
                max_vol_mult=sc["max_vol_mult"],
                bull_only=sc["bull_only"],
                breakeven_trigger_pct=sc["breakeven_trigger_pct"],
                breakeven_mode=sc["breakeven_mode"]
            )
            sc_trades.extend(t_list)

        summary_rows.append(summarize_scenario(s_name, sc, sc_trades))
        if sc_trades:
            df_sc = pd.DataFrame(sc_trades).sort_values(by=["進場日期", "股票代號"]).reset_index(drop=True)
        else:
            df_sc = pd.DataFrame([{"訊息": "此條件組合於回測區間內無符合交易訊號"}])
        sheet_tables.append((s_name, df_sc))

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by=["獲利因子", "單筆期望值(%)"], ascending=[False, False]).reset_index(drop=True)

    print("\n📊 總覽比較表（依獲利因子排序）：")
    print(summary_df.to_string(index=False))

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="總覽比較表", index=False)
        for s_name, df_sc in sheet_tables:
            df_sc.to_excel(writer, sheet_name=s_name, index=False)

        for sname in writer.sheets:
            ws = writer.sheets[sname]
            ws.freeze_panes = "A2"
            for col_idx in range(1, ws.max_column + 1):
                col_letter = ws.cell(row=1, column=col_idx).column_letter
                max_len = max(
                    sum(2 if ord(ch) > 127 else 1 for ch in str(ws.cell(row=r, column=col_idx).value or ""))
                    for r in range(1, min(ws.max_row, 300) + 1)
                )
                ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 40)

    print(f"✅ 已將所有 {len(sheet_tables)} 組結果寫入單一 Excel 檔案：{args.output}（共 {1 + len(sheet_tables)} 個工作表）")


def parse_args():
    parser = argparse.ArgumentParser(description="均線壓縮一陽穿多線 (v11) 單一 XLSX 多工作表排列組合回測腳本")
    parser.add_argument("--config", type=str, default="", help="外部 YAML/JSON 情境設定檔路徑（選填）")
    parser.add_argument("--start", type=str, default="2024-01-01", help="回測起始日 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2026-08-31", help="回測結束日 (YYYY-MM-DD)")
    parser.add_argument("--tickers", type=str, default="", help="指定股票代號，逗號分隔（留空則掃描全市場普通股）")
    parser.add_argument("--max-price", type=float, default=150.0, help="訊號日收盤價上限（預設 150，0 代表不限）")
    parser.add_argument("--ma20-confirm-days", type=int, default=2, help="波段停利：連續跌破 20MA 確認天數（預設 2）")
    parser.add_argument("--max-hold", type=int, default=60, help="單筆最長持有交易日數（預設 60）")
    parser.add_argument("--fee-pct", type=float, default=0.00585, help="單筆來回交易成本比例（預設 0.00585）")
    parser.add_argument("--grid-overheat", type=str, default="both", choices=["both", "on", "off"], help="測試過熱濾網：both/on/off（預設 both）")
    parser.add_argument("--grid-vol-mults", type=str, default="4.0,0", help="測試量比上限逗號清單（預設 4.0,0）")
    parser.add_argument("--grid-bull", type=str, default="both", choices=["both", "on", "off"], help="測試大盤多頭濾網：both/on/off（預設 both）")
    parser.add_argument("--grid-be-triggers", type=str, default="0,6.0,8.0", help="測試保本觸發浮盈(%)逗號清單（預設 0,6.0,8.0）")
    parser.add_argument("--grid-be-modes", type=str, default="intraday,close", help="測試保本判定模式：intraday,close（預設 intraday,close）")
    parser.add_argument("--chunk-size", type=int, default=40, help="每批下載標的數（預設 40）")
    parser.add_argument("--delay", type=float, default=0.8, help="每批下載間隔秒數（預設 0.8）")
    parser.add_argument("--output", type=str, default="backtest_ma_squeeze_all_combos.xlsx", help="輸出單一 Excel 報表檔名")
    return parser.parse_args()


if __name__ == "__main__":
    run_multi_sheet_backtest(parse_args())
