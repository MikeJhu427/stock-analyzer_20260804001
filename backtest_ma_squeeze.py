#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
均線壓縮一陽穿多線（v11）歷史回測驗證腳本 v4（分批鎖利＋20MA波段抱單制）
==========================================================================
更新重點（v4 出場邏輯：方案 B 分批停利 ＋ 方案 A 防微破洗盤）：
  1. 訊號日 t：MA_Squeeze_Pass == True（自動往前多抓 2 年暖機期，確保 120MA 與 12 個月還原月KD準確）。
  2. 進場日 t+1：以隔日開盤價買進（自動排除一字漲停鎖死無法買進之虛假交易）。
  3. 出場規則（收盤確認制，以觸發當日收盤價平倉）：
     - 【硬停損（全倉 100%）】：收盤價 < 訊號日 t 最低價（起漲防線），立即全倉出場。
     - 【第一段停利（先賣 50% 鎖利）】：持倉 100% 期間，滿足以下任一條件即先獲利了結 50%：
       (A) 高檔爆量長上影：進場滿 3 個交易日後，盤中最高價 >= 進場價 * 1.15（+15%），
           當日量 >= 前日 5MA * 1.8 倍、振幅 >= 2.0%、上影線佔總振幅 >= 40%。
       (B) 防微破洗盤之爆量關鍵支撐：爆量 K 棒（量 >= 前日 5MA * 1.5 倍）且最低價 >= 進場價 * 1.05（+5%）
           動態建立／上移支撐價；後續須滿足「連續 2 日收盤跌破支撐價」或「單日帶量黑 K（量 >= 前日 5MA）
           收盤深破支撐逾 -2.5%」，才觸發先賣 50%（濾除像 -0.7% 的量縮微破洗盤）。
     - 【第二段停利（剩餘 50% 沿 20MA 抱波段）】：第一段鎖利後，剩餘 50% 部位改守 20MA（月線）：
       連續 2 個交易日收盤跌破 20MA 即全清出場（若跌破硬停損亦立即全清）。
     - 【最長持有】：超過 --max-hold（預設 60 個交易日）強制全清。
  4. 摩擦成本：各段出場皆扣除 0.585%（買賣手續費 0.1425%*2 + 證交稅 0.3%），分批出場以 50%/50% 加權計算淨報酬。

使用範例：
  # 快速測試指定標的
  python backtest_ma_squeeze_v4.py --tickers 6147,6909,2344,3029 --start 2025-08-01 --end 2026-08-31

  # 全市場普通股 2024~2025 完整回測（150 元以下）
  python backtest_ma_squeeze_v4.py --start 2024-01-01 --end 2025-12-31 --max-price 150
"""

import argparse
import datetime
import time
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

import strategy_core as core
import ma_squeeze_strategy as msq

warnings.filterwarnings("ignore")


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


def classify_ignition_bucket(score: int, kbar_ok: bool) -> str:
    """將點火結果歸類為統計分層標籤。"""
    if score >= 1 and not kbar_ok:
        return "⚠️ 具點火失敗風險"
    if score == 3:
        return "🔥 3/3全中(達標)"
    if score == 2:
        return "⚡ 2/3(達標)"
    if score == 1:
        return "1/3(達標)"
    return "0/3(無點火)"


def simulate_stock_trades(
    ticker: str,
    stock_name: str,
    df: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    twii_bull_map: Dict[pd.Timestamp, bool],
    max_price: float = 150.0,
    max_hold_days: int = 60,
    round_trip_cost: float = 0.00585,
    upper_shadow_vol_mult: float = 1.8,
    upper_shadow_ratio_th: float = 0.40,
    upper_shadow_min_amp_pct: float = 2.0,
    upper_shadow_min_profit_pct: float = 15.0,
    upper_shadow_min_hold_days: int = 3,
    pivot_vol_mult: float = 1.5,
    pivot_min_profit_pct: float = 5.0,
    support_confirm_days: int = 2,
    support_deep_break_pct: float = 2.5,
    ma20_confirm_days: int = 2
) -> List[Dict]:
    """
    針對單一標的執行逐日無未來函數回測模擬（v4 分批鎖利＋20MA波段抱單制）。
    """
    if df is None or df.empty or len(df) < 130:
        return []

    work = df.copy()
    work["Volume_Lots"] = work["Volume"] / 1000.0
    work["Vol_MA5"] = work["Volume_Lots"].rolling(5).mean()
    work["MA20"] = work["Close"].rolling(20).mean()

    sq_res = msq.MASqueezeBreakoutStrategy.evaluate(work)
    for col in sq_res.columns:
        work[col] = sq_res[col]

    dates = work.index
    opens = work["Open"].values
    highs = work["High"].values
    lows = work["Low"].values
    closes = work["Close"].values
    vols = work["Volume_Lots"].values
    vol_ma5s = work["Vol_MA5"].values
    ma20s = work["MA20"].values

    pass_flags = work["MA_Squeeze_Pass"].fillna(False).astype(bool).values
    ign_scores = work["MA_Squeeze_Ignition_Score"].fillna(0).astype(int).values
    ign_kbar_oks = work["MA_Squeeze_Ignition_KBar_OK"].fillna(False).astype(bool).values
    ign_labels = work["MA_Squeeze_Ignition_Label"].astype(str).values
    spreads = work["MA_Squeeze_Spread_Pct"].values
    vol_mults = work["MA_Squeeze_Vol_Mult5"].values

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

        entry_idx = i + 1
        entry_open = float(opens[entry_idx])
        entry_high = float(highs[entry_idx])
        entry_low = float(lows[entry_idx])

        # 排除隔日一字漲停鎖死買不到的虛假交易
        open_gap_pct = (entry_open / sig_close - 1.0) * 100.0
        if (entry_open == entry_high == entry_low) and (open_gap_pct >= 9.5):
            i += 1
            continue

        hard_stop = float(lows[i])
        key_vol_support: Optional[float] = None
        key_vol_support_date: str = "-"
        consec_below_support = 0

        half_exited = False
        half_exit_price: Optional[float] = None
        half_exit_date: str = "-"
        half_exit_reason: str = "-"
        consec_below_ma20 = 0

        exit_idx = min(n - 1, entry_idx + max_hold_days)
        exit_reason = "到期平倉"

        max_high_seen = entry_high
        min_low_seen = entry_low

        for j in range(entry_idx, min(n, entry_idx + max_hold_days + 1)):
            o_j = float(opens[j])
            h_j = float(highs[j])
            l_j = float(lows[j])
            c_j = float(closes[j])
            v_j = float(vols[j])
            prev_c_j = float(closes[j - 1]) if j > 0 else c_j
            prev_vma5 = float(vol_ma5s[j - 1]) if (j > 0 and pd.notna(vol_ma5s[j - 1])) else np.nan
            ma20_j = float(ma20s[j]) if pd.notna(ma20s[j]) else np.nan

            if h_j > max_high_seen:
                max_high_seen = h_j
            if l_j < min_low_seen:
                min_low_seen = l_j

            # 1. 硬停損優先（無論全倉或半倉，收盤跌破訊號日最低點即全清）
            if c_j < hard_stop:
                exit_idx = j
                exit_reason = "硬停損(破起漲低點)" if not half_exited else "餘倉停損(破起漲低點)"
                break

            if not half_exited:
                # ========================================================
                # 第一階段（持有 100%）：觸發高檔爆量長上影 或 防微破之爆量支撐 -> 先賣 50% 鎖利
                # ========================================================
                stage1_trigger = False
                stage1_reason = ""

                # 停利 A：高檔爆量長上影
                if (j - entry_idx) >= upper_shadow_min_hold_days and pd.notna(prev_vma5) and prev_vma5 > 0 and prev_c_j > 0:
                    total_range = h_j - l_j
                    amp_pct = (total_range / prev_c_j) * 100.0
                    ushadow_ratio = ((h_j - max(o_j, c_j)) / total_range) if total_range > 0 else 0.0
                    min_high_for_shadow = entry_open * (1.0 + upper_shadow_min_profit_pct / 100.0)
                    if (
                        (h_j >= min_high_for_shadow)
                        and (v_j >= prev_vma5 * upper_shadow_vol_mult)
                        and (amp_pct >= upper_shadow_min_amp_pct)
                        and (ushadow_ratio >= upper_shadow_ratio_th)
                    ):
                        stage1_trigger = True
                        stage1_reason = "半倉鎖利(高檔爆量長上影)"

                # 停利 B：防微破洗盤之爆量關鍵支撐（連 2 日站不回 或 單日帶量黑K深破 > 2.5%）
                if (not stage1_trigger) and (key_vol_support is not None):
                    if c_j < key_vol_support:
                        consec_below_support += 1
                        deep_break = (c_j < key_vol_support * (1.0 - support_deep_break_pct / 100.0))
                        heavy_black = (c_j < o_j) and pd.notna(prev_vma5) and prev_vma5 > 0 and (v_j >= prev_vma5)
                        if consec_below_support >= support_confirm_days:
                            stage1_trigger = True
                            stage1_reason = f"半倉鎖利(連{support_confirm_days}日破爆量支撐{key_vol_support:.2f})"
                        elif deep_break and heavy_black:
                            stage1_trigger = True
                            stage1_reason = f"半倉鎖利(帶量深破爆量支撐{key_vol_support:.2f})"
                    else:
                        consec_below_support = 0

                if stage1_trigger:
                    half_exited = True
                    half_exit_price = c_j
                    half_exit_date = dates[j].strftime("%Y-%m-%d")
                    half_exit_reason = stage1_reason
                    # 若當日已經跌破 20MA，同步起算連破天數
                    if pd.notna(ma20_j) and c_j < ma20_j:
                        consec_below_ma20 = 1
                    else:
                        consec_below_ma20 = 0
                    continue

                # 動態更新爆量關鍵支撐（須爆量 K 棒最低價 >= 進場價 * (1 + pivot_min_profit_pct%) 且 > 硬停損，只上移不下移）
                if pd.notna(prev_vma5) and prev_vma5 > 0 and v_j >= prev_vma5 * pivot_vol_mult:
                    min_support_price = max(hard_stop, entry_open * (1.0 + pivot_min_profit_pct / 100.0))
                    if l_j >= min_support_price:
                        if key_vol_support is None or l_j > key_vol_support:
                            key_vol_support = l_j
                            key_vol_support_date = dates[j].strftime("%Y-%m-%d")
                            consec_below_support = 0

            else:
                # ========================================================
                # 第二階段（剩餘 50%）：沿 20MA（月線）抱整段波段，連 2 日收盤破 20MA 全清
                # ========================================================
                if pd.notna(ma20_j) and c_j < ma20_j:
                    consec_below_ma20 += 1
                    if consec_below_ma20 >= ma20_confirm_days:
                        exit_idx = j
                        exit_reason = f"餘倉全清(連{ma20_confirm_days}日破20MA)"
                        break
                else:
                    consec_below_ma20 = 0

        exit_price = float(closes[exit_idx])
        if half_exited and half_exit_price is not None:
            gross_1 = (half_exit_price / entry_open - 1.0) * 100.0
            gross_2 = (exit_price / entry_open - 1.0) * 100.0
            net_1 = ((half_exit_price / entry_open) * (1.0 - round_trip_cost) - 1.0) * 100.0
            net_2 = ((exit_price / entry_open) * (1.0 - round_trip_cost) - 1.0) * 100.0
            gross_ret = 0.5 * gross_1 + 0.5 * gross_2
            net_ret = 0.5 * net_1 + 0.5 * net_2
            if exit_reason == "到期平倉":
                exit_reason = "餘倉全清(到期平倉)"
        else:
            gross_ret = (exit_price / entry_open - 1.0) * 100.0
            net_ret = ((exit_price / entry_open) * (1.0 - round_trip_cost) - 1.0) * 100.0

        mfe_pct = (max_high_seen / entry_open - 1.0) * 100.0
        mae_pct = (min_low_seen / entry_open - 1.0) * 100.0
        hold_days = int(exit_idx - entry_idx + 1)

        twii_bull = twii_bull_map.get(sig_dt, None)
        if twii_bull is True:
            mkt_label = "大盤多頭(TWII>=20MA)"
        elif twii_bull is False:
            mkt_label = "大盤空頭(TWII<20MA)"
        else:
            mkt_label = "大盤未知"

        ign_score = int(ign_scores[i])
        ign_kbar_ok = bool(ign_kbar_oks[i])
        ign_bucket = classify_ignition_bucket(ign_score, ign_kbar_ok)

        trades.append({
            "股票代號": ticker.split(".")[0],
            "股票名稱": stock_name,
            "訊號年份": sig_dt.year,
            "訊號日期": sig_dt.strftime("%Y-%m-%d"),
            "進場日期": dates[entry_idx].strftime("%Y-%m-%d"),
            "半倉出場日期": half_exit_date,
            "半倉出場價": round(half_exit_price, 2) if half_exit_price is not None else np.nan,
            "半倉出場原因": half_exit_reason,
            "出場日期": dates[exit_idx].strftime("%Y-%m-%d"),
            "持有天數": hold_days,
            "訊號收盤價": round(sig_close, 2),
            "硬停損價": round(hard_stop, 2),
            "爆量關鍵支撐價": round(key_vol_support, 2) if key_vol_support is not None else np.nan,
            "爆量支撐日期": key_vol_support_date,
            "進場開盤價": round(entry_open, 2),
            "出場收盤價": round(exit_price, 2),
            "毛報酬(%)": round(gross_ret, 2),
            "淨報酬(%)": round(net_ret, 2),
            "最大有利MFE(%)": round(mfe_pct, 2),
            "最大不利MAE(%)": round(mae_pct, 2),
            "出場原因": exit_reason,
            "點火分級": ign_bucket,
            "點火分數": ign_score,
            "K棒品質達標": "是" if ign_kbar_ok else "否",
            "點火標籤": ign_labels[i],
            "均線極差(%)": round(float(spreads[i]), 2) if pd.notna(spreads[i]) else np.nan,
            "突破量比(5MA)": round(float(vol_mults[i]), 2) if pd.notna(vol_mults[i]) else np.nan,
            "大盤環境": mkt_label
        })

        # 全部平倉後才接受下一次訊號
        i = exit_idx + 1

    return trades


def compute_performance_summary(trades_df: pd.DataFrame, group_name: str = "全部標的") -> Dict:
    """計算單一分組之核心績效統計指標。"""
    if trades_df is None or trades_df.empty:
        return {
            "分組": group_name,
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
            "平均持有天數": 0.0
        }

    df = trades_df.sort_values(by=["進場日期", "股票代號"]).reset_index(drop=True)
    rets = df["淨報酬(%)"].astype(float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]

    total = len(rets)
    win_rate = len(wins) / total * 100.0
    avg_ret = float(rets.mean())
    med_ret = float(rets.median())
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss < 0 else (np.inf if avg_win > 0 else 0.0)

    sum_win = float(wins.sum()) if len(wins) > 0 else 0.0
    sum_loss = abs(float(losses.sum())) if len(losses) > 0 else 0.0
    profit_factor = (sum_win / sum_loss) if sum_loss > 0 else (np.inf if sum_win > 0 else 0.0)

    expectancy = (win_rate / 100.0) * avg_win + (1.0 - win_rate / 100.0) * avg_loss

    equity = (1.0 + (rets / 100.0) * 0.10).cumprod()
    peak = equity.cummax()
    dd = (equity / peak - 1.0) * 100.0
    mdd = float(dd.min()) if len(dd) > 0 else 0.0

    return {
        "分組": group_name,
        "交易筆數": int(total),
        "勝率(%)": round(win_rate, 2),
        "平均淨報酬(%)": round(avg_ret, 2),
        "中位數淨報酬(%)": round(med_ret, 2),
        "平均獲利(%)": round(avg_win, 2),
        "平均虧損(%)": round(avg_loss, 2),
        "盈虧比": round(payoff, 2) if np.isfinite(payoff) else 99.99,
        "獲利因子": round(profit_factor, 2) if np.isfinite(profit_factor) else 99.99,
        "單筆期望值(%)": round(expectancy, 2),
        "逐筆等權MDD(%)": round(mdd, 2),
        "平均持有天數": round(float(df["持有天數"].mean()), 1)
    }


def build_summary_table(trades_df: pd.DataFrame) -> pd.DataFrame:
    """產出總覽與多維度分層績效表（整體、點火分級、大盤環境、年度）。"""
    rows = [compute_performance_summary(trades_df, "【全部訊號總覽】")]
    if trades_df.empty:
        return pd.DataFrame(rows)

    for bucket in ["🔥 3/3全中(達標)", "⚡ 2/3(達標)", "1/3(達標)", "0/3(無點火)", "⚠️ 具點火失敗風險"]:
        sub = trades_df[trades_df["點火分級"] == bucket]
        if not sub.empty:
            rows.append(compute_performance_summary(sub, f"點火分級：{bucket}"))

    for mkt in ["大盤多頭(TWII>=20MA)", "大盤空頭(TWII<20MA)"]:
        sub = trades_df[trades_df["大盤環境"] == mkt]
        if not sub.empty:
            rows.append(compute_performance_summary(sub, f"大盤濾網：{mkt}"))

    for yr in sorted(trades_df["訊號年份"].unique()):
        sub = trades_df[trades_df["訊號年份"] == yr]
        rows.append(compute_performance_summary(sub, f"年度統計：{yr}"))

    return pd.DataFrame(rows)


def export_report(summary_df: pd.DataFrame, trades_df: pd.DataFrame, output_path: str):
    """匯出雙工作表 Excel 報表（若未安裝 openpyxl 則自動降級 CSV）。"""
    try:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="總覽與分層績效", index=False)
            trades_df.to_excel(writer, sheet_name="逐筆交易明細", index=False)

            for sname in ("總覽與分層績效", "逐筆交易明細"):
                ws = writer.sheets[sname]
                ws.freeze_panes = "A2"
                for col_idx in range(1, ws.max_column + 1):
                    col_letter = ws.cell(row=1, column=col_idx).column_letter
                    max_len = max(
                        sum(2 if ord(ch) > 127 else 1 for ch in str(ws.cell(row=r, column=col_idx).value or ""))
                        for r in range(1, min(ws.max_row, 300) + 1)
                    )
                    ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)
        print(f"✅ 已匯出回測報表：{output_path}")
    except ImportError:
        base = output_path.rsplit(".", 1)[0]
        summary_df.to_csv(f"{base}_summary.csv", index=False, encoding="utf-8-sig")
        trades_df.to_csv(f"{base}_trades.csv", index=False, encoding="utf-8-sig")
        print(f"⚠️ 未安裝 openpyxl，已改匯出 CSV：{base}_summary.csv / {base}_trades.csv")


def run_backtest(args):
    start_ts = pd.to_datetime(args.start).normalize()
    end_ts = pd.to_datetime(args.end).normalize()
    dl_start = (start_ts - datetime.timedelta(days=730)).strftime("%Y-%m-%d")
    dl_end = (end_ts + datetime.timedelta(days=120)).strftime("%Y-%m-%d")

    session = core.get_yf_session()
    print(f"🚀 開始回測區間：{args.start} ~ {args.end}（資料下載：{dl_start} ~ {dl_end}）")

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
    print(
        f"📌 預計檢測標的數：{len(tickers)} 檔 | 股價上限：{args.max_price if args.max_price > 0 else '不限'} | "
        f"v4 分批停利：50%鎖利(高檔長上影 或 連{args.support_confirm_days}日破/帶量深破{args.support_deep_break:.1f}%爆量支撐) ＋ "
        f"50%守20MA(連{args.ma20_confirm_days}日破) | 最長持有：{args.max_hold} 日"
    )

    twii_bull_map = fetch_twii_regime_map(dl_start, dl_end, session)
    all_trades: List[Dict] = []
    chunk_size = max(1, int(args.chunk_size))

    for idx in range(0, len(tickers), chunk_size):
        chunk = tickers[idx:idx + chunk_size]
        done = min(idx + chunk_size, len(tickers))
        print(f"⏳ 進度：{done} / {len(tickers)} 檔（目前累計交易 {len(all_trades)} 筆）...")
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
                    if df_t.empty or len(df_t) < 130:
                        continue

                    t_trades = simulate_stock_trades(
                        ticker=t,
                        stock_name=target_map[t],
                        df=df_t,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        twii_bull_map=twii_bull_map,
                        max_price=float(args.max_price),
                        max_hold_days=int(args.max_hold),
                        round_trip_cost=float(args.fee_pct),
                        upper_shadow_vol_mult=float(args.upper_shadow_vol_mult),
                        upper_shadow_ratio_th=float(args.upper_shadow_ratio),
                        upper_shadow_min_amp_pct=float(args.upper_shadow_min_amp),
                        upper_shadow_min_profit_pct=float(args.upper_shadow_min_profit),
                        upper_shadow_min_hold_days=int(args.upper_shadow_min_hold),
                        pivot_vol_mult=float(args.pivot_vol_mult),
                        pivot_min_profit_pct=float(args.pivot_min_profit),
                        support_confirm_days=int(args.support_confirm_days),
                        support_deep_break_pct=float(args.support_deep_break),
                        ma20_confirm_days=int(args.ma20_confirm_days)
                    )
                    all_trades.extend(t_trades)
                except Exception:
                    continue
        except Exception:
            pass
        if done < len(tickers):
            time.sleep(float(args.delay))

    trades_df = pd.DataFrame(all_trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(by=["進場日期", "股票代號"]).reset_index(drop=True)

    summary_df = build_summary_table(trades_df)
    print("\n📊 回測績效總覽與分層統計：")
    print(summary_df.to_string(index=False))

    export_report(summary_df, trades_df, args.output)


def parse_args():
    parser = argparse.ArgumentParser(description="均線壓縮一陽穿多線 (v11) 歷史回測驗證腳本 v4（分批鎖利＋20MA波段抱單制）")
    parser.add_argument("--start", type=str, default="2024-01-01", help="回測起始日 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2025-12-31", help="回測結束日 (YYYY-MM-DD)")
    parser.add_argument("--tickers", type=str, default="", help="指定股票代號，逗號分隔（留空則掃描全市場普通股）")
    parser.add_argument("--max-price", type=float, default=150.0, help="訊號日收盤價上限（0 代表不限）")
    parser.add_argument("--trail-ma", type=int, default=10, help="（相容舊版 Workflow 保留參數，v4 餘倉固定守 20MA）")
    parser.add_argument("--upper-shadow-vol-mult", type=float, default=1.8, help="高檔爆量長上影：量比門檻（對前日 5MA，預設 1.8）")
    parser.add_argument("--upper-shadow-ratio", type=float, default=0.40, help="高檔爆量長上影：上影線佔總振幅門檻（預設 0.40）")
    parser.add_argument("--upper-shadow-min-amp", type=float, default=2.0, help="高檔爆量長上影：最低日振幅百分比（預設 2.0%）")
    parser.add_argument("--upper-shadow-min-profit", type=float, default=15.0, help="高檔爆量長上影：盤中最低浮盈門檻百分比（預設 15.0%）")
    parser.add_argument("--upper-shadow-min-hold", type=int, default=3, help="高檔爆量長上影：進場後最少持有交易日數（預設 3）")
    parser.add_argument("--pivot-vol-mult", type=float, default=1.5, help="爆量關鍵支撐：爆量 K 棒量比門檻（對前日 5MA，預設 1.5）")
    parser.add_argument("--pivot-min-profit", type=float, default=5.0, help="爆量關鍵支撐：爆量日最低價須高於進場價之百分比（預設 5.0%）")
    parser.add_argument("--support-confirm-days", type=int, default=2, help="防微破洗盤：連續跌破爆量支撐確認天數（預設 2）")
    parser.add_argument("--support-deep-break", type=float, default=2.5, help="防微破洗盤：單日帶量黑K深破支撐百分比（預設 2.5%）")
    parser.add_argument("--ma20-confirm-days", type=int, default=2, help="餘倉波段停利：連續跌破 20MA 確認天數（預設 2）")
    parser.add_argument("--max-hold", type=int, default=60, help="單筆最長持有交易日數（預設 60）")
    parser.add_argument("--fee-pct", type=float, default=0.00585, help="單筆來回交易成本比例（預設 0.00585）")
    parser.add_argument("--chunk-size", type=int, default=40, help="每批下載標的數（預設 40）")
    parser.add_argument("--delay", type=float, default=0.8, help="每批下載間隔秒數（預設 0.8）")
    parser.add_argument("--output", type=str, default="backtest_ma_squeeze_report.xlsx", help="輸出報表檔名")
    return parser.parse_args()


if __name__ == "__main__":
    run_backtest(parse_args())
