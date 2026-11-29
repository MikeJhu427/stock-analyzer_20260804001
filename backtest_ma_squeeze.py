#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
均線壓縮一陽穿多線（v11）歷史回測驗證腳本 v5（全倉守硬停損＋連2日破20MA抱滿波段＋過熱濾網）
========================================================================================
更新重點（v5 出場與進場過熱濾網）：
  1. 訊號日 t：MA_Squeeze_Pass == True（自動往前多抓 2 年暖機期，確保 120MA 與 12 個月還原月KD準確）。
  2. 進場濾網（可選，預設開啟）：
     - --max-vol-mult（預設 4.0）：排除突破量比(5MA) 超過上限之爆天量追高訊號（0 代表不限）。
     - --exclude-overheat（預設啟用，可用 --no-exclude-overheat 關閉）：排除 MA_Squeeze_Overheat_Flag == True
       （即爆量過熱 >= 4.5x 或高點火 >= 2/3）之追高訊號，專注捕捉剛啟動之低過熱主升段。
  3. 進場日 t+1：以隔日開盤價全倉（100%）買進（自動排除一字漲停鎖死無法買進之虛假交易）。
  4. 出場規則（收盤確認制，全倉 100% 進出以完整吃滿主升段）：
     - 【硬停損】：收盤價 < 訊號日 t 最低價（起漲防線），立即全清出場。
     - 【波段移動停利】：進場次日（t+2）起，連續 2 個交易日收盤價 < 20MA（月線）即全清出場
       （可透過 --ma20-confirm-days 調整確認天數）。
     - 【最長持有】：超過 --max-hold（預設 60 個交易日）強制全清。
  5. 摩擦成本：單筆統一扣除 0.585%（買賣手續費 0.1425%*2 + 證交稅 0.3%）。

使用範例：
  # 1. 指定標的驗證（預設排除過熱與量比>4.0x）
  python backtest_ma_squeeze_v5.py --tickers 6147,6909,2344,3029 --start 2025-08-01 --end 2026-08-31

  # 2. 全市場普通股完整回測（含過熱濾網）
  python backtest_ma_squeeze_v5.py --start 2025-08-01 --end 2026-08-31 --max-price 150

  # 3. 關閉過熱濾網、僅測試純全倉抱 20MA 出場效果
  python backtest_ma_squeeze_v5.py --start 2025-08-01 --end 2026-08-31 --no-exclude-overheat --max-vol-mult 0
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
    ma20_confirm_days: int = 2,
    max_vol_mult: float = 4.0,
    exclude_overheat: bool = True,
    breakeven_trigger_pct: float = 6.0
) -> List[Dict]:
    """
    針對單一標的執行逐日無未來函數回測模擬（v5 全倉守硬停損＋連2日破20MA抱滿波段）。
    """
    if df is None or df.empty or len(df) < 130:
        return []

    work = df.copy()
    work["Volume_Lots"] = work["Volume"] / 1000.0
    work["MA20"] = work["Close"].rolling(20).mean()

    sq_res = msq.MASqueezeBreakoutStrategy.evaluate(work)
    for col in sq_res.columns:
        work[col] = sq_res[col]

    dates = work.index
    opens = work["Open"].values
    highs = work["High"].values
    lows = work["Low"].values
    closes = work["Close"].values
    ma20s = work["MA20"].values

    pass_flags = work["MA_Squeeze_Pass"].fillna(False).astype(bool).values
    ign_scores = work["MA_Squeeze_Ignition_Score"].fillna(0).astype(int).values
    ign_kbar_oks = work["MA_Squeeze_Ignition_KBar_OK"].fillna(False).astype(bool).values
    ign_labels = work["MA_Squeeze_Ignition_Label"].astype(str).values
    spreads = work["MA_Squeeze_Spread_Pct"].values
    vol_mults = work["MA_Squeeze_Vol_Mult5"].values

    if "MA_Squeeze_Overheat_Flag" in work.columns:
        oh_flags = work["MA_Squeeze_Overheat_Flag"].fillna(False).astype(bool).values
    else:
        oh_flags = (
            ((pd.Series(vol_mults).fillna(0.0).values >= 4.5) | (ign_scores >= 2))
        )

    if "MA_Squeeze_Overheat_Tags" in work.columns:
        oh_tags = work["MA_Squeeze_Overheat_Tags"].fillna("").astype(str).values
    else:
        oh_tags = np.full(len(work), "", dtype=object)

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
        breakeven_price = entry_open * (1.0 + max(0.0, float(round_trip_cost)) + 0.0002)
        breakeven_active = False
        consec_below_ma20 = 0
        exit_idx = min(n - 1, entry_idx + max_hold_days)
        exit_reason = "到期平倉"

        max_high_seen = entry_high
        min_low_seen = entry_low

        for j in range(entry_idx, min(n, entry_idx + max_hold_days + 1)):
            h_j = float(highs[j])
            l_j = float(lows[j])
            c_j = float(closes[j])
            ma20_j = float(ma20s[j]) if pd.notna(ma20s[j]) else np.nan

            if h_j > max_high_seen:
                max_high_seen = h_j
            if l_j < min_low_seen:
                min_low_seen = l_j

            # 浮盈達標後啟動保本停損（上移至覆蓋交易成本之保本價，不影響後續大波段）
            if breakeven_trigger_pct > 0 and ((max_high_seen / entry_open - 1.0) * 100.0) >= breakeven_trigger_pct:
                breakeven_active = True

            # 1. 保本停損或硬停損優先（收盤跌破防線即全清）
            if breakeven_active and c_j < breakeven_price:
                exit_idx = j
                exit_reason = f"保本停損(曾達+{breakeven_trigger_pct:.1f}%)"
                break

            if c_j < hard_stop:
                exit_idx = j
                exit_reason = "硬停損(破起漲低點)"
                break

            # 2. 波段移動停利（進場次日起，連續 ma20_confirm_days 日收盤跌破 20MA 全清）
            if j > entry_idx and pd.notna(ma20_j) and c_j < ma20_j:
                consec_below_ma20 += 1
                if consec_below_ma20 >= ma20_confirm_days:
                    exit_idx = j
                    exit_reason = f"波段停利(連{ma20_confirm_days}日破20MA)"
                    break
            else:
                consec_below_ma20 = 0

        exit_price = float(closes[exit_idx])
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
            "出場日期": dates[exit_idx].strftime("%Y-%m-%d"),
            "持有天數": hold_days,
            "訊號收盤價": round(sig_close, 2),
            "硬停損價": round(hard_stop, 2),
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
            "過熱警示": oh_tags[i] if oh_tags[i] else "無",
            "均線極差(%)": round(float(spreads[i]), 2) if pd.notna(spreads[i]) else np.nan,
            "突破量比(5MA)": round(vm_val, 2) if pd.notna(vm_val) else np.nan,
            "大盤環境": mkt_label
        })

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
    vol_cap_str = f"<={args.max_vol_mult:.1f}x" if args.max_vol_mult > 0 else "不限"
    oh_str = "開啟(排除爆量>=4.5x或高點火>=2/3)" if args.exclude_overheat else "關閉"
    print(
        f"📌 預計檢測標的數：{len(tickers)} 檔 | 股價上限：{args.max_price if args.max_price > 0 else '不限'} | "
        f"量比上限：{vol_cap_str} | 過熱濾網：{oh_str} | "
        f"出場：全倉守硬停損 ＋ 連{args.ma20_confirm_days}日破20MA全清 | 最長持有：{args.max_hold} 日"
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
                        ma20_confirm_days=int(args.ma20_confirm_days),
                        max_vol_mult=float(args.max_vol_mult),
                        exclude_overheat=bool(args.exclude_overheat),
                        breakeven_trigger_pct=float(args.breakeven_trigger)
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
    parser = argparse.ArgumentParser(description="均線壓縮一陽穿多線 (v11) 歷史回測驗證腳本 v5（全倉抱20MA＋過熱濾網）")
    parser.add_argument("--start", type=str, default="2024-01-01", help="回測起始日 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2025-12-31", help="回測結束日 (YYYY-MM-DD)")
    parser.add_argument("--tickers", type=str, default="", help="指定股票代號，逗號分隔（留空則掃描全市場普通股）")
    parser.add_argument("--max-price", type=float, default=150.0, help="訊號日收盤價上限（0 代表不限）")
    parser.add_argument("--trail-ma", type=int, default=20, help="（相容舊版 Workflow 保留參數，v5 全倉固定守 20MA）")
    parser.add_argument("--ma20-confirm-days", type=int, default=2, help="波段停利：連續跌破 20MA 確認天數（預設 2）")
    parser.add_argument("--max-vol-mult", type=float, default=4.0, help="進場濾網：突破量比(5MA) 上限（預設 4.0，0 代表不限）")
    parser.add_argument("--breakeven-trigger", type=float, default=6.0, help="保本停損觸發浮盈百分比（預設 6.0，0 代表關閉）")
    parser.add_argument("--exclude-overheat", action=argparse.BooleanOptionalAction, default=True, help="進場濾網：是否排除過熱警示標的（預設啟用，可用 --no-exclude-overheat 關閉）")
    parser.add_argument("--max-hold", type=int, default=60, help="單筆最長持有交易日數（預設 60）")
    parser.add_argument("--fee-pct", type=float, default=0.00585, help="單筆來回交易成本比例（預設 0.00585）")
    parser.add_argument("--chunk-size", type=int, default=40, help="每批下載標的數（預設 40）")
    parser.add_argument("--delay", type=float, default=0.8, help="每批下載間隔秒數（預設 0.8）")
    parser.add_argument("--output", type=str, default="backtest_ma_squeeze_report.xlsx", help="輸出報表檔名")
    return parser.parse_args()


if __name__ == "__main__":
    run_backtest(parse_args())
