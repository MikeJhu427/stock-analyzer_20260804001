import numpy as np
import pandas as pd
from typing import Dict, Optional
import strategy_core as core

MA_SQUEEZE_TAG = "均線壓縮一陽穿多線"
MA_SQUEEZE_LOOKBACK_COL = "均線壓縮一陽穿多線回測滿足次數"
MA_SQUEEZE_IGNITION_STRENGTH_COL = "飆股點火強度(當日)"
MA_SQUEEZE_IGNITION_LOOKBACK_COL = "均線壓縮飆股點火30日回測次數"
MA_SQUEEZE_LEAD_COLUMNS = [
    MA_SQUEEZE_LOOKBACK_COL,
    MA_SQUEEZE_IGNITION_STRENGTH_COL,
    MA_SQUEEZE_IGNITION_LOOKBACK_COL
]

MA_SQUEEZE_COLUMNS = [
    "均線壓縮一陽穿多線",
    "均線壓縮診斷",
    "均線壓縮極差(%)",
    "壓縮布林帶寬(%)",
    "突破量比(5MA)"
]

MA_SQUEEZE_DEFAULT_PARAMS = {
    "ma_squeeze_window": 5,
    "ma_max_spread_pct": 7.0,
    "bbw_max_pct": 12.0,
    "bbw_lookback": 60,
    "bbw_low_quantile": 0.50,
    "anti_choppy_window": 10,
    "ma20_cross_deadband_pct": 0.5,
    "max_ma20_crosses": 2,
    "max_kd_crosses": 2,
    "min_body_pct": 3.5,
    "max_upper_shadow_pct": 1.5,
    "min_open_below_mas": 2,
    "prev_close_above_ma_max_pct": 1.5,
    "open_above_ma_max_pct": 2.0,
    "min_vol_mult_5ma": 1.8,
    "min_vol_lots": 1500.0,
    "min_turnover_twd": 50_000_000.0,
    "kd_low_lookback": 5,
    "kd_div_lookback": 20,
    "kd_high_zone_th": 70.0,
    "macd_prior_lookback": 25,
    "macd_prior_min_hist": -0.15,
    "macd_prior_min_pct": -0.25,
    "macd_cur_min_hist": -0.10,
    "macd_cur_max_pct": 1.50,
    "ignition_bb_break_pct": 1.0,
    "ignition_max_upper_shadow_pct": 1.0,
    "ignition_high_lookback": 60,
    "ignition_min_kd_spread": 12.0,
    "ignition_min_macd_hist_pct": 0.30,
    "ignition_max_upper_shadow_range_ratio": 0.22,
    "ignition_max_upper_shadow_body_ratio": 0.50,
    "ignition_min_body_range_ratio": 0.40,
    "monthly_kd_n": 9,
    "monthly_kd_m1": 3,
    "monthly_kd_m2": 3,
    "monthly_kd_gc_lookback_months": 12,
    "monthly_kd_flat_tol": 1e-6,
    "lookback_min_ignition_score": 0,
    "lookback_min_ret_pct": -3.0,
    "lookback_max_ret_pct": 15.0,
    "lookback_dump_drop_pct": -5.0,
    "lookback_dump_consec_days": 3,
    "lookback_max_fail_risk": 3,
    "overheat_vol_mult_5ma": 4.5,
    "overheat_high_ignition_score": 2
}


class MASqueezeBreakoutStrategy:
    """
    獨立右側波段選股策略：「零模糊、均線極致壓縮後一陽穿多線」（一票否決制）。
    不參與既有 ALGO_REGISTRY 分數計算，獨立於第一階段平行判定。
    """

    @staticmethod
    def _merge_params(params: Optional[Dict] = None) -> Dict:
        cfg = MA_SQUEEZE_DEFAULT_PARAMS.copy()
        if isinstance(params, dict):
            for k in cfg.keys():
                if k in params:
                    cfg[k] = params[k]
        return cfg

    @staticmethod
    def _count_series_crosses(diff_values: np.ndarray, deadband: float = 0.0) -> int:
        """統計序列在零軸上下的有效穿越次數（絕對值 <= deadband 視為貼線忽略）。"""
        if deadband > 0.0:
            signs = np.where(diff_values > deadband, 1, np.where(diff_values < -deadband, -1, 0))
        else:
            signs = np.sign(diff_values)
        non_zero = signs[signs != 0]
        if len(non_zero) < 2:
            return 0
        return int(np.sum(non_zero[1:] != non_zero[:-1]))

    @staticmethod
    def _compute_monthly_kd_point_in_time(
        df: pd.DataFrame,
        n: int = 9,
        m1: int = 3,
        m2: int = 3,
        gc_lookback_months: int = 12,
        flat_tol: float = 1e-6
    ) -> pd.DataFrame:
        """
        計算無未來函數（Point-in-Time）之還原月K KD(n, m1, m2) 與近 N 個月金叉濾網：
        - 若輸入 df 含 'Adj Close' 欄位，會先以 Adj Close / Close 比例還原 High/Low/Close；
          若無 'Adj Close'（yfinance auto_adjust=True 預設），則直接採用已還原之 OHLC。
        - 每個交易日 i 僅使用「過去已完成月份」加上「當月截至交易日 i 的累積高低與收盤價」，
          完全排除未來函數，確保當日判定與過去 30 日回測邏輯 100% 一致。
        - 條件 5 規則：
          1. 近 gc_lookback_months 個月內（含當月截至當日）還原月K之 K、D 曾發生金叉（K > D 且前月 K <= D）。
          2. 金叉發生後至當日止不得出現死叉（每個後續月份至當日皆須維持 K > D）。
          3. 不強迫金叉後月 K 與月 D 不能往下走（只要未發生死叉即算符合）。
        回傳含 SQ_MK、SQ_MD、SQ_Prev_MK、SQ_Prev_MD、SQ_MK_GC_Pass、SQ_MK_GC_Diag 之 DataFrame。
        """
        idx_orig = df.index
        out = pd.DataFrame(index=idx_orig)
        out["SQ_MK"] = np.nan
        out["SQ_MD"] = np.nan
        out["SQ_Prev_MK"] = np.nan
        out["SQ_Prev_MD"] = np.nan
        out["SQ_MK_GC_Pass"] = False
        out["SQ_MK_GC_Diag"] = "未過5:還原月KD樣本不足"

        if df is None or df.empty:
            return out

        dt_idx = pd.to_datetime(idx_orig)
        try:
            if dt_idx.tz is not None:
                dt_idx = dt_idx.tz_convert("Asia/Taipei").tz_localize(None)
        except Exception:
            if dt_idx.tz is not None:
                dt_idx = dt_idx.tz_localize(None)

        high_s = pd.to_numeric(df["High"], errors="coerce").astype(float).values.copy()
        low_s = pd.to_numeric(df["Low"], errors="coerce").astype(float).values.copy()
        close_s = pd.to_numeric(df["Close"], errors="coerce").astype(float).values.copy()

        # 若未預先 auto_adjust 且具備 Adj Close，自動進行除權息還原
        if "Adj Close" in df.columns:
            adj_c = pd.to_numeric(df["Adj Close"], errors="coerce").astype(float).values
            valid_ratio = (~np.isnan(adj_c)) & (~np.isnan(close_s)) & (close_s > 0)
            ratio = np.ones_like(close_s)
            ratio[valid_ratio] = adj_c[valid_ratio] / close_s[valid_ratio]
            high_s = high_s * ratio
            low_s = low_s * ratio
            close_s = close_s * ratio

        ym = dt_idx.to_period("M")
        work_m = pd.DataFrame({
            "High": high_s,
            "Low": low_s,
            "Close": close_s,
            "YM": ym
        })

        # 依月分彙整各月完整 OHLC（用以取得各已完成月份的基準月K與月KD）
        m_agg = work_m.groupby("YM", sort=True).agg(
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last")
        )
        if len(m_agg) < 2:
            return out

        m_low_min = m_agg["Low"].rolling(window=n, min_periods=1).min()
        m_high_max = m_agg["High"].rolling(window=n, min_periods=1).max()
        m_rsv = (m_agg["Close"] - m_low_min) / (m_high_max - m_low_min + 1e-8) * 100.0
        m_k = m_rsv.ewm(com=m1 - 1, adjust=False).mean()
        m_d = m_k.ewm(com=m2 - 1, adjust=False).mean()

        # 每個月份 m 對應「前 1 ~ L 個已完成月份」的 K、D
        L = max(1, int(gc_lookback_months))
        lag_k_maps = {lag: m_k.shift(lag).to_dict() for lag in range(1, L + 1)}
        lag_d_maps = {lag: m_d.shift(lag).to_dict() for lag in range(1, L + 1)}

        prev_low_map = m_agg["Low"].shift(1).rolling(window=max(1, n - 1), min_periods=1).min().to_dict()
        prev_high_map = m_agg["High"].shift(1).rolling(window=max(1, n - 1), min_periods=1).max().to_dict()

        # 當月截至當日 i 的累積最高價與最低價（無未來資料）
        mtd_high = work_m.groupby("YM")["High"].cummax().values
        mtd_low = work_m.groupby("YM")["Low"].cummin().values

        prev_k_arr = np.array([lag_k_maps[1].get(p, np.nan) for p in ym], dtype=float)
        prev_d_arr = np.array([lag_d_maps[1].get(p, np.nan) for p in ym], dtype=float)
        prev_low_arr = np.array([prev_low_map.get(p, np.nan) for p in ym], dtype=float)
        prev_high_arr = np.array([prev_high_map.get(p, np.nan) for p in ym], dtype=float)

        low_nm = np.fmin(prev_low_arr, mtd_low)
        high_nm = np.fmax(prev_high_arr, mtd_high)
        rsv_pit = (close_s - low_nm) / (high_nm - low_nm + 1e-8) * 100.0

        alpha_k = 1.0 / float(m1)
        alpha_d = 1.0 / float(m2)
        cur_mk = (1.0 - alpha_k) * prev_k_arr + alpha_k * rsv_pit
        cur_md = (1.0 - alpha_d) * prev_d_arr + alpha_d * cur_mk

        # 組合每個交易日 i 的 (L + 1) 個月度 KD 序列：[M_{-L}, ..., M_{-1}, M_0(PIT)]
        n_rows = len(df)
        lag_k_arrs = {lag: np.array([lag_k_maps[lag].get(p, np.nan) for p in ym], dtype=float) for lag in range(1, L + 1)}
        lag_d_arrs = {lag: np.array([lag_d_maps[lag].get(p, np.nan) for p in ym], dtype=float) for lag in range(1, L + 1)}

        gc_pass_arr = np.zeros(n_rows, dtype=bool)
        gc_diag_arr = np.full(n_rows, "未過5:還原月KD樣本不足", dtype=object)

        for i in range(n_rows):
            ks = [lag_k_arrs[lag][i] for lag in range(L, 0, -1)] + [cur_mk[i]]
            ds = [lag_d_arrs[lag][i] for lag in range(L, 0, -1)] + [cur_md[i]]

            if np.isnan(ks[-1]) or np.isnan(ds[-1]) or np.isnan(ks[-2]) or np.isnan(ds[-2]):
                gc_diag_arr[i] = "未過5:還原月KD樣本不足"
                continue

            # 由最近月 M_0 往回找近 L 個月（u = L, L-1, ..., 1）最近一次金叉
            gc_pos = None
            for u in range(L, 0, -1):
                if any(np.isnan([ks[u], ds[u], ks[u - 1], ds[u - 1]])):
                    continue
                if ks[u] > ds[u] and ks[u - 1] <= ds[u - 1]:
                    gc_pos = u
                    break

            if gc_pos is None:
                gc_diag_arr[i] = f"未過5:近{L}月還原月KD無金叉(月K:{ks[-1]:.1f},月D:{ds[-1]:.1f})"
                continue

            # 檢查金叉後至當日不可出現死叉（每個月份皆須維持 K > D）
            has_death_cross = False
            for u in range(gc_pos, L + 1):
                if np.isnan(ks[u]) or np.isnan(ds[u]) or ks[u] <= ds[u]:
                    has_death_cross = True
                    break
            if has_death_cross:
                gc_diag_arr[i] = f"未過5:還原月KD金叉後死叉(月K:{ks[-1]:.1f},月D:{ds[-1]:.1f})"
                continue

            gc_pass_arr[i] = True
            gc_diag_arr[i] = "✅ 還原月KD符合"

        out["SQ_MK"] = cur_mk
        out["SQ_MD"] = cur_md
        out["SQ_Prev_MK"] = prev_k_arr
        out["SQ_Prev_MD"] = prev_d_arr
        out["SQ_MK_GC_Pass"] = gc_pass_arr
        out["SQ_MK_GC_Diag"] = gc_diag_arr
        return out

    @staticmethod
    def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "Volume_Lots" not in out.columns:
            out["Volume_Lots"] = pd.to_numeric(out["Volume"], errors="coerce") / 1000.0
        if "K" not in out.columns or "D" not in out.columns:
            out = core.TechnicalIndicators.add_kd(out, n=9, m1=3, m2=3)
        if "MACD" not in out.columns or "MACD_Signal" not in out.columns or "MACD_Hist" not in out.columns:
            out = core.TechnicalIndicators.add_macd(out, fast=12, slow=26, signal=9)

        close = out["Close"].astype(float)
        out["SQ_MA5"] = close.rolling(5).mean()
        out["SQ_MA10"] = close.rolling(10).mean()
        out["SQ_MA20"] = close.rolling(20).mean()
        out["SQ_MA60"] = close.rolling(60).mean()
        out["SQ_MA120"] = close.rolling(120).mean()

        std20 = close.rolling(20).std()
        bb_upper = out["SQ_MA20"] + 2.0 * std20
        bb_lower = out["SQ_MA20"] - 2.0 * std20
        out["SQ_BB_Upper"] = bb_upper
        out["SQ_BBW_Pct"] = (bb_upper - bb_lower) / (out["SQ_MA20"] + 1e-8) * 100.0
        out["SQ_Vol_MA5"] = out["Volume_Lots"].astype(float).rolling(5).mean()

        return out

    @staticmethod
    def evaluate(df: Optional[pd.DataFrame], params: Optional[Dict] = None) -> pd.DataFrame:
        """
        逐日檢核硬性條件（一票否決制），回傳與輸入 df 等長之結果 DataFrame：
        - MA_Squeeze_Pass (bool)
        - MA_Squeeze_Diag (str，記錄通過狀態或第一個未過條件與實際數值)
        - MA_Squeeze_Spread_Pct (float，取突破前 5 日壓縮極差)
        - MA_Squeeze_BBW_Pct (float，取突破前一日布林帶寬)
        - MA_Squeeze_Vol_Mult5 (float，當日量對前一日 5 日均量倍數)
        """
        if df is None or df.empty:
            return pd.DataFrame(columns=[
                "MA_Squeeze_Pass",
                "MA_Squeeze_Diag",
                "MA_Squeeze_Spread_Pct",
                "MA_Squeeze_BBW_Pct",
                "MA_Squeeze_Vol_Mult5",
                "MA_Squeeze_Ignition_Score",
                "MA_Squeeze_Ignition_KBar_OK",
                "MA_Squeeze_Ignition_Pass",
                "MA_Squeeze_Ignition_Label",
                "MA_Squeeze_Lookback_Valid",
                "MA_SQUEEZE_Overheat_Flag" if False else "MA_Squeeze_Overheat_Flag",
                "MA_Squeeze_Overheat_Tags"
            ])

        res = pd.DataFrame(index=df.index)
        res["MA_Squeeze_Pass"] = False
        res["MA_Squeeze_Diag"] = "資料不足(<66日)"
        res["MA_Squeeze_Spread_Pct"] = np.nan
        res["MA_Squeeze_BBW_Pct"] = np.nan
        res["MA_Squeeze_Vol_Mult5"] = np.nan
        res["MA_Squeeze_Ignition_Score"] = 0
        res["MA_Squeeze_Ignition_KBar_OK"] = False
        res["MA_Squeeze_Ignition_Pass"] = False
        res["MA_Squeeze_Ignition_Label"] = "0/3(無)"
        res["MA_Squeeze_Lookback_Valid"] = False
        res["MA_Squeeze_Overheat_Flag"] = False
        res["MA_Squeeze_Overheat_Tags"] = ""

        if len(df) < 66:
            return res

        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        if any(c not in df.columns for c in required_cols):
            res["MA_Squeeze_Diag"] = "缺少OHLCV欄位"
            return res

        cfg = MASqueezeBreakoutStrategy._merge_params(params)
        work = MASqueezeBreakoutStrategy._prepare_dataframe(df)

        opens = work["Open"].astype(float).values
        highs = work["High"].astype(float).values
        lows = work["Low"].astype(float).values
        closes = work["Close"].astype(float).values
        vols = work["Volume_Lots"].astype(float).values
        vol_ma5 = work["SQ_Vol_MA5"].astype(float).values

        ma5 = work["SQ_MA5"].astype(float).values
        ma10 = work["SQ_MA10"].astype(float).values
        ma20 = work["SQ_MA20"].astype(float).values
        ma60 = work["SQ_MA60"].astype(float).values
        ma120 = work["SQ_MA120"].astype(float).values
        bb_upper_vals = work["SQ_BB_Upper"].astype(float).values
        bbw = work["SQ_BBW_Pct"].astype(float).values

        k_vals = work["K"].astype(float).values
        d_vals = work["D"].astype(float).values
        macd_hist = work["MACD_Hist"].astype(float).values

        mkd_df = MASqueezeBreakoutStrategy._compute_monthly_kd_point_in_time(
            work,
            n=int(cfg["monthly_kd_n"]),
            m1=int(cfg["monthly_kd_m1"]),
            m2=int(cfg["monthly_kd_m2"]),
            gc_lookback_months=int(cfg["monthly_kd_gc_lookback_months"]),
            flat_tol=float(cfg["monthly_kd_flat_tol"])
        )
        mk_gc_pass_vals = mkd_df["SQ_MK_GC_Pass"].astype(bool).values
        mk_gc_diag_vals = mkd_df["SQ_MK_GC_Diag"].astype(object).values

        sq_win = int(cfg["ma_squeeze_window"])
        max_spread_pct = float(cfg["ma_max_spread_pct"])
        bbw_max_pct = float(cfg["bbw_max_pct"])
        bbw_lookback = int(cfg["bbw_lookback"])
        bbw_low_q = float(cfg["bbw_low_quantile"])

        chop_win = int(cfg["anti_choppy_window"])
        ma20_deadband_pct = float(cfg["ma20_cross_deadband_pct"])
        max_ma20_crosses = int(cfg["max_ma20_crosses"])
        max_kd_crosses = int(cfg["max_kd_crosses"])

        min_body_pct = float(cfg["min_body_pct"])
        max_upper_shadow_pct = float(cfg["max_upper_shadow_pct"])
        min_open_below = int(cfg["min_open_below_mas"])
        prev_c_above_pct = float(cfg["prev_close_above_ma_max_pct"])
        open_above_pct = float(cfg["open_above_ma_max_pct"])
        min_vol_mult_5ma = float(cfg["min_vol_mult_5ma"])
        min_vol_lots = float(cfg["min_vol_lots"])
        min_turnover_twd = float(cfg["min_turnover_twd"])
        lb_min_ign_score = int(cfg["lookback_min_ignition_score"])
        overheat_vol_mult = cfg.get("overheat_vol_mult_5ma", 4.5)
        overheat_vol_mult = float(overheat_vol_mult) if overheat_vol_mult is not None else None
        overheat_ign_score = int(cfg.get("overheat_high_ignition_score", 2))

        kd_low_lb = int(cfg["kd_low_lookback"])
        kd_div_lb = int(cfg["kd_div_lookback"])
        kd_high_th = float(cfg["kd_high_zone_th"])

        macd_prior_lb = int(cfg["macd_prior_lookback"])
        macd_prior_min = float(cfg["macd_prior_min_hist"])
        macd_prior_min_pct = float(cfg["macd_prior_min_pct"])
        macd_cur_min = float(cfg["macd_cur_min_hist"])
        macd_cur_max_pct = float(cfg["macd_cur_max_pct"])

        ign_bb_break_pct = float(cfg["ignition_bb_break_pct"])
        ign_max_ushadow_pct = float(cfg["ignition_max_upper_shadow_pct"])
        ign_high_lb = int(cfg["ignition_high_lookback"])
        ign_min_kd_spread = float(cfg["ignition_min_kd_spread"])
        ign_min_macd_pct = float(cfg["ignition_min_macd_hist_pct"])
        ign_max_ushadow_range = float(cfg["ignition_max_upper_shadow_range_ratio"])
        ign_max_ushadow_body = float(cfg["ignition_max_upper_shadow_body_ratio"])
        ign_min_body_range = float(cfg["ignition_min_body_range_ratio"])

        pass_arr = np.zeros(len(work), dtype=bool)
        diag_arr = np.full(len(work), "樣本不足", dtype=object)
        spread_arr = np.full(len(work), np.nan, dtype=float)
        bbw_arr = np.full(len(work), np.nan, dtype=float)
        vol_mult_arr = np.full(len(work), np.nan, dtype=float)
        ign_score_arr = np.zeros(len(work), dtype=int)
        ign_kbar_ok_arr = np.zeros(len(work), dtype=bool)
        ign_pass_arr = np.zeros(len(work), dtype=bool)
        ign_label_arr = np.full(len(work), "0/3(無)", dtype=object)
        lb_valid_arr = np.zeros(len(work), dtype=bool)
        overheat_flag_arr = np.zeros(len(work), dtype=bool)
        overheat_tags_arr = np.full(len(work), "", dtype=object)

        start_idx = max(60 + sq_win, chop_win + 1, macd_prior_lb + 1, kd_div_lb + 1)

        for i in range(start_idx, len(work)):
            oh_reasons = []
            o_i = opens[i]
            h_i = highs[i]
            l_i = lows[i]
            c_i = closes[i]
            v_i = vols[i]
            prev_c = closes[i - 1]
            v_ma5_prev = vol_ma5[i - 1]

            if any(np.isnan([o_i, h_i, c_i, v_i, prev_c, v_ma5_prev])) or o_i <= 0 or c_i <= 0 or prev_c <= 0 or v_ma5_prev <= 0:
                diag_arr[i] = "價量缺值或為零"
                continue

            # ------------------------------------------
            # 獨立邏輯：三大飆股點火強度檢核（不影響原有 MA_Squeeze_Pass 判定）
            # 1. 強破布林上軌：收盤 > BB_Upper * (1 + 1.5%) 且 上影線 <= 1.0%
            # 2. 突破近 60 日新高：收盤 >= 過去 60 個交易日最高價（吃掉前高套牢）
            # 3. 動能爆發力：KD 開口 (K - D) >= 12 且 MACD_Hist / Close >= 0.30%
            # ------------------------------------------
            ign_hits = []
            bb_u_i = bb_upper_vals[i]
            ushadow_i = (h_i - c_i) / c_i * 100.0
            if pd.notna(bb_u_i) and bb_u_i > 0 and (c_i > bb_u_i * (1.0 + ign_bb_break_pct / 100.0)) and (ushadow_i <= ign_max_ushadow_pct):
                ign_hits.append("強破布林")

            if i >= ign_high_lb:
                prior_60d_high = float(np.nanmax(highs[i - ign_high_lb:i]))
                if pd.notna(prior_60d_high) and prior_60d_high > 0 and c_i >= prior_60d_high:
                    ign_hits.append("創60日新高")

            if pd.notna(k_vals[i]) and pd.notna(d_vals[i]) and pd.notna(macd_hist[i]):
                kd_spread_i = float(k_vals[i] - d_vals[i])
                macd_pct_i = float(macd_hist[i] / c_i * 100.0)
                if kd_spread_i >= ign_min_kd_spread and macd_pct_i >= ign_min_macd_pct:
                    ign_hits.append("動能爆發")

            # 點火確認 K 棒品質：上影線 < 整體振幅 22%、上影線長度 < 實體長度 50%，且實體 > 整體振幅 40%
            total_range_i = h_i - l_i if pd.notna(l_i) else 0.0
            body_len_i = abs(c_i - o_i)
            ushadow_len_i = h_i - max(o_i, c_i)
            if total_range_i > 0 and body_len_i > 0:
                ushadow_range_ratio = ushadow_len_i / total_range_i
                body_range_ratio = body_len_i / total_range_i
                kbar_ign_ok = (
                    (ushadow_range_ratio < ign_max_ushadow_range)
                    and (ushadow_len_i < body_len_i * ign_max_ushadow_body)
                    and (body_range_ratio > ign_min_body_range)
                )
            else:
                kbar_ign_ok = False

            ign_kbar_ok_arr[i] = kbar_ign_ok
            ign_cnt = len(ign_hits)
            ign_score_arr[i] = ign_cnt
            if ign_cnt == 3:
                if kbar_ign_ok:
                    ign_label_arr[i] = f"🔥 3/3全中({'+'.join(ign_hits)})"
                else:
                    ign_label_arr[i] = f"⚠️ 具點火失敗風險(3/3但K棒未達標)"
            elif ign_cnt == 2:
                if kbar_ign_ok:
                    ign_label_arr[i] = f"⚡ 2/3({'+'.join(ign_hits)})"
                else:
                    ign_label_arr[i] = f"⚠️ 具點火失敗風險(2/3:{'+'.join(ign_hits)})"
            elif ign_cnt == 1:
                if kbar_ign_ok:
                    ign_label_arr[i] = f"1/3({'+'.join(ign_hits)})"
                else:
                    ign_label_arr[i] = f"⚠️ 具點火失敗風險(1/3:{'+'.join(ign_hits)})"
            else:
                ign_label_arr[i] = "0/3(無)"

            oh_reasons = []
            if pd.notna(v_ma5_prev) and v_ma5_prev > 0 and pd.notna(v_i):
                _vm = float(v_i / v_ma5_prev)
                if overheat_vol_mult is not None and overheat_vol_mult > 0 and _vm >= overheat_vol_mult:
                    oh_reasons.append(f"爆量過熱{_vm:.1f}x")
            if ign_cnt >= overheat_ign_score:
                oh_reasons.append(f"高點火{ign_cnt}/3")

            if len(oh_reasons) > 0:
                overheat_flag_arr[i] = True
                overheat_tags_arr[i] = "⚠️" + "+".join(oh_reasons)
                ign_label_arr[i] = f"{ign_label_arr[i]} [{overheat_tags_arr[i]}]"

            # 突破前 5 個交易日（i-5 ~ i-1）檢核均線是否具備完整 120MA
            pre_start = i - sq_win
            use_ma120 = (not np.any(np.isnan(ma120[pre_start:i + 1])))
            if use_ma120:
                ma_matrix_pre = np.vstack([
                    ma5[pre_start:i],
                    ma10[pre_start:i],
                    ma20[pre_start:i],
                    ma60[pre_start:i],
                    ma120[pre_start:i]
                ])
                prev_mas = np.array([ma5[i - 1], ma10[i - 1], ma20[i - 1], ma60[i - 1], ma120[i - 1]], dtype=float)
                cur_mas = np.array([ma5[i], ma10[i], ma20[i], ma60[i], ma120[i]], dtype=float)
            else:
                ma_matrix_pre = np.vstack([
                    ma5[pre_start:i],
                    ma10[pre_start:i],
                    ma20[pre_start:i],
                    ma60[pre_start:i]
                ])
                prev_mas = np.array([ma5[i - 1], ma10[i - 1], ma20[i - 1], ma60[i - 1]], dtype=float)
                cur_mas = np.array([ma5[i], ma10[i], ma20[i], ma60[i]], dtype=float)

            if np.any(np.isnan(ma_matrix_pre)) or np.any(ma_matrix_pre <= 0) or np.any(np.isnan(cur_mas)):
                diag_arr[i] = "均線缺值"
                continue

            # 紀錄突破前壓縮數值與當日量比（供報表呈現）
            ma_min_5d = np.min(ma_matrix_pre, axis=0)
            ma_max_5d = np.max(ma_matrix_pre, axis=0)
            spread_5d_pct = (ma_max_5d - ma_min_5d) / ma_min_5d * 100.0
            max_spread_5d = float(np.max(spread_5d_pct))
            pre_bbw = float(bbw[i - 1]) if not np.isnan(bbw[i - 1]) else np.nan
            cur_vol_mult = float(v_i / v_ma5_prev)

            spread_arr[i] = round(max_spread_5d, 2)
            bbw_arr[i] = round(pre_bbw, 2) if not np.isnan(pre_bbw) else np.nan
            vol_mult_arr[i] = round(cur_vol_mult, 2)

            # ------------------------------------------
            # 條件 1：均線高度壓縮糾結 + 布林帶寬近 60 日低檔壓縮（皆檢核突破前一日 i-1）
            # ------------------------------------------
            if max_spread_5d > max_spread_pct:
                diag_arr[i] = f"未過1:均線極差{max_spread_5d:.2f}%>{max_spread_pct:.1f}%"
                continue

            if np.isnan(pre_bbw):
                diag_arr[i] = "未過1:前日BBW缺值"
                continue

            if pre_bbw >= bbw_max_pct:
                diag_arr[i] = f"未過1:前日BBW({pre_bbw:.2f}%)>={bbw_max_pct:.1f}%"
                continue

            bbw_hist_start = max(0, i - bbw_lookback)
            bbw_hist = bbw[bbw_hist_start:i]
            bbw_hist = bbw_hist[~np.isnan(bbw_hist)]
            if len(bbw_hist) < 20:
                diag_arr[i] = "未過1:BBW歷史不足20日"
                continue

            bbw_q_val = float(np.quantile(bbw_hist, bbw_low_q))
            if pre_bbw > bbw_q_val:
                diag_arr[i] = f"未過1:前日BBW({pre_bbw:.2f}%)>60日分位({bbw_q_val:.2f}%)"
                continue

            # ------------------------------------------
            # 條件 2：排除「連續穿插」鋸齒雜訊區（檢核突破前 10 日 i-10 ~ i-1，20MA 含 ±0.5% 貼線死區）
            # ------------------------------------------
            chop_start = i - chop_win
            ma20_seg = ma20[chop_start:i]
            if np.any(np.isnan(ma20_seg)) or np.any(ma20_seg <= 0):
                diag_arr[i] = "未過2:20MA缺值"
                continue

            ma20_diff_pct = (closes[chop_start:i] - ma20_seg) / ma20_seg * 100.0
            ma20_crosses = MASqueezeBreakoutStrategy._count_series_crosses(ma20_diff_pct, deadband=ma20_deadband_pct)
            if ma20_crosses > max_ma20_crosses:
                diag_arr[i] = f"未過2:20MA穿刺{ma20_crosses}次>{max_ma20_crosses}次"
                continue

            kd_diff = k_vals[chop_start:i] - d_vals[chop_start:i]
            if np.any(np.isnan(kd_diff)):
                diag_arr[i] = "未過2:KD缺值"
                continue

            kd_crosses = MASqueezeBreakoutStrategy._count_series_crosses(kd_diff, deadband=0.0)
            if kd_crosses > max_kd_crosses:
                diag_arr[i] = f"未過2:KD交叉{kd_crosses}次>{max_kd_crosses}次"
                continue

            # ------------------------------------------
            # 條件 3：一陽穿多線實心長紅突破（支援原定義與貼線點火）+ 量能與流動性
            # ------------------------------------------
            body_pct = (c_i - o_i) / o_i * 100.0
            upper_shadow_pct = (h_i - c_i) / c_i * 100.0
            if body_pct < min_body_pct:
                diag_arr[i] = f"未過3:實體{body_pct:.2f}%<{min_body_pct:.1f}%"
                continue

            if upper_shadow_pct > max_upper_shadow_pct:
                diag_arr[i] = f"未過3:上影{upper_shadow_pct:.2f}%>{max_upper_shadow_pct:.1f}%"
                continue

            prev_ma_max = float(np.max(prev_mas))
            cur_ma_max = float(np.max(cur_mas))
            close_above_all = bool(np.all(c_i > cur_mas))
            if not close_above_all:
                diag_arr[i] = f"未過3:收盤{c_i:.2f}未站上全部均線(頂{cur_ma_max:.2f})"
                continue

            open_below_cnt = int(np.sum(o_i < cur_mas))
            cond_classic_pierce = open_below_cnt >= min_open_below
            cond_tight_ignition = (
                prev_c <= prev_ma_max * (1.0 + prev_c_above_pct / 100.0)
                and o_i <= cur_ma_max * (1.0 + open_above_pct / 100.0)
            )
            if not (cond_classic_pierce or cond_tight_ignition):
                prev_gap_pct = (prev_c / prev_ma_max - 1.0) * 100.0
                open_gap_pct = (o_i / cur_ma_max - 1.0) * 100.0
                diag_arr[i] = f"未過3:起漲位階(開低{open_below_cnt}線/前收{prev_gap_pct:+.2f}%/開{open_gap_pct:+.2f}%)"
                continue

            if cur_vol_mult <= min_vol_mult_5ma:
                diag_arr[i] = f"未過3:量比{cur_vol_mult:.2f}x<={min_vol_mult_5ma:.1f}x"
                continue

            if v_i <= min_vol_lots:
                diag_arr[i] = f"未過3:成交量{v_i:.0f}張<={min_vol_lots:.0f}張"
                continue

            turnover_twd_i = c_i * v_i * 1000.0
            if turnover_twd_i < min_turnover_twd:
                diag_arr[i] = f"未過3:成交額{turnover_twd_i / 1e6:.1f}M<{min_turnover_twd / 1e6:.0f}M"
                continue

            # ------------------------------------------
            # 條件 4：雙指標低檔同步翻多共振（KD 近 5 日低點平滑上升無頂背離 + MACD 綠柱收斂翻揚）
            # ------------------------------------------
            if np.isnan(k_vals[i]) or np.isnan(d_vals[i]) or np.isnan(k_vals[i - 1]):
                diag_arr[i] = "未過4:KD缺值"
                continue

            if not (k_vals[i] > d_vals[i] and k_vals[i] >= k_vals[i - 1]):
                diag_arr[i] = f"未過4:KD未翻多(K={k_vals[i]:.1f},D={d_vals[i]:.1f},前K={k_vals[i-1]:.1f})"
                continue

            kd_seg = k_vals[max(0, i - kd_low_lb + 1):i + 1]
            if np.any(np.isnan(kd_seg)) or len(kd_seg) < 5:
                diag_arr[i] = "未過4:KD樣本不足"
                continue

            min_k_pos = int(np.argmin(kd_seg))
            if min_k_pos == len(kd_seg) - 1 or k_vals[i] <= float(kd_seg[min_k_pos]):
                diag_arr[i] = f"未過4:KD非低點上升(K={k_vals[i]:.1f})"
                continue

            rise_seg = kd_seg[min_k_pos:]
            if len(rise_seg) >= 3:
                down_steps = int(np.sum(np.diff(rise_seg) < -2.0))
                if down_steps > 1:
                    diag_arr[i] = f"未過4:KD上升不平滑(回折{down_steps}次)"
                    continue

            div_start = max(0, i - kd_div_lb + 1)
            mid_pt = div_start + (i - div_start + 1) // 2
            older_p_max = float(np.max(highs[div_start:mid_pt]))
            recent_p_max = float(np.max(highs[mid_pt:i + 1]))
            older_k_max = float(np.max(k_vals[div_start:mid_pt]))
            recent_k_max = float(np.max(k_vals[mid_pt:i + 1]))
            if older_k_max >= kd_high_th and recent_p_max > older_p_max and recent_k_max < older_k_max:
                diag_arr[i] = f"未過4:KD頂背離(前K高{older_k_max:.1f},近K高{recent_k_max:.1f})"
                continue

            cur_hist = macd_hist[i]
            prev_hist = macd_hist[i - 1]
            prior_hists = macd_hist[max(0, i - macd_prior_lb):i]
            prior_closes = closes[max(0, i - macd_prior_lb):i]
            if np.isnan(cur_hist) or np.isnan(prev_hist) or np.all(np.isnan(prior_hists)):
                diag_arr[i] = "未過4:MACD缺值"
                continue

            prior_min_hist = float(np.nanmin(prior_hists))
            prior_hist_pct = prior_hists / (prior_closes + 1e-8) * 100.0
            prior_min_pct = float(np.nanmin(prior_hist_pct))
            if not (prior_min_hist < macd_prior_min or prior_min_pct < macd_prior_min_pct):
                diag_arr[i] = f"未過4:MACD前波綠柱不足(最深{prior_min_hist:.3f}/{prior_min_pct:.2f}%)"
                continue

            cur_hist_pct = float(cur_hist / c_i * 100.0)
            if cur_hist < macd_cur_min or cur_hist_pct > macd_cur_max_pct:
                diag_arr[i] = f"未過4:MACD柱體越界({cur_hist:.3f}/{cur_hist_pct:.2f}%)"
                continue

            if cur_hist <= prev_hist:
                diag_arr[i] = f"未過4:MACD未翻揚({prev_hist:.3f}->{cur_hist:.3f})"
                continue

            # ------------------------------------------
            # 條件 5：還原月K的 K、D 近 12 個月內發生金叉且金叉後無死叉（不強迫 K、D 不可往下走，當日與回測同邏輯）
            # ------------------------------------------
            if not mk_gc_pass_vals[i]:
                diag_arr[i] = str(mk_gc_diag_vals[i])
                continue

            pass_arr[i] = True
            diag_arr[i] = "✅ 全部通過"
            # 即使「具點火失敗風險」(kbar_ign_ok=False)也不因單次風險直接排除，改由回測區間累計 >= lookback_max_fail_risk(預設3次)才排除
            if ign_score_arr[i] >= lb_min_ign_score:
                lb_valid_arr[i] = True
            if ign_score_arr[i] == 3 and ign_kbar_ok_arr[i]:
                ign_pass_arr[i] = True

        res["MA_Squeeze_Pass"] = pass_arr
        res["MA_Squeeze_Diag"] = diag_arr
        res["MA_Squeeze_Spread_Pct"] = spread_arr
        res["MA_Squeeze_BBW_Pct"] = bbw_arr
        res["MA_Squeeze_Vol_Mult5"] = vol_mult_arr
        res["MA_Squeeze_Ignition_Score"] = ign_score_arr
        res["MA_Squeeze_Ignition_KBar_OK"] = ign_kbar_ok_arr
        res["MA_Squeeze_Ignition_Pass"] = ign_pass_arr
        res["MA_Squeeze_Ignition_Label"] = ign_label_arr
        res["MA_Squeeze_Lookback_Valid"] = lb_valid_arr
        res["MA_Squeeze_Overheat_Flag"] = overheat_flag_arr
        res["MA_Squeeze_Overheat_Tags"] = overheat_tags_arr
        return res

    @staticmethod
    def get_metrics(row) -> Dict:
        passed = bool(row.get("MA_Squeeze_Pass", False))
        diag = row.get("MA_Squeeze_Diag", "-")
        spread = row.get("MA_Squeeze_Spread_Pct", np.nan)
        bbw = row.get("MA_Squeeze_BBW_Pct", np.nan)
        vol_m = row.get("MA_Squeeze_Vol_Mult5", np.nan)
        return {
            "均線壓縮一陽穿多線": "✅ 是" if passed else "❌ 否",
            "均線壓縮診斷": str(diag) if pd.notna(diag) else "-",
            "均線壓縮極差(%)": round(float(spread), 2) if pd.notna(spread) else np.nan,
            "壓縮布林帶寬(%)": round(float(bbw), 2) if pd.notna(bbw) else np.nan,
            "突破量比(5MA)": round(float(vol_m), 2) if pd.notna(vol_m) else np.nan
        }

    @staticmethod
    def _is_breakout_alive(
        df: pd.DataFrame,
        t0_pos: int,
        end_pos: int,
        params: Optional[Dict] = None
    ) -> bool:
        """
        檢核近 30 日內最近一次突破日 t0_pos 至基準日 end_pos 是否仍「存活且未遭主力帶量出貨」：
        1. 守住起漲防線：基準日收盤 >= 突破日 t0_pos 之最低價。
        2. 月線趨勢向上：基準日收盤 >= 20MA 且 20MA 走平或上揚。
        3. 漲幅未失控：基準日收盤相對突破日收盤介於 -3.0% ~ +15.0%。
        4. 突破後無連續 3 日相對於突破日(t0)長黑出貨：(t0_pos+1 ~ end_pos) 不可出現連續 3 個交易日
           同時符合「收黑 + 相對突破日收盤價跌幅 >= 5.0%」之出貨 K 棒。
        """
        req = ("Open", "Low", "Close")
        if any(c not in df.columns for c in req):
            return True

        cfg = MASqueezeBreakoutStrategy._merge_params(params)
        min_ret = float(cfg["lookback_min_ret_pct"])
        max_ret = float(cfg["lookback_max_ret_pct"])
        dump_drop = float(cfg["lookback_dump_drop_pct"])

        closes = pd.to_numeric(df["Close"], errors="coerce").astype(float).values
        opens = pd.to_numeric(df["Open"], errors="coerce").astype(float).values
        lows = pd.to_numeric(df["Low"], errors="coerce").astype(float).values

        c_now = closes[end_pos]
        c_t0 = closes[t0_pos]
        l_t0 = lows[t0_pos]
        if any(np.isnan([c_now, c_t0, l_t0])) or c_t0 <= 0:
            return False

        # (1) 守住起漲防線
        if c_now < l_t0:
            return False

        # (2) 漲幅未失控（-3% ~ +15%）
        ret_pct = (c_now / c_t0 - 1.0) * 100.0
        if ret_pct < min_ret or ret_pct > max_ret:
            return False

        # (3) 站穩月線且月線走平或上揚
        if "MA20" in df.columns:
            ma20 = pd.to_numeric(df["MA20"], errors="coerce").astype(float).values
        else:
            ma20 = pd.Series(closes).rolling(20).mean().values
        if end_pos >= 1 and pd.notna(ma20[end_pos]) and pd.notna(ma20[end_pos - 1]):
            if c_now < ma20[end_pos] or ma20[end_pos] < ma20[end_pos - 1]:
                return False

        # (4) 突破後無連續 N 日相對於「突破日 t0」收黑長黑出貨
        #     （連續 3 日同時滿足：收黑 + 相對突破日收盤價 c_t0 之跌幅 <= dump_drop）
        dump_consec_req = max(1, int(cfg.get("lookback_dump_consec_days", 3)))
        consec_dump = 0
        for j in range(t0_pos + 1, end_pos + 1):
            if j <= 0:
                continue
            if any(np.isnan([closes[j], opens[j]])):
                continue
            drop_vs_t0_pct = (closes[j] / c_t0 - 1.0) * 100.0
            is_dump_j = (closes[j] < opens[j]) and (drop_vs_t0_pct <= dump_drop)
            if is_dump_j:
                consec_dump += 1
                if consec_dump >= dump_consec_req:
                    return False
            else:
                consec_dump = 0

        return True

    @staticmethod
    def count_lookback_passes(
        df: Optional[pd.DataFrame],
        base_offset: int = 0,
        lookback_days: int = 30,
        params: Optional[Dict] = None
    ) -> int:
        """
        統計基準日（不含基準日當天）往前 lookback_days 個交易日內，
        符合「均線壓縮一陽穿多線」且「點火強度 >= 0/3（無失敗風險）」之有效突破次數；
        同時對最近一次突破日執行「突破存活檢核」與「無帶量長黑出貨」檢核，若已失效則歸零。
        """
        if df is None or df.empty:
            return 0
        flag_col = "MA_Squeeze_Lookback_Valid" if "MA_Squeeze_Lookback_Valid" in df.columns else "MA_Squeeze_Pass"
        if flag_col not in df.columns:
            return 0

        n = len(df)
        end_pos = n - 1 - int(base_offset)
        if end_pos <= 0:
            return 0
        start_pos = max(0, end_pos - int(lookback_days))
        seg = df[flag_col].iloc[start_pos:end_pos].fillna(False).astype(bool).values
        rel_hits = np.where(seg)[0]
        if len(rel_hits) == 0:
            return 0

        latest_t0 = start_pos + int(rel_hits[-1])
        if not MASqueezeBreakoutStrategy._is_breakout_alive(df, latest_t0, end_pos, params=params):
            return 0

        cfg = MASqueezeBreakoutStrategy._merge_params(params)
        max_fail_risk = max(1, int(cfg.get("lookback_max_fail_risk", 3)))
        if "MA_Squeeze_Ignition_Score" in df.columns and "MA_Squeeze_Ignition_KBar_OK" in df.columns:
            ign_sc_seg = pd.to_numeric(df["MA_Squeeze_Ignition_Score"].iloc[start_pos:end_pos], errors="coerce").fillna(0).values
            kbar_ok_seg = df["MA_Squeeze_Ignition_KBar_OK"].iloc[start_pos:end_pos].fillna(False).astype(bool).values
            fail_risk_cnt = int(np.sum((ign_sc_seg >= 1) & (~kbar_ok_seg)))
            if fail_risk_cnt >= max_fail_risk:
                return 0

        return int(len(rel_hits))

    @staticmethod
    def count_ignition_lookback_passes(
        df: Optional[pd.DataFrame],
        base_offset: int = 0,
        lookback_days: int = 30,
        params: Optional[Dict] = None
    ) -> int:
        """
        統計基準日（不含基準日當天）往前 lookback_days 個交易日內，
        同時滿足「均線壓縮一陽穿多線」、「3 項飆股點火全中」且「K 棒品質達標」的總次數；
        若最近一次突破未通過存活與無帶量出貨檢核，則歸零。
        """
        if df is None or df.empty or "MA_Squeeze_Ignition_Pass" not in df.columns:
            return 0
        n = len(df)
        end_pos = n - 1 - int(base_offset)
        if end_pos <= 0:
            return 0
        start_pos = max(0, end_pos - int(lookback_days))
        seg = df["MA_Squeeze_Ignition_Pass"].iloc[start_pos:end_pos].fillna(False).astype(bool).values
        rel_hits = np.where(seg)[0]
        if len(rel_hits) == 0:
            return 0

        latest_t0 = start_pos + int(rel_hits[-1])
        if not MASqueezeBreakoutStrategy._is_breakout_alive(df, latest_t0, end_pos, params=params):
            return 0
        return int(len(rel_hits))

    @staticmethod
    def get_lead_metrics(
        df: Optional[pd.DataFrame],
        row,
        base_offset: int = 0,
        lookback_days: int = 30
    ) -> Dict:
        """回傳放置於「演算法建議結果」後方之獨立欄位字典。"""
        sq_cnt = MASqueezeBreakoutStrategy.count_lookback_passes(df, base_offset=base_offset, lookback_days=lookback_days)
        ign_cnt = MASqueezeBreakoutStrategy.count_ignition_lookback_passes(df, base_offset=base_offset, lookback_days=lookback_days)
        ign_lbl = row.get("MA_Squeeze_Ignition_Label", "0/3(無)") if row is not None else "0/3(無)"
        return {
            MA_SQUEEZE_LOOKBACK_COL: sq_cnt,
            MA_SQUEEZE_IGNITION_STRENGTH_COL: str(ign_lbl) if pd.notna(ign_lbl) else "0/3(無)",
            MA_SQUEEZE_IGNITION_LOOKBACK_COL: ign_cnt
        }

    @staticmethod
    def get_tags(item: Dict) -> list:
        if item.get("均線壓縮一陽穿多線") == "✅ 是":
            return [MA_SQUEEZE_TAG]
        return []
