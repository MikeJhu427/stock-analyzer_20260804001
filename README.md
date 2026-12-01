# 📈 台股 K線型態與位階深度解析與自動化掃描系統 (v8.8)

本專案是一套整合**總經跨市場波動率體制濾網**、**外資實質資金流向連動監控**、**空方訊號評分與加權指數歷史區間回測**、**空頭避風港強勢股掃描（方案 B）**、**第一階段流動性過濾（月均量 $> 300$ 張）與 8 大多空／波段選股策略引擎**、**第一階段獨立並行之「均線極致壓縮後一陽穿多線」右側突破引擎 (`ma_squeeze_strategy.py` v11)**、**均線壓縮無未來函數歷史回測驗證引擎 (`backtest_ma_squeeze.py` v5) 與多維度排列組合單一 XLSX 分頁網格引擎 (`backtest_ma_squeeze_grid.py`)**、**第二階段威科夫吸籌 (`WyckoffAccumulationAnalyzer`) 有限狀態機偵測**、**朱氏技術分析實戰體系 (`ZhuTechnicalSystemAnalyzer`) 獨立診斷**、**實體波段留倉量 (`RealTurnoverVolumeAnalyzer`) 後置籌碼判讀**、**K 棒振幅佔比指標 (`CANDLE_RATIO_COLUMNS`)**，以及**機構級財報三表交叉勾稽 (`FinancialAuditStrategy` V5)** 的全方位台股量化分析平台。

系統同時支援 **Streamlit 7 大分頁互動式 Web 介面 (`app.py`)** 與 **GitHub Actions 無人值守盤後排程 (`scan_task3.py`)**，並可將完整報表透過 JSON + Base64 無損上傳至 Google Drive。

---

## 🧭 系統功能分頁與核心模組總覽

| 功能分頁 / 模組名稱 | 核心類別 / 腳本 | 主要用途與定位 |
| :--- | :--- | :--- |
| **🛡️ 跨市場波動率監控** (Tab 1) | `CrossMarketVolatilityMonitor`、`fetch_foreign_fund_flow`、`ZhuTechnicalSystemAnalyzer`、`BearishSignalScorer` | 監控美股與台股波動率體制、外資現貨買賣超與 USD/TWD 匯率連動、朱氏大盤道氏與變盤線結構、空方訊號評分（0～9 分與含前兆 0～12 分）及 `^TWII` 歷史區間回測（含雙條件模式） |
| **📊 單檔深度解析** (Tab 2) | `app.py`、`TechnicalIndicators`、`ExpertTradingStrategy`、`ZhuTechnicalSystemAnalyzer` | 針對單一股票代號進行近兩年日線深度診斷，整合均線、VWMA20 籌碼成本線、近兩月最大量防守線、量能動能圖與朱氏獨立診斷 |
| **🚀 全市場智慧掃描** (Tab 3 & `scan_task3.py`) | `ScanEngine`、`ALGO_REGISTRY`、`MASqueezeBreakoutStrategy`、`WyckoffAccumulationAnalyzer`、`RealTurnoverVolumeAnalyzer` | 自動抓取上市櫃清單，執行 300 張流動性濾網、8 大策略與均線壓縮一陽穿多線獨立並行、長天期複審、威科夫吸籌、朱氏體系、實體波段留倉量與 K 棒上引／實體／下引佔比計算 |
| **📑 財報三表地雷掃描** (Tab 4) | `FinancialAuditStrategy` (V5) | 交叉勾稽損益表、資產負債表與現金流量表，內建合約負債與存貨擴張防誤判引擎，提供單檔健檢與自選股批次掃描 |
| **📐 幾何型態滿足點測距** (Tab 5) | `GeometricPatternStrategy`、`ZhuTechnicalSystemAnalyzer` | 自動萃取波段轉折極值，提供實體收盤與影線極值雙模式 W 底／M 頭 1:1 與 1.618 測距、SPC Z-Score 管制及三日不破檢核 |
| **🤖 量化型態狀態機 (程式A)** (Tab 6) | `QuantPatternEngine`、`PatternState`、`ZhuTechnicalSystemAnalyzer` | 結合 60 日波段位階濾網、7 種水平型態演化狀態、6 類斜向收斂楔形／通道趨勢線引擎與盤中即時價模擬 |
| **🛡️ 空頭避風港 (方案B)** (Tab 7) | `BearMarketSafeHavenStrategy` | 專為大盤破季線後進入第二波壓力測試期設計，檢核大盤雙波閘門後掃描上市櫃普通股抗跌領先股 |

---

## 🛡️ 壹、總經風險與資金流向最高濾網

### 1. 跨市場波動率體制監控（`CrossMarketVolatilityMonitor`）
為避免海外雲端機房直接存取台灣期交所或玩股網抓取 `VIXTWN` 遭 HTTP 403 或逾時阻擋，本模組採**純 `yfinance` 架構**（`auto_adjust=False, progress=False`），統一轉換為台北時間（`UTC+8`），預設下載近 `6mo` 日線作為暖機期並切片近 `3mo` 供圖表展示：

* **監控標的**：`^VIX`（美股大盤恐慌）、`^VXN`（那斯達克科技股恐慌）、`^VVIX`（美股二階波動率／尾部避險）、`^TWII`（台灣加權指數）。
* **核心衍生與本地波動替代指標**：
  * **科技股風險溢價**：$\text{Spread} = \text{VXN} - \text{VIX}$，同步追蹤 `5MA`、`20MA` 與單日變動量。
  * **布林上軌與 20MA 乖離**：針對 `^VIX` 與 `^VXN` 計算 $\text{BB\_Upper}_{20} = \text{MA}_{20} + 2\text{Std}_{20}$ 與 $\text{BIAS}_{20} = \frac{\text{Close} - \text{MA}_{20}}{\text{MA}_{20}} \times 100\%$。
  * **台股本地波動替代指標**：計算 20 日年化已實現波動率 $\text{HV}_{20} = \text{Std}_{20}(\ln(C_t / C_{t-1})) \times \sqrt{252} \times 100\%$ 與 14 日 Wilder EMA 真實波幅百分比 $\text{ATR14\%} = \frac{\text{ATR}_{14}}{\text{Close}} \times 100\%$，並計算各自的 `5MA`、`20MA` 與近 `60` 日滾動百分位數。
* **體制切換與四狀態判定**：
  * **戰時恐慌警戒區**（$\text{VIX} > 25$、$\text{VXN} > 30$ 或突破 20 日布林上軌）：
    * **狀態 A（止跌反彈確認）**：$\text{VIX} < \text{VIX}_{5\text{MA}}$ 且 $\text{VXN} < \text{VXN}_{5\text{MA}}$（若 `^TWII` 近 5 日破前 20 日低點但美股波動率未過前高，附加「恐慌高點下移背離」提示）。
    * **狀態 B（尚未止血警戒）**：$\text{VIX}$ 或 $\text{VXN}$ 仍高於 `5MA`（若 `VXN > 5MA` 且 `VXN - VIX` 利差擴大，發出科技股高危警示）。
  * **平時常態震盪區**（未達戰時恐慌條件）：
    * **狀態 C（大跌前避險預警）**：滿足 `VVIX > 95` 且站上 `20MA`，或 `HV20`／`ATR14%` 任一於前 10 日內曾處於 60 日低分位（$< 20\%$）後向上突破 `20MA` 且 `^TWII` 跌破 `10MA` 或 `20MA`。
    * **狀態 D（結構正常）**：無上述預警訊號，回歸個股均線與籌碼操作。

### 2. 外資實質資金流向監控（`fetch_foreign_fund_flow`）
* **資料來源與對齊**：串接台灣證交所 `BFI82U` JSON 端點抓取「外資及陸資（不含外資自營商）」單日買進、賣出與買賣差額（換算為億元，週末／休市自動回退最多 10 日），並取得當月累計買賣超；同時透過 `yfinance` 抓取 `TWD=X` 近 5 個交易日匯率並對齊日期，計算單日匯率變動率（`%`）、變動元數與變動角數。
* **股匯連動四狀態判定**：
  * **實質撤資匯出警報**：外資單日賣超 $\ge 200$ 億（$\text{Net} \le -200$）且台幣單日貶值 $\ge +0.35\%$。
  * **帳上換股停泊（未匯出）**：外資單日賣超 $\ge 100$ 億（$\text{Net} \le -100$）但台幣持平或升值（$\Delta \text{FX}\% \le 0.00\%$）。
  * **實質資金匯入偏多**：外資單日買超 $\ge 150$ 億（$\text{Net} \ge +150$）且台幣升值 $\ge 0.30\%$（$\Delta \text{FX}\% \le -0.30\%$）。
  * **中性常態波動**：其餘區間。
* **歷史紀錄整合**：`scan_task3.py` 執行時會讀取既有 `foreign_fund_flow_history.xlsx`（或最新 `auto_scan_all_*.xlsx`）中之「外資資金流向監控」分頁，依 `日期` 去重合併保存；`app.py` 亦會整合歷史紀錄呈現。

### 3. 空方訊號評分獨立模組與歷史區間回測（`BearishSignalScorer`）
獨立封裝於 `strategy_core.py`，不影響既有 8 大策略、均線壓縮、威科夫、實體量、朱氏體系與方案 B 邏輯：

* **前波反彈高點結構與有效突破防線**：
  * 尋找前波下跌局部低點 $\rightarrow$ 低點後反彈最高點 $\rightarrow$ 後續回檔確認成立；若收盤連續 2 日站上或單日帶量（$\ge \text{VolMA5}_{t-1} \times 1.3$）有效突破，該高點標記失效並自動尋找下一個尚未突破的前波反彈高點（若突破後回測不破則標記支撐轉換）。
  * 接近有效前波反彈高點且未突破失效得 `1` 分；突破前波反彈高點則原壓力分數歸零；並獨立輸出「目前空頭結構是否仍然成立」檢核反彈高點與低點是否維持空頭結構或出現雙墊高轉折。
* **原確認型評分（0～9 分）**：
  * 進入預設壓力區（`1` 分）、上漲量能萎縮（`1` 分）、高檔長上影線／吞噬（`1` 分）、跌破前一日低點（`2` 分）、OTC 櫃買指數同步轉弱（`1` 分，改由 FinMind `TaiwanStockPrice` `TPEx` 抓取，避免 Yahoo Finance 無 `^TWOII` 代號問題）、外資現貨期貨同步偏空（`2` 分，期貨查詢 FinMind `TaiwanFuturesInstitutionalInvestors` `TX`）、`VIX` 或 `VXN` 重新向上（`1` 分）。
  * **燈號分級**：`0～2 分` 等待、`3～4 分` 警戒、`5～6 分` 確認候選、`7～9 分` 強空方訊號。
* **三項急跌前兆獨立擴充（各 1 分，含前兆滿分 12 分）**：
  * `空方預警_均線跌破(1分)`：收盤跌破 `20MA`，或同時跌破 `5MA` 與 `10MA` 且 `5MA` 走平或下彎。
  * `空方預警_量價背離(1分)`：近 5 日高點不弱於前 6～20 日高點，但量能明顯萎縮。
  * `空方預警_波動率壓縮突破(1分)`：`HV20` 或 `ATR14%` 由 60 日低分位（$< 20\%$）向上突破 `20MA`，或 `VVIX > 95` 且站上 `20MA`。
  * 輸出 `強化空方預警總分(含前兆)`、`強化空方預警燈號`（`0～3` 等待、`4～5` 警戒、`6～7` 確認候選、`8～12` 強空方訊號）與 `空方預警明細`。
* **加權指數（`^TWII`）無未來函數區間回測（`BearishSignalScorer.backtest()` 與 `app.py` Tab 1）**：
  * 支援自訂回測起訖日期（`start_date`、`end_date`）、最長持有交易日數（預設 `15` 日）、轉弱平倉分數（預設 `< 3` 分）與交易成本，於訊號確認隔日（$t+1$）開盤建立空單，遇「結構失效停損（突破前波高點／空頭結構不成立）」、「訊號轉弱平倉」或「到期平倉」出場。
  * 支援三種進場模式：**原版分數門檻（0～9 分）**、**含前兆強化分數門檻（0～12 分）**與**雙條件同時滿足（`dual_condition_mode=True`，同時要求 `空方訊號總分 >= entry_score_threshold` 且 `強化空方預警總分(含前兆) >= enhanced_entry_threshold`，並以原版分數跌破 `exit_score_below` 作為轉弱平倉基準）**，可匯出包含「回測績效總覽」、「逐筆交易明細（含 MFE / MAE）」與「每日空方分數軌跡」的三工作表 Excel 報表。

---

## 🚀 貳、全市場選股、威科夫、朱氏體系、實體波段留倉量與 K 棒佔比

### 1. 第一階段流動性過濾與 8 大選股策略（`ALGO_REGISTRY`）
* **流動性前置濾網**：將 `yfinance` 成交量（股）除以 `1,000` 換算為「張」，計算 20 日均量（`Vol_MA20`），第一階段預設僅保留 $\text{Vol\_MA20} > 300$ 張標的（`app.py` 指定個股測試除外），策略計分預設月均量門檻為 `1,000` 張。
* **8 大策略清單**：
  1. **底部翻轉 (`BottomReversalStrategy`)**：月線乖離 $\text{BIAS}_{20} \le 0$ 下，低檔長下影釘子線或實體收紅漲幅 $\ge 2.5\%$ 搭配量能係數計分。
  2. **VCP 波動收斂 (`VCPStrategy`)**：$\text{Close} > \text{MA}_{20} > \text{MA}_{60}$、量縮與布林帶寬 $< 10\%$ 綜合評分（滿分 20 分）。
  3. **雙指標共振 (`IndicatorResonanceStrategy`)**：KD 區間濾網與 MACD 零軸波段切割低點墊高，搭配指定天數內黃金交叉動能加分（滿分 15 分）。
  4. **量價雙背離 (`PriceVolDivergenceStrategy`)**：單日漲幅 $3.4\% \sim 10.5\%$、成交量 $\ge 1{,}000$ 張、量增倍數 $2.4 \sim 15$ 倍且近期具備 KD 與 MACD 雙底背離。
  5. **長下引突破 (`LongLowerShadowBreakoutStrategy`)**：低檔布林下軌附近長下影線承接後，帶量收紅突破前高。
  6. **回測走揚年線 (`MA240PullbackRightSideStrategy`)**：
     * **Phase 1**：滿足「（收紅且站上 `5MA`）**或**（當日收盤過前 1 日高點且出量紅 K 且長上影極小：`Close > Open`、`Close > High.shift(1)`、`Volume > Volume.shift(1)` 且 `Volume >= 5日均量 * 1.2`、上影線佔總振幅 $\le 15\%$ 且 $\le$ 實體長度 $35\%$）」，並守住近 3 日不破 10 日低點、20MA 乖離介於 $[-8\%, +6\%]$ 且月線止穩。
     * **Phase 2（2 年資料複審，滿分 15.0 分，門檻 `8.0` 分）**：綜合年線 5 日斜率、近 15 日回測年線防守、月季線排列、右側點火（含上述出量紅 K 過前 1 日高點且長上影極小條件）與量能計分，並輸出長天期（60/120/240MA）與短天期（5/10/20MA）均線糾結狀態。
  7. **低位長下引量縮突破 (`LowPositionShrinkVolumeBreakoutStrategy`)**：60 日位階 $\le 20\%$、昨日量增釘子線，今日量縮收盤突破昨高。
  8. **雙底正背離與右肩回測 (`AdvancedBottomStrategy`)**：支援日線與 60 分 K 雙時間框架，透過 `argrelextrema(order=5)` 偵測破底雙底與 KD/MACD 雙背離，輸出底倉突破（Signal A）、右肩回測加碼（Signal B）與 1x / 3x 延伸目標價。

### 2. 獨立並行策略：`MASqueezeBreakoutStrategy`（`ma_squeeze_strategy.py` v11）
* 獨立於既有 8 大策略並行執行，不混算分數，採一票否決制：
  1. **均線高度壓縮與低波動**：突破前 5 日每日均線極差比 $\le 7.0\%$；前一日 20 日布林帶寬 $< 12.0\%$ 且不高於近 60 日中位數。
  2. **排除鋸齒雜訊**：突破前 10 日收盤穿越 `20MA`（含 $\pm 0.5\%$ 貼線死區）$\le 2$ 次，且 KD 交叉次數 $\le 2$ 次。
  3. **一陽穿多線實心長紅突破**：當日漲幅 $\ge 3.5\%$、上影線 $\le 1.5\%$、收盤站上目標均線、起漲位階符合穿線或貼線點火、成交量 $> \text{VolMA5}_{t-1} \times 1.8$ 倍、成交量 $> 1{,}500$ 張且**當日成交金額 $\ge 5{,}000$ 萬元**。
  4. **雙指標低檔翻多共振**：$K > D$ 且 $K_t \ge K_{t-1}$、近 5 日低 K 起漲且回折受控、無近 20 日高檔頂背離，且 MACD 柱體自前波綠柱修正後翻揚且比例不超標。
  5. **還原月 K KD 近 12 個月金叉硬性濾網**：無未來函數逐日計算還原月 K `KD(9,3,3)`，要求近 12 個月內曾發生金叉且金叉後至當日未出現死叉。
* **30 日回測與飆股點火強度**：輸出 `均線壓縮一陽穿多線回測滿足次數`、`飆股點火強度(當日)`、`均線壓縮飆股點火30日回測次數`、過熱警示標籤與存活防出貨檢核。

### 3. 威科夫吸籌、朱氏技術分析體系、實體波段留倉量與 K 棒佔比
* **威科夫吸籌有限狀態機 (`WyckoffAccumulationAnalyzer`)**：於近 180 日視窗內依 `DOWNTREND` $\rightarrow$ `SC_DETECTED` $\rightarrow$ `TR_FORMED` $\rightarrow$ `SPRING_TRIGGERED` $\rightarrow$ `SOS_CONFIRMED` 順序推進，結合 14 日 ATR、`find_peaks` 與 BBW 收斂界定 TR 支撐／壓力，支援淨非當沖量切換、三大法人背離預留介面與連續 3 日破底重置。
* **朱氏技術分析實戰體系 (`ZhuTechnicalSystemAnalyzer`)**：獨立輸出 14 項欄位，涵蓋近 90 日道氏趨勢結構、5MA/20MA 扣抵狀態、前波高低點 1/2 中線與打腳位階、20MA 三日不破狀態（及頸線三日檢核）、右側收盤過前高確認、大量變盤線高低點突破／跌破、5MA 乖離防追高與硬停損／5MA/10MA 移動停利參考。
* **實體波段留倉量 (`RealTurnoverVolumeAnalyzer`)**：僅針對入選候選標的批次抓取當沖張數（FinMind `TaiwanStockDayTrading`，備援 TWSE `TWTB4U` 與 TPEx 當沖統計），計算當沖率、實體留倉量、實體 20 日均量、實體量比、前後日實體量增減、收紅過前高與三級量能判讀（`有效實體放量`、`⚠️高當沖假爆量陷阱`、`一般換手`）及資料日期同步狀態。
* **K 棒振幅佔比指標 (`TechnicalIndicators.calc_candle_ratios` & `CANDLE_RATIO_COLUMNS`)**：以當日 K 棒總振幅（$\text{High} - \text{Low}$）為 `1`，計算 `上引佔比`、`實體佔比`、`下引佔比`（保留 4 位小數，高低點相等時回傳 `0.0`），並納入 `scan_task3.py` 與 `app.py` 匯出欄位（含 0 檔空表結構）及 Excel 工作表數值格式化。
* **系統穩定性與日誌優化**：`ExpertTradingStrategy.evaluate()` 週 KD 序列採用 `.astype('boolean').fillna(False).astype(bool)` 消除 pandas `FutureWarning`；`scan_task3.py` 與 `app.py` 設定 `logging.getLogger("yfinance").setLevel(logging.CRITICAL)` 抑制下市或無行情代號雜訊。

---

## 🛡️ 參、空頭避風港強勢股掃描（方案 B — `BearMarketSafeHavenStrategy`）

* **普通股過濾**：篩選上市（`.TW`）與上櫃（`.TWO`）4 碼純數字、非 `00` 開頭且排除 `91` 開頭與 `-DR` 結尾之 TDR（排除 ETF、權證、ETN 與 TDR）。
* **大盤雙波閘門**：
  1. **條件 1**：`^TWII` 最新收盤低於 `60MA`，且近 10 個交易日至少 7 日收盤位於 `60MA` 之下。
  2. **條件 2**：近 7 個交易日最低點 $\le$ 前段（第 -25 至 -8 日）波段低點 $\text{Low}_1 \times 1.01$。
  * 未同時通過閘門時立即鎖定並略過個股下載。
* **個股五項篩選與分級**：全程 15 日收盤守穩 `60MA` 且 `60MA` 走勢穩健、近 7 日低點高於前段低點 $2\%$ 以上、近 15 日對大盤超額報酬 `RS > +8%`、5 日均量 $> 1{,}500$ 張；依 `15日超額報酬RS(%)` 降冪排序並區分為 `🚀 突破點火（右側試單訊號）` 與 `🛡️ 通過雙波測試（抗跌蓄勢觀察中）`。

---

## 📑 肆、財報三表地雷掃描、幾何測距與量化狀態機

* **財報三表交叉診斷 (`FinancialAuditStrategy` V5)**：自動辨識金融股，勾稽營收、淨利、營益率、毛利率、營業現金流、應收帳款、存貨、合約負債、ROE/ROA 與 CCC 週期；透過合約負債與存貨連動區分「正向擴張（大單備料期）」與「存貨去化危機／黑字倒閉風險」，產出 `0～100` 體質分數、風險分數與五大綜合評級。
* **幾何型態滿足點測距 (`GeometricPatternStrategy`)**：支援實體收盤價與影線極值兩種模式，自動計算 W 底與 M 頭之頸線、型態高度、1:1 與 1.618 延伸目標價及布林 2$\sigma$ Z-Score 統計狀態。
* **量化型態狀態機 (`QuantPatternEngine`)**：內建 60 日波段位階濾網、7 種水平型態演化狀態、6 類斜向趨勢通道／楔形診斷、盤中即時價模擬與實質風險報酬比計算。

---

## ⏱️ 伍、均線壓縮策略回測引擎

* **單一組合回測 (`backtest_ma_squeeze.py` v5)**：支援自訂起訖日期（自動往前暖機 2 年、往後延伸 120 日）、價格上限、量比上限、過熱濾網、保本停損上移、起漲低點硬停損、連 2 日破 `20MA` 波段移動停利與 `0.585%` 交易成本，輸出 `backtest_ma_squeeze_report.xlsx`。
* **多維度排列組合網格回測 (`backtest_ma_squeeze_grid.py`)**：單次下載全市場資料後於記憶體同步跑完 40 組排列組合（涵蓋過熱濾網、量比上限、大盤多頭濾網、保本觸發比例與盤中／收盤保本判定），輸出單一多分頁活頁簿 `backtest_ma_squeeze_all_combos.xlsx`（含總覽比較表與分期績效對照）。

---

## 📁 專案檔案結構

```text
├── app.py                                 # Streamlit 互動式 Web 系統主程式（7 大功能分頁）
├── strategy_core.py                       # 核心領域運算模組（波動率、外資流向、空方評分與回測、8大策略、威科夫、實體量、朱氏體系、K棒佔比、方案B、財報、幾何與狀態機）
├── ma_squeeze_strategy.py                 # 獨立並行策略模組：均線極致壓縮後一陽穿多線 (v11)
├── scan_task3.py                          # 無人值守盤後全市場掃描與多工作表 Excel/CSV 報表匯出腳本
├── backtest_ma_squeeze.py                 # 均線壓縮策略單一參數組合歷史回測腳本 (v5)
├── backtest_ma_squeeze_grid.py            # 均線壓縮策略多維度排列組合單一 XLSX 分頁網格回測引擎
├── params_config.json                     # 掃描與策略參數設定檔
├── requirements.txt                       # Python 套件相依清單
├── README.md                              # 專案功能與操作說明文件
└── 演算法與架構說明20261129005_優化版.md   # 完整量化公式、狀態機規格與系統架構技術文件
```

---

## 🚀 安裝與執行方式

### 1. 安裝環境與套件
建議使用 Python 3.10+ 環境：
```bash
pip install -r requirements.txt
```

### 2. 啟動 Streamlit Web 介面
```bash
streamlit run app.py
```

### 3. 執行全市場盤後自動掃描
```bash
python scan_task3.py
```
* **環境變數設定（選填）**：
  * `SCAN_EXPORT_FORMAT`：匯出格式，支援 `xlsx`（預設）、`csv` 或 `both`。
  * `GAS_WEBHOOK_URL`、`GAS_SECRET_TOKEN`：Google Apps Script Webhook 網址與權杖，啟用後自動上傳報表至 Google Drive。

### 4. 執行均線壓縮策略回測
```bash
# 單一參數組合回測
python backtest_ma_squeeze.py --start 2024-01-01 --end 2026-11-30 --max-price 150

# 多維度排列組合網格回測（輸出單一多分頁 XLSX）
python backtest_ma_squeeze_grid.py --start 2024-01-01 --end 2026-11-30
```

---

## ⚠️ 免責聲明
本系統所有量化指標、評分模型、歷史回測數據、技術型態與財報診斷結果僅供研究與分析參考，不構成任何投資買賣或期貨選擇權交易建議。金融市場存在波動風險，實際操作請自行評估風險承受度並嚴格執行停損與資金控管。