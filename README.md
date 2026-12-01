# 📈 台股量化與基本面雙軌分析平台
**Taiwan Stock Quant & Fundamental Analysis Platform**

基於 Python 與 Streamlit 開發的全方位台股技術面量化、總經波動率與外資資金流向監控、空頭避風港選股、獨立並行「均線極致壓縮後一陽穿多線」右側突破選股（v11）、歷史回測與多維度排列組合網格驗證引擎（v5 / Grid）、威科夫吸籌（Wyckoff Accumulation）量化偵測、實體波段留倉量（Real Turnover Volume）籌碼判讀，以及機構級基本面分析系統。本系統採用「核心邏輯抽離（Single Source of Truth）」的三層模組化架構，維持高度鬆散耦合，確保全市場自動化排程掃描、歷史回測驗證與 Web 互動介面邏輯保持 100% 同步。

---

## 🏗️ 系統架構設計

為維持全市場自動化掃描與 Web 互動邏輯同步，系統將所有領域計算模型統一抽離至核心庫與獨立策略模組，並以三層架構進行分工：

```text
├── strategy_core.py                     # 核心運算庫：波動率體制監控、外資資金流向、方案B空頭避風港、威科夫吸籌偵測、實體波段留倉量分析、朱氏技術分析體系、指標計算(含ATR14)、8大選股策略、財報診斷、幾何狀態機、三級備援爬蟲、雲端上傳
├── ma_squeeze_strategy.py               # 獨立並行策略模組 (v11)：均線極致壓縮後一陽穿多線（一票否決制、還原月KD近12月金叉、點火強度與過熱警示標籤、30日回測存活與防出貨檢核）
├── backtest_ma_squeeze.py               # 歷史回測驗證腳本 (v5)：無未來函數逐日回測 v11 策略，採「全倉守硬停損＋保本停損＋連2日破20MA抱滿波段＋過熱追高濾網」，輸出雙工作表 Excel 報表
├── backtest_ma_squeeze_grid.py          # 多維度排列組合網格回測腳本 (Grid Search)：單次下載全市場日線，記憶體內同步跑完所有條件排列組合並寫入單一 XLSX 多分頁報表
├── .github/workflows/
│   ├── backtest_ma_squeeze.yml          # GitHub Actions 單一組合回測工作流程（workflow_dispatch + Artifact 報表下載）
│   └── ma_squeeze_grid_sheets.yml       # GitHub Actions 多排列組合單一 XLSX 多工作表回測工作流程
├── app.py                               # Streamlit 互動式視覺化分析平台（Web UI，共 7 大分頁）
├── scan_task3.py                        # 全市場自動化批次掃描引擎（CLI / GitHub Actions / Cron，5 工作表 Excel、CSV 與方案 B CSV 輸出）
├── params_config.json                   # 自訂策略參數設定檔（本機自動保存）
├── foreign_fund_flow_history.xlsx       # 外資資金流向歷史紀錄（自動依日期去重附加）
├── plan_b_safe_haven_YYYY-MM-DD.csv     # 方案 B 空頭避風港盤後選股報表（大盤閘門通過時產生，UTF-8-SIG 編碼）
├── requirements.txt                     # 依賴套件清單
└── README.md                            # 專案說明文件
```

### 1) `strategy_core.py`（核心領域層）
集中維護以下能力：
- **全域參數集中管理**（`DEFAULT_CONFIG`）：統一控管第一階段流動性門檻（`phase1_liquidity_min_vol_ma20_lots = 300` 張）、8 大策略門檻、威科夫吸籌參數字典（`wyckoff_params`）與朱氏技術體系參數（`zhu_system_params`）。
- **跨市場波動率體制與避險／反彈監控**（`CrossMarketVolatilityMonitor`，純 `yfinance` 資料源，相容海外機房部署）。
- **外資實質資金流向監控**（`fetch_foreign_fund_flow`／`build_foreign_fund_flow_df`，串接證交所 `BFI82U` 與 `TWD=X` 匯率連動判讀）。
- **空頭避風港強勢股引擎（方案 B）**（`BearMarketSafeHavenStrategy`，大盤雙波回測閘門、普通股過濾、`ThreadPoolExecutor` 多執行緒批次掃描與快取複用）。
- **威科夫吸籌量化偵測模組**（`WyckoffAccumulationAnalyzer`／`WYCKOFF_COLUMNS`，獨立純運算函式，包含 14 日 ATR、TR 盤整區間界定、SC／努力與結果背離／Spring／SOS 事件偵測、嚴格順序 FSM 與破底重置、台股法人背離預留介面）。
- **實體波段留倉量後置分析模組**（`RealTurnoverVolumeAnalyzer`，以 FinMind `TaiwanStockDayTrading` 為主、證交所 `TWTB4U` 與櫃買中心當沖統計為備援，僅針對篩選後入選標的附加 8 項實體量與資料日期同步欄位，不覆蓋既有表面成交量與選股邏輯）。
- **朱氏技術分析實戰體系獨立模組**（`ZhuTechnicalSystemAnalyzer`／`ZHU_SYSTEM_COLUMNS`，涵蓋道氏結構、均線扣抵、1/2 中線打腳、三日不破、右側收盤過前高、大量變盤線、5MA 乖離與硬停損／移動停利參考）。
- **技術指標與選股註冊中心**（KD、MACD、RSI、ATR14、多週期背離、大盤濾網 `MarketRegimeFilter`、老手實戰濾網 `ExpertTradingStrategy`，以及 `ALGO_REGISTRY`／`ScanEngine` 8 大策略）。
- **財報三表交叉健檢 V5**（`FinancialAuditStrategy`，含合約負債防誤判引擎與金融股辨識）。
- **幾何型態測距與量化型態狀態機**（`GeometricPatternStrategy`、`QuantPatternEngine`）。
- **基礎設施**：三級備援爬蟲（`fetch_all_tw_stocks`）與 JSON + Base64 雲端上傳整合（`GoogleDriveUploader`）。

### 2) `ma_squeeze_strategy.py`（獨立並行策略模組 v11）
- 獨立實作 `MASqueezeBreakoutStrategy`（「零模糊、均線極致壓縮後一陽穿多線」右側突破策略），與 `strategy_core.py` 的 `ALGO_REGISTRY` 完全隔離、不混算分數。
- 預設於 `scan_task3.py` 與 `app.py` 第一階段自動平行執行，嚴格採取一票否決制：
  - **條件 1（突破前均線與布林壓縮）**：突破前 5 日均線極差 $\le 7.0\%$、前一日布林帶寬 $< 12.0\%$ 且低於近 60 日中位數。
  - **條件 2（防鋸齒濾網）**：突破前 10 日 `20MA` 穿刺 $\le 2$ 次（內建 $\pm 0.5\%$ 貼線死區緩衝）、`KD` 交叉 $\le 2$ 次。
  - **條件 3（實心長紅突破與流動性金額）**：實體 $\ge 3.5\%$、上影線 $\le 1.5\%$、收盤站上全部均線、支援經典穿線（開低至少 2 線）或貼線點火，成交量 $> 1.8$ 倍前日 5 日均量、$> 1{,}500$ 張且**當日成交金額 $\ge 5{,}000$ 萬元**（以成交額取代股價門檻，保住低價熱門權值股並過濾低價冷門傳產）。
  - **條件 4（雙指標低檔翻多共振）**：`KD` 近 5 日低點平滑上升無高檔頂背離、`MACD` 前波具明顯綠柱修正且當日翻揚並以股價比例正規化防高價股誤殺。
  - **條件 5（還原月K KD 近 12 月金叉濾網，當日與 30 日回測一致）**：逐日無未來函數計算還原月K `KD(9,3,3)`，要求近 12 個月內曾發生金叉（$K > D$ 且前月 $K \le D$），且金叉發生後至當日不可有死叉（維持 $K > D$）；不強迫月 K 與月 D 不能往下走。
- **獨立點火強度、過熱警示標籤與 30 日回測存活濾網**：
  - 獨立計算 `飆股點火強度(當日)`（強破布林上軌 $> 1.0\%$、創近 60 日新高、動能爆發 $K-D \ge 12$ 且 $\text{MACD\_Hist}/\text{Close} \ge 0.30\%$），並加入 K 棒品質確認（上影線 $<$ 振幅 $22\%$、上影線 $<$ 實體 $50\%$、實體 $>$ 振幅 $40\%$），未達標標示 `⚠️ 具點火失敗風險`。
  - 針對隔日追高風險訊號，同步產出 `MA_Squeeze_Overheat_Flag` 與 `MA_Squeeze_Overheat_Tags`（當突破量比 $\ge 4.5\times$ 或點火命中 $\ge 2/3$ 時標記 `[⚠️爆量過熱... / 高點火...]`，不否決當日訊號，供排序與回測濾網參考）。
  - 30 日回測納入點火強度 $\ge 0/3$（`lookback_min_ignition_score = 0`）之有效壓縮突破紀錄（區間內累計出現「具點火失敗風險」達 `3` 次以上才排除），並對最近一次突破日 $t_0$ 執行**存活與防出貨檢核**（基準日收盤守住 $t_0$ 低點、站穩 `20MA`、相對 $t_0$ 收盤漲跌幅介於 $-5.0\% \sim +30.0\%$，且 $t_0$ 隔日至基準日間無連續 `3` 個交易日出現「收黑且相對 $t_0$ 收盤跌幅 $\le -5.0\%$」之出貨走勢）。
- 固定輸出 5 項報表欄位：`均線壓縮一陽穿多線`、`均線壓縮診斷`、`均線壓縮極差(%)`、`壓縮布林帶寬(%)`、`突破量比(5MA)`，並於 `演算法建議結果` 後方附加 `均線壓縮一陽穿多線回測滿足次數`、`飆股點火強度(當日)`、`均線壓縮飆股點火30日回測次數`。

### 3) `backtest_ma_squeeze.py`（單一組合回測驗證引擎 v5）與 `backtest_ma_squeeze_grid.py`（多排列組合單一 XLSX 分頁網格引擎）
- **`backtest_ma_squeeze.py` (v5)**：
  - 專為 `ma_squeeze_strategy.py` (v11) 設計的無未來函數歷史績效驗證腳本，支援單檔指定測試與全市場上市櫃普通股批次驗證；自動往前多抓 2 年暖機日線，訊號隔日（$t+1$）開盤全倉（100%）買進並排除一字漲停鎖死虛假交易。
  - **進出場與防守機制**：
    - **過熱追高濾網（預設啟用）**：排除突破量比（5MA）$> 4.0\times$（`--max-vol-mult 4.0`）以及標記 `MA_Squeeze_Overheat_Flag == True`（`--exclude-overheat`，可用 `--no-exclude-overheat` 關閉）之追高訊號。
    - **保本停損上移（`--breakeven-trigger 6.0`，`0` 可關閉）**：全倉進場後一旦波段最大浮盈達 `+6.0%`，將防守線上移至覆蓋來回 `0.585%` 交易成本的保本價，避免曾浮盈逾 `6%～15%` 卻抱回倒賠。
    - **硬停損與波段停利（全倉 100% 進出）**：收盤價 $<$ 訊號日 $t$ 最低點立即硬停損；進場次日（$t+2$）起，**連續 2 個交易日收盤價 $<$ 20MA（月線）**（`--ma20-confirm-days 2`）或達最長持有上限（`--max-hold 60`）全清出場，單筆扣除 $0.585\%$ 摩擦成本。
  - 產出雙工作表 Excel 報表（`總覽與分層績效`、`逐筆交易明細`）。
- **`backtest_ma_squeeze_grid.py`（多維度排列組合網格回測引擎 + `.github/workflows/ma_squeeze_grid_sheets.yml`）**：
  - 僅下載並預計算一次全市場普通股與 `^TWII` 歷史日線，在記憶體中同步執行所有條件排列組合，並將結果寫入**同一個 `.xlsx` 檔案的不同工作表（`backtest_ma_squeeze_all_combos.xlsx`）**。
  - **預設測試 5 大條件維度（共 40 組不重複有效組合）**：
    1. **過熱濾網（`--grid-overheat`）**：`開啟` vs. `關閉`
    2. **突破量比上限（`--grid-vol-mults`）**：`<= 4.0x` vs. `0（不限）`
    3. **大盤多頭濾網（`--grid-bull`）**：`多空皆做` vs. `僅大盤多頭（TWII >= 20MA）進場`
    4. **保本觸發浮盈（`--grid-be-triggers`）**：`0（關閉）` vs. `+6.0%` vs. `+8.0%`
    5. **保本判定方式（`--grid-be-modes`）**：`intraday`（盤中觸及保本價即成交，模擬券商觸價智慧單） vs. `close`（收盤跌破保本價才賣）
  - **單一 Excel 輸出結構**：`Sheet 1` 為 **`總覽比較表`**（依獲利因子與單筆期望值排序，並同時顯示 `2024~2025平均報酬(%)` 與 `2026平均報酬(%)` 分期對照），`Sheet 2..N` 為各組合獨立工作表（如 `C01_濾熱_量4x_多空_無保本`），完整保存該組逐筆交易明細；亦支援透過 `--config` 讀取外部 YAML/JSON 自訂多情境清單。

### 4) `app.py`（展示層 / Web UI）
提供直覺式操作介面，包含：
- **七大功能分頁**（以「🛡️ 跨市場波動率監控」為預設首頁，尾端獨立配置「🛡️ 空頭避風港 (方案B)」分頁）。
- 即時圖表視覺化（近 3 個月 4 層波動率走勢圖、近 240 日個股 3 層解析圖）、大盤閘門即時看板與手動重整快取控制。
- 全市場智慧掃描第一階段強制套用月均量 $> 300$ 張流動性濾網（指定個股測試模式可繞過），並預設獨立並行「均線壓縮一陽穿多線」策略；第二階段整合威科夫吸籌 5 項欄位、朱氏體系 14 項欄位與後置 8 項實體量欄位，支援 `.xlsx`（含數值格式與自動欄寬）與 `.csv`（`UTF-8-SIG`）雙格式下載、0 檔入選空表結構保留，以及 Google Drive 自動上傳。
- 自選股一鍵傳送至財報批次健檢、參數設定檔管理（`params_config.json`）、`@st.cache_data` 記憶體快取機制與 `importlib.reload` 模組熱重載。

### 5) `scan_task3.py`（排程層 / CLI）
負責每日自動化盤後任務，執行管線包含：
- **Step 0**：執行跨市場波動率體制與避險／反彈監控並輸出終端機日誌。
- **Step 0.5**：執行外資實質資金流向監控，並與本地 `foreign_fund_flow_history.xlsx`（或既有掃描報表）依日期去重合併保留趨勢。
- **Step 0.6**：執行朱氏大盤道氏趨勢結構與大量變盤線獨立監控。
- **Step 1（初篩、流動性過濾與獨立並行策略）**：全市場每 40 檔分批下載 2 年日線與 60 分 K，優先快取達標長度的上市櫃普通股日線供方案 B 複用，接著統一將成交量換算為「張」並執行**月均量（20 日均量）$> 300$ 張**前置流動性過濾，通過者同步執行 8 大策略與獨立並行之 `MASqueezeBreakoutStrategy`。
- **Step 2（長天期深度複審、威科夫偵測與朱氏體系診斷）**：針對初篩標的下載 2 年長天期日線，計算年線回測評分、雙軌均線糾結、週 K／日 K 背離，並呼叫 `WyckoffAccumulationAnalyzer.evaluate()` 與 `ZhuTechnicalSystemAnalyzer.evaluate()`。
- **Step 2.5**：僅針對 Step 2 最終入選的候選標的，批次抓取近 20 個交易日當沖資料，附加 8 項實體波段留倉量與日期同步狀態欄位。
- **Step 3**：執行方案 B 空頭避風港大盤閘門檢核；若大盤通過條件 1 與條件 2，優先複用 Step 1 快取執行全市場普通股掃描並匯出本地 `plan_b_safe_haven_YYYY-MM-DD.csv`（即使主掃描為 0 檔仍會執行方案 B）。
- **報表輸出（`export_scan_reports`）**：同步更新本地 `foreign_fund_flow_history.xlsx`，支援透過環境變數 `SCAN_EXPORT_FORMAT` 切換 `xlsx`（預設）、`csv` 或 `both`；透過 `openpyxl` 產生 **5 工作表 `.xlsx`**（Sheet 1：`全市場掃描結果`、Sheet 2：`波動率體制監控`、Sheet 3：`外資資金流向監控`、Sheet 4：`空頭避風港_方案B`、Sheet 5：`朱氏大盤趨勢與變盤線`）自動備份至 Google Drive。即使當日入選標的為 0 檔，仍保留完整欄位標頭結構。

---

## ✨ 核心特色與功能模組

### 🛡️ Tab 1: 跨市場波動率監控（含外資實質資金流向連動）
專為 GitHub Actions 與 Streamlit Cloud 等海外機房 IP 設計，波動率監控全程採用純 `yfinance`（`auto_adjust=False, progress=False`，相容 MultiIndex 並統一轉換為台北時間 UTC+8），並整合外資匯率與現貨買賣超連動判讀、朱氏大盤結構與近 3 個月 4 層走勢圖。

- **跨市場波動率體制與四狀態訊號**：
  - 監控 `^VIX`、`^VXN`、`^VVIX` 與 `^TWII`（同步計算 20 日年化已實現波動率 `HV20` 與 `ATR14%` 作為台股本地波動替代指標，取代易遭封鎖之 VIXTWN）。
  - **【戰時恐慌警戒區】**（$\text{VIX} > 25$ 或 $\text{VXN} > 30$ 或突破 20 日布林上軌）：區分 **狀態 A（止跌反彈確認）** 與 **狀態 B（尚未止血警戒）**，自動偵測恐慌高點下移背離與科技股風險溢價（$\text{VXN} - \text{VIX}$）擴大警示。
  - **【平時常態震盪區】**（$\text{VIX} \le 25$ 且 $\text{VXN} \le 30$ 且未破布林上軌）：區分 **狀態 C（大跌前避險預警，由 VVIX 或台股 HV20／ATR14% 低分位突破觸發）** 與 **狀態 D（結構正常）**。
- **💱 外資資金流向監控（匯率＋現貨買賣超連動）**：
  - 自動抓取台灣證交所 `BFI82U`「外資及陸資（不含外資自營商）」單日買進、賣出、買賣超與當月累計買賣超（週末與休市自動回退），並連動 `yfinance` 的 `TWD=X` 計算單日匯率漲跌幅與變動角數。
  - 自動輸出四大流向判定：`實質撤資匯出警報`、`帳上換股停泊（未匯出）`、`實質資金匯入偏多`、`中性常態波動`，並合併本地歷史紀錄表單檢視。
- **📈 近 3 個月 4 層走勢圖**：依序繪製 `^TWII` 均線、`^VIX`／`^VXN` 與布林上軌、`^VVIX` 與科技股風險溢價，以及台股 `HV20%`／`ATR14%` 本地波動走勢。

### 📊 Tab 2: 單檔深度解析（Technical Analysis）
針對單一個股抓取近 2 年歷史資料進行技術與籌碼結構診斷：
- **三大演算法計分卡**：即時呈現底部翻轉分數、VCP 收斂分數、指標共振分數與達標門檻狀態。
- **老手實戰交易濾網**：提供 RSI 盤整過濾、日／週多週期 KD 狀態與三指標共振持股水位建議。
- **量化雙底正背離提示**：觸發 Signal A（底倉突破）或 Signal B（右肩回測加碼）時自動顯示左腳低點、破底停損價、頸線、右肩支撐與 1 段／3 段目標價。
- **位階摘要與近 240 日三層走勢圖**：彙整月線趨勢方向、VWMA20 籌碼支撐與近 60 日最大量主力防守線，並繪製價格防線圖、動能標準差（$\pm 1.5\sigma$）區間圖與反轉分數柱狀圖。

### 🚀 Tab 3: 全市場智慧掃描（Market Scanner + 均線壓縮獨立並行 + 威科夫吸籌 + 實體波段留倉量）
全自動掃描台股上市櫃與 ETF 標的（亦支援「指定個股測試」），具備三級備援容錯機制，透過 `ALGO_REGISTRY` 支援 8 大策略引擎（底部翻轉、VCP、指標共振、量價雙背離、長下引突破、*回測走揚年線（支援收紅站上 5MA 或過前高出量且上影線 ≤ 15% 紅 K）、低位長下引量縮突破、雙底正背離與右肩回測），並預設獨立並行 `ma_squeeze_strategy.py`。
- **第一階段流動性前置過濾**：將 `yfinance` 股數統一除以 $1{,}000$ 換算為「張」，僅保留最新 20 日均量 $> 300$ 張之標的進入技術指標與策略評估，剔除低流動性冷門股並加速全市場掃描。
- **第一階段獨立並行策略（均線極致壓縮後一陽穿多線 v11）**：不混算既有策略分數，採一票否決制篩選壓縮起漲實心長紅標的，並附加 5 項診斷欄位與 3 項前置點火／30 日回測欄位。
- **第二階段威科夫吸籌（Wyckoff Accumulation）量化偵測**：針對通過初篩之標的，以 2 年期長天期日線執行 14 日 ATR 標準化、TR 支撐／壓力界定與嚴格順序有限狀態機（`DOWNTREND` $\rightarrow$ `SC_DETECTED` $\rightarrow$ `TR_FORMED` $\rightarrow$ `SPRING_TRIGGERED` $\rightarrow$ `SOS_CONFIRMED`，含破底連續 3 日重置），附加 5 項欄位：
  - `威科夫狀態`、`威科夫TR支撐價`、`威科夫TR壓力價`、`威科夫最近事件`、`威科夫事件日期`。
- 提供兩階段掃描、選配 **60 分 K 雙底／右肩掃描**（Web 端預設關閉以維持互動速度，排程端 `scan_task3.py` 預設開啟）、長短天期雙軌均線糾結判定、近 30 日觸發統計、指定日期時光機回測與大盤環境濾網。
- **實體波段留倉量後置擴充（非破壞性附加）**：在既有篩選邏輯完全結束後，僅針對最終入選清單呼叫當沖 API，於報表最右側依序新增 8 項欄位：
  - `實體量資料日期`、`實體量是否更新至指定日期`（`已更新`／`未更新(最新:YYYY-MM-DD)`）、`當沖張數`、`當沖率(%)`、`實體留倉量(張)`、`實體20日均量(張)`、`實體量比`、`實體量能判讀`（`有效實體放量`／`⚠️高當沖假爆量陷阱`／`一般換手`）。
- 支援設定檔儲存／刪除（`params_config.json`）、`.xlsx` 與 `.csv`（`UTF-8-SIG`）雙格式下載（0 檔入選亦維持完整欄位標頭）、Google Drive 自動備份，以及一鍵將入選標的傳送至 Tab 4 進行財報批次健檢。

### 📑 Tab 4: 財報三表地雷掃描（Fundamental Audit V5）
透過損益表、資產負債表與現金流量表交叉勾稽，內建**合約負債（Contract Liabilities）防誤判引擎**，精準區分滯銷地雷與健康接單備料。提供體質綜合分數（0–100）與財務風險分數（0–100）雙軌評分，涵蓋最新季度、4 季短中期與 8 季歷史軌跡，支援單檔七大診斷面板與自選股批次健檢 Excel／CSV 下載。

### 📐 Tab 5: 幾何型態滿足點測距（Geometric Pattern Projection）
自動辨識波段轉折極值，提供「模式一：實體收盤價模型」與「模式二：影線極值模型」之 W 底／M 頭判定，同步計算 1:1 等幅滿足位、1.618 費氏延伸目標價與 SPC 統計管制（$\pm 2\sigma$ 與 Z-Score）。

### 🤖 Tab 6: 量化型態狀態機（程式 A / Quant Pattern State Machine）
結合 60 日波段位階濾網、斜向趨勢軌道／收斂楔形引擎與即時狀態演化（`FORMING`、`NECKLINE_TEST`、`DAY1_BREAK_WARNING`、`BREAKOUT_CONFIRMED`、`RETEST`、`BREAKOUT_FAILED`、`INVALIDATED`），支援參數微調、盤中即時價模擬與以頸線防守之實質風險報酬比試算。

### 🛡️ Tab 7: 空頭避風港 (方案B)（Bear Market Safe Haven Scanner）
專為大盤跌破季線並進入第二波回測壓力測試期打造的盤後強勢股掃描器，嚴格過濾上市（`.TW`）與上櫃（`.TWO`）4 碼普通股（自動排除 ETF、權證、ETN 與 TDR）。

- **大盤雙重閘門即時看板（`^TWII`）**：
  - **條件 1（時間閘門）**：加權指數最新收盤低於 `60MA`，且過去 10 個交易日至少 7 日收盤位於 `60MA` 之下。
  - **條件 2（雙波壓力測試）**：近 7 個交易日最低點再次回測至前段（第 $-25$ 至 $-8$ 交易日）波段低點 $\text{Low}_1 \times 1.01$ 以內，或直接破底創新低。
  - 若大盤未同時滿足條件 1 與條件 2，直接顯示鎖定提示並停止個股下載，避免於第一波無差別恐慌期過早進場。
- **個股三大嚴格篩選條件**：
  - **條件 3（守穩季線）**：過去 15 個交易日每日收盤皆大於當日 `60MA`，且最新 `60MA` 維持走平或上揚（$\ge$ 10 個交易日前 `60MA` $\times 0.99$）。
  - **條件 4（底背離與強勢超額報酬）**：近 7 日低點高於前段低點至少 $+2\%$，且近 15 日對大盤超額報酬 $\text{RS} > +8\%$。
  - **條件 5（流動性濾網）**：5 日均量 $> 1{,}500$ 張（$1{,}500{,}000$ 股）。
- **訊號分級與輸出**：
  - `🚀 突破點火（右側試單訊號）`：收盤突破近 10 日（不含當日）最高價，且當日量 $>$ 前一日 5 日均量 $\times 1.3$。
  - `🛡️ 通過雙波測試（抗跌蓄勢觀察中）`：符合全部 5 項核心條件但尚未帶量突破。
  - 結果依 `15日超額報酬RS(%)` 由高到低排序，輸出標準 9 欄表格並提供含當日日期之 `UTF-8-SIG` 編碼 CSV 下載。

---

## 🛠️ 環境需求與安裝指引

### 1) 系統需求
- Python：3.9 以上
- 作業系統：Windows / macOS / Linux

### 2) 安裝套件
確認 `requirements.txt` 包含以下依賴套件（多執行緒採用 Python 標準庫 `concurrent.futures`，不需額外安裝）：

```txt
streamlit
yfinance
pandas
numpy
matplotlib
beautifulsoup4
requests
urllib3
scipy
openpyxl
pyyaml
```

執行安裝：

```bash
pip install -r requirements.txt
```

---

## 🚀 執行方式

### 1) 啟動 Web 視覺化分析平台（Streamlit）
```bash
streamlit run app.py
```

啟動後，請在瀏覽器開啟 `http://localhost:8501`，預設將直接載入「🛡️ 跨市場波動率監控」首頁，可透過上方分頁列快速切換至其餘 6 項分析功能。

### 2) 執行全市場無人值守掃描（CLI 批次腳本）
適合設定於伺服器排程（如 Crontab 或 GitHub Actions）每日盤後自動執行：

```bash
python scan_task3.py
```

可選環境變數切換輸出格式（預設為 `xlsx`）：

```bash
export SCAN_EXPORT_FORMAT="xlsx"   # 支援 xlsx / csv / both
```

### 3) 執行歷史回測與多維度排列組合驗證

#### A. 單一參數組合歷史回測（`backtest_ma_squeeze.py` v5）
```bash
# 1. 快速驗證指定個股（預設排除過熱、量比<=4.0x、+6%啟動保本、連2日破20MA抱滿波段）
python backtest_ma_squeeze.py --tickers 6147,6909,2344,3029 --start 2025-08-01 --end 2026-08-31

# 2. 全市場普通股完整回測（預設 150 元以下）
python backtest_ma_squeeze.py --start 2025-08-01 --end 2026-08-31 --max-price 150

# 3. 關閉保本停損與過熱濾網，單獨測試純全倉抱 20MA 出場表現
python backtest_ma_squeeze.py --start 2025-08-01 --end 2026-08-31 \
  --breakeven-trigger 0 --no-exclude-overheat --max-vol-mult 0
```

#### B. 多維度排列組合單一 XLSX 分頁網格回測（`backtest_ma_squeeze_grid.py`）
```bash
# 1. 一次下載全市場日線並跑完 40 組排列組合，寫入單一 backtest_ma_squeeze_all_combos.xlsx 不同工作表
python backtest_ma_squeeze_grid.py --start 2024-01-01 --end 2026-08-31 --max-price 150

# 2. 放寬股價上限至 300 元測試
python backtest_ma_squeeze_grid.py --start 2024-01-01 --end 2026-08-31 --max-price 300
```

#### C. GitHub Actions 手動觸發執行
1. 單一組合回測：進入 **Actions** $\rightarrow$ **回測驗證 - 均線壓縮一陽穿多線 (v11)**（`.github/workflows/backtest_ma_squeeze.yml`）$\rightarrow$ **Run workflow**。
2. 多排列組合單一 XLSX 分頁回測：進入 **Actions** $\rightarrow$ **Run MA Squeeze All-Combos Single XLSX Backtest**（`.github/workflows/ma_squeeze_grid_sheets.yml`）$\rightarrow$ **Run workflow**，執行完畢後於 **Artifacts** 下載 `backtest_ma_squeeze_all_combos.xlsx`（Sheet 1 為 `總覽比較表`，Sheet 2..41 為各組獨立交易明細工作表）。

---

## 🔒 雲端自動備份設定（選填）

若需將掃描產生的報表（`.xlsx` 或 `.csv`）自動上傳至 Google Drive，請設定 Google Apps Script（GAS）Webhook。

### Streamlit 應用（`app.py`）
在 `.streamlit/secrets.toml` 中加入（亦支援讀取同名環境變數）：

```toml
GAS_WEBHOOK_URL = "https://script.google.com/macros/s/你的GAS發佈ID/exec"
GAS_SECRET_TOKEN = "你的自訂安全性Token"
```

### 批次掃描腳本（`scan_task3.py`）
設定系統環境變數：

```bash
export GAS_WEBHOOK_URL="https://script.google.com/macros/s/你的GAS發佈ID/exec"
export GAS_SECRET_TOKEN="你的自訂安全性Token"
```

---

## 📐 朱氏技術分析實戰體系獨立模組（`ZhuTechnicalSystemAnalyzer`）

本模組獨立封裝於 `strategy_core.py`，採「**獨立邏輯、獨立欄位、零破壞**」原則，不影響既有 8 大策略分數、均線壓縮、威科夫、實體量、財報或幾何狀態機之任何原有運算與輸出欄位。

### 獨立輸出欄位（`ZHU_SYSTEM_COLUMNS`，固定附加於報表最右側）
1. `朱氏_道氏趨勢結構`：依近 90 日波段高低點判定多頭（頭頭高／底底高）、空頭（頭頭低／底底低）或盤整趨勢。
2. `朱氏_5MA扣抵狀態`／`朱氏_20MA扣抵狀態`：比對最新收盤與 $N$ 日前扣抵收盤價，標示「扣低助漲」、「扣高反壓」或「扣抵持平」。
3. `朱氏_1/2中線價`／`朱氏_打腳位階判定`：計算前波高低點 $1/2$ 中線 $L + (H - L)/2$，判定守穩 $1/2$ 中線（強勢 N 字）、跌破 $1/2$ 中線（弱勢 W 底）或跌破前低（空頭續跌 C 波）。
4. `朱氏_20MA三日不破狀態`：連續 3 個交易日收盤站穩或站不回 20MA 之客觀確認（另提供 `evaluate_three_day_level()` 供 Tab 5／Tab 6 頸線獨立檢核）。
5. `朱氏_右側收盤過前高確認`：嚴格以收盤價站過前一根 K 棒最高點且收紅確認，區分盤中過高留上影線之無效誘多。
6. `朱氏_大量變盤線狀態`／`朱氏_大量變盤高點`／`朱氏_大量變盤低點`：追蹤近 20 日內成交量 $\ge 1.5$ 倍 5 日均量之最新巨量 K 棒高低點，判定收盤突破轉多或跌破轉空。
7. `朱氏_5MA乖離率(%)`／`朱氏_乖離防追高提醒`：監控短線 5MA 正負乖離（預設 $\pm 5\%$），防止急噴追高。
8. `朱氏_硬停損參考價`／`朱氏_移動停利參考(5MA/10MA)`：提供近 5 日低點硬停損參考與 5MA／10MA 階梯式移動停利基準。

### 排程與介面整合位置
* `scan_task3.py`：Step 0.6 獨立評估加權指數（`^TWII`）並輸出獨立第 5 工作表「`朱氏大盤趨勢與變盤線`」；Step 2 針對入選標的附加 `ZHU_SYSTEM_COLUMNS`（含 0 檔空表標頭保留與數值格式化）。
* `app.py`：於 Tab 1（大盤獨立監控）、Tab 2（單檔獨立診斷）、Tab 3（全市場掃描獨立欄位）、Tab 5（1/2 中線與頸線三日不破獨立參考）、Tab 6（道氏／1/2 中線／大量變盤線／三日不破獨立參考）以獨立區塊呈現。

### 🔁 均線壓縮一陽穿多線 30 日回測回溯欄位
* **欄位名稱**：`均線壓縮一陽穿多線回測滿足次數`（緊接於 `演算法建議結果` 正後方，其餘既有欄位依序往右遞延）。
* **計算規則**：由 `ma_squeeze_strategy.MASqueezeBreakoutStrategy.count_lookback_passes(df, base_offset, lookback_days=30)` 統一計算，統計**不含基準日當天、往前 30 個交易日**內滿足 `MA_Squeeze_Pass == True`（含突破日成交金額 $\ge 5{,}000$ 萬元、點火強度 $\ge 0/3$）的總次數（區間內若累計出現「具點火失敗風險」達 `3` 次以上才排除）；並針對最近一次突破日 $t_0$ 執行**存活與防出貨檢核**（基準日收盤守住 $t_0$ 最低價、站穩 `20MA`、相對 $t_0$ 收盤漲跌幅介於 $-5.0\% \sim +30.0\%$，且 $t_0$ 隔日至基準日間無連續 `3` 個交易日出現「收黑且相對 $t_0$ 收盤價跌幅 $\le -5.0\%$」之出貨走勢），任一項不符則次數歸零。
* **入選規則**：即使標的於基準日當日未命中任何策略，只要往前 30 個交易日內滿足次數 $> 0$，即自動納入最終掃描清單（`scan_task3.py` 與 `app.py` 同步適用）。

### 🔥 均線壓縮「飆股點火強度」獨立欄位、過熱警示與 30 日回測
* **獨立欄位位置**：緊接於 `演算法建議結果` 與 `均線壓縮一陽穿多線回測滿足次數` 正後方，依序新增 `飆股點火強度(當日)` 與 `均線壓縮飆股點火30日回測次數`，其餘既有欄位往右遞延（不干擾原本 `MA_Squeeze_Pass` 與 8 大策略分數）。
* **三大獨立量化特徵**：
  1. **強破布林上軌**：收盤價 $> \text{BB\_Upper} \times 1.010$（強破上軌逾 $1.0\%$）且上影線 $\le 1.0\%$。
  2. **突破近 60 日新高**：收盤價 $\ge$ 過去 60 個交易日最高價（吃掉前高套牢）。
  3. **動能爆發力**：KD 開口 $(K - D) \ge 12.0$ 且 $\text{MACD\_Hist} / \text{Close} \times 100\% \ge 0.30\%$。
* **點火 K 棒品質確認與過熱警示**：除上述 3 項特徵外，點火確認須同時滿足**上影線 $<$ 整體振幅 $22\%$**（$(H - \max(O, C)) / (H - L) < 0.22$）、**上影線長度 $<$ 實體長度 $50\%$**（$(H - \max(O, C)) < 0.50 \times |C - O|$）且**實體 $>$ 整體振幅 $40\%$**（$|C - O| / (H - L) > 0.40$）；若未滿足則標示為 `⚠️ 具點火失敗風險`，且不計入 30 日點火全中回測次數。若突破量比 $\ge 4.5\times$ 或點火命中 $\ge 2/3$，同步附加 `[⚠️爆量過熱... / 高點火...]` 標籤並設 `MA_Squeeze_Overheat_Flag = True`。
* **30 日回測統計**：`MASqueezeBreakoutStrategy.count_ignition_lookback_passes(df, base_offset, lookback_days=30)` 統計不含基準日當天、往前 30 個交易日內同時滿足「均線壓縮一陽穿多線」、「3 項飆股點火全中」且「K 棒品質確認通過」的總次數，並同步套用存活與防出貨檢核。

* **條件 5（還原月K KD 近 12 月金叉硬性濾網，當日與 30 日回測一致）**：`MASqueezeBreakoutStrategy.evaluate()` 逐日以無未來函數方式計算還原月K之 `KD(9,3,3)`（僅取過去已完成月份＋當月截至當日之累積高低與收盤價），嚴格要求：(1) 近 12 個月內曾發生金叉（`K > D` 且前月 `K <= D`）；(2) 金叉發生後至當日不可出現死叉（每個後續月份至當日皆維持 `K > D`）；不強迫月 K 與月 D 不能往下走。未滿足則直接判定不通過（`MA_Squeeze_Pass = False`、`MA_Squeeze_Ignition_Pass = False`），30 日回測計數亦完全套用相同邏輯。
