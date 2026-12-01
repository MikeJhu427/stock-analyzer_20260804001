# 📈 台股 K線型態與位階深度解析與自動化掃描系統 (v8.8)

本專案是一套專為台股設計的**多維度技術分析、籌碼結構與基本面雙軌量化分析平台**，支援 **Streamlit 互動式 Web 儀表板 (`app.py`)** 與 **GitHub Actions 無人值守雲端自動掃描排程 (`scan_task3.py`)**，並內建無未來函數歷史回測驗證引擎。

---

## ✨ 核心功能亮點

### 1. 🛡️ 總經波動率體制與資金流向最高濾網（Tab 1）
* **跨市場波動率體制監控 (`CrossMarketVolatilityMonitor`)**：
  * 透過純 `yfinance` 監控 `^VIX`、`^VXN`、`^VVIX` 與 `^TWII` 本地波動替代指標（`HV20` 年化已實現波動率與 `ATR14%`），自動判定「戰時恐慌警戒區」與「平時常態震盪區」及 A/B/C/D 四種交易狀態。
* **外資實質資金流向監控 (`fetch_foreign_fund_flow`)**：
  * 串接台灣證交所 `BFI82U` 外資買賣超（含當月累計）與 `USD/TWD` (`TWD=X`) 匯率變動，自動辨識「實質撤資匯出警報」、「帳上換股停泊」、「實質資金匯入偏多」與「中性常態波動」，並支援歷史趨勢持久化追蹤。
* **空方訊號評分獨立監控與歷史區間回測 (`BearishSignalScorer`)**：
  * **確認型評分（0～9 分）**：整合前波反彈高點結構壓力（支援有效突破失效遞補與支撐轉換）、空頭結構（頭頭低／底底低）狀態判定、量縮漲、高檔長上影／吞噬、破昨低、OTC 櫃買指數轉弱（FinMind `TPEx`）、外資現期貨同步偏空及 `VIX/VXN` 轉升。
  * **急跌前兆獨立擴充（0～12 分）**：獨立計算 `均線跌破(1分)`、`量價背離(1分)` 與 `波動率壓縮突破(1分)`，提供原版總分與含前兆強化總分雙軌判讀。
  * **加權指數 (`^TWII`) 歷史區間回測**：支援指定起訖日期、持有天數、轉弱平倉分數與三種進場模式（原版分數門檻、含前兆分數門檻、**雙條件同時滿足模式**），並匯出三工作表 Excel 回測報表。

### 2. 🚀 全市場智慧選股引擎（Tab 3 & `scan_task3.py`）
* **第一階段流動性前置濾網**：統一將成交量換算為「張」，優先過濾 20 日均量 $> 300$ 張標的，排除極度冷門股。
* **8 大多空與波段策略 (`ALGO_REGISTRY`)**：
  1. **底部翻轉 (`BottomReversalStrategy`)**：低檔長下影釘子線與實體長紅破底翻。
  2. **VCP 波動收斂 (`VCPStrategy`)**：多頭排列下量縮與布林帶寬收斂。
  3. **雙指標共振 (`IndicatorResonanceStrategy`)**：KD 與 MACD 零軸波段低檔同步轉強金叉。
  4. **量價雙背離 (`PriceVolDivergenceStrategy`)**：帶量長紅突破搭配多週期 KD/MACD 底背離。
  5. **長下引突破 (`LongLowerShadowBreakoutStrategy`)**：布林下軌長下影承接後帶量過高。
  6. **回測走揚年線 (`MA240PullbackRightSideStrategy`)**：年線走揚且回測守穩，右側點火支援「收紅站上 5MA」**或**「當日收盤過前 1 日高點且出量紅 K 且長上影極小」。
  7. **低位長下引量縮突破 (`LowPositionShrinkVolumeBreakoutStrategy`)**：60 日低位階釘子線後量縮過昨高。
  8. **雙底正背離與右肩回測 (`AdvancedBottomStrategy`)**：支援日線與 60 分 K 雙時間框架之底倉突破（Signal A）與右肩回測加碼（Signal B）。
* **獨立並行策略 — 均線極致壓縮一陽穿多線 (`ma_squeeze_strategy.py` v11)**：
  * 獨立於既有 8 大策略並行運算，檢核多均線極致壓縮、布林低帶寬、排除鋸齒雜訊、成交金額 $\ge 5{,}000$ 萬元帶量實心長紅突破、雙指標低檔共振及**還原月 K KD 近 12 個月金叉**，並附帶近 30 日回測滿足次數與飆股點火強度診斷。
* **第二階段深度結構與籌碼驗證**：
  * **威科夫吸籌有限狀態機 (`WyckoffAccumulationAnalyzer`)**：自動辨識 `SC` $\rightarrow$ `TR` $\rightarrow$ `Spring` $\rightarrow$ `SOS` 吸籌階段與破底重置。
  * **朱氏技術分析實戰體系 (`ZhuTechnicalSystemAnalyzer`)**：獨立評估道氏趨勢結構、5MA/20MA 扣抵、1/2 中線打腳位階、20MA 三日不破、右側收盤過前高與大量變盤線。
  * **實體波段留倉量 (`RealTurnoverVolumeAnalyzer`)**：針對入選標的批次抓取當沖數據，剔除當沖虛量並計算真實留倉量比，防範高當沖假爆量陷阱。

### 3. 🛡️ 空頭避風港強勢股掃描 — 方案 B（Tab 7）
* 專為大盤跌破季線並進入第二波壓力測試期設計，先檢核 `^TWII` 破季線時間閘門與雙波回測條件；閘門開啟後掃描上市櫃普通股（排除 ETF、權證、ETN 與 TDR），鎖定全程守穩 `60MA`、結構底底高、15 日超額報酬 `RS > +8%` 且 5 日均量 $> 1{,}500$ 張之抗跌領先股。

### 4. 📊 單檔解析、財報三表地雷掃描與幾何狀態機（Tab 2, 4, 5, 6）
* **單檔深度解析**：整合均線、VWMA20 籌碼成本線、近兩月最大量主力防守線與朱氏體系診斷。
* **財報三表交叉勾稽 (`FinancialAuditStrategy` V5)**：結合損益表、資產負債表與現金流量表，內建「動態合約負債與存貨擴張防誤判引擎」，區分大單備料期與黑字倒閉地雷。
* **幾何型態滿足點測距與量化型態狀態機 (程式 A)**：提供實體收盤／影線極值 W 底與 M 頭 1:1 及 1.618 測距、斜向收斂楔形／通道趨勢線引擎，以及 7 種水平型態演化狀態與盤中即時模擬。

---

## 📁 專案檔案結構

```text
├── app.py                                 # Streamlit Web 互動式分析系統主程式（7 大功能分頁）
├── strategy_core.py                       # 核心領域模型（總經波動率、外資流向、空方評分與回測、8大策略、威科夫、實體量、朱氏體系、方案B、財報與幾何狀態機）
├── ma_squeeze_strategy.py                 # 獨立並行策略模組：均線極致壓縮後一陽穿多線 (v11)
├── scan_task3.py                          # GitHub Actions 盤後自動全市場掃描與 5 工作表 Excel/CSV 報表產出腳本
├── backtest_ma_squeeze.py                 # 均線壓縮策略單一參數組合歷史回測驗證腳本 (v5)
├── backtest_ma_squeeze_grid.py            # 均線壓縮策略多維度排列組合單一 XLSX 多分頁網格回測引擎
├── params_config.json                     # Web 端自訂參數設定檔儲存檔
├── requirements.txt                       # Python 套件相依清單
└── 演算法與架構說明20261129005_優化版.md   # 完整量化公式、狀態機規格與系統架構技術文件
```

---

## 🚀 快速開始

### 1. 安裝相依套件
建議使用 Python 3.10 或以上版本：
```bash
pip install -r requirements.txt
```

### 2. 啟動 Streamlit Web 互動介面
```bash
streamlit run app.py
```

### 3. 執行全市場盤後掃描腳本（CLI / 自動化排程）
```bash
python scan_task3.py
```
* **可選環境變數設定**：
  * `SCAN_EXPORT_FORMAT`：設定匯出格式，支援 `xlsx`（預設，輸出 5 工作表完整報表）、`csv` 或 `both`。
  * `GAS_WEBHOOK_URL` 與 `GAS_SECRET_TOKEN`：設定 Google Apps Script Webhook 網址與驗證權杖，掃描完成後自動透過 JSON + Base64 無損上傳至 Google Drive。

### 4. 執行均線壓縮策略歷史回測
* **單一組合回測**：
  ```bash
  python backtest_ma_squeeze.py --start 2024-01-01 --end 2026-11-30 --max-price 150
  ```
* **多維度排列組合網格回測（輸出單一多分頁 Excel）**：
  ```bash
  python backtest_ma_squeeze_grid.py --start 2024-01-01 --end 2026-11-30
  ```

---

## ⚠️ 免責聲明
本系統所提供之技術指標、量化評分、歷史回測數據與財報診斷結果僅供研究與教學參考，不構成任何投資買賣建議。金融市場具備波動風險，實際交易請審慎評估自身風險承受度並嚴格執行資金控管。