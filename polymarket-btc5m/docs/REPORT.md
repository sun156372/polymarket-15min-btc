# BTC 5m 涨跌「极端赔率 → 反向修正」策略：数据源选型与最小样本验证报告

> 阶段：第一步（只做数据源选型 + 最小样本字段确认）。
> 明确未做：任何入场/出场逻辑、参数扫描、回测、实盘连接、旧框架交易执行模块改动。
> 生成时间：2026-12-12。所有数字均为本次会话实测，不是文献引用。

---

## 0. 结论速览

| 角色 | 数据源 | 粒度 | 标签 | 密钥 |
|---|---|---|---|---|
| **主数据源** | Zenodo `10.5281/zenodo.22084977` → `updown_5m.parquet` | 1 秒、全档 L2、双向 token | `winner` / `is_winning_outcome` | 不需要 |
| **交叉验证源** | GitHub `marketlenstrade/polymarket-historical-data` / `bitcoin-5m-15m-hourly-2026-06-15` | 毫秒事件流（snapshot+delta+trade）+ BTC 参考价 | `winning_outcome` | 不需要 |
| 广度补充（可选） | HF `heaouwtj/polymarket-crypto-5m-15m`（或 `obadiaha` 镜像） | 10 秒、10 档、387 个 BTC 5m 市场/天 | `resolutions.outcome` | 不需要 |
| 暂缓 | marketlens SDK（付费/免费层） | 秒级、含 trades/reference | 有 | 必须 |
| 不推荐 | HF `Solal9/polymarket-crypto-updown-binary` | 60 秒、5 档 | **无** | 不需要 |
| **不可用** | 官方 `/v1/info/book-history` | 30 秒栅格、100bps 截断 | 无 | 不需要，但对象是**永续合约** |

一句话：**主源给「秒级全档 + 结算方向」用于验证信号是否存在，交叉源给「毫秒级盘口重建 + 成交带 + 现货参考价」用于检验 1 秒粒度是否够。两者都免密钥、都是同一批 Polymarket 市场的公开归档。**

---

## 1. 现有项目的数据存储盘点

### 1.1 抓取模块把数据存在哪里

**结论：内存里，不落盘。** 工作目录 `.` 下：

| 位置 | 内容 | 是否含市场数据 |
|---|---|---|
| `new-polymarket-trader-main/data/` | 空（无 parquet/csv/json） | — |
| `new-polymarket-trader-main/logs/` | 空 | — |
| `new-polymarket-trader-main/data/state.json` + 3 个 `examples/state_*.json` | 持仓 + 历史成交（见 1.2） | 否（只有成交价，无盘口） |
| `new-polymarket-trader-main/core/feed.py` | `Market`(39-48)、`Tick`(70-80) 两个内存 dataclass | 是，但**不写盘** |
| `new-polymarket-trader-main/data/processed/`、`data/external/` | `backtest_strategy.py:33-36` 引用的 l2/chainlink parquet | **文件不存在**（旧回测脚本残留路径，`--data` 默认值 `data/processed/l2_t240_spot0.parquet`） |

字段（`core/feed.py`）：

- `Market`: `slug, condition_id, up_token, down_token, start_ms, end_ms, question, neg_risk`
- `Tick`: `token_id, mid, best_bid, best_ask, bids(dict[price→size]), asks(dict), ready, last_update_ms, raw`

即：现框架只保存「某一刻的快照 + 撮合结果」，没有任何盘口时间序列，也没有 raw 原始层。

### 1.2 模拟盘结算模块读什么结构

`core/state_manager.py` → `load_state()` 读 `data/state.json`：

```
{ "version": 1, "updated_at_ms": ..., "positions": [Position...], "history": [row...] }
```

- `Position`（`core/state_manager.py:79-111`，24 字段）：`trade_id, market_slug, condition_id, token_id, side, entry_price, shares, opened_at_ms, end_time_ms, status, order_id, tx_hash, redeemed_at_ms, amount_usdc, attempts, last_error, last_attempt_ms, neg_risk, spot_open, spot_close, twap_open, twap_close, twap_open_ts_ms, twap_close_ts_ms, twap_window_s, twap_source, resolution_source, extra`
- `history` 行（`mark_open` 写，`close_trade` 补）：`trade_id, market_id, side, entry_price, size, cost_usdc, timestamp, status(WIN/LOSS), payout, pnl, settled_at_ms, resolution_source`（另会复制 `twap_*`）
- `analytics.py::rebuild_from_history` 只消费 7 个字段：`status, pnl, payout, cost_usdc, settled_at_ms, market_id, side`（+ `resolution_source` 统计）
- 结算动作 `main.py::_settle_paper` 只读 `Position`，走 `resolution → RTDS TWAP → Binance 30s 均价 → 180s 强制亏损` 阶梯。

### 1.3 沿用还是新建

**新建独立原始层，不改旧层。** 理由：旧层的主键是「我下的单」（`trade_id`），字段语义是成交与结算结果；新策略的主键是「市场 × 秒 × token」的整个盘口状态。两者没有可复用的 schema，硬塞进 `state.json` 会把 raw 归档和仓位状态耦死（旧文件同时被 `main.py`、`analytics.py`、`utils/*` 读写）。建议目录：`data/raw/<source>/<dataset>/<YYYY-MM-DD>/`，元数据单独写 `_manifest.json`。

---

## 2. 四条公开路径逐条评估（含两处路径勘误）

### B. Zenodo 学术数据集 —— ✅ 主源

两件数据里有一件不在 Zenodo：

- **`updown_5m.parquet` 存在且可用**：记录 `22084977`，标题 «Polymarket Crypto Up/Down Order Books: 1-Second L2 Depth Across Three Contract Lengths»，2026-08-24 发布，文件 `updown_4h.parquet` 14.6MB / `updown_15m.parquet` 16.5MB / `updown_5m.parquet` 14.2MB / `README.md`；全库 897,192 条快照、805 个已结算市场、8 个币种、采集期 2026-08-21→08-24 UTC。
- **「2026-06-15 单日毫秒级 + trade tape」不在 Zenodo**：对 updown / "L2 Depth" / polymarket order book / btc 5m 做了定向检索，无该记录。它就是 **GitHub `marketlenstrade/polymarket-historical-data`** 的免费单日样本（见下）。

字段满足度：时间戳 **1 秒（微秒位恒 0，整秒对齐）**、`best_bid/best_ask`、spread 可算、**全档 `bid_prices/bid_sizes/ask_prices/ask_sizes`（档位中位 35，p90 92，max 128）**、`winner`+`is_winning_outcome` 结算方向。**支持「在信号触发时刻算价差和深度」——这正是它的原生形状**（一行就是一个 token 的一秒整簿）。
难度：免注册、免密钥、直链 HTTPS 下载。
一句话理由：**唯一同时具备「秒级 + 全档 + 双向 token + 事后结算标签」的公开数据集，14MB 即可跑通全流程**；缺点是只有 3.5 天、62 个 BTC 5m 市场，量不足以做统计结论，足够验证字段与信号形态。

### B′. GitHub marketlens 单日样本 —— ✅ 交叉验证源

`https://raw.githubusercontent.com/marketlenstrade/polymarket-historical-data/main/bitcoin-5m-15m-hourly-2026-06-15/`

- 目录 408 个市场（5m 288 / 15m 96 / hourly 24）、1,264 万行、111.2MB，覆盖 2026-06-15 00:00→06-16 00:07。
- `history-<uuid>-compact.parquet`：`event_type ∈ {snapshot, delta, trade}`、`t` 为**毫秒 int64**、`bids/asks` 为 JSON 字符串全档 → 可逐条重放到任意毫秒。
- `reference-BTC.parquet`：同日 Binance BTC 逐笔 810,680 笔，作为现货参考价。
- `markets.csv` 带 `winning_outcome`；5m 结算 Up 148 / Down 140。
- 实测关键点：单市场 601 秒内 28,894 行；快照间隔中位 38.6s（p90 60.5s），**所以「用快照表看盘口」会丢事件，必须用 delta 重放**；best_bid 15 个快照里 ask 侧整簿为空 8 次。
难度：免密钥、免 clone，raw 直链即可。
一句话理由：**唯一能回答「1 秒粒度够不够」的毫秒级对照样本**，且自带成交带与现货价；缺点只有一天、5m 市场成交量中位仅 $43（很多窗口几乎没有成交，天然是「流动性真空」的样本池，但也是「噪声」的样本池）。

### A. Hugging Face 静态数据集 —— A1 不推荐 / A2 作广度补充

- **A1 `Solal9/polymarket-crypto-updown-binary`（含 `polymarket_btc_5m_*`）**：60 秒轮询、两侧固定 **5 档**。`snapshots.csv` 有 `best_bid/best_ask/spread/bid_depth_shares/ask_depth_shares/bid_levels_count/ask_levels_count/implied_probability`，`orderbook.csv` 是长表 `side/level/price/size/usdc_value`。**但 README 的 "Resolution outcomes" 是未填模板 `[FILL IN: ...]`，全库没有结算方向列**（`outcome_prices` 只是采集时点价）。→ 字段够看 60s 粗粒度价差与 5 档深度，**不够**验「秒级真空」，也**不能独立产标签**（须 join 外部 resolutions）。
- **A2 `heaouwtj/polymarket-crypto-5m-15m`（+ `obadiaha` 镜像，同一格式）**：`orderbooks/YYYY-MM-DD.parquet` 实测 2026-03-04 = 306,232 行 / 7.76MB / 1,548 个市场（BTC 76,600 行 / 387 个市场）；列 `timestamp, asset, market_id, condition_id, question, best_bid, best_ask, spread, mid_price, bid_levels, ask_levels`，**10 档/侧**，**实际约 10 秒一档**（同市场相邻间隔 p90 11.1s / p99 15.9s）；空侧仅 1.9%；`resolutions/all.parquet` 有 `outcome`（heaouwtj 7,399 / obadiaha 28,016 行，覆盖 2026-01-09→03-19、5.33M 行盘口），另有 `trades/`（obadiaha 3,710 万笔）与 `crypto_prices`。
  一句话：**量最大、有标签、免密钥，但 10 秒栅格只能看「粗粒度真空」，适合做长期广度/稳定性抽样，不适合当主源。**

### C. marketlens Python SDK —— 暂缓（不必买）

`pip install marketlens` → 1.8.14 安装成功。`MarketLens(api_key=None, base_url='https://api.marketlens.trade/v1', ...)`，**无 key 构造即抛 `AuthenticationError: No API key provided ... sign in at https://marketlens.trade/?signin=1`**，所以 `client.exports.download_series(...)` 的实跑无法在无 key 下验证（签名已静态确认）：
`Exports.download(market_id, *, data_dir, progress, coalesce) -> Path`、`Exports.download_series(series_id, *, after, before, data_dir, progress, coalesce, concurrency, dry_run, subtype) -> SeriesDownloadResult`，另有 `download_market_bars(_batch)`；order book 历史自 2026-03-01；**免费层只读最近 7 天内开市的 market、单次 2M 数据行**；结算后约 2h 导出才 ready（未 ready 抛 `ExportNotReadyError`）。
一句话：**能拉 `btc-up-or-down-5m` 的 Parquet 导出、含 snapshot/delta/trade/reference，但需要注册付费层，而同一批数据在 GitHub 上有免费单日样本、在 Zenodo 上有免费 3 天全档——现在付费没有增量价值，留到实盘前的增量归档再考虑。**

### D. 官方 `/v1/info/book-history` —— ❌ 不可用（对象不对）

实测：`GET https://api.perpetuals.polymarket.com/v1/info/book-history?instrument_id=6&start_timestamp=...&end_timestamp=...&depth=3` → **200，无需密钥**（OpenAPI 里 `security: []`），返回 `{data:[{timestamp,bids,asks,...}], more}`。

- 时间戳全部 `% 30000 == 0`（例如 11:03:30 / 11:04:00 / 11:04:30 UTC），即**固定 30 秒栅格**，`timestamp` 是窗口起点；只给已关闭窗口（最新约 60s 前）；单次最多 360 条（3 小时），cursor 翻页；历史自 2026-05-05。
- 盘口被**聚合为价档**且「只保留距最优价 100 bps 以内的档位，再截断到 `depth`（默认 20，最大 100）」，一侧无挂单返回空数组。
- **决定性事实：这是 `api.perpetuals.polymarket.com` —— Polymarket Perps（永续合约）API**。`/v1/info/instruments` 返回 87 个 instrument，`instrument_type` 枚举**只有 `perpetual`**，含 BTC 的只有 `(instrument_id=6, symbol='BTC-USD', perpetual, crypto)`。**不存在「BTC 5m 涨跌」二元市场的 instrument_id**，映射无从谈起。
- 另：`api.polymarket.us/v1/info/*` 是 Polymarket US（401 `Missing required API key headers`），与本端点无关，易混淆。

一句话：**30 秒粒度本身就压不住「秒级真空」信号；更根本的是它服务的是永续合约，BTC 5m 二元市场根本不在这个 instrument 空间里 → 直接排除，不要为它写映射。**

### 推荐顺序与组合

1. **B-Zenodo `updown_5m.parquet`（主）** —— 秒级全档 + 标签，直接算出触发时刻的 spread/深度。
2. **B′-GitHub 单日毫秒样本（交叉验证）** —— 检验 1 秒粒度是否漏掉瞬时真空，补成交带与现货参考价。
3. **A2 heaouwtj/obadiaha（广度）** —— 需要 >60 个 BTC 市场时扩展到 2026-01→03 的 387 市场/天。
4. **C marketlens（暂缓）** —— 与 2 同源，付费配额留给实盘前增量。
5. **A1 Solal9（不用）** —— 60 秒 + 5 档 + 无结算方向。
6. **D 官方 book-history（排除）** —— 永续合约对象，且 30 秒栅格。

---

## 3. 最小样本「获取 → 加载 → 字段确认」实测

可复跑脚本：`data_source_probe/probe_zenodo_5m.py`（主源）、`data_source_probe/probe_marketlens_day.py`（交叉源）。缓存命中即跳过下载。

### 3.1 主源样本

```
下载: https://zenodo.org/records/22084977/files/updown_5m.parquet  (14,249,234 B)
加载: 167,941 行 × 17 列
列名: market_slug, coin, contract_length, token_id, outcome, winner,
      is_winning_outcome, market_end_at, captured_at, seconds_to_close,
      bid_prices, bid_sizes, ask_prices, ask_sizes, best_bid, best_ask, crossed
BTC 5m 子集: 25,543 行 / 62 个市场 / 每市场行数中位 469；采集时刻中位 204 个/市场（min 1 / max 357）
时间范围: captured_at 2026-08-21 00:15:48 → 2026-08-24 11:44:59 UTC
精度:     datetime64[us, UTC]；微秒位恒 0（名义 1 秒、整秒对齐）
         采集时刻级间隔 中位 1.000s / ==1s 占 76.1% / p90 3.0s / p99 13.0s / max 232s（同市场内）
         注：同一采集时刻 Up/Down 两 token 各一行，行级 diff 有 50.1% 为 0
标签一致性: 每市场 winner 唯一；is_winning_outcome True/False = 83,963/83,978
单侧空簿: bid 空 8.4% / ask 空 8.4%（5m 全币种口径；README 称 5m 合约 16.9%）
```

**字段映射（就是你要的四列）**

| 策略需求 | 主源对应列 | 说明 |
|---|---|---|
| 某一方向的赔率 | `best_bid` / `best_ask`（配合 `outcome ∈ {Up, Down}`） | 一行一个 token；Up 行与 Down 行在同一秒互补（实测 0.48/0.49 vs 0.51/0.52）。若要「唯一一条价格轨迹」，取 `outcome=='Up'` 的 `best_bid` 即 Up 的隐含概率 |
| 买卖价差 | `best_ask - best_bid` | 中位 **0.020**；`crossed` 是官方给的「买价 ≥ 卖价」异常标记，实测 5,446 行为 True |
| 两侧深度 | `sum(bid_sizes)` / `sum(ask_sizes)`（全档）；档位数 `len(bid_prices)` | 深度中位 **5,839 / 5,847**（单位是 shares）；档位中位 35、max 128 |
| 事后标注是否反转 | `is_winning_outcome`（bool）与 `winner`（yes/no） | 按 `market_slug` 聚合，与捕获时刻的 `best_bid` 对比即得「是否反向修正」 |

轨迹样例（`btc-updown-5m-1787271900`，158 行，00:24:03→00:29:57）：同一秒 Up `best_bid=0.48` / Down `best_bid=0.52`，最终 `winner=Down`。

### 3.2 交叉验证样本（毫秒级对照）

```
markets.csv:   408 行（5m 288 / 15m 96 / hourly 24），winning_outcome 齐全
history-*.parquet: 单市场 28,894 行 = delta 26,422 / trade 2,457 / snapshot 15
t 范围/精度: 12:39:27.646 → 12:49:28.990 UTC（601 秒），int64 毫秒，t%1000≠0 占 28,870/28,894 行
重建: 从首个 snapshot 起逐条 apply delta → 任意毫秒的 bids/asks；不能只读 snapshot 表（间隔中位 38.6s）
```

对应列：赔率 → `event_type=='delta'` 中 `price/size/side` 应用到档位后的两侧最优价（或 `snapshots.csv.midpoint` 作粗查）；价差 → 重建后 `ask-best − bid-best`；两侧深度 → `bids/asks` 全档 `sum(size)`；反转标注 → `markets.csv.winning_outcome` + 重建后的价格轨迹。

### 3.3 缺什么 / 用哪条路径补

| 缺失字段 | 影响 | 补齐路径 |
|---|---|---|
| 逐笔成交（trade tape） | 无法区分「真空来自撤单」还是「吃单」 | GitHub 单日样本 `event_type=='trade'`；heaouwtj/obadiaha `trades/`（3,710 万笔） |
| BTC 现货 / Chainlink 参考价 | 无法验证「赔率反转」是否跟随标的实际反转 | GitHub `reference-BTC.parquet`；heaouwtj `crypto_prices/`（Binance 1m） |
| 市场 open/start 时间、condition_id、token 方向映射 | 只能用 slug 尾部的 unix 秒还原窗口起点（`btc-updown-5m-1787271900`） | Gamma `markets` 接口 / 旧框架 `feed.py` 已有解析逻辑可复用；GitHub `markets.csv` 有 `condition_id` |
| 60 个市场以上的 BTC 样本 | 统计上不足 | A2 heaouwtj/obadiaha（387 市场/天，2026-01→03） |
| 1 秒以下的瞬时真空 | 主源看不见 | GitHub 毫秒样本（单日）→ 决定是否需要自建采集器 |

---

## 4. 负样本的自动生成方式

**核心逻辑（不依赖手动交易记录，也不依赖「先挑出反转」——避免幸存者偏差）：**

1. 以「市场 × 时间」为扫描单位，在**原始层**上逐秒（主源）或逐事件（交叉源）重算盘口状态；
2. 对**每一个**满足「极端赔率变化 + 流动性真空」的窗口，无论最终是否反转，都写入一条候选样本；
3. 候选样本写入时**不读**结算标签，只写「触发时刻的特征快照 + 窗口指针」；
4. 标签在样本生成之后单独 join（结算方向 / 事后轨迹），正负自然分流：结算方向与「押注的反向修正方向」一致 → 正样本，否则 → 负样本；
5. 同一窗口可同时产生正负两条（如果同时记录两个方向的赔率），或按「押注方向」单一取值，由下游策略决定，数据层不做选择。

**必须保证的工程约束（来自实测数据）：**

- **窗口必须卡 `seconds_to_close`**：实测真空信号与临近到期高度重合（毫秒样本 mid 序列 0.475→0.48→0.625→0.775→0.745→0.795→0.98，15 个快照里 ask 侧整簿为空 8 次）。若不卡到期窗口，负样本会被「已定局的真空」淹没，标签全部落在最后几十秒。
- **不要把「时间连续」当默认**：同市场采集时刻 p99 13s、单市场最长空档 232s，必须按 `market_slug` 分组后再找间隔，不能对全表做 diff。
- **标签必须在样本冻结后 join**，且 `is_winning_outcome`/`winner` 不得进入特征矩阵（否则标签泄漏）。

**自动生成负样本所需的最小字段集（8 列）：**

| # | 字段 | 来源列（主源） | 作用 |
|---|---|---|---|
| 1 | 市场标识 | `market_slug` | 窗口归组、join 标签 |
| 2 | 方向 | `outcome`（Up/Down）+ `token_id` | 该行代表哪一边的赔率 |
| 3 | 捕获时刻 | `captured_at`（秒）+ `market_end_at` 或 `seconds_to_close` | 定位触发时刻、算到期距离 |
| 4 | 买一/卖一 | `best_bid`, `best_ask` | 赔率水平与价差 |
| 5 | 全档买卖 | `bid_prices/bid_sizes/ask_prices/ask_sizes` | 两侧深度、真空判定（缺全档就只剩「最优价一跳」，测不出真空） |
| 6 | 结算标签 | `is_winning_outcome` 或 `winner` | 正负样本判定 |
| 7 | （交叉源才需要）事件时间 | `t`（毫秒）+ `event_type` | 逐档重建 |
| 8 | （交叉源才需要）成交 | `event_type=='trade'` 的 `price/size/side` | 区分真空成因、事后修正强度 |

即：**主源 6 列即可自动产正负样本**；交叉源再补 2 列即可把「真空成因」也记录进去。

---

## 5. 待确认

1. 是否批准「主源 Zenodo `updown_5m` + 交叉源 GitHub 单日毫秒样本」这个组合（含 A2 作为广度补充、C 暂缓、A1/D 淘汰）。
2. 若批准，下一步我只做**数据层落盘 schema + 采集器骨架 + 负样本候选表结构**（仍不写入场/出场逻辑），是否需要我先出这份 schema 再动手？
