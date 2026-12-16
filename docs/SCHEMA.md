# 候选样本 Schema（v0.1，待确认）

> 阶段：第一步最后一环。**本文件只有表结构与伪代码，不含任何 Python 落盘实现、不含入场/出场逻辑、不连实盘。**
> 所有阈值均由 `data_source_probe/threshold_study*.py` 对主源 167,941 行实算得出（只读统计，未落任何数据集）。

---

## 0. 三条硬约束的落地方式（决定 schema 形状）

| 约束 | 落地方式 |
|---|---|
| 必须卡 `seconds_to_close` | 候选窗口固定 `60 ≤ stc ≤ 240`（5m 合约共 300s）。实测：不卡窗口时 `spread≥0.04` 覆盖全表 23–36%，其中包含大量「已定局」行 |
| 按 `market_slug` 分组防时间断层 | 一律 `groupby(['market_slug','token_id'])` 后组内排序、秒栅格 reindex；**禁止对全表做 `diff/shift`**。实测同市场采集间隔 p99 13s、单市场最长空档 232s |
| 严禁标签泄漏 | **物理分表**：T1 特征表与 T2 标签表分开，T1 生成时列白名单硬断言不含 `label_*`；T2 由独立 labeler 事后 join |

补充两条本数据特有的事实（必须写进 schema，否则会出系统性错误）：

1. **相对变化率不可用**：`|dmid_5s|/mid` 中位 **6.7%**、p90 **37.7%**（另一口径 `mid_ret_5s = mid_t/mid_{t−5}−1` 为 5.8% / 31%）——因为 mid 常在 0.02 附近。→ 改用 **logit 差 + 绝对概率点**双条件。
2. **绝对阈值不可跨币种**：BTC 的 spread 中位 0.010、深度中位 27,704；hype 的 spread 中位 0.030、深度中位 512。全局常数 `spread≥0.10` 对 BTC 永不触发，对 zec 恒真。→ 阈值按币种校准，特征存 **比值**（相对该市场自身 300s 滚动基线）。

---

## 1. 任务一：特征快照表 `T1 cand_feature_snapshot`

**一行 = 一个候选触发 × 一个方向**。同一个 `(market, trigger)` 若两个方向都成立，就写两行——因为「赔率下跌的一方」决定了方向，而两个方向不可能同涨同跌。

### 1.1 主键与索引

| 列名 | 类型 | 定义 | 说明 |
|---|---|---|---|
| `snapshot_id` | str | `{market_slug}\|{trigger_ms}\|{signal_direction}` | 全表唯一主键，T2 靠它 join |
| `market_slug` | str | 如 `btc-updown-5m-1787271900` | PK 组成 1 |
| `trigger_ms` | int64 | epoch 毫秒（UTC） | PK 组成 2；与 GitHub 源 `t` 同单位，便于横向对齐 |
| `signal_direction` | str | `Up` / `Down` | PK 组成 3。**定义：在 `[t-5s, t]` 内 mid 下跌的一方**（即"被砸下去的那一边"，也就是候选的反向修正方向） |
| `source_id` | str | `zenodo:22084977:updown_5m` / `github:2026-06-15` | 多源合并时区分血缘 |
| `tier` | str | `L` / `M` / `S` | 触发档位（见 §2.4），仅用于对比筛选宽度，**不进特征矩阵** |
| `rule_version` | str | 如 `vac-v0.1+mov-v0.1` | 阈值改动后旧样本仍可解释 |

### 1.2 时间维度

| 列名 | 类型 | 定义 | 说明 |
|---|---|---|---|
| `trigger_ts` | datetime64[us, UTC] | `captured_at` 原值 | 主源整秒对齐（微秒恒 0，实测 100%） |
| `market_end_at` | datetime64[us, UTC] | 主源同名列 | 结算时刻 |
| `seconds_to_close` | float32 | 主源同名列 | 实测范围 3–357（**不要假设 ≤300**，有 357 的行：采集早于开市） |
| `seconds_from_open` | float32 | `300 - seconds_to_close`（或由 slug 尾 unix 秒推） | 定位在合约生命周期的位置 |
| `lookback_s` | float32 | 实际回看跨度 | 名义 5.0；用 asof 取「≤t-5s 的最近一条」时记录真实跨度 |
| `lookback_slack_s` | float32 | `lookback_s - 5.0` | 抖动诊断，用于过滤劣质行 |
| `n_obs_5s` | int16 | `[t-5s, t]` 内该 token 的观测点数 | 实测 p25=3 / p50=5；`≥2` 才可用（33% 的组存在 1–4s 缺口） |
| `grid_gap_max_s` | float32 | 该组内最大相邻间隔 | 数据质量标记（实测 max 232s） |

### 1.3 基础盘口（触发时刻，两侧都存，`up_`/`down_` 前缀）

| 列名 | 类型 | 定义 |
|---|---|---|
| `up_best_bid`, `up_best_ask` | float32 | Up token 买一/卖一（`best_bid` 即 Up 的隐含概率） |
| `up_mid` | float32 | `(best_bid + best_ask) / 2`；单侧空簿时为 NaN |
| `up_spread` | float32 | `best_ask - best_bid`；单侧空簿 NaN；实测存在负值（`crossed`，全表 5,446 行） |
| `up_bid_depth`, `up_ask_depth` | float32 | `Σ bid_sizes` / `Σ ask_sizes`（shares）。实测中位 5,839 / 5,847 |
| `up_n_bid`, `up_n_ask` | int16 | 档位数（实测中位 35、p90 92、max 128） |
| `up_imbalance` | float32 | `(bid_depth - ask_depth) / (bid_depth + ask_depth)`，∈[-1,1] |
| `down_best_bid`, `down_best_ask`, `down_mid`, `down_spread`, `down_bid_depth`, `down_ask_depth`, `down_n_bid`, `down_n_ask`, `down_imbalance` | 同上 | Down token 镜像 |
| `one_sided` | bool | 任一侧空簿（实测 16.9% 的行如此） |
| `crossed` | bool | 主源原始列（买价 ≥ 卖价） |

> 只存 `up_*`/`down_*` 原始量，再派生 `sig_*`（= `signal_direction` 那一侧）与 `opp_*`（另一侧）两个别名，避免下游每次自己算。

### 1.4 特征工程原材料（触发时刻可算、只用 t 及之前的数据）

**A 组 · 变化率（核心）**

| 列名 | 计算 | 实测分布（窗口内） |
|---|---|---|
| `sig_dlogit_5s` | `logit(mid_t) − logit(mid_{t−5})`，`logit(p)=ln(p/(1−p))` | p50=0.16 / p90=0.59 / p99=1.44（取绝对值） |
| `sig_dmid_5s` | `mid_t − mid_{t−5}`（概率点） | p50=0.030 / p90=0.110 / p99=0.265 |
| `sig_dlogit_10s`, `sig_dmid_10s` | 同上，回看 10s | p90=0.81 / 0.150 |
| `sig_dlogit_30s` | 同上，回看 30s | 仅作背景，不参与触发 |
| `sig_dlogit_per_s` | `sig_dlogit_5s / 5` | 变化速度，用于区分「一步跳」与「磨下去」 |
| `sig_mid_lag5` | `mid_{t−5}` | 起始赔率水平（供剔除低位伪信号） |
| `up_down_gap` | `up_mid + down_mid − 1` | 互补性偏离；>0 说明两侧都存在买价偏置（错价/摩擦指示） |

**B 组 · 价差**

| 列名 | 计算 | 实测 |
|---|---|---|
| `sig_spread` | = `sig_best_ask − sig_best_bid` | BTC p90=0.01；全币种 p90=0.12 |
| `sig_dspread_5s` | `spread_t − spread_{t−5}` | 价差扩张速度 |
| `sig_base_spread_300s` | 滚动 300s 中位（**只用 ≤t 的数据**） | 基线 |
| `sig_spread_ratio` | `sig_spread / sig_base_spread_300s` | BTC p90=1.00（几乎不放大）；hype p95=5.0 |

**C 组 · 深度与真空**

| 列名 | 计算 | 实测（BTC） |
|---|---|---|
| `sig_ask_depth`, `sig_bid_depth` | Σ 各档 size | 27,704 / — |
| `sig_base_ask_depth_300s`, `sig_base_bid_depth_300s` | 滚动 300s 中位 | 基线 |
| `sig_ask_depth_ratio` | `sig_ask_depth / sig_base_ask_depth_300s` | p10=0.237 |
| `sig_bid_depth_ratio` | 同上，买侧 | — |
| `sig_ask_depth_ret_5s` | `ask_depth_t / ask_depth_{t−5} − 1` | 撤单速度（关键：真空常由撤单造成） |
| `sig_bid_depth_ret_5s` | 同上，买侧 | 砸盘消耗速度 |
| `sig_n_ask_delta_5s` | `n_ask_t − n_ask_{t−5}` | 档位消失速度（比总量更抗大单干扰） |
| `opp_ask_depth_ratio`, `opp_bid_depth_ratio` | 反向那一侧的镜像 | 用于「反向簿真空」口径变体 |

**D 组 · 失衡**

| 列名 | 计算 |
|---|---|
| `sig_imbalance` | `(bid_depth − ask_depth)/(bid_depth + ask_depth)` |
| `sig_dimbalance_5s` | `imbalance_t − imbalance_{t−5}` |
| `opp_imbalance` | 反向一侧的失衡 |

### 1.5 标签（T2 独立表 `cand_label`，事后 join）

| 列名 | 类型 | 定义 | 来源 |
|---|---|---|---|
| `snapshot_id` | str | 主键（FK → T1） | — |
| `label_winner` | str | `Up` / `Down` | 主源 `winner` 归一化 |
| `label_sig_won` | bool | `signal_direction` 这一侧最终是否结算获胜 | 主源 `is_winning_outcome` |
| `label_mid_t` | float32 | 触发时刻 mid（冗余核对） | T1 |
| `label_mid_plus_60s` | float32 | `t+60s` 处 mid（缺失为 null） | 重放 |
| `label_mfe_60s` | float32 | `max(mid_{t+1..t+60}) − mid_t`（最大有利偏移） | 重放 |
| `label_mae_60s` | float32 | `mid_t − min(mid_{t+1..t+60})`（最大不利偏移） | 重放 |
| `label_reversed_60s` | bool | `label_mfe_60s ≥ θ_rev`（初版 θ_rev=0.05） | 派生 |
| `label_seconds_to_reverse` | int16/null | 首次达到 θ_rev 的秒数；未达到为 null | 派生 |
| `label_final_mid` | float32 | 到期前最后一个有效 mid | 重放 |
| `label_status` | str | `settled` / `no_data` | 质量 |
| `label_rule_version`, `label_generated_at` | str | 可追溯 | — |

> ⚠️ 两个标签口径并存是**故意**的：`label_sig_won` 是结算口径（慢、绝对），`label_reversed_60s` 是短期修正口径（快、相对）。下游用哪个由策略层决定，数据层不做选择——这正是「负样本自然区分」的落点。

---

## 2. 任务二：初版数学表达

### 2.1 基础量

```
mid_t      = (best_bid_t + best_ask_t) / 2
logit(p)   = ln(p / (1 - p)),   p clipped to [1e-6, 1-1e-6]
dlogit_Δ_t = logit(mid_t) - logit(mid_{t-Δ})
dmid_Δ_t   = mid_t - mid_{t-Δ}
base_X_t   = rolling_median(X, window="300s", min_periods=30)   # 仅含 ≤ t 的观测
ratio_X_t  = X_t / base_X_t
```

### 2.2 流动性真空（作用在 `signal_direction` 那一侧）

```
V1 价差型:  sig_spread_ratio_t >= K_spread[coin]       且 sig_spread_t >= 3 ticks
V2 深度型:  sig_ask_depth_ratio_t <= K_depth[coin]
V3 档位型:  sig_n_ask_t <= 2
V4 空簿型:  sig_n_ask_t == 0 或 sig_n_bid_t == 0        # 记录 one_sided，单独标记

vacuum_t = (V1 或 V2 或 V3 或 V4)
```

`K_depth[coin]` 取该币种 `ask_depth_ratio` 的 **p10**；实测校准值：

| coin | K_depth (p10) | K_spread (p90) | spread 绝对 p90 |
|---|---|---|---|
| btc | 0.25 | 1.0（≈不放大） | 0.01 |
| eth | 0.09 | 2.0 | 0.02 |
| sol | 0.13 | 2.5 | 0.06 |
| bnb | 0.09 | 2.0 | 0.11 |
| xrp | 0.05 | 2.0 | 0.11 |
| doge | 0.08 | 2.1 | 0.14 |
| hype | 0.10 | 3.0 | 0.15 |
| zec | 0.14 | 1.4 | 0.98 |

> BTC 的 `spread_ratio` p90 只有 1.0（报价被 0.01 tick 钉死）→ **对 BTC，价差型真空基本失效，只有 V2/V3/V4 有效**。这是必须按币种分表/分阈值的直接原因。

### 2.3 极端赔率变化

```
E1 几率型:  sig_dlogit_5s_t <= -K_logit          # 赔率下跌（odds ratio 1/e^K）
E2 点位型:  |sig_dmid_5s_t| >= K_pts            # 至少 K 个概率点
extreme_t = E1 且 E2
```

两条必须同时满足：只卡 E1 会把「mid 0.02→0.01」这种无意义跳变算进来（相对变化 50%），只卡 E2 会把中位附近的普通波动算进来。实测 `|dmid_5s|` 在窗口内 p90=0.110，`dlogit_5s` 的 p99=1.44。

### 2.4 触发条件与档位

```
candidate(market, t, d) =
      60 <= seconds_to_close_t <= 240
  AND 0.05 <= mid_t <= 0.95  且  0.05 <= mid_{t-5} <= 0.95     # 剔除已定局与死盘
  AND n_obs_5s >= 2                                            # 剔除时间断层
  AND extreme_t  AND vacuum_t
```

| 档位 | E1 `K_logit` | E2 `K_pts` | V 阈值 | 实测产出（3.48 天全币种 / BTC） |
|---|---|---|---|---|
| **L 宽松（默认）** | 0.7 | 0.08 | `K_depth=p10`，`K_spread=3` | 229 事件 / 148 市场；**BTC 10 事件 / 8 市场** |
| M 默认 | 1.0 | 0.10 | `p10`，`4` | 54 事件 / 46 市场；**BTC 0** |
| S 严格 | 1.5 | 0.15 | `p05`，`6` | 6 事件 / 5 市场；**BTC 0** |

> **必须提前告知的样本量事实**：主源 3.48 天里，BTC 在 L 档只有 **10 个候选事件（8 个市场）**，折合 3 事件/天。这对训模型远远不够，但对"验证 schema 与采集器"够用。要把 BTC 样本做到千级，只有三条路：① 扩大主源时间跨度（Zenodo 只有这一版）；② 重新启用 A2（heaouwtj/obadiaha：387 个 BTC 市场/天 × 2026-01→03）③ 上 C（marketlens 付费，同一批数据的增量）。**这是我在写代码前需要你拍板的唯一实质问题。**

---

## 3. 任务三：采集器骨架（伪代码，实现留待确认后）

```
INPUT   raw/zenodo/22084977/updown_5m.parquet
OUTPUT  derived/cand_feature_snapshot/coin=<coin>/part-*.parquet     (T1，不含标签)
        derived/_manifest/{run}.json                                  (规则版本、行数、参数)

STEP 0  常量与白名单
        REQUIRED = [market_slug, coin, token_id, outcome, captured_at, seconds_to_close,
                    best_bid, best_ask, bid_prices, bid_sizes, ask_prices, ask_sizes, crossed]
        FORBIDDEN_IN_T1 = [winner, is_winning_outcome]        # 硬断言
        加载后：assert REQUIRED ⊆ columns；assert FORBIDDEN ∩ OUTPUT_COLS == ∅

STEP 1  预处理（不排序全表，先分组）
        df["n_bid"] = len(bid_prices); df["n_ask"] = len(ask_prices)
        df["bid_depth"] = sum(bid_sizes); df["ask_depth"] = sum(ask_sizes)
        df["spread"] = best_ask - best_bid;  df["mid"] = (best_bid + best_ask) / 2
        df["imbalance"] = (bid_depth - ask_depth) / (bid_depth + ask_depth)
        groups = df.groupby(["market_slug", "token_id"], sort=False)   # ← 断层只在本组内处理

STEP 2  组内：秒栅格 + 时间平移特征（for each group）
        g   = group.reset_index(drop=True)                 # ← 必须先 reset，否则对齐错位
        idx = DatetimeIndex(g.captured_at)                 # 已按时间升序
        grid = date_range(idx.min(), idx.max(), freq="1s")
        mid, ad, bd, sp = [series.reindex(grid) for each]
        logit = log(mid/(1-mid))  (clip 1e-6)
        feat = {
          dlogit_5s : (logit - logit.shift(5)).reindex(idx),
          dmid_5s   : (mid   - mid.shift(5)).reindex(idx),
          mid_lag5  : mid.shift(5).reindex(idx),
          base_spread      : sp.rolling("300s", min_periods=30).median(),   # 只用 ≤t
          base_ask_depth   : ad.rolling("300s", min_periods=30).median(),
          n_obs_5s         : mid.rolling("5s", min_periods=1).count(),
          grid_gap_max_s   : idx.to_series().diff().dt.total_seconds().max(),
        }
        # 缺 t-5s 观测 → 特征为 NaN → 该行直接出局（不做 ffill，禁止伪造）
        ratio_ask_depth = ad / base_ask_depth
        ratio_spread    = sp / base_spread

STEP 3  宽表化：把同一 (market, t) 的 Up / Down 两行合成一行
        wide = pivot(index=(market_slug, captured_at), columns=outcome)  # up_*/down_* 前缀
        每行派生 sig_*/opp_* 两个方向的视图（同一份原始量的两个别名，不重复计算）

STEP 4  逐 (market, t) 对两个方向分别判定（方向 = 该侧 dlogit_5s < 0 的一侧）
        for d in (Up, Down):
            if not (60 <= stc <= 240): continue
            if not (0.05 <= mid_d_t <= 0.95 and 0.05 <= mid_d_lag5 <= 0.95): continue
            if n_obs_5s < 2: continue
            if not (dlogit_5s_d <= -K_logit and abs(dmid_5s_d) >= K_pts): continue
            vac = (ratio_ask_depth_d <= K_depth[coin]) or (n_ask_d <= 2) \
                  or (n_ask_d == 0) or (n_bid_d == 0) \
                  or (ratio_spread_d >= K_spread[coin] and spread_d >= 3*tick)
            if not vac: continue
            emit row(snapshot_id = f"{market}|{trigger_ms}|{d}", ...特征...)

STEP 5  冷却与去重（同市场同方向 60s 内只留首条）
        sort by (market_slug, signal_direction, trigger_ms)
        keep = gap_to_previous >= 60s or first

STEP 6  写出与自检
        assert no column startswith "label_"
        assert snapshot_id.is_unique
        write parquet (partition by coin) + manifest{rule_version, tier, n_rows, n_markets,
                                                    thresholds, source_sha256}
        print 诊断：行数 / 市场数 / 逐币分布 / 每列 NaN 率 / stc 与 spread 中位

STEP 7  （独立进程、独立脚本，本次不写）labeler
        read T1 + raw → 逐 snapshot_id 重放 t..t+60s 与结算 → 写 T2
        labeler 唯一允许读 winner/is_winning_outcome 的地方
```

**为什么标签必须后置**：主源的 `winner`/`is_winning_outcome` 是整市场的最终结果，任何在 T1 阶段的 join 都会让"候选筛选"隐含地知道未来（例如先看结果再挑窗口）；分表 + 独立进程是最省事的物理隔离。

---

## 4. 需要你确认的 4 点

1. **`signal_direction` 口径**：我定义为「`[t-5s,t]` 内 mid 下跌的一方」，即赔率被砸下去、预期反弹的一侧，真空也按这一侧度量。如果你要的是「押注相反的那一边」，说一声，我改成 `opp_*` 口径即可（原始量两类都存了，改口径不用重新采集）。
2. **档位默认值**：建议先用 **L 档**（BTC 10 事件）跑通采集器与 schema 校验，M/S 档留作后续敏感性；不要一开始就用 M（BTC 会 0 条）。
3. **BTC 样本量**：3.48 天只有 10 个事件。是否重新启用 A2（heaouwtj/obadiaha，387 个 BTC 市场/天）作为 BTC 专用扩样？这是唯一会影响后续工作量的决定。
4. **标签口径**：`label_sig_won`（结算）与 `label_reversed_60s`（60s 内反向修正 ≥5 点）并存，下游二选一——确认 θ_rev=0.05 与 60s 窗口是否合理。

确认后我再写 `collector.py` 与 `labeler.py` 的落盘实现。
