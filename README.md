# Polymarket BTC 5 分钟涨跌 · 研究仓库

用公开数据回答一个问题：**5 分钟二元合约上，存不存在比手续费更值钱的可捕获位移？**

结论是**基本没有**。这个仓库保留了完整的检验过程（9 个阶段、5 个独立数据源）、可复现的研究脚本，以及一套可以 24/7 跑的**影子盘**（paper trading）基础设施——用来在真实行情里继续验证那个唯一还没被否掉的形态。

---

## 结论先行

| # | 证据 | 数据 | 结果 |
|---|---|---|---|
| 1 | 开盘 90 秒方向模型 | Zenodo 1 秒 L2，62 个市场 | 组外 AUC **0.524**（折间 0.37~0.66），学不到东西 |
| 2 | 暴跌后反转 | 成交 tape，56 天 / 2,570 事件 | **动量延续**，60 秒净变化 −3.8pp，不是均值回归 |
| 3 | 挂单（maker）省费 | 同上 | 省 1.7pp 手续费，但被逆向选择吃掉 **2~3pp** |
| 4 | 领先-滞后套利 | Binance 1 秒 vs Polymarket | 领先只有 **0~2 秒**，位移 1.5pp < 手续费 1.75pp |
| 5 | 参考价错配 | 1 秒现货 + 盘口，10 万秒 | 斜率 0.49（赔率只跟一半），但**错配后不回补** |
| 6 | 更高频（250ms L2） | 3 天 / 697 市场 | 毛收益 ≈ 0，往返成本 3~4pp |

**唯一非零的发现**：开盘 60 秒内「BTC 跌 + 赔率没跟上」的形态，在 56 天 1 小时级样本上是 **+2.75pp（n=704，95% CI [1.05, 4.39]）**；但在 3 天 250ms 样本上符号相反。**这正是影子盘要定案的东西**。

> 所有报告在 [`docs/`](docs/)，研究口径与字段定义在 [`docs/SCHEMA.md`](docs/SCHEMA.md)。

---

## 仓库结构

```
polymarket-btc5m/
├── shadow/          影子盘：实时行情 → 策略 → SQLite → 对照报告
│   ├── daemon.py          主循环（主模型 + 策略 B 并行）
│   ├── live.py            Gamma 发现 + CLOB WebSocket 盘口
│   ├── refs.py            BTC 1 秒参考价（只取已收盘的秒，因果对齐）
│   ├── strategy_lag.py    策略 B：动量滞后（momentum_lag）
│   ├── store.py           SQLite 落库（信号/成交/结算）
│   ├── report_shadow.py   A/B 对照报告
│   ├── replay_lag.py      用 250ms 历史 L2 回放（不联网）
│   ├── selftest_lag.py    离线自测（1 正例 + 4 负例）
│   ├── train_export.py    训练并导出模型
│   ├── deploy/            systemd + 看门狗 + 依赖（路径自动识别，不写死 /opt）
│   ├── model_btc5m.txt    已训练模型（LightGBM 纯文本，24 特征）——优先加载，不依赖 sklearn/pandas 版本
│   ├── model_btc5m.joblib 同一模型的 joblib 备份（仅当 txt 缺失时回退）
│   └── model_meta.json    特征顺序、阈值、训练口径
├── research/        全部研究脚本（按阶段命名，可直接复跑）
├── docs/            各阶段结论报告（Markdown）
└── data/            数据占位（真实数据不入库）
```

---

## 快速开始

### 影子盘（Linux 云服务器）

```bash
sudo bash shadow/deploy/install.sh   # 一键：venv + 依赖 + 自检 + systemd + 看门狗（仓库放在任意目录都行）
```

手动分步（不想用 install.sh 时）：

```bash
python3 -m venv venv && ./venv/bin/pip install -r shadow/deploy/requirements.txt
./venv/bin/python shadow/selftest_lag.py    # ① 离线自测，不联网，10 秒出结果
./venv/bin/python shadow/daemon.py --check  # ② 启动前自检：依赖/模型/目录/网络，逐项打印 OK 或失败原因
./venv/bin/python shadow/daemon.py          # ③ 常驻，两种策略并行写 shadow.db
./venv/bin/python shadow/report_shadow.py   # ④ 几小时后出 A/B 对照
```

**`daemon.py --check` 是排查“一启动就退出（退出码 1）”的第一命令**：它把依赖、模型加载、
日志目录可写、数据库、Gamma/Binance/DataAPI 可达性逐条打印出来，不用去翻 journald。
真正运行时如果仍有未捕获异常，会把完整 traceback 打到 stderr 并追加到 `shadow/logs/crash.log`。

### 离线回放（不联网、不下单）

```bash
python shadow/replay_lag.py --start 2026-10-03 --days 3
```

把 250ms 全档 L2 当成实时行情喂进去，走**和线上完全相同的**策略与落库代码，先验证链路再上云。

### 研究脚本

```bash
pip install -r requirements.txt
python research/threshold_study4.py
```

研究脚本默认从 `<repo>/data_source_probe/{a2,zen,ml,cex,newdata}/` 读数据（可用 `PM_DATA` 等环境变量覆盖）。数据结构见 [`docs/SCHEMA.md`](docs/SCHEMA.md)；每个 `REPORT_*.md` 末尾都写了它对应的脚本。

---

## shadow/ 里有什么

| 模块 | 作用 |
|---|---|
| `daemon.py` | 主循环：发现市场 → 订阅盘口 → 特征 → 策略 → 落库 → 到点结算 |
| `live.py` | Gamma 发现 5m 市场、CLOB WebSocket 维护盘口快照 |
| `refs.py` | BTC 1 秒参考价（`data-api.binance.vision`），**不使用未来数据** |
| `strategy_lag.py` | 策略 B：BTC 60 秒涨 ≥0.1% + Up 中间价 0.60~0.70 + 近 10 秒未跌 → 吃 ask 买、60 秒后吃 bid 卖 |
| `store.py` | SQLite：`signals` 表带 `strategy` 列，老库自动迁移 |
| `report_shadow.py` | 按策略分组统计：信号数 / 成交率 / 平均净收益 / 胜率 |
| `smoke_exec.py` | 下单链路冒烟（用隔离测试库，不污染正式库） |

**注意**：`model` 策略与 `momentum_lag` 策略完全独立，共用一张表但互不影响。

---

## 数据来源

| 数据 | 来源 | 说明 |
|---|---|---|
| 1 秒 L2（5m/15m/4h） | Zenodo `updown_*.parquet` | 已结算市场带 `winner`，最适合做标签 |
| 1Hz top-of-book 全币种 | HuggingFace `kachoio/...` | 56 天，BTC 15,682 市场 |
| 250ms 全档 L2 | HuggingFace `tickfoundry/...` | 3 天，697 市场，用于执行验证 |
| 1 秒 K 线 | `data.binance.vision` | 参考价，月包直下 |
| 实时行情 | Polymarket Gamma / CLOB / Data API | 影子盘在线使用 |

> HuggingFace 上 `heaouwtj/polymarket-crypto-5m-15m` 的 `orderbooks` 档位被**截断**（只保留 0.01~0.10 与 0.90~0.99），不可直接用于深度研究——这是本项目踩过的坑之一。

---

## 免责声明

- 纯研究用途，**不是投资建议**。
- 仓库只有 paper trading（模拟成交 + 模拟结算），**不含实盘下单、私钥、API 凭证**，也没有任何资金相关代码。
- 所有收益数字都是历史数据上的统计，不构成任何收益承诺。
