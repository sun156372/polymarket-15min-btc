# Polymarket BTC 5 分钟涨跌 · 影子盘

用公开行情数据做 **paper trading（模拟成交 + 模拟结算）** 的影子测试系统，回答一个问题：5 分钟二元合约上，有没有比手续费更值钱的可捕获位移。

- 只读公开接口（Gamma / CLOB WebSocket / Data API / Binance），**不需要 Polymarket API key，不连接私钥，不下任何真实订单**。
- 所有信号、模拟成交、结算写入本地 SQLite，方便事后对账。
- 当前结论（历史回测）：**没有稳定为正的策略**。这套系统的用途是继续收集真实盘口的成交样本。

---

## P0 遥测口径（schema v2，先读这一节）

本版（P0）只修遥测、落库与行情处理器：**不改入场过滤、仓位、持有 60 秒或结算规则；不新增特征、不写实盘下单代码。**

`Store` 打开数据库时自动迁移旧库（`PRAGMA user_version` 升到 3），**只迁移一次**：

- 迁移前用 SQLite 在线备份 API 生成同目录只读逻辑快照 `*.pre_p0_YYYYmmdd_HHMMSS.bak`（含 WAL 中已提交的数据），然后才迁移；
  再次打开不会重复备份，也不会改动已有数据。全新库 / 零字节库直接建 v2，不产生备份。
- **不要删除 `shadow.db-wal` / `-shm`**；停服请用正常停止命令（或 `systemctl stop`）。
- 旧库只回填能确定的数据：旧整秒时间戳 ×1000 → `ts_ms`；旧信号缺 `strategy` 时记为 `model`；
  旧 `outcomes` 的 `settlement_px=exit_bid`、`exit_reason=exit_kind`、`won=(net>0)` 由旧列回填。
  旧行没有真实模型版本/配置哈希，**不臆造**；`fee_entry/fee_exit` 不从合并手续费硬拆（保持 `NULL`）；旧成交无法还原 `position_path`。

新增 / 变更字段：

| 表 | 字段 | 口径 |
|---|---|---|
| `signals` | `ts_ms, model_version, config_hash` | 墙钟毫秒；模型版本取元数据；配置哈希是有效策略参数的规范化 SHA-256 |
| `executions` | `signal_ts_ms, submit_ts_ms, fill_ts_ms, latency_ms, fill_latency_ms, latency_source` | 毫秒时间；`latency_ms` = tick 起点→发单前、`fill_latency_ms` = 发单→成交/超时，均由 `time.monotonic_ns()` 实测；旧秒级 `ts/fill_ts` 保留 |
| `outcomes` | `entry_ts_ms, exit_ts_ms, fee_entry, fee_exit, won, settlement_px, exit_reason, model_version, config_hash` | 逐腿费；`won = (net > 0)`（该笔影子是否盈利）；`settlement_px = exit_bid`（影子平仓价，**不是链上结算结果**）；`exit_reason` ∈ `timeout` / `timeout_no_bid` / `window_end` / `window_end_no_bid` |
| `position_path` | `signal_id, ts_ms, bid, ask, p_model, px, sfo` | 每个 tick 的持仓路径；`px` 为双边中间价或单边回退，无盘口为 NULL；规则 B 的 `p_model` 为 NULL；同一 `(signal_id, ts_ms)` 幂等 |

逐腿手续费：`fee_entry = 0.07 × entry × (1 − entry)`，`fee_exit = 0.07 × exit × (1 − exit)`，`fee = fee_entry + fee_exit`，`net = (exit − entry) − fee`。

### schema v3：P0 数据正确性修复

- **持仓按 `signal_id` 存**，同一 token 不再相互覆盖（消除 #96/#105 类"已成交但无结算"的孤儿单）。`daemon.py` 启动时会列出历史孤儿单并写 `events`；`report_shadow.py` 的「孤儿成交」节也不会伪造结算。
- **同 token 冲突明确拒绝**：已有持仓/待成交时不再为同一 token 开新仓；撮合中若同 token 已有持仓，该 pending 记为 `cancelled_duplicate_token`（不覆盖、不丢单）。
- **事务对账**：写信号+pending、写成交/取消+路径、写结算+清仓，各自在一个 SQLite 事务里（`BEGIN IMMEDIATE`，异常回滚）。
- **原始深度分离**：`executions` 新增 `ask_size_at_fill / bid_size_at_signal / bid_size_at_fill`；下单时的深度只写 `*_at_signal`，成交/超时只写 `*_at_fill`，互不覆盖。
- **陈旧盘口禁止撮合**：`SHADOW_BOOK_MAX_AGE_MS`（默认 3000ms）。过期的盘口不成交、不结算（回退 `entry − 0.01` 并记 `*_no_bid`）、也不开新仓。
- **无 ask 不再悬挂**：pending 到 2 秒 deadline 强制结束（`missed_2s_no_ask`；陈旧为 `missed_2s_stale`）。
- **主模型新开仓默认暂停**：需显式 `SHADOW_MODEL_ENTRY_ENABLED=1` 才开。暂停时只运行 `momentum_lag`、已有持仓结算与数据采集；`model_meta.json`/模型缺失时 `--check` 也不阻塞。
- **报告不再用 `COALESCE` 把 NULL 混入均值**：`report_shadow.py` 逐项打印 NULL 计数、孤儿成交、`won` 非空胜率；均值只用非空值（旧库无 `won` 列时显示 `—`）。
- 新增 `smoke_exec.py`：离线模拟成交/结算冒烟测试。

主模型 MFE/MAE 以实际 `entry` 为基准：`bid_best/bid_worst` 初值为 `None`，未见有效 bid 时回退 `entry`，
因此 `mfe = max(0, high − entry)`、`mae = min(0, low − entry)`，不再把 0/1 哨兵算成 ±1。

### P0 自检（改代码 / 部署前先跑）

需要一个带 `numpy` 的 Python（venv 或系统环境均可）。自检只写临时目录，**源库不动**；仓库不带 `shadow.db`，
脚本会在临时目录现造一个 schema v1 夹具验证迁移；机器上若正好有真实旧库，也会一并跑。

```bash
./venv/bin/python shadow/selftest_p0.py   # 全新库 / 旧库迁移 / 活跃 WAL 备份 / 幂等 / 逐腿费 / MFE MAE / 路径 / 单调延迟 / WS 桩
./venv/bin/python shadow/selftest_lag.py  # 策略 B 正例 + 4 个负例
./venv/bin/python shadow/smoke_exec.py    # 模拟成交 + 60 秒结算冒烟
```

通过时 `selftest_p0.py` 打印 `[A]`–`[F]` 全 PASS、退出码 0；`selftest_lag.py` 打印信号/成交/结算 PASS 与 4 个负例 PASS。

---

## 目录结构

```
polymarket-btc5m/
├── README.md
├── requirements.txt          运行期依赖（锁定版本）
├── requirements-train.txt    仅重训模型时需要的额外依赖
├── .gitignore
├── .gitattributes            统一 LF（模型文本、shell 脚本）
└── shadow/
    ├── common.py             配置、日志、文本模型加载与校验、时间/费用工具
    ├── live.py               Gamma 发现市场、CLOB WebSocket 盘口、特征计算
    ├── refs.py               BTC 1 秒参考价（只取已收盘的秒，因果对齐）
    ├── store.py              SQLite：schema v2、自动迁移 + 只读备份
    ├── strategy_lag.py       策略 B：momentum_lag
    ├── daemon.py             主循环（主模型 + 策略 B 并行）
    ├── report_shadow.py      A/B 对照报告
    ├── selftest_p0.py        P0 遥测离线验收（迁移/WAL/逐腿费/路径/延迟/WS）
    ├── selftest_lag.py       离线自测（不联网）
    ├── smoke_exec.py         离线成交/结算冒烟
    ├── train_export.py       重训并导出纯文本模型
    ├── model_btc5m.txt       已训练模型（LightGBM 纯文本，24 特征，300 棵树）
    ├── model_meta.json       特征顺序、阈值、训练口径、模型版本与 sha256
    └── deploy/
        ├── install.sh                   一键部署（venv + systemd + 看门狗 + 自检）
        ├── polymarket-shadow.service    systemd 服务模板
        ├── pm-watchdog.sh               日志 5 分钟没更新就重启
        ├── pm-watchdog.service
        └── pm-watchdog.timer
```

---

## 快速开始（本地）

需要 Python **3.12+**（依赖里 `numpy==2.5.5` 要求 3.12 及以上）。

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt

./venv/bin/python shadow/selftest_p0.py       # ① P0 遥测离线验收，不联网
./venv/bin/python shadow/selftest_lag.py      # ② 策略 B 离线自测，不联网
./venv/bin/python shadow/smoke_exec.py        # ②b 成交/结算冒烟
./venv/bin/python shadow/daemon.py --check    # ③ 自检：依赖 / 模型 / 目录 / 网络端点
./venv/bin/python shadow/daemon.py --minutes 60   # ④ 跑 1 小时；不带 --minutes 就是常驻
./venv/bin/python shadow/report_shadow.py     # ⑤ 看信号 / 成交 / 结算统计
```

Windows 把 `./venv/bin/python` 换成 `venv\Scripts\python.exe` 即可。

---

## 部署到云服务器（Ubuntu/Debian）

仓库目录里 `polymarket-btc5m/` 是实际要部署的目录（`shadow/`、`requirements.txt` 都在它下面）：

```bash
git clone <你的仓库地址> /opt/polymarket-btc5m
cd /opt/polymarket-btc5m/polymarket-btc5m
sudo bash shadow/deploy/install.sh
```

`install.sh` 会：创建 venv → 安装 `requirements.txt` → 装 systemd 服务和看门狗 → 先跑一遍 `daemon.py --check` → 通过后启动服务。脚本会自动识别仓库路径（放在任意目录都行），也支持 `PY_BIN=python3.12` 覆盖解释器。

手动分步：

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python shadow/selftest_p0.py
./venv/bin/python shadow/selftest_lag.py
./venv/bin/python shadow/daemon.py --check
./venv/bin/python shadow/daemon.py          # 前台常驻
```

常用运维命令：

```bash
journalctl -u polymarket-shadow -f          # systemd 日志
tail -f shadow/logs/shadow.log              # 文件日志（10MB × 5 轮转）
tail -f shadow/logs/crash.log               # 未捕获异常（有才出现）
systemctl restart polymarket-shadow         # 改代码后重启
./venv/bin/python shadow/report_shadow.py   # 出报告
sqlite3 shadow/shadow.db "PRAGMA user_version; SELECT name FROM sqlite_master WHERE name='position_path';"
```

需要放通的域名：`gamma-api.polymarket.com`、`ws-subscriptions-clob.polymarket.com`、`data-api.polymarket.com`、`data-api.binance.vision`。

---

## 模型：纯文本，不依赖 pickle

运行期只加载 `shadow/model_btc5m.txt`（LightGBM 文本模型）+ `shadow/model_meta.json`，**不使用 joblib/pickle**，换 Python 小版本或 venv 不会因为反序列化失败而报错。

`common.load_model()` 在加载前会校验：

- 首行是 `tree`、含 `end of trees`（没被截断）
- `max_feature_idx + 1` 等于 `model_meta.json` 里的特征数
- `Tree=` 数量等于 `n_trees`
- 文本 sha256 等于 `model_sha256`（对统一换行、去 BOM 后的文本计算，LF/CRLF 都能通过）
- 加载后再核对 `booster.num_feature()` / `booster.num_trees()`
- 用 `lgb.Booster(model_str=text)` 加载：不经过 C++ 的文件打开，Windows 中文路径也不会失败

校验失败会打印具体原因并以退出码 1 结束（不再静默退出）。

`model_meta.json` 关键字段：`feats`（24 列顺序）、`n_trees`、`model_version`、`model_sha256`、`p_thr_90`、`p_thr_95`（主策略阈值）、`base_rate`、`tick`、`fee_rate`、`trained_at`。

### 重新训练 / 导出

```bash
./venv/bin/pip install -r requirements-train.txt
./venv/bin/python shadow/train_export.py --features /path/to/tape_btc5m_feat.parquet
```

输出覆盖 `shadow/model_btc5m.txt` 与 `shadow/model_meta.json`（含新的 `n_trees` 和 `model_sha256`），并写出 `model_importance.csv`。脚本末尾会用运行期同样的方式重新加载文本模型并比对预测。

### 当前模型口径

- 训练域：BTC 5m、`sfo < 180` 秒、`0.15 < px < 0.85`
- 特征 24 个：价格/动量（`dpx_5/10/30`、`ret_60`）、买卖成交（`vb/vs/imb/n/avg_sz/maxsz/maker/dnotional` 的 5s 与 10s 窗口）、吸收/突破标记（`absorb_*`、`break_*`）
- 入场：`60 ≤ sfo ≤ 180`，模型概率 ≥ `p_thr_95`，且 `P − ask > 0.02`、盘口至少 20 股
- 结算：持有 60 秒后按 best bid 模拟卖出，手续费按两腿分别扣：`0.07×entry×(1−entry) + 0.07×exit×(1−exit)`（v2 起；旧行保留原合并 `fee`）

---

## 两条策略（同库并行，互不影响）

| 策略 | 条件 | 说明 |
|---|---|---|
| `model` | 60≤sfo≤180；P ≥ 阈值；P−ask>0.02 | 主模型 |
| `momentum_lag` | 60≤sfo≤180；Up 中间价 0.60~0.70；BTC 60s 涨≥0.1%；10s 内赔率未跌超 2 分；卖盘≥max(50,20) 股 | 吃 ask 买，60s 后按 bid 卖 |

`--pmin` / `--edge` / `--db` 为调试参数。

---

## 环境变量

| 变量 | 作用 |
|---|---|
| `SHADOW_HOME` | 仓库根目录（默认自动推断） |
| `SHADOW_LIBS` | 额外依赖目录（默认 `<root>/.pylibs`；用 venv 时无需设置） |
| `SHADOW_NO_FILE_LOG=1` | 只输出 stdout，不写文件日志（自测脚本用） |
| `SHADOW_MODEL_ENTRY_ENABLED` | 主模型新开仓开关（默认 0=暂停；设 1 才开仓） |
| `SHADOW_BOOK_MAX_AGE_MS` | 盘口新鲜度上限（默认 3000 毫秒） |

---

## 排查"启动即退出（退出码 1）"

1. 先跑 `./venv/bin/python shadow/daemon.py --check`，它会逐项打印依赖、模型、日志目录、SQLite、四个网络端点的状态。
2. 看 stderr 或 `shadow/logs/crash.log` 的完整 traceback。
3. 常见原因：Python < 3.12、依赖没装进 venv、`shadow/model_btc5m.txt` 或 `model_meta.json` 没上传完整、服务器访问不了 Polymarket/Binance 端点。

---

## 数据与免责声明

- 行情来自 Polymarket 公开 API 与 Binance 公开 K 线，本仓库不包含任何研究数据集（体积大，未入库）。
- 纯研究用途，不是投资建议；所有收益数字都是历史数据上的统计，不构成收益承诺。
- 仓库不含实盘下单、私钥、API 凭证，也没有任何资金相关代码。
