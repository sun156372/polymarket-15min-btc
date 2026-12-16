# 影子交易监听（Shadow Trading）

用真实 WebSocket + REST 行情驱动已训练的模型，**不发任何真实订单**，只记录「如果下单会发生什么」。
目标：拿到回测里无法得到的三个数——**真实成交率、真实延迟下的滑点、扣真实手续费后的净收益**。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 常量、日志、模型加载（与训练一致的特征名注释） |
| `model_btc5m.txt` | LightGBM 纯文本模型（优先加载；不依赖 sklearn/pandas 版本） |
| `model_btc5m.joblib` | 同一模型的 joblib 备份（仅回退用） |
| `store.py` | SQLite 落库（WAL），表 `markets / signals / executions / outcomes / events` |
| `live.py` | Gamma 发现、盘口簿、秒级 Tape、实时特征（与 `tape_ml.panel()` 同口径） |
| `daemon.py` | 守护主程序：WSS + REST + 引擎三个协程 |
| `train_export.py` | 从 `tape_btc5m_feat.parquet` 训练并导出 `model_btc5m.joblib` |
| `report_shadow.py` | 跑完一段时间后生成汇总报告 |
| `smoke_exec.py` | 模拟执行链路的确定性自测（不连网） |
| `diag_live.py` | 连实时行情打印特征/概率，用来确认数据管线正常 |

## 运行

### Linux 云服务器（systemd，推荐）

```bash
sudo bash deploy/install.sh          # 目录自动识别，仓库放在哪都行
systemctl status polymarket-shadow   # 看是否常驻
journalctl -u polymarket-shadow -f   # 实时日志
```

**一启动就退出（退出码 1）时先跑：**

```bash
./venv/bin/python daemon.py --check
```

它会逐项打印：Python 版本、依赖（numpy/lightgbm/websockets）、模型能否加载、
日志目录/数据库是否可写、Gamma/Binance/DataAPI 三个网络端点是否可达。
哪一项失败就修哪一项——不用猜。

常见原因：① `deploy/install.sh` 装到了错误目录（旧版写死 `/opt/pm/data_source_probe/shadow`，现已改为自动识别）；
② 服务器 uv/venv 里的 lightgbm 反序列化失败（现在改用纯文本模型，不再依赖 sklearn/pandas）；
③ 日志目录不可写（现在会自动回退到当前目录 `logs/`，并在 stderr 打印原因）。

### Windows / 本地

```powershell
# 1) 前台试跑 5 分钟，看日志里 P 值和信号
& "<python>" daemon.py --minutes 5

# 2) 长期挂机（3–5 天）：后台隐藏窗口，日志写 logs/shadow.log
powershell -ExecutionPolicy Bypass -File start_shadow.ps1

# 3) 随时看进度
Get-Content ..\..\logs\shadow.log -Tail 30 -Encoding utf8
& "<python>" report_shadow.py

# 4) 停止
powershell -ExecutionPolicy Bypass -File stop_shadow.ps1
```

> 进程被重启后自动接着跑（不设 `--minutes` 即常驻，直到手动停）。Windows 休眠会中断 WS，
> 建议用「任务计划程序」以「登录时」触发；重连逻辑已经在 `ws_loop/trades_loop` 里。

## 四个核心指标怎么读

| 你的问题 | 看哪张表/哪列 |
|---|---|
| 模型期望买入价 | `signals.expect_px`（信号时刻 best_ask）、`signals.px`（参考价）、`signals.features`（全特征 JSON） |
| 真实下单延迟 | `executions.latency_ms` = 从「整秒边界」到「决策发出」的管道耗时；`book_age_ms` = 盘口陈旧度。两者差得大说明行情安静 |
| 延迟后还能不能 1 tick 内成交 | `executions.fill_ok`（1=成交，0=2 秒内未吃到）、`slippage` = 成交价 − 期望价、`filled_size` |
| 持有 60 秒卖出扣费后净赚 | `outcomes.gross / fee / net`，另有 `mfe / mae`（期间最好/最坏价）、`hold_s` |

## 手动检查数据库

```sql
SELECT COUNT(*) FROM signals;                                   -- 信号数
SELECT fill_ok, COUNT(*), AVG(latency_ms), AVG(slippage) FROM executions GROUP BY fill_ok;
SELECT COUNT(*), AVG(gross), AVG(fee), AVG(net), SUM(net) FROM outcomes;
SELECT outcome, COUNT(*), AVG(p) FROM signals GROUP BY outcome;  -- 方向分布
```

## 已知口径与限制

1. **成交判定是保守近似**：信号后 2 秒内，若 `best_ask ≤ 期望价 + 1 tick` 且当时 `ask_size ≥ qty`，
   记为「能成交」并按当时 ask 记成本；否则记 `missed_2s`。这**不含排队位置**，真实排队会更差，
   所以真实成交率大概介于「全部成交」和这里的数字之间，偏差方向对你有利（悲观）。
2. **手续费按 taker 双边估**：`2 × 0.07 × entry × (1 − entry)`。若你实际用 maker 挂单，费用更低。
3. **`maker_5` 是 maker/taker 成交额之比**，由 REST 逐笔的 `side` 推断（`side=BUY` 视为 taker 买）。
   数据源没有单独的 maker 标记，这个近似与训练口径一致。
4. **成交 tape 来自 REST 轮询（2 秒一次、每次 200 条）**，高频时段可能漏单；`last_trade_price`
   WS 通道消息量太小（实测 22 秒 3 条），不能作为主来源。
5. **信号稀疏是正常的**：阈值 P95=0.733，训练集里只有 5% 的秒数能过；安静窗口可能几十分钟没有信号。
   日志每 30 秒会报一次「最大 P / 过阈值数 / 过边际数 / 过深度数」，用来看门槛卡在哪一环。
6. **样本自相关**：同一市场连续多秒可能重复触发，脚本对同一 token 有 60 秒冷却，但统计时仍建议
   按市场聚合，不要把每一笔当独立样本。

## 云服务器 24/7 部署（Linux）

实测资源：**内存 ~160 MB、CPU ~3%（1 vCPU 够用）**，模型文件 465 KB。1 核 1 GB 的 VPS 足够。

```bash
# 把仓库传到 /opt/pm，然后：
sudo bash /opt/pm/data_source_probe/shadow/deploy/install.sh
journalctl -u polymarket-shadow -f
```

`deploy/` 里包含：`requirements.txt`（版本与训练环境一致，必须锁死）、`polymarket-shadow.service`
（`Restart=always`）、`pm-watchdog.{sh,service,timer}`（日志 5 分钟不更新就重启）、`install.sh`。

### 选机与网络（最容易翻车的一步）

- **不要用中国大陆机房**。实测本机：百度 0.1s / 必应 0.8s，而 HuggingFace、Binance、Polymarket
  **全部 10 秒超时** —— 大陆网络到 Polymarket 是不通的，守护进程只能空转重连。
- 选**新加坡 / 东京 / 法兰克福**这类节点，部署后先跑两个检查：

```bash
curl -s -o /dev/null -w "gamma %{time_total}s\n" "https://gamma-api.polymarket.com/markets?limit=1"
curl -s -o /dev/null -w "data-api %{time_total}s\n" "https://data-api.polymarket.com/v2/trades?condition=0x0&limit=1"
curl -s https://polymarket.com/api/geoblock          # 看是否被地理限制
```

- RTT 建议 < 100ms；本项目按秒决策、持有 60 秒，不需要 HFT 级机房，但**延迟会直接决定 `fill_ok`**。

### 运行期注意

1. **时钟必须准**：全部用 epoch 秒和 5 分钟边界，`timedatectl set-ntp true` 后确认 `timedatectl` 里 NTP 已同步。
2. **模型版本锁死**：`lightgbm==4.7.0 / scikit-learn==1.10.0 / joblib==1.6.0`，版本漂了 joblib 反序列化会告警甚至预测偏移。
3. **断网不是崩溃**：`ws_loop` 每 ~17 秒重连一次，`trades_loop` 超时后继续重试，进程不会退出（实测日志里连续 10+ 次 handshake timeout 仍存活）。
4. **日志已轮转**：10 MB × 5；数据库建议每天备份一次：
   `sqlite3 shadow.db "PRAGMA wal_checkpoint(TRUNCATE)" && cp shadow.db shadow.db.$(date +%F)`。
5. **阈值会漂**：0.733 是训练集 P 的 95 分位。跑几天后看日志里的「最大 P」，若长期低于阈值就下调或改自适应分位；
   训练数据只有 19 天，建议每 2–4 周重训一次。
6. **重启要有预热**：进程启动后约 60 秒才能算出 `ret_60 / dpx_30`，这段 `特征可用 0 次` 是正常的。

## 策略 B：momentum_lag（与主模型 A/B 并行）

| 文件 | 作用 |
|---|---|
| `refs.py` | BTC 1 秒参考价（`data-api.binance.vision`，只取已收盘的秒，保证因果） |
| `strategy_lag.py` | 规则：BTC 60 秒涨 ≥0.1% + Up 中间价 0.60~0.70 + 近 10 秒未跟跌 → 吃 ask 买入，60 秒后吃 bid 卖出 |
| `replay_lag.py` | 用 250ms 历史 L2 回放，走**同一套** `LagStrategy`+`Store` 代码路径 |
| `selftest_lag.py` | 离线自测：1 个正例 + 4 个负例（参考价没涨 / 超区间 / 低于区间 / 10 秒内跌 5 分） |

参数都在 `common.py`：`LAG_PX_LO/HI`、`LAG_REF_RET_MIN`、`LAG_LOOKBACK_S`、`LAG_MID_NO_DROP`、`LAG_ENTRY_SFO_MIN/MAX`。

- 两种策略写同一张 `signals` 表，用 `strategy` 列区分（`model` / `momentum_lag`），`store.by_strategy()` 直接出对照。
- 策略 B 是 **taker**：信号这一秒直接吃 ask（实测 250/500/1000ms 延迟的中位滑点是 0），只要求最优档挂单 ≥ 下单股数。
- 主模型的开仓窗口已按 `ENTRY_SFO_MAX=180` 修正；成交/结算提到入场判断之前，避免 180 秒后开出或持有的仓位永远等不到结算。

## 运行前必查

| 依赖 | 本机实测 | 说明 |
|---|---|---|
| Polymarket（gamma / clob / data-api） | **全部 20 秒超时** | 影子盘必须在能访问 Polymarket 的机器上跑（云服务器 / 代理） |
| Binance `data-api.binance.vision` | 通（~0.7s） | 策略 B 的参考价来源 |

## 上线

```bash
python daemon.py            # 常驻，两种策略并行，写 shadow/shadow.db
python report_shadow.py     # 跑几小时后看 A/B 汇总
python replay_lag.py --days 3   # 不联网验证链路（用 250ms 历史数据）
python selftest_lag.py         # 改代码后先跑这个
```
