# Polymarket BTC 5 分钟涨跌 · 影子盘

用公开行情数据做 **paper trading（模拟成交 + 模拟结算）** 的影子测试系统，回答一个问题：5 分钟二元合约上，有没有比手续费更值钱的可捕获位移。

- 只读公开接口（Gamma / CLOB WebSocket / Data API / Binance），**不需要 Polymarket API key，不连接私钥，不下任何真实订单**。
- 所有信号、模拟成交、结算写入本地 SQLite，方便事后对账。
- 当前结论（历史回测）：**没有稳定为正的策略**。这套系统的用途是继续收集真实盘口的成交样本。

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
    ├── common.py             配置、日志、文本模型加载与校验
    ├── live.py               Gamma 发现市场、CLOB WebSocket 盘口、特征计算
    ├── refs.py               BTC 1 秒参考价（只取已收盘的秒，因果对齐）
    ├── store.py              SQLite：信号 / 成交 / 结算
    ├── strategy_lag.py       策略 B：momentum_lag
    ├── daemon.py             主循环（主模型 + 策略 B 并行）
    ├── report_shadow.py      A/B 对照报告
    ├── selftest_lag.py       离线自测（不联网）
    ├── train_export.py       重训并导出纯文本模型
    ├── model_btc5m.txt       已训练模型（LightGBM 纯文本，24 特征，300 棵树）
    ├── model_meta.json       特征顺序、阈值、训练口径、模型 sha256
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

./venv/bin/python shadow/selftest_lag.py     # ① 离线自测，不联网
./venv/bin/python shadow/daemon.py --check   # ② 自检：依赖 / 模型 / 目录 / 网络端点
./venv/bin/python shadow/daemon.py --minutes 60   # ③ 跑 1 小时；不带 --minutes 就是常驻
./venv/bin/python shadow/report_shadow.py    # ④ 看信号 / 成交 / 结算统计
```

Windows 把 `./venv/bin/python` 换成 `venv\Scripts\python.exe` 即可。

---

## 部署到云服务器（Ubuntu/Debian）

```bash
git clone <你的仓库地址> /opt/polymarket-btc5m
cd /opt/polymarket-btc5m
sudo bash shadow/deploy/install.sh
```

`install.sh` 会：创建 venv → 安装 `requirements.txt` → 装 systemd 服务和看门狗 → 先跑一遍 `daemon.py --check` → 通过后启动服务。脚本会自动识别仓库路径（放在任意目录都行），也支持 `PY_BIN=python3.12` 覆盖解释器。

手动分步：

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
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

`model_meta.json` 关键字段：`feats`（24 列顺序）、`n_trees`、`model_sha256`、`p_thr_90`、`p_thr_95`（主策略阈值）、`base_rate`、`tick`、`fee_rate`、`trained_at`。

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
- 结算：持有 60 秒后按 best bid 模拟卖出，双边手续费 `2 × 0.07 × entry × (1 − entry)`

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
