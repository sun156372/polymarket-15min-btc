# Polymarket BTC 5 分钟合约：研究脚本 + 影子交易系统

Polymarket BTC 5m / 15m / 4h 二元合约的**研究代码**，外加一套**不接实盘**的影子交易守护进程。
全程 paper / shadow：不签名、不下单、不需要私钥。

先说结论：在免费公开数据的精度下，没有找到正期望的入场条件（价差 1 tick + 双边手续费 ≈ 0.0175 美元/份，
把可捕获位移吃掉了）。脚本留下是为了可复现，不是为了直接跑策略。

## 安装

```bash
pip install -r requirements.txt
```

## 四个入口脚本

| 脚本 | 做什么 | 需要的数据 |
|---|---|---|
| `data_source_probe/tb_scan.py` | 三重障碍法参数网格（止盈 / 止损 / 结算） | A2 逐笔成交 parquet |
| `data_source_probe/tape_ml.py` | 逐笔成交特征 + 梯度提升模型 | 同上 |
| `data_source_probe/zen_ml.py` | 1 秒 L2 + 秒级现货 + 凯利公式 | Zenodo `updown_5m.parquet` |
| `data_source_probe/shadow/daemon.py` | 影子交易守护进程（实时） | 联网 |

## 数据

仓库**不含**行情数据（体积与上游授权原因），需要先下载：

- `dl_trades.py` → `build_trades_1s.py`：逐笔成交 → 秒级 tape
- `ll_fetch.py`：Binance `BTCUSDT` 1 秒 K 线
- `build_zen_panel.py`：需先手动下载 Zenodo 的 `updown_5m.parquet`
- `ml_dataset.py` → `ml_train.py`：特征与模型

脚本把图、表写到 `ml/ cex/ zen/ a2/`（目录已建好，没数据时会报找不到输入文件）。

## 影子系统

```bash
cd data_source_probe/shadow
python daemon.py --minutes 5 --verbose   # 冒烟测试
python daemon.py                         # 常驻，Ctrl+C 退出
python report_shadow.py                  # 汇总已落库的记录
```

模型 `shadow/model_btc5m.joblib` 随仓库提供，直接可用；重新训练用 `shadow/train_export.py`。
云端 24/7 部署见 `shadow/deploy/install.sh`（systemd + 看门狗）。

## 注意

- 回测收益均已扣除手续费 `0.07 × p × (1−p)` 与买卖价差；
- maker 成交用「累计吃单量」近似排队，比真实情况**乐观**；
- 参考价按「已收盘的那一秒」对齐，避免前视；
- 不构成投资建议。
