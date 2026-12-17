"""影子测试公共配置。"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

# 部署时可用环境变量覆盖，不必改代码：
#   SHADOW_HOME  项目根目录（默认本文件所在目录的上一级）
#   SHADOW_LIBS  额外依赖目录（默认 <ROOT>/.pylibs；用 venv 时不需要）
_DEFAULT_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SHADOW_HOME") or _DEFAULT_ROOT)
LIBS = Path(os.environ["SHADOW_LIBS"]) if os.environ.get("SHADOW_LIBS") else ROOT / ".pylibs"
SHADOW = Path(__file__).resolve().parent      # 代码放哪就用哪，不依赖 ROOT
if LIBS.exists() and str(LIBS) not in sys.path:
    sys.path.insert(0, str(LIBS))

try:  # Windows 控制台
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

WS_MARKET = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
GAMMA = "https://gamma-api.polymarket.com/markets?slug="
TRADES = "https://data-api.polymarket.com/v2/trades"

TICK = 0.01
FEE_RATE = 0.07
HOLD_S = 60
ENTRY_SFO_MAX = 180
PX_LO, PX_HI = 0.15, 0.85
EDGE_MIN = 0.02          # P − ask 至少要超过的最小边际
MIN_ASK_SIZE = 20        # 盘口至少 20 股可吃
SLOT_S = 300

# ---- P0 数据正确性 ----
# 盘口超过该毫秒数未更新即视为陈旧：禁止用于开仓撮合与平仓估值。
BOOK_MAX_AGE_MS = int(os.environ.get("SHADOW_BOOK_MAX_AGE_MS", "3000"))
# 主模型是否允许开新仓。风险暂停起默认关闭；设 SHADOW_MODEL_ENTRY_ENABLED=1 才恢复。
MODEL_ENTRY_ENABLED = os.environ.get("SHADOW_MODEL_ENTRY_ENABLED", "0").strip().lower() in (
    "1", "true", "yes", "on")

# ---- 策略 B：momentum_lag（BTC 涨 + 赔率停在 0.60~0.70 + 近 10 秒未跟跌）----
LAG_PX_LO, LAG_PX_HI = 0.60, 0.70   # Up token 中间价区间
LAG_REF_RET_MIN = 0.001             # BTC 60 秒涨幅下限（0.1%）
LAG_LOOKBACK_S = 10                 # 「未跟跌」的观察窗口
LAG_MID_NO_DROP = 0.02              # 10 秒内赔率下跌不超过 2 分
LAG_ENTRY_SFO_MIN, LAG_ENTRY_SFO_MAX = 60, 180

DB_PATH = SHADOW / "shadow.db"
MODEL_TXT = SHADOW / "model_btc5m.txt"          # 纯文本模型（唯一运行期模型格式）
META_PATH = SHADOW / "model_meta.json"
LOG_DIR = SHADOW / "logs"

# ---- P0 遥测口径 ----
# 策略/模型参数未变时，这两个身份值必须保持稳定；改动任一有效参数都会改变 config_hash。
TELEMETRY_SCHEMA = "shadow-p0-v1"
LAG_MODEL_VERSION = "momentum_lag_rule_v1"


def now_ms() -> int:
    """Unix epoch 毫秒（墙钟，仅用于事件时间戳）。"""
    return time.time_ns() // 1_000_000


def mono_ns() -> int:
    """单调时钟纳秒（仅用于计算耗时，不受 NTP 校时影响）。"""
    return time.monotonic_ns()


def elapsed_ms(start_ns: int, end_ns: int | None = None) -> float:
    """单调时钟起点 → 终点的真实耗时（毫秒，保留 3 位小数，不允许负值）。"""
    end = time.monotonic_ns() if end_ns is None else end_ns
    return round(max(0, int(end) - int(start_ns)) / 1_000_000.0, 3)


def leg_fee(price: float, fee_rate: float = FEE_RATE) -> float:
    """单腿手续费：fee = rate · p · (1-p)。

    入场按实际入场价、出场按实际出场价分别计算；不能用同一个入场价乘两倍。
    """
    p = float(price)
    return fee_rate * p * (1.0 - p)


def leg_fees(entry: float, exit_px: float, fee_rate: float = FEE_RATE) -> tuple[float, float]:
    """返回 (fee_entry, fee_exit)，两腿各自按自己的成交价计费。"""
    return leg_fee(entry, fee_rate), leg_fee(exit_px, fee_rate)


def mark_price(bid: float | None, ask: float | None) -> float | None:
    """时点标记价（position_path.px）：双边盘口取中间价；单边回退该边报价；无盘口为 NULL。"""
    if bid is not None and ask is not None:
        return round((bid + ask) / 2, 4)
    if bid is not None:
        return round(bid, 4)
    if ask is not None:
        return round(ask, 4)
    return None


def book_is_fresh(last_evt_ms: int | None, now_ms: int,
                  max_age_ms: int = BOOK_MAX_AGE_MS) -> bool:
    """盘口最近一次更新距 now_ms 不超过 max_age_ms 才可用于撮合；从未更新视为陈旧。"""
    if not last_evt_ms:
        return False
    return (int(now_ms) - int(last_evt_ms)) <= int(max_age_ms)


def model_version(meta: dict | None) -> str:
    """模型版本：优先用元数据显式版本，否则用模型文件 sha256 前缀稳定派生。"""
    if not meta:
        return "unknown"
    explicit = meta.get("model_version")
    if explicit:
        return str(explicit)
    sha = str(meta.get("model_sha256") or "")
    return f"lgbm_btc5m_{sha[:12]}" if sha else "unknown"


def config_fingerprint(strategy: str, *, meta: dict | None = None, qty: float = 50.0,
                       edge_min: float = EDGE_MIN, p_thr: float | None = None) -> str:
    """对策略的有效运行参数做规范化 JSON 的 sha256，供 signals/outcomes 追溯。

    只纳入实际影响决策/计费/时段的参数，不把日志级别、数据库路径等环境项混入。
    """
    if strategy == "momentum_lag":
        cfg = {
            "hash_schema": 1, "strategy": "momentum_lag",
            "model_version": LAG_MODEL_VERSION,
            "px_lo": float(LAG_PX_LO), "px_hi": float(LAG_PX_HI),
            "ref_ret_min": float(LAG_REF_RET_MIN), "lookback_s": int(LAG_LOOKBACK_S),
            "mid_no_drop": float(LAG_MID_NO_DROP),
            "entry_sfo_min": int(LAG_ENTRY_SFO_MIN), "entry_sfo_max": int(LAG_ENTRY_SFO_MAX),
            "qty": float(qty), "min_ask_size": float(MIN_ASK_SIZE),
            "fee_rate": float(FEE_RATE), "tick": float(TICK),
            "hold_s": int(HOLD_S), "slot_s": int(SLOT_S),
            "book_max_age_ms": int(BOOK_MAX_AGE_MS),
        }
    else:
        m = meta or {}
        effective_p = float(p_thr if p_thr is not None else m.get("p_thr_95", 0.70))
        cfg = {
            "hash_schema": 1, "strategy": "model",
            "model_version": model_version(m),
            "model_sha256": str(m.get("model_sha256") or ""),
            "feats": list(m.get("feats") or []),
            "p_threshold": effective_p, "edge_min": float(edge_min), "qty": float(qty),
            "fee_rate": float(FEE_RATE), "tick": float(TICK),
            "entry_sfo_min": 60, "entry_sfo_max": int(ENTRY_SFO_MAX),
            "px_lo": float(PX_LO), "px_hi": float(PX_HI),
            "min_ask_size": float(MIN_ASK_SIZE),
            "hold_s": int(HOLD_S), "slot_s": int(SLOT_S),
            "pending_timeout_s": 2.0,
            "book_max_age_ms": int(BOOK_MAX_AGE_MS),
            "model_entry_enabled": bool(MODEL_ENTRY_ENABLED),
        }
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _log_dir() -> Path | None:
    """日志目录不可写时不让整个进程崩掉——退出码 1 且看不到原因，正是最难查的那类故障。"""
    for cand in (LOG_DIR, Path.cwd() / "logs"):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    return None


def setup_log(name: str = "shadow", verbose: bool = False) -> logging.Logger:
    """文件日志按 10MB × 5 轮转（24/7 长跑不会把磁盘写满），同时输出到 stdout 供 systemd 收走。"""
    from logging.handlers import RotatingFileHandler

    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", "%Y-%m-%d %H:%M:%S")
    if os.environ.get("SHADOW_NO_FILE_LOG") != "1":     # 自测脚本不去污染正式日志
        d = _log_dir()
        if d is not None:
            try:
                fh = RotatingFileHandler(d / f"{name}.log", maxBytes=10 * 1024 * 1024,
                                         backupCount=5, encoding="utf-8")
                fh.setFormatter(fmt)
                lg.addHandler(fh)
            except OSError:
                pass
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    return lg


async def to_thread(fn, *args, **kwargs):
    """`asyncio.to_thread` 的兼容版：Python 3.8 没有它（Ubuntu 20.04 默认就是 3.8）。"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


class BoosterModel:
    """把 LightGBM 的纯文本 Booster 包成和 sklearn 分类器一样的 predict_proba 接口。

    文本模型不依赖 sklearn/pandas 版本，也不会因为反序列化 pickle 报错——
    在服务器上换 Python 版本、换 venv 都能加载。
    """

    def __init__(self, booster) -> None:
        self.booster = booster

    def predict_proba(self, X):
        import numpy as np

        p = self.booster.predict(X)
        p = np.asarray(p, dtype=float)
        return np.column_stack([1.0 - p, p])


def _model_text_sha(text: str) -> str:
    """对规范化后的文本（统一 LF、去 BOM）求 sha256；与换行符/编码转换无关。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_model():
    """加载纯文本 LightGBM 模型并做几何校验，失败时抛出带原因和修复提示的 SystemExit。"""
    import numpy as np  # noqa: F401  (Booster.predict 需要 numpy)

    if not META_PATH.exists():
        raise SystemExit(f"缺少模型元数据 {META_PATH}，请确认 shadow/model_meta.json 已上传")
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8-sig"))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"模型元数据 {META_PATH.name} 无法解析：{type(e).__name__}: {e}")
    feats = meta.get("feats")
    if not isinstance(feats, list) or not feats:
        raise SystemExit(f"模型元数据缺少 feats 列表：{META_PATH}")

    if not MODEL_TXT.exists():
        raise SystemExit(
            f"缺少模型文件 {MODEL_TXT}（纯文本 LightGBM 模型）。\n"
            "  shadow/ 下应同时有 model_btc5m.txt 与 model_meta.json，请重新上传/拉取仓库"
        )
    try:
        raw = MODEL_TXT.read_bytes()
        text = raw.decode("utf-8-sig")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"模型文件 {MODEL_TXT.name} 读取失败：{type(e).__name__}: {e}")
    text = text.replace("\r\n", "\n").replace("\r", "\n")   # git/Windows 可能把 LF 变 CRLF

    errs: list[str] = []
    lines = text.split("\n")
    if lines[0] != "tree":
        errs.append("首行不是 `tree`，不是 LightGBM 文本模型")
    if "end of trees" not in text:
        errs.append("缺少 `end of trees`（文件可能被截断）")
    if not re.search(r"(?m)^version=", text):
        errs.append("缺少 version 行")
    m = re.search(r"(?m)^max_feature_idx=(\d+)$", text)
    if not m:
        errs.append("缺少 max_feature_idx 行")
    elif int(m.group(1)) + 1 != len(feats):
        errs.append(f"特征数不一致：模型 {int(m.group(1)) + 1} 个，元数据 feats {len(feats)} 个")
    n_trees = sum(1 for ln in lines if ln.startswith("Tree="))
    if meta.get("n_trees") is not None and n_trees != int(meta["n_trees"]):
        errs.append(f"树数不一致：模型 {n_trees} 棵，元数据 {int(meta['n_trees'])} 棵")
    sha = meta.get("model_sha256")
    if sha and _model_text_sha(text) != sha:
        errs.append("模型文本 sha256 与元数据不一致（传输损坏或被替换）")
    if errs:
        raise SystemExit(
            "模型文件校验失败：\n  - " + "\n  - ".join(errs)
            + f"\n  文件：{MODEL_TXT}\n  请重新上传 shadow/model_btc5m.txt 与 shadow/model_meta.json"
        )

    try:
        import lightgbm as lgb
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"lightgbm 未安装或无法导入：{type(e).__name__}: {e}\n  "
            "pip install -r requirements.txt（Python 3.12 环境）"
        )
    try:
        booster = lgb.Booster(model_str=text)     # 用字符串加载：不经过 C++ 的 fopen，非 ASCII 路径也安全
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"LightGBM 解析模型失败：{type(e).__name__}: {e}")
    if booster.num_feature() != len(feats):
        raise SystemExit(f"加载后特征数不一致：模型 {booster.num_feature()}，元数据 {len(feats)}")
    if meta.get("n_trees") is not None and booster.num_trees() != int(meta["n_trees"]):
        raise SystemExit(f"加载后树数不一致：模型 {booster.num_trees()}，元数据 {int(meta['n_trees'])}")
    return BoosterModel(booster), meta
