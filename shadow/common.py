"""影子测试公共配置。"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import sys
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

# ---- 策略 B：momentum_lag（BTC 涨 + 赔率停在 0.60~0.70 + 近 10 秒未跟跌）----
LAG_PX_LO, LAG_PX_HI = 0.60, 0.70   # Up token 中间价区间
LAG_REF_RET_MIN = 0.001             # BTC 60 秒涨幅下限（0.1%）
LAG_LOOKBACK_S = 10                 # 「未跟跌」的观察窗口
LAG_MID_NO_DROP = 0.02              # 10 秒内赔率下跌不超过 2 分
LAG_ENTRY_SFO_MIN, LAG_ENTRY_SFO_MAX = 60, 180

DB_PATH = SHADOW / "shadow.db"
MODEL_PATH = SHADOW / "model_btc5m.joblib"
META_PATH = SHADOW / "model_meta.json"
LOG_DIR = SHADOW / "logs"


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


def load_model():
    """优先加载文本模型（model_btc5m.txt），失败再回退到 joblib。错误信息必须打出来。"""
    import numpy as np  # noqa: F401  (Booster.predict 需要 numpy)

    if not META_PATH.exists():
        raise SystemExit(f"缺少模型元数据 {META_PATH}，仓库文件不完整，请重新拉取/上传 shadow/")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    errs: list[str] = []

    txt = MODEL_PATH.with_suffix(".txt")
    if txt.exists():
        try:
            import lightgbm as lgb

            return BoosterModel(lgb.Booster(model_file=str(txt))), meta
        except Exception as e:  # noqa: BLE001
            errs.append(f"文本模型 {txt.name}: {type(e).__name__}: {e}")

    if MODEL_PATH.exists():
        try:
            import joblib

            return joblib.load(MODEL_PATH), meta
        except Exception as e:  # noqa: BLE001
            errs.append(f"joblib 模型 {MODEL_PATH.name}: {type(e).__name__}: {e}")
    else:
        errs.append(f"缺少模型文件 {txt.name} / {MODEL_PATH.name}")

    raise SystemExit(
        "模型加载失败，无法启动影子盘：\n  - " + "\n  - ".join(errs)
        + "\n请确认已执行 pip install -r shadow/deploy/requirements.txt，且 shadow/ 下的模型文件已上传。"
    )
