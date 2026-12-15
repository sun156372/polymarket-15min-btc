"""下载 A2 的 trades 逐日文件（成交带），用于在「orderbook 失效」时重建价格路径。"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_probe" / "raw"
DST = ROOT / "data_source_probe" / "a2" / "trades"
REPO = "obadiaha/polymarket-crypto-5m-15m"
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

DST.mkdir(parents=True, exist_ok=True)
tree = json.loads((RAW / "hf_tree_obadiaha.json").read_text(encoding="utf-8"))
want = [e["path"] for e in tree if e.get("path", "").startswith("trades/") and (e.get("size") or 0) > 1_000_000]
print(f"待下载 {len(want)} 个文件，共 {sum(e['size'] for e in tree if e.get('path','').startswith('trades/'))/1e6:.0f}MB", flush=True)


def dl(path: str):
    out = DST / path.split("/")[-1]
    if out.exists() and out.stat().st_size > 100_000:
        return path, out.stat().st_size, 0.0
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "probe"}), timeout=600) as r:
                data = r.read()
            out.write_bytes(data)
            return path, len(data), time.time() - t0
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                print(f"  FAIL {path}: {type(exc).__name__}", flush=True)
                return path, 0, time.time() - t0
            time.sleep(3)
    return path, 0, 0.0


tot, t0 = 0, time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    for k, fut in enumerate(as_completed({ex.submit(dl, p): p for p in want}), 1):
        path, size, secs = fut.result()
        tot += size
        print(f"[{k:>2}/{len(want)}] {path:<26} {size/1e6:>6.1f}MB {secs:>5.1f}s", flush=True)
print(f"\n完成 {tot/1e6:.0f}MB / {time.time()-t0:.0f}s", flush=True)
