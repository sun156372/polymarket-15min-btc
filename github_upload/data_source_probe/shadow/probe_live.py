"""30 秒连通性自检：Gamma 发现 BTC 5m 市场 → WSS 订阅 → 打印前几条消息。"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import websockets  # noqa: E402

GAMMA = "https://gamma-api.polymarket.com/markets?closed=false&tag_slug=crypto&limit=500"
WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


def discover() -> list[dict]:
    req = urllib.request.Request(GAMMA, headers={"User-Agent": "shadow-probe/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        rows = json.loads(r.read())
    now = int(time.time())
    out = []
    for m in rows:
        slug = (m.get("slug") or "").lower()
        if "bitcoin-up-or-down" not in slug and "btc-up-or-down" not in slug:
            continue
        end = m.get("endDateIso") or m.get("end_date_iso")
        try:
            toks = json.loads(m.get("clobTokenIds") or "[]")
        except Exception:  # noqa: BLE001
            continue
        if len(toks) != 2:
            continue
        out.append({"slug": slug, "question": m.get("question"), "condition_id": m.get("conditionId"),
                    "tokens": toks, "end": end, "accepting": m.get("acceptingOrders"),
                    "bestBid": m.get("bestBid"), "bestAsk": m.get("bestAsk")})
    return out


async def main() -> None:
    ms = discover()
    print(f"发现 {len(ms)} 个疑似 BTC 5m 市场")
    for m in ms[:4]:
        print("  ", m["slug"], "|", m["question"][:60], "| end", m["end"], "| accepting", m["accepting"])
    if not ms:
        return
    mk = ms[0]
    sub = {"type": "market", "assets_ids": mk["tokens"], "custom_feature_enabled": True}
    print("\n订阅:", json.dumps(sub)[:160])
    t0 = time.time()
    n = 0
    async with websockets.connect(WS, open_timeout=15, ping_interval=None) as ws:
        await ws.send(json.dumps(sub))
        while time.time() - t0 < 25:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=6)
            except asyncio.TimeoutError:
                await ws.send("PING")
                print(f"  [{time.time()-t0:5.1f}s] 无消息，已发 PING")
                continue
            if raw == "PONG":
                print("  PONG")
                continue
            msg = json.loads(raw)
            items = msg if isinstance(msg, list) else [msg]
            for it in items:
                et = it.get("event_type")
                n += 1
                if n <= 8:
                    keys = {k: it[k] for k in ("event_type", "asset_id", "price", "size", "side", "timestamp") if k in it}
                    print(f"  [{time.time()-t0:5.1f}s] {json.dumps(keys, ensure_ascii=False)[:170]}")
            if n > 40:
                break
    print(f"\n共收到 {n} 条事件，耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
