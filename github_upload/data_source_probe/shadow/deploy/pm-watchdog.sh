#!/usr/bin/env bash
# 看门狗：进程活着但"卡住"（日志 5 分钟没更新）时重启。
# 守护进程每 30 秒写一行状态，所以日志陈旧 = 假死。
set -eu

SERVICE="${SERVICE:-polymarket-shadow}"
LOG="${LOG:-/opt/pm/data_source_probe/shadow/logs/shadow.log}"
STALE="${STALE:-300}"

if [ ! -f "$LOG" ]; then
    echo "日志不存在，跳过：$LOG"
    exit 0
fi

age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
if [ "$age" -gt "$STALE" ]; then
    echo "日志已 $age 秒未更新（阈值 ${STALE}s），重启 $SERVICE" >&2
    systemctl restart "$SERVICE"
else
    echo "正常：日志 ${age}s 前更新"
fi
