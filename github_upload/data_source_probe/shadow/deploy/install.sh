#!/usr/bin/env bash
# 一键部署到 Linux 云服务器（Debian/Ubuntu 系）。
# 用法：把整个仓库传到 /opt/pm，然后 sudo bash deploy/install.sh
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/pm}"
SVC_DIR="$APP_DIR/data_source_probe/shadow"
PY_BIN="${PY_BIN:-python3}"

id -u pm >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin pm

echo "==> 创建虚拟环境"
"$PY_BIN" -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --upgrade pip >/dev/null
"$APP_DIR/venv/bin/pip" install -r "$SVC_DIR/deploy/requirements.txt"

echo "==> 权限"
chown -R pm:pm "$APP_DIR"
mkdir -p "$SVC_DIR/logs"

echo "==> 安装 systemd 服务与看门狗"
install -m 644 "$SVC_DIR/deploy/polymarket-shadow.service" /etc/systemd/system/
install -m 755 "$SVC_DIR/deploy/pm-watchdog.sh" /usr/local/bin/pm-watchdog.sh
install -m 644 "$SVC_DIR/deploy/pm-watchdog.service" /etc/systemd/system/
install -m 644 "$SVC_DIR/deploy/pm-watchdog.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now polymarket-shadow.service
systemctl enable --now pm-watchdog.timer

echo "==> 自检"
sleep 3
systemctl --no-pager status polymarket-shadow.service | head -12
echo
echo "看日志： journalctl -u polymarket-shadow -f"
echo "看文件日志： tail -f $SVC_DIR/logs/shadow.log"
echo "出报告： $APP_DIR/venv/bin/python $SVC_DIR/report_shadow.py"
