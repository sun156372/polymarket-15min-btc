#!/usr/bin/env bash
# 一键部署到 Linux 云服务器（Debian/Ubuntu 系，Python >= 3.12）。
# 用法：把整个仓库传到服务器任意目录，然后 sudo bash shadow/deploy/install.sh
# 目录自动识别：脚本在 <仓库>/shadow/deploy/ 下，仓库根 = 上两级，服务目录 = 上一级。
# 可选环境变量：PY_BIN=python3.12（默认 python3）、APP_DIR、SVC_DIR
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SVC_DIR="${SVC_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"     # <仓库>/shadow
APP_DIR="${APP_DIR:-$(cd "$SVC_DIR/.." && pwd)}"        # <仓库>
PY_BIN="${PY_BIN:-python3}"

echo "==> 仓库目录：$APP_DIR"
echo "==> 服务目录：$SVC_DIR"
echo "==> Python：$("$PY_BIN" -V 2>&1)"

"$PY_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' || {
    echo "需要 Python >= 3.12（requirements.txt 已锁定版本）。可用 PY_BIN=python3.12 重新执行，或先安装 python3.12。"
    exit 1;
}
test -f "$SVC_DIR/daemon.py" || { echo "找不到 $SVC_DIR/daemon.py，请确认上传的是整个 shadow/ 目录"; exit 1; }
test -f "$SVC_DIR/model_btc5m.txt" || { echo "缺少模型文件：$SVC_DIR/model_btc5m.txt"; exit 1; }
test -f "$SVC_DIR/model_meta.json" || { echo "缺少模型元数据：$SVC_DIR/model_meta.json"; exit 1; }
test -f "$APP_DIR/requirements.txt" || { echo "找不到 $APP_DIR/requirements.txt"; exit 1; }

id -u pm >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin pm

echo "==> 创建虚拟环境"
"$PY_BIN" -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --upgrade pip >/dev/null
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements.txt"

echo "==> 权限"
chown -R pm:pm "$APP_DIR"
mkdir -p "$SVC_DIR/logs"

echo "==> 安装 systemd 服务与看门狗"
sed -e "s#__SVC_DIR__#$SVC_DIR#g" -e "s#__APP_DIR__#$APP_DIR#g" \
    "$SVC_DIR/deploy/polymarket-shadow.service" > /etc/systemd/system/polymarket-shadow.service
sed -e "s#__SVC_DIR__#$SVC_DIR#g" -e "s#__APP_DIR__#$APP_DIR#g" \
    "$SVC_DIR/deploy/pm-watchdog.sh" > /usr/local/bin/pm-watchdog.sh
chmod 755 /usr/local/bin/pm-watchdog.sh
install -m 644 "$SVC_DIR/deploy/pm-watchdog.service" /etc/systemd/system/
install -m 644 "$SVC_DIR/deploy/pm-watchdog.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now pm-watchdog.timer

echo "==> 启动前自检"
"$APP_DIR/venv/bin/python" "$SVC_DIR/daemon.py" --check || {
    echo "自检未通过：先解决上面标失败的项目，再启动服务（不要直接 enable）"; exit 1; }

echo "==> 启动影子盘"
systemctl enable --now polymarket-shadow.service

echo "==> 状态"
sleep 3
systemctl --no-pager status polymarket-shadow.service | head -12 || true
echo
echo "看日志： journalctl -u polymarket-shadow -f"
echo "看文件日志： tail -f $SVC_DIR/logs/shadow.log"
echo "出报告： $APP_DIR/venv/bin/python $SVC_DIR/report_shadow.py"
