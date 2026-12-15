# 后台启动影子交易守护进程（不占终端、不弹窗）
$ErrorActionPreference = "Stop"
$dir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$root  = Resolve-Path (Join-Path $dir "..")
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { throw "找不到 python，请先装 Python 3.10+ 并加入 PATH" }
if (-not (Test-Path $py)) { throw "找不到 Python: $py" }

$pythonw = Join-Path (Split-Path $py) "pythonw.exe"
if (-not (Test-Path $pythonw)) { $pythonw = $py }

$log = Join-Path $logDir "shadow.log"
$pidFile = Join-Path $dir "shadow.pid"

if (Test-Path $pidFile) {
    $old = (Get-Content $pidFile -ErrorAction SilentlyContinue) -as [int]
    if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
        Write-Host "已经在运行（PID $old）。如需重启请先执行 stop_shadow.ps1"
        exit 0
    }
}

$env:PYTHONIOENCODING = "utf-8"
$p = Start-Process -FilePath $pythonw `
        -ArgumentList @("daemon.py") `
        -WorkingDirectory $dir `
        -WindowStyle Hidden `
        -RedirectStandardOutput $log `
        -RedirectStandardError (Join-Path $logDir "shadow.err.log") `
        -PassThru
$p.Id | Set-Content -Path $pidFile -Encoding ascii
Write-Host "影子守护已启动 PID=$($p.Id)；日志：$log"
Write-Host "看进度： Get-Content '$log' -Tail 30 -Encoding utf8"
