# 停止后台影子交易守护进程
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $dir "shadow.pid"
if (-not (Test-Path $pidFile)) { Write-Host "未找到 shadow.pid，可能没在运行"; exit 0 }
$procId = (Get-Content $pidFile) -as [int]
if ($procId -and (Get-Process -Id $procId -ErrorAction SilentlyContinue)) {
    Stop-Process -Id $procId -Force
    Write-Host "已停止 PID=$procId"
} else {
    Write-Host "PID $procId 不在运行"
}
Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
