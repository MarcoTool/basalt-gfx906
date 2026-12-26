# Example launcher (Windows PowerShell): starts imgproxy if it is not listening yet, preloads the undici timeout
# shim, then runs dsh with the given arguments.
# Usage: $env:IMGPROXY_UPSTREAM = "http://SERVER:4000"; $env:IMGPROXY_STORE_URL = "http://SERVER:8081/img/"
#        powershell -ExecutionPolicy Bypass -File run-dsh.ps1 <dsh args>
# -ProxyPort and -Python are named-only; every other argument goes to dsh.
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)] [string[]]$DshArgs,
    [int]$ProxyPort = 8082,
    [string]$Python = "python"
)

$Root = Split-Path -Parent $PSScriptRoot
# An existing IMGPROXY_LISTEN wins over -ProxyPort, so check the port imgproxy will actually use.
if (-not $env:IMGPROXY_LISTEN) { $env:IMGPROXY_LISTEN = "127.0.0.1:$ProxyPort" }
$i = $env:IMGPROXY_LISTEN.LastIndexOf(':')
$ProxyHost = $env:IMGPROXY_LISTEN.Substring(0, $i).Trim('[', ']')
$ProxyPort = [int]$env:IMGPROXY_LISTEN.Substring($i + 1)
if ($ProxyHost -in @('', '0.0.0.0', '::')) { $ProxyHost = '127.0.0.1' }   # a wildcard listener answers on loopback

$up = $false
try {
    $c = New-Object System.Net.Sockets.TcpClient
    $up = $c.ConnectAsync($ProxyHost, $ProxyPort).Wait(500) -and $c.Connected
    $c.Close()
} catch { $up = $false }
if (-not $up) {
    if (-not $env:IMGPROXY_UPSTREAM -or -not $env:IMGPROXY_STORE_URL) {
        Write-Error "run-dsh: set IMGPROXY_UPSTREAM and IMGPROXY_STORE_URL (imgproxy is not running on port $ProxyPort)"
        exit 1
    }
    $err = Join-Path $env:TEMP 'imgproxy.err.log'
    Start-Process -WindowStyle Hidden -FilePath $Python -RedirectStandardError $err `
        -ArgumentList '-I', ('"' + (Join-Path $Root 'imgproxy\imgproxy.py') + '"')
    Start-Sleep 1
}

# --import needs a file URL on Windows
$shim = ([System.Uri](Join-Path $Root 'dsh\undici-timeout.mjs')).AbsoluteUri
$env:NODE_OPTIONS = (@($env:NODE_OPTIONS, "--import=$shim") | Where-Object { $_ }) -join ' '

dsh @DshArgs
exit $LASTEXITCODE
