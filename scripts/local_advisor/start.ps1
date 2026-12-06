# Start the existing merged RL16 model and expose loopback APIs on Windows and WSL.
[CmdletBinding()]
param(
    [string]$ModelRoot,
    [string]$Distro = 'Ubuntu',
    [int]$Port = 18765,
    [int]$WindowsPort = ($Port + 1),
    [ValidateRange(4096, 262144)][int]$ContextSize = 131072,
    [ValidateSet('f16', 'q8_0')][string]$CacheType = 'q8_0',
    [ValidateRange(0, 999)][int]$GpuLayers = 99,
    [ValidateRange(10, 1800)][int]$StartupTimeout = 300,
    [switch]$Check,
    [switch]$NoBridge
)
$ErrorActionPreference = 'Stop'
if (!$ModelRoot) {
    $bundledRoot = Join-Path $PSScriptRoot '..\..\local-advisor'
    if (Test-Path -LiteralPath (Join-Path $bundledRoot 'manifest.json')) {
        $ModelRoot = (Resolve-Path -LiteralPath $bundledRoot).Path
    } else {
        $ModelRoot = 'F:\Simjecture_local_inference_20261128'
    }
}
if ($WindowsPort -eq $Port) { throw 'Use distinct Windows and WSL ports to prevent loopback forwarding recursion.' }
$aliasName = 'Simjecture-Qwen3.5-9B-RL16-Q4_K_M'
$server = Join-Path $ModelRoot 'llama-bin\llama-server.exe'
$model = Join-Path $ModelRoot "models\$aliasName.gguf"
$python = Join-Path $ModelRoot 'python\python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = Join-Path $ModelRoot '.venv\Scripts\python.exe' }
$script = Join-Path $PSScriptRoot 'loopback_bridge.py'
foreach ($item in @($server, $model, $python, $script)) {
    if (!(Test-Path -LiteralPath $item -PathType Leaf)) { throw "Missing file $item" }
}
if ($Check) {
    & $python (Join-Path $PSScriptRoot 'verify_bundle.py') --root $ModelRoot
    if ($LASTEXITCODE -ne 0) { throw 'Local advisor bundle verification failed' }
    return
}
$client = New-Object Net.WebClient
$client.Proxy = $null
function Read-LocalJson([string]$Path) {
    return ($client.DownloadString("http://127.0.0.1:$WindowsPort/$Path") | ConvertFrom-Json)
}
$logDir = Join-Path $ModelRoot "logs\advisor-$Port"
New-Item -Type Directory -Force -Path $logDir | Out-Null
$existing = @(Get-NetTCPConnection -State Listen -LocalPort $WindowsPort -ErrorAction SilentlyContinue)
if ($existing.Count) {
    $models = Read-LocalJson 'v1/models'
    if (@($existing | Where-Object LocalAddress -ne '127.0.0.1').Count -or $aliasName -notin $models.data.id) {
        throw "Another listener owns port $WindowsPort"
    }
} else {
    $env:PATH = (Join-Path $ModelRoot 'cuda-runtime') + ';' + $env:PATH
    $env:HF_HUB_OFFLINE = '1'
    $arguments = @('-m', ('"{0}"' -f $model), '--alias', $aliasName, '--host', '127.0.0.1',
        '--port', $WindowsPort, '-c', $ContextSize, '-ngl', $GpuLayers, '-np', '1', '-fa', 'on',
        '-ctk', $CacheType, '-ctv', $CacheType,
        '-b', '512', '-ub', '256', '-t', '12', '--jinja', '--no-context-shift', '--offline')
    $process = Start-Process -WindowStyle Hidden -PassThru -FilePath $server -ArgumentList $arguments -RedirectStandardOutput (Join-Path $logDir 'server.out') -RedirectStandardError (Join-Path $logDir 'server.err')
    $until = (Get-Date).AddSeconds($StartupTimeout)
    do {
        Start-Sleep -Milliseconds 500
        if ($process.HasExited) { throw "Server exited. Inspect $logDir\server.err (exit $($process.ExitCode))" }
        try { $ready = (Read-LocalJson 'health').status -eq 'ok' } catch { $ready = $false }
    } until ($ready -or (Get-Date) -ge $until)
    if (!$ready) { throw "Server did not become ready: $logDir" }
}
$props = Read-LocalJson 'props'
if ($props.default_generation_settings.n_ctx -ne $ContextSize) {
    throw "Existing model context is $($props.default_generation_settings.n_ctx); requested $ContextSize"
}
if ($NoBridge) {
    Write-Output "Windows API: http://127.0.0.1:$WindowsPort/v1; model=$aliasName; context=$ContextSize"
    return
}
function To-WslPath([string]$WindowsPath) {
    $portablePath = $WindowsPath.Replace('\','/')
    $result = & wsl.exe -d $Distro --exec wslpath -u $portablePath
    if ($LASTEXITCODE -ne 0 -or !$result) { throw "Cannot translate path $WindowsPath" }
    return $result.Trim()
}
$linuxPython = To-WslPath $python
$linuxScript = To-WslPath $script
$linuxLauncher = To-WslPath (Join-Path $PSScriptRoot 'start_bridge.py')
& wsl.exe -d $Distro --exec python3 $linuxLauncher --port $Port --upstream-port $WindowsPort --windows-python $linuxPython --windows-script $script.Replace('\','/') --bridge $linuxScript --model $aliasName
if ($LASTEXITCODE -ne 0) { throw "WSL loopback setup failed" }
Write-Output "Windows API: http://127.0.0.1:$WindowsPort/v1; $Distro API: http://127.0.0.1:$Port/v1; model=$aliasName; context=$ContextSize; KV=$CacheType (on a new server)"
