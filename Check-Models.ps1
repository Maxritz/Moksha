param(
    [string[]]$Models = 'E:\s1-mini-IQ3_M.gguf',
    [string]$PromptFile = "$env:TEMP\opencode\prompt512.txt",
    [int]$Threads = 12,
    [ValidateRange(10,30)][int]$Pairs = 10,
    [ValidateSet('WIDE','GDN','SHARED','ROUTED','IQ3')][string[]]$Features = @('WIDE','GDN','SHARED','ROUTED','IQ3'),
    [string]$FrozenExe = ''
)
$ErrorActionPreference = 'Stop'
$PromptFile = (Resolve-Path -LiteralPath $PromptFile).Path
if ($FrozenExe) { $FrozenExe = (Resolve-Path -LiteralPath $FrozenExe).Path }
$build = Join-Path $PSScriptRoot 'build-prefill'
cmake -S $PSScriptRoot -B $build -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { throw 'CMake configuration failed' }
cmake --build $build --config Release --target moksha test_prefill_tile pf_compare test_pf_math --parallel 6
if ($LASTEXITCODE) { throw 'Build failed' }
$bin = "$build\bin\Release"
if (!(Test-Path "$bin\moksha.exe")) { $bin = "$build\bin" }
$exe = "$bin\moksha.exe"
& "$bin\pf_compare.exe"
if ($LASTEXITCODE) { throw 'IQ3_S verification failed or CPU unsupported' }
& "$bin\test_pf_math.exe"
if ($LASTEXITCODE) { throw 'Projection oracle failed' }
$previous = @{}
try {
    foreach ($key in 'MOKSHA_PF_TILE4','MOKSHA_NO_PF_TILE','MOKSHA_PF_GROUPED','MOKSHA_PF_DOT4','MOKSHA_ATTN_ABLATE') {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    $env:MOKSHA_PF_TILE4 = '1'
    $env:MOKSHA_NO_PF_TILE = '0'
    $env:MOKSHA_ATTN_ABLATE = '0'
    $env:MOKSHA_PF_GROUPED = '0'
    foreach ($v in '0','1') {
        $env:MOKSHA_PF_DOT4 = $v
        & "$bin\test_prefill_tile.exe"
        if ($LASTEXITCODE) { throw 'Attention verification failed' }
    }
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key,$previous[$key]) }
}
function Measure-MokshaRun([string]$Binary,[string]$Mode,[string]$Name) {
    $on = $Mode -eq 'candidate'
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $Binary
    $start.Arguments = '--model "' + $Model + '" --prompt-file "' + $PromptFile + '" --no-spec --max-tokens 24 --threads ' + $Threads + ' --seed 42'
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.EnvironmentVariables['MOKSHA_TRACE'] = '1'
    $start.EnvironmentVariables["MOKSHA_PF_SHAPES"] = [string][int]($Name -eq "candidate-0")
    $start.EnvironmentVariables['MOKSHA_NO_PF_TILE'] = '0'
    $start.EnvironmentVariables['MOKSHA_PF_TILE4'] = [string][int]($Mode -ne 'reference')
    $start.EnvironmentVariables['MOKSHA_PF_GROUPED'] = '0'
    $start.EnvironmentVariables['MOKSHA_PF_DOT4'] = '0'
    $start.EnvironmentVariables['MOKSHA_IQ3_X4'] = [string][int]($on -and ($Features -contains 'IQ3'))
    foreach ($f in 'WIDE','GDN','SHARED','ROUTED') {
        $start.EnvironmentVariables["MOKSHA_PF_$f"] = [string][int]($on -and ($Features -contains $f))
    }
    $start.EnvironmentVariables['MOKSHA_ATTN_ABLATE'] = '0'
    $p = [Diagnostics.Process]::Start($start)
    $err = $p.StandardError.ReadToEndAsync()
    $file = [IO.File]::Create("$logs\$Name.bin")
    try { $p.StandardOutput.BaseStream.CopyTo($file) } finally { $file.Dispose() }
    $p.WaitForExit()
    $log = $err.Result
    [IO.File]::WriteAllText("$logs\$Name.log",$log)
    if ($p.ExitCode -or !(Get-Item "$logs\$Name.bin").Length -or $log -match 'Decode error') { throw "Run failed in $Name" }
    if ($log -notmatch 'Prefill\s+:\s+(\d+) tok in ([\d.]+) ms') { throw 'Missing prefill telemetry' }
    $n = [int]$Matches[1]
    $ms = [double]$Matches[2]
    $sample = [ordered]@{Run=$Name; Mode=$Mode; Rows=$n; WallMs=$ms; Hash=(Get-FileHash "$logs\$Name.bin").Hash}
    foreach ($key in 'attn_batch','kv_store','qkv_gemm','ffn_gemm','wo_gemm','moe_block','hybrid_ms','serial_hybrid_rows','gdn_batches','shared_ms','shared_batches','routed_groups','other_ms') {
        if ($log -match ("\b"+$key+"\s*[:=]?\s*([\d.]+)")) { $sample[$key]=[double]$Matches[1] }
        else { $sample[$key]=$null }
    }
    $sample['ActualIQ3x4'] = $log -match 'IQ3_S x4 active'
    [pscustomobject]$sample
}
$root = Join-Path $build ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $root | Out-Null
$baseline = if ($FrozenExe) { $FrozenExe } else { $exe }
if (!$FrozenExe) { Write-Warning 'Switch-only comparison. Use -FrozenExe to include always-on changes.' }
$summary = foreach ($item in $Models) {
$logs = Join-Path $root ([guid]::NewGuid().ToString())
try {
    New-Item -ItemType Directory -Path $logs | Out-Null
    $Model = (Resolve-Path -LiteralPath $item).Path
    Write-Host "Checking $Model"
    $ref = Measure-MokshaRun $baseline 'reference' 'reference'
$results = foreach ($i in 0..$Pairs) {
    foreach ($mode in 'baseline','candidate') {
        $binary = if ($mode -eq 'baseline') { $baseline } else { $exe }
        $sample = Measure-MokshaRun $binary $mode "$mode-$i"
        if ($sample.Hash -ne $ref.Hash -or $sample.Rows -ne $ref.Rows) { throw "Generation or prompt mismatch on $mode-$i" }
        if ($i -gt 0) { $sample }
    }
}
$results | Export-Csv "$logs\results.csv" -NoTypeInformation
function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $half = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2) { return $sorted[$half] }
    return ($sorted[$half-1]+$sorted[$half])/2
}
Write-Host "Enabled candidates $Features"
$a = @($results | Where-Object Mode -eq 'baseline')
$b = @($results | Where-Object Mode -eq 'candidate')
$deltas = for ($i=0;$i -lt $Pairs;$i++) {
    100*($a[$i].WallMs-$b[$i].WallMs)/$a[$i].WallMs
}
$rng = New-Object System.Random 42
$bootstrap = 1..2000 | ForEach-Object {
    $sample = for ($j=0;$j -lt $Pairs;$j++) { $deltas[$rng.Next($Pairs)] }
    Get-Median $sample
} | Sort-Object
$gain = Get-Median $deltas
Write-Host "Raw output SHA-256 matched $($ref.Hash)"
Write-Host "Rows $($ref.Rows), median prefill ms $(Get-Median $a.WallMs) -> $(Get-Median $b.WallMs)"
Write-Host "Median attention ms $(Get-Median $a.attn_batch) -> $(Get-Median $b.attn_batch)"
Write-Host "Paired time reduction $gain percent, bootstrap 95% CI [$($bootstrap[49]), $($bootstrap[1949])]"
$verdict = if ($bootstrap[49] -gt 0 -and $gain -gt 5) { 'Faster' } elseif ($bootstrap[1949] -lt 0 -and $gain -lt -5) { 'Slower' } else { 'Inconclusive' }
[pscustomobject]@{Model=$Model;Status=$verdict;Rows=$ref.Rows;PreviousMs=(Get-Median $a.WallMs);CurrentMs=(Get-Median $b.WallMs);GainPct=$gain;Low=$bootstrap[49];High=$bootstrap[1949];Logs=$logs;ErrorText=''}
} catch {
    Write-Warning "$item failed. $_"
    [pscustomobject]@{Model=$item;Status='Failed';Rows=0;PreviousMs=0;CurrentMs=0;GainPct=0;Low=0;High=0;Logs=$logs;ErrorText=$_.Exception.Message}
}
}
$summary | Export-Csv "$root\summary.csv" -NoTypeInformation
$summary | Format-Table Model,Status,Rows,PreviousMs,CurrentMs,GainPct
Write-Host "Report in $root"
if ($summary | Where-Object Status -eq 'Failed') { throw 'A model failed verification. Inspect the logs.' }
