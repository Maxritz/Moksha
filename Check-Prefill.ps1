param(
    [string]$Model = 'E:\s1-mini-IQ3_M.gguf',
    [string]$PromptFile = "$env:TEMP\opencode\prompt512.txt",
    [int]$Threads = 12,
    [ValidateRange(10,30)][int]$Pairs = 10,
    [ValidateSet('IQ3','Attention','Both')][string]$Candidate = 'IQ3',
    [string]$FrozenExe = ''
)
$ErrorActionPreference = 'Stop'
$Model = (Resolve-Path -LiteralPath $Model).Path
$PromptFile = (Resolve-Path -LiteralPath $PromptFile).Path
if ($FrozenExe) { $FrozenExe = (Resolve-Path -LiteralPath $FrozenExe).Path }
$build = Join-Path $PSScriptRoot 'build-prefill'
cmake -S $PSScriptRoot -B $build -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { throw 'CMake configuration failed' }
cmake --build $build --config Release --target moksha test_prefill_tile pf_compare --parallel 6
if ($LASTEXITCODE) { throw 'Build failed' }
$bin = "$build\bin\Release"
if (!(Test-Path "$bin\moksha.exe")) { $bin = "$build\bin" }
$exe = "$bin\moksha.exe"
& "$bin\pf_compare.exe"
if ($LASTEXITCODE) { throw 'IQ3_S verification failed or CPU unsupported' }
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
$logs = Join-Path $build ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $logs | Out-Null
Write-Host "Logs in $logs"
function Measure-MokshaRun([string]$Binary,[string]$Mode,[string]$Name) {
    $packed = $Mode -eq 'candidate' -and $Candidate -ne 'IQ3'
    $iq = $Mode -eq 'candidate' -and $Candidate -ne 'Attention'
    $label = if ($packed) { 'packed4' } else { 'rows4' }
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $Binary
    $start.Arguments = '--model "' + $Model + '" --prompt-file "' + $PromptFile + '" --no-spec --max-tokens 24 --threads ' + $Threads + ' --seed 42'
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.EnvironmentVariables['MOKSHA_TRACE'] = '1'
    $start.EnvironmentVariables['MOKSHA_NO_PF_TILE'] = '0'
    $start.EnvironmentVariables['MOKSHA_PF_TILE4'] = [string][int]($Mode -ne 'reference')
    $start.EnvironmentVariables['MOKSHA_PF_GROUPED'] = '0'
    $start.EnvironmentVariables['MOKSHA_PF_DOT4'] = [string][int]$packed
    $start.EnvironmentVariables['MOKSHA_IQ3_X4'] = [string][int]$iq
    $start.EnvironmentVariables['MOKSHA_ATTN_ABLATE'] = '0'
    $p = [Diagnostics.Process]::Start($start)
    $err = $p.StandardError.ReadToEndAsync()
    $file = [IO.File]::Create("$logs\$Name.bin")
    try { $p.StandardOutput.BaseStream.CopyTo($file) } finally { $file.Dispose() }
    $p.WaitForExit()
    $log = $err.Result
    [IO.File]::WriteAllText("$logs\$Name.log",$log)
    if ($p.ExitCode -or !(Get-Item "$logs\$Name.bin").Length -or $log -match 'Decode error') { throw "Run failed in $Name" }
    if ($Mode -ne 'reference' -and $log -notmatch "$label active") { throw "No $Mode dispatch in $Name" }
    if ($iq -and $log -notmatch 'IQ3_S x4 active') { throw 'No IQ3_S batch dispatch for this model' }
    if ($log -notmatch 'Prefill\s+:\s+(\d+) tok in ([\d.]+) ms') { throw 'Missing prefill telemetry' }
    $n = [int]$Matches[1]
    $ms = [double]$Matches[2]
    if ($log -notmatch 'attn_batch\s+([\d.]+)') { throw 'Missing attention timing' }
    [pscustomobject]@{Run=$Name; Mode=$Mode; Rows=$n; WallMs=$ms; AttentionMs=[double]$Matches[1]; Hash=(Get-FileHash "$logs\$Name.bin").Hash}
}
if (!$FrozenExe) { $FrozenExe = $exe }
$ref = Measure-MokshaRun $FrozenExe 'reference' 'reference'
$results = foreach ($i in 0..$Pairs) {
    foreach ($mode in 'rows4','candidate') {
        $sample = Measure-MokshaRun $exe $mode "$mode-$i"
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
Write-Host "Candidate $Candidate"
$a = @($results | Where-Object Mode -eq 'rows4')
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
Write-Host "Median attention ms $(Get-Median $a.AttentionMs) -> $(Get-Median $b.AttentionMs)"
Write-Host "Paired time reduction $gain percent, bootstrap 95% CI [$($bootstrap[49]), $($bootstrap[1949])]"
if ($bootstrap[49] -le 0 -or $gain -le 5) { Write-Warning 'Keep rows4. Performance gate did not clear.' }
else { Write-Host "Performance gate cleared for this prompt. Tested $Candidate." }
