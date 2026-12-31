#Requires -Version 7.0

param(
    [ValidateSet('all', 'staged', 'history', 'working-tree')]
    [string]$Mode = 'all'
)

$ErrorActionPreference = 'Stop'

function Resolve-ApplicationPath {
    param([Parameter(Mandatory)][string]$Name)

    $path = @(Get-Command -Name $Name -CommandType Application -ErrorAction Stop)[0].Source
    if ($path -isnot [string] -or [string]::IsNullOrWhiteSpace($path) -or
        -not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Could not resolve '$Name' to an existing executable file."
    }
    $path
}

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory)][string]$Command,
        [Parameter(Mandatory)][string[]]$Arguments
    )

    $executable = Resolve-ApplicationPath -Name $Command
    & $executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command $($Arguments -join ' ') failed with exit code $LASTEXITCODE."
    }
}

function Get-GitleaksScannedBytes {
    param(
        [object[]]$ScanOutput,
        [int]$ExitCode,
        [switch]$GitScan,
        [switch]$AllowZeroBytes
    )

    if ($ExitCode -ne 0) {
        throw "Gitleaks scan failed with exit code $ExitCode."
    }

    $timestamp = '(?:(?:1[0-2]|[1-9]):[0-5][0-9](?:AM|PM)\s+)?'
    $commitPattern = '^{0}INF\s+[0-9]+\s+commits?\s+scanned\.$' -f $timestamp
    $summary = $null
    $summaryCount = 0
    foreach ($outputLine in $ScanOutput) {
        $line = (([string]$outputLine) -replace '\x1B(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1B]*(?:\x07|\x1B\\)|[ -/]*[0-~])', '').Trim()
        if ($line -match '(?i)(?:^|\s)(?:WRN|ERR)(?:\s|$)') {
            throw 'Gitleaks reported a warning or error during the scan.'
        }
        if ($GitScan -and $line -cmatch $commitPattern) {
            continue
        }
        if ($line -match '(?i)\bscanned\b|scanned~') {
            $summaryCount++
            $summary = $line
        }
    }
    if ($summaryCount -ne 1) {
        throw 'Gitleaks must report exactly one byte scan summary.'
    }

    $summaryPrefix = $timestamp + 'INF\s+scanned\s+~'
    if ($GitScan -and $AllowZeroBytes) {
        # Gitleaks renders the zero display without a unit for an empty Git scan.
        $summary = $summary -creplace ('^(' + $summaryPrefix + '0\s+bytes)\s+\(0\)(?=\s+in\s+|$)'), '$1 (0 bytes)'
    }
    $durationToken = '(?<int>[0-9]+)(?:\.(?<frac>[0-9]+))?(?<unit>ns|\u00b5s|us|ms|s|m|h)'
    $summaryPattern = '^' + $summaryPrefix + '(?<bytes>[0-9]+)\s+bytes' +
        '(?:\s+\((?<dispVal>[0-9]+(?:\.[0-9]{1,2})?)\s+(?<dispUnit>bytes|KB|MB|GB|TB)\))?' +
        '(?:\s+in\s+(?<dur>(?:' + $durationToken + ')+))?$'
    $summaryMatch = [regex]::Match($summary, $summaryPattern)
    $invariant = [Globalization.CultureInfo]::InvariantCulture
    $integerStyle = [Globalization.NumberStyles]::None
    $decimalStyle = [Globalization.NumberStyles]::AllowDecimalPoint
    $byteCount = 0L
    if (-not $summaryMatch.Success -or
        -not [Int64]::TryParse($summaryMatch.Groups['bytes'].Value, $integerStyle, $invariant, [ref]$byteCount)) {
        throw 'Gitleaks reported a malformed byte scan summary.'
    }
    if ($byteCount -eq 0 -and -not $AllowZeroBytes) {
        throw 'Gitleaks scanned zero bytes when a positive byte count was required.'
    }

    $displayUnit = $summaryMatch.Groups['dispUnit'].Value
    $displayValue = $summaryMatch.Groups['dispVal'].Value
    if ($displayUnit -ceq 'bytes') {
        $displayBytes = 0L
        if ($byteCount -ge 1000 -or
            -not [Int64]::TryParse($displayValue, $integerStyle, $invariant, [ref]$displayBytes) -or
            $displayBytes -ne $byteCount) {
            throw 'Gitleaks reported an inconsistent byte display value.'
        }
    }
    elseif ($displayUnit) {
        $displayUnits = @('bytes', 'KB', 'MB', 'GB', 'TB')
        $displayScales = @(1d, 1000d, 1000000d, 1000000000d, 1000000000000d)
        $unitIndex = 0
        while ($unitIndex -lt $displayUnits.Count - 1 -and $byteCount -ge $displayScales[$unitIndex + 1]) {
            $unitIndex++
        }
        $displayNumber = 0d
        if ($displayUnit -cne $displayUnits[$unitIndex] -or
            -not [decimal]::TryParse($displayValue, $decimalStyle, $invariant, [ref]$displayNumber) -or
            [Math]::Abs($displayNumber - ([decimal]$byteCount / $displayScales[$unitIndex])) -gt 0.005d) {
            throw 'Gitleaks reported an inconsistent byte display value.'
        }
    }

    if ($summaryMatch.Groups['dur'].Success) {
        $nanosecondScales = @{ ns = 1; us = 1000; 'µs' = 1000; ms = 1000000;
            s = 1000000000; m = 60000000000; h = 3600000000000 }
        $totalNs = [bigint]::Zero
        foreach ($token in [regex]::Matches($summaryMatch.Groups['dur'].Value, $durationToken)) {
            $multiplier = [bigint]$nanosecondScales[$token.Groups['unit'].Value]
            $tokenNs = [bigint]::Parse($token.Groups['int'].Value, $integerStyle, $invariant) * $multiplier
            $fraction = $token.Groups['frac']
            if ($fraction.Success) {
                $scale = [bigint]::Pow(10, $fraction.Length)
                $fracScaled = [bigint]::Parse($fraction.Value, $integerStyle, $invariant) * $multiplier
                if ($fracScaled % $scale -ne 0) {
                    throw 'Gitleaks reported a scan duration with a fractional nanosecond.'
                }
                $tokenNs += $fracScaled / $scale
            }
            $totalNs += $tokenNs
            if ($totalNs -gt [bigint][Int64]::MaxValue) {
                throw 'Gitleaks reported a scan duration outside the Int64 nanosecond range.'
            }
        }
    }

    $byteCount
}

function Invoke-IsolatedGitleaks {
    param(
        [Parameter(Mandatory)][string[]]$Arguments,
        [switch]$GitScan,
        [switch]$AllowZeroBytes
    )

    $gitleaks = Resolve-ApplicationPath -Name gitleaks
    $PSNativeCommandUseErrorActionPreference = $false
    $previousConfigPath = $env:GITLEAKS_CONFIG
    $previousConfigToml = $env:GITLEAKS_CONFIG_TOML
    $isolationDirectory = $null
    try {
        $isolationDirectory = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "krishimitra-gitleaks-$([guid]::NewGuid())")
        $configPath = Join-Path $isolationDirectory.FullName 'gitleaks.toml'
        $ignoreDirectory = Join-Path $isolationDirectory.FullName 'ignore'
        [IO.File]::WriteAllText($configPath, "[extend]`nuseDefault = true`n")
        $null = [IO.Directory]::CreateDirectory($ignoreDirectory)
        $env:GITLEAKS_CONFIG = $null
        $env:GITLEAKS_CONFIG_TOML = $null
        $scanOutput = @(& $gitleaks @Arguments --config $configPath --gitleaks-ignore-path $ignoreDirectory `
            --ignore-gitleaks-allow --redact 2>&1)
        $scanExitCode = $LASTEXITCODE
    }
    finally {
        $env:GITLEAKS_CONFIG = $previousConfigPath
        $env:GITLEAKS_CONFIG_TOML = $previousConfigToml
        if ($null -ne $isolationDirectory) {
            [IO.Directory]::Delete($isolationDirectory.FullName, $true)
        }
    }
    $byteCount = Get-GitleaksScannedBytes -ScanOutput $scanOutput -ExitCode $scanExitCode `
        -GitScan:$GitScan -AllowZeroBytes:$AllowZeroBytes
    Write-Output "Gitleaks scanned ~$byteCount bytes."
}

# Preserve Git's NUL-delimited paths, including spaces and Unicode.
function Get-GitFilePaths {
    param([Parameter(Mandatory)][string[]]$Arguments)

    $git = Resolve-ApplicationPath -Name git
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new($git)
    $startInfo.WorkingDirectory = (Get-Location).ProviderPath
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.StandardOutputEncoding = [System.Text.UTF8Encoding]::new($false, $true)
    foreach ($argument in @('ls-files', '-z') + $Arguments) {
        $startInfo.ArgumentList.Add($argument)
    }
    $process = [System.Diagnostics.Process]::Start($startInfo)
    try {
        $output = $process.StandardOutput.ReadToEnd()
        $process.WaitForExit()
        if ($process.ExitCode -ne 0) {
            throw "git ls-files failed with exit code $($process.ExitCode)."
        }
        $output.Split([char]0, [System.StringSplitOptions]::RemoveEmptyEntries)
    }
    finally {
        $process.Dispose()
    }
}

function Get-RegularScanFile {
    param([Parameter(Mandatory)][string]$GitPath)

    $segments = $GitPath.Split('/')
    if ([IO.Path]::IsPathRooted($GitPath) -or $GitPath.Contains('\') -or
        $segments -contains '..' -or $segments -contains '.' -or $segments -contains '') {
        throw 'Git returned an unsafe scan path.'
    }
    $path = (Get-Location).ProviderPath
    foreach ($segment in $segments) {
        $path = Join-Path $path $segment
        try {
            $item = Get-Item -LiteralPath $path -Force
        }
        catch [System.Management.Automation.ItemNotFoundException] {
            return
        }
        # A link or junction could lead outside the selected Git paths.
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            return
        }
    }
    if ($item -is [IO.FileInfo]) {
        $item
    }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($Mode -in @('staged', 'history')) {
        $insideWorkTree = Invoke-CheckedCommand git @('rev-parse', '--is-inside-work-tree')
        if ($insideWorkTree -cne 'true') {
            throw 'Gitleaks Git scans require a Git work tree.'
        }

        if ($Mode -eq 'staged') {
            $stagedPaths = @(Invoke-CheckedCommand git @('diff', '--cached', '--name-only'))
            $hasStagedContent = $false
            if ($stagedPaths.Count -gt 0) {
                $stagedStats = @(Invoke-CheckedCommand git @('diff', '--cached', '--numstat', '--no-color',
                    '--no-ext-diff', '--no-textconv'))
                if ($stagedStats.Count -eq 0 -or @($stagedStats -notmatch '^(?:[0-9]+\t[0-9]+|-\t-)\t').Count -gt 0) {
                    throw 'Git did not report valid statistics for the staged paths.'
                }
                # Numstat reports text line changes and marks binary content changes with two dashes.
                $hasStagedContent = @($stagedStats -match '^(?:[1-9][0-9]*\t|[0-9]+\t[1-9][0-9]*\t|-\t-\t)').Count -gt 0
            }
            # Empty and metadata-only staged diffs can legitimately scan zero bytes.
            Invoke-IsolatedGitleaks -Arguments @('git', '--staged', '--pre-commit') `
                -GitScan -AllowZeroBytes:(-not $hasStagedContent)
        }
        else {
            $commitCountOutput = @(Invoke-CheckedCommand git @('rev-list', '--all', '--count'))
            $commitCount = 0L
            if ($commitCountOutput.Count -ne 1 -or -not [Int64]::TryParse($commitCountOutput[0],
                [Globalization.NumberStyles]::None, [Globalization.CultureInfo]::InvariantCulture, [ref]$commitCount)) {
                throw 'Git did not report a valid count of commits.'
            }
            Invoke-IsolatedGitleaks -Arguments @('git', '--log-opts=--all --diff-merges=first-parent') `
                -GitScan -AllowZeroBytes:($commitCount -eq 0)
        }
        return
    }

    foreach ($path in @('.env.example', 'model/manifest.json')) {
        if (Test-Path -LiteralPath $path -PathType Container) {
            throw "The scan exception '$path' must be a file, not a directory."
        }
    }

    $requiredFiles = @(
        '.gitignore'
        '.dockerignore'
        '.gitattributes'
        '.editorconfig'
        '.env.example'
        '.pre-commit-config.yaml'
        'AGENTS.md'
        'SECURITY.md'
        'README.md'
        'scripts/check.ps1'
    )
    foreach ($path in $requiredFiles) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Missing required safeguard file: $path"
        }
    }

    Invoke-CheckedCommand git @('--no-optional-locks', 'status', '--short', '--untracked-files=all')

    $candidates = @(Get-GitFilePaths -Arguments @('--cached', '--others', '--exclude-standard'))
    $ignoredTracked = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($path in Get-GitFilePaths -Arguments @('--cached', '--ignored', '--exclude-standard')) {
        $null = $ignoredTracked.Add($path)
    }

    # Protect sensitive paths independently of ignore rules, including force-added files.
    $protectedDirectories = '(?:^|/)(?:\.git|\.venv[^/]*|node_modules|secrets|data|datasets|uploads|private|kyc-documents|artifacts|checkpoints|runs|wandb|tmp|\.local)(?:/|$)'
    $protectedNames = '(?:^|/)(?:\.env[^/]*|\.npmrc|\.pypirc|(?:credentials|service-account)[^/]*\.json|google-services\.json|GoogleService-Info\.plist|(?:key|keystore|local)\.properties)(?:/|$)'
    $protectedExtensions = '\.(?:pem|key|p12|pfx|jks|keystore|mobileprovision|cer|crt|p8|provisionprofile|xcconfig\.local|onnx|pt|pth|safetensors|tflite|ckpt|h5|hdf5|keras|sqlite[^/]*|db|log|har|dump|bak|swp|jpg|jpeg|png|webp|gif|bmp|tiff?|heic|avif)$'
    $scanDirectory = $null
    try {
        $scanDirectory = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "krishimitra-scan-$([guid]::NewGuid())")
        $scanRoot = Join-Path $scanDirectory.FullName 'source'
        $null = [IO.Directory]::CreateDirectory($scanRoot)
        $copied = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        foreach ($path in $candidates) {
            $isEnvExample = $path -ceq '.env.example'
            $isModelManifest = $path -ceq 'model/manifest.json'
            if ($path -match '^(?:\.env\.example|model/manifest\.json)(?:/|$)' -and
                -not ($isEnvExample -or $isModelManifest)) {
                throw 'Git returned a case variant or directory descendant of a scan exception. Use the exact file paths .env.example and model/manifest.json.'
            }
            if ($ignoredTracked.Contains($path) -or -not $copied.Add($path)) {
                continue
            }
            if (-not $isEnvExample -and (
                $path -match $protectedDirectories -or $path -match $protectedNames -or
                $path -match $protectedExtensions -or
                ($path -match '^model/' -and -not $isModelManifest))) {
                continue
            }
            $file = Get-RegularScanFile -GitPath $path
            if ($null -eq $file) {
                continue
            }
            $destination = Join-Path $scanRoot $path
            $null = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination))
            [IO.File]::Copy($file.FullName, $destination)
        }
        if (-not (Test-Path -LiteralPath (Join-Path $scanRoot '.env.example') -PathType Leaf)) {
            throw 'The root .env.example must be a scannable Git candidate.'
        }

        Invoke-IsolatedGitleaks -Arguments @('dir', $scanRoot, '--no-color')
    }
    finally {
        if ($null -ne $scanDirectory) {
            [IO.Directory]::Delete($scanDirectory.FullName, $true)
        }
    }

    if ($Mode -eq 'working-tree') { return }

    if (Test-Path -LiteralPath 'web/package.json' -PathType Leaf) {
        Invoke-CheckedCommand npm @('--prefix', 'web', 'run', 'lint')
        Invoke-CheckedCommand npm @('--prefix', 'web', 'test')
        Invoke-CheckedCommand npm @('--prefix', 'web', 'run', 'build')
    }
    if (Test-Path -LiteralPath 'api/tests' -PathType Container) {
        Invoke-CheckedCommand python @('-m', 'pytest', 'api/tests')
        Invoke-CheckedCommand python @('-m', 'ruff', 'check', 'api')
        Invoke-CheckedCommand python @('-m', 'pip_audit', '-r', 'api/requirements.txt')
    }
    if (Test-Path -LiteralPath '.venv-ml' -PathType Container) {
        $mlPython = if ($IsWindows) { '.venv-ml/Scripts/python.exe' } else { '.venv-ml/bin/python' }
        Invoke-CheckedCommand (Resolve-Path -LiteralPath $mlPython).Path @('-m', 'ml.check_ml')
    }
}
finally {
    Pop-Location
}
