[CmdletBinding()]
param(
    [string]$Python,
    [string]$ProfileDirectory = (Join-Path $env:LOCALAPPDATA 'MicScopeLab'),
    [ValidatePattern('^[0-9A-Fa-f]{40}$')]
    [string]$SigningThumbprint,
    [uri]$TimestampServer
)

$ErrorActionPreference = 'Stop'
$version = '1.8.1'
$modelHash = '10c95ea3eb9a7bb4cb8bddf6feb023250381008177ac162ce169694d05c317de'
$publisher = $null
if ($SigningThumbprint) {
    if (-not $TimestampServer -or $TimestampServer.Scheme -ne 'https') {
        throw 'Provide the approved HTTPS timestamp service for the signing certificate.'
    }
    $certificates = @(Get-ChildItem Cert:\CurrentUser\My,Cert:\LocalMachine\My -CodeSigningCert |
        Where-Object { $_.Thumbprint -eq $SigningThumbprint -and $_.HasPrivateKey })
    if (-not $certificates) { throw 'No code-signing certificate with that private key is available.' }
    $publisher = $certificates[0]
}

$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$allowed = @($identity, 'S-1-5-18', 'S-1-5-32-544')
$privateRoot = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($ProfileDirectory))
$localAppData = [IO.Path]::TrimEndingDirectorySeparator($env:LOCALAPPDATA)
if ([IO.Path]::GetDirectoryName($privateRoot) -ine $localAppData) {
    throw 'Choose a build profile directory directly under LocalAppData.'
}
New-Item -ItemType Directory -Path $privateRoot -Force | Out-Null
$acl = Get-Acl -LiteralPath $privateRoot
$extra = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) |
    Where-Object { $_.AccessControlType -eq 'Allow' -and $_.IdentityReference.Value -notin $allowed })
if ($extra -or ((Get-Item -LiteralPath $privateRoot).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Use a private build directory that is not a reparse point.'
}
$sourceRoot = Get-Item -LiteralPath $PSScriptRoot
$prefix = [IO.Path]::TrimEndingDirectorySeparator($privateRoot) + [IO.Path]::DirectorySeparatorChar
if (-not $sourceRoot.FullName.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Run the build from a reviewed source copy under the selected private build profile.'
}
for ($directory = $sourceRoot; $directory.FullName -ne $privateRoot; $directory = $directory.Parent) {
    $directoryAcl = Get-Acl -LiteralPath $directory.FullName
    $unexpected = @($directoryAcl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) |
        Where-Object { $_.AccessControlType -eq 'Allow' -and $_.IdentityReference.Value -notin $allowed })
    if ($unexpected -or ($directory.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "The source path has an untrusted directory: $($directory.FullName)"
    }
}
if (-not $Python) {
    $Python = Join-Path $privateRoot 'toolchain\Python31411\python.exe'
}
& $Python -I -c "import sys,platform; sys.exit(0 if sys.version_info[:3] == (3,14,11) and platform.machine().upper() == 'AMD64' and sys.platform == 'win32' else 1)"
if ($LASTEXITCODE -ne 0) { throw 'The Windows x64 lock requires CPython 3.14.11.' }

$uv = Join-Path $privateRoot 'toolchain\uv-0.14.0\uv.exe'
$uvHash = '6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646'
if ((Get-FileHash -LiteralPath $uv -Algorithm SHA256).Hash -ne $uvHash) {
    throw 'The private uv executable does not match the approved digest.'
}

$run = Join-Path $privateRoot ('MicScope-' + [guid]::NewGuid().ToString('N'))
$source = Join-Path $run 'source'
$candidateDir = Join-Path $run 'candidate'
$sampleDirectory = Join-Path $source 'examples\event_samples'
New-Item -ItemType Directory -Path (Join-Path $source 'assets'), $candidateDir, $sampleDirectory | Out-Null
$inputs = @('audio_analysis.py', 'capture.py', 'mic_scope.py', 'sound_events.py', 'spectrum.py',
    'wav_events.py', 'wav_event_dialog.py', 'wav_plots.py', 'scope_plots.py', 'ui_theme.py', 'release_inventory.py', 'release-requirements.lock',
    'assets\yamnet.tflite', 'assets\LICENSE-YAMNet.txt', 'examples\event_samples\yell.wav',
    'examples\event_samples\cough.wav', 'examples\event_samples\alarm.wav', 'examples\event_samples\siren.wav')
foreach ($relative in $inputs) {
    $inputFile = Get-Item -LiteralPath (Join-Path $PSScriptRoot $relative)
    if ($inputFile.PSIsContainer -or ($inputFile.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Invalid release input: $relative"
    }
    Copy-Item -LiteralPath $inputFile.FullName -Destination (Join-Path $source $relative)
}
if ((Get-FileHash -LiteralPath (Join-Path $source 'assets\yamnet.tflite') -Algorithm SHA256).Hash -ne $modelHash) {
    throw 'The YAMNet model does not match its approved SHA-256 digest.'
}

& $Python -I -m venv --without-pip (Join-Path $run 'venv')
if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated build environment.' }
$buildPython = Join-Path $run 'venv\Scripts\python.exe'
$lock = Join-Path $source 'release-requirements.lock'
& $uv --quiet --no-config --no-cache pip sync --python $buildPython --default-index https://pypi.org/simple --require-hashes --only-binary :all: $lock
if ($LASTEXITCODE -ne 0) { throw 'The locked build environment could not be installed.' }
& $buildPython -I -m pip check
if ($LASTEXITCODE -ne 0) { throw 'The locked build environment is inconsistent.' }

Push-Location -LiteralPath $source
try {
    $assets = Join-Path $source 'assets'
    $work = Join-Path $run 'work'
    $bundleArgs = @('--onefile', '--windowed', '--noupx', '--name', "Mic Scope $version",
        '--distpath', $candidateDir, '--workpath', $work, '--specpath', $work,
        '--add-data', "${assets}:assets", '--add-data', "${sampleDirectory}:examples/event_samples",
        '--collect-binaries', 'ai_edge_litert', 'mic_scope.py')
    & $buildPython -I -m PyInstaller @bundleArgs
    if ($LASTEXITCODE -ne 0) { throw 'The packaged build failed.' }
} finally {
    Pop-Location
}

$executable = Join-Path $candidateDir "Mic Scope $version.exe"
$smoke = Start-Process -FilePath $executable -ArgumentList '--self-test' -Wait -PassThru -WindowStyle Hidden
if ($smoke.ExitCode -ne 0) { throw "The packaged audio-model check failed ($($smoke.ExitCode))." }
if ($publisher) {
    $signing = @{ LiteralPath = $executable; Certificate = $publisher; IncludeChain = 'NotRoot';
                  HashAlgorithm = 'SHA256'; TimestampServer = $TimestampServer.AbsoluteUri }
    Set-AuthenticodeSignature @signing | Out-Null
    $signature = Get-AuthenticodeSignature -LiteralPath $executable
    if ($signature.Status -ne 'Valid' -or -not $signature.TimeStamperCertificate -or
        $signature.SignerCertificate.Thumbprint -ne $SigningThumbprint) {
        throw 'The executable failed publisher or timestamp verification.'
    }
}
& $buildPython -I (Join-Path $source 'release_inventory.py') $executable $source $version
if ($LASTEXITCODE -ne 0) { throw 'The release inventory could not be created.' }
$hash = (Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash.ToLowerInvariant()
"$hash  $(Split-Path -Leaf $executable)" | Set-Content -LiteralPath "$executable.sha256" -Encoding ascii
if (-not $publisher) { Write-Warning 'Unsigned local candidate. Distribution requires a valid timestamped Authenticode signature.' }
Write-Output "Candidate: $executable"
