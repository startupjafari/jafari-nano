# Authenticode signing on a Windows CI runner. Used only when the secrets exist
# (docs/release/SIGNING.md); without them the release is built unsigned.
#
#   pwsh scripts/release/windows-sign.ps1 import
#       WINDOWS_CERTIFICATE (base64 .pfx with the code signing certificate and its key) +
#       WINDOWS_CERTIFICATE_PASSWORD → Cert:\CurrentUser\My; exports
#       WINDOWS_CERT_THUMBPRINT to $GITHUB_ENV (Tauri signs with it, see build-desktop.sh).
#   pwsh scripts/release/windows-sign.ps1 sign <file>
#       signtool with that certificate, SHA-256 and an RFC 3161 timestamp
#       (WINDOWS_TIMESTAMP_URL, default DigiCert).
param(
    [Parameter(Mandatory = $true)][ValidateSet('import', 'sign')][string]$Mode,
    [string]$File
)
$ErrorActionPreference = 'Stop'

if ($Mode -eq 'import') {
    $pfx = Join-Path $env:RUNNER_TEMP 'jafari-signing.pfx'
    [IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($env:WINDOWS_CERTIFICATE))
    $password = ConvertTo-SecureString $env:WINDOWS_CERTIFICATE_PASSWORD -AsPlainText -Force
    $cert = Import-PfxCertificate -FilePath $pfx -CertStoreLocation Cert:\CurrentUser\My -Password $password
    Remove-Item $pfx
    if (-not $cert.HasPrivateKey) { throw 'the .pfx has no private key' }
    $env:WINDOWS_CERT_THUMBPRINT = $cert.Thumbprint  # for `sign` later in the same step
    "WINDOWS_CERT_THUMBPRINT=$($cert.Thumbprint)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    Write-Host "windows-sign: certificate $($cert.Subject), thumbprint $($cert.Thumbprint)"
    exit 0
}

if (-not $File) { throw 'usage: windows-sign.ps1 sign <file>' }
if (-not $env:WINDOWS_CERT_THUMBPRINT) { throw 'WINDOWS_CERT_THUMBPRINT is not set (run import first)' }
$signtool = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe' |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $signtool) { throw 'signtool.exe not found' }
$timestamp = if ($env:WINDOWS_TIMESTAMP_URL) { $env:WINDOWS_TIMESTAMP_URL } else { 'http://timestamp.digicert.com' }
& $signtool.FullName sign /sha1 $env:WINDOWS_CERT_THUMBPRINT /s My /fd sha256 /tr $timestamp /td sha256 $File
if ($LASTEXITCODE -ne 0) { throw "signtool sign failed ($LASTEXITCODE)" }
& $signtool.FullName verify /pa $File
if ($LASTEXITCODE -ne 0) { throw "signtool verify failed ($LASTEXITCODE)" }
