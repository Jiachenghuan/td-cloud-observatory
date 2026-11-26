param(
    [Parameter(Mandatory=$true)][string]$AssetsDirectory,
    [string]$Proxy,
    [ValidateRange(1,20)][int]$MaxAttempts = 6
)
function Invoke-GhRead {
    param([string[]]$Arguments, [switch]$AllowNotFound)
    for ($attempt=1; $attempt -le $MaxAttempts; $attempt++) {
        $savedPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $result = & gh @Arguments 2>&1
        $code = $LASTEXITCODE
        $ErrorActionPreference = $savedPreference
        $text = ($result | ForEach-Object { $_.ToString() }) -join "`n"
        if ($code -eq 0) { return $text.Trim() }
        if ($AllowNotFound -and $text -match 'release not found|HTTP 404') { return $null }
        if ($attempt -lt $MaxAttempts) {
            Write-Host "GitHub read failed; retry $attempt/$MaxAttempts"
            Start-Sleep -Seconds ([Math]::Min([Math]::Pow(2,$attempt),30))
        }
    }
    throw "GitHub request failed after retries: $text"
}
function Publish-Research {
$ErrorActionPreference = 'Stop'
$repoPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$assetsPath = (Resolve-Path -LiteralPath $AssetsDirectory).ProviderPath
$manifestPath = Join-Path $repoPath 'release/research-2026-11-26/assets.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$validation = Get-Content -LiteralPath (Join-Path $repoPath 'release/research-2026-11-26/VALIDATION.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($validation.status -ne 'PASS_STANDALONE_REPRODUCTION' -or $validation.archive_sha256 -ne $manifest.archive.sha256) { throw 'Validated release receipt does not match assets' }
$repository = $manifest.repository
$tag = $manifest.tag
function Check-Exit([string]$label) { if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE)" } }

$account = Invoke-GhRead -Arguments @('api','user','--jq','.login')
Write-Host ('GitHub account: ' + $account)
$origin = git -C $repoPath remote get-url origin
Check-Exit 'Read origin'
if ($origin -ne "https://github.com/$repository.git") { throw 'Unexpected Git origin; check before publishing' }
$branch = git -C $repoPath branch --show-current
if ($branch -ne 'main') { throw 'The prepared checkout must be on main' }
$dirty = git -C $repoPath status --porcelain
if ($dirty) { throw 'Working tree has uncommitted files; review and commit them first' }
$head = git -C $repoPath rev-parse HEAD
Check-Exit 'Read commit'
foreach ($part in $manifest.parts) {
    $file = Join-Path $assetsPath $part.name
    if ((Get-Item -LiteralPath $file).Length -ne $part.bytes -or (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $part.sha256) { throw "Local asset mismatch: $($part.name)" }
}
git -c http.version=HTTP/1.1 -C $repoPath fetch origin main
Check-Exit 'Fetch remote main'
git -C $repoPath merge-base --is-ancestor origin/main HEAD
Check-Exit 'Remote main has advanced; integrate its changes before publishing'
$remoteBase = git -C $repoPath rev-parse origin/main
$existingTag = git -C $repoPath ls-remote --tags origin "refs/tags/$tag"
Check-Exit 'Check existing release tag'
if ($existingTag -and ($existingTag -split '\s+')[0] -ne $head) { throw 'Release tag already points to another commit; do not overwrite it' }

# Stage verified assets on a draft release before changing main.
$releaseText = Invoke-GhRead -Arguments @('release','view',$tag,'--repo',$repository,'--json','isDraft,tagName') -AllowNotFound
if (-not $releaseText) {
    gh release create $tag --repo $repository --draft --target $remoteBase --title 'Reproducible microwave-supervised research and paper (2026-11-26)' --notes-file (Join-Path $repoPath 'release/research-2026-11-26/RELEASE_NOTES.md')
    Check-Exit 'Create draft release'
} else {
    $existing = $releaseText | ConvertFrom-Json
    if (-not $existing.isDraft) { throw 'This release is already published. Verify its tag and assets rather than overwriting it.' }
}
$releaseId = Invoke-GhRead -Arguments @('release','view',$tag,'--repo',$repository,'--json','databaseId','--jq','.databaseId')
$localPython = Join-Path $repoPath '../.venv-sam31/Scripts/python.exe'
$uploadScript = Join-Path $repoPath 'scripts/upload_release_parts.py'
if (Test-Path -LiteralPath $localPython) {
    & $localPython -B $uploadScript --manifest $manifestPath --assets-dir $assetsPath --release-id $releaseId --attempts $MaxAttempts
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.12 -B $uploadScript --manifest $manifestPath --assets-dir $assetsPath --release-id $releaseId --attempts $MaxAttempts
} else {
    python -B $uploadScript --manifest $manifestPath --assets-dir $assetsPath --release-id $releaseId --attempts $MaxAttempts
}
Check-Exit 'Upload and remote SHA-256 verification'
$currentHead = git -C $repoPath rev-parse HEAD
Check-Exit 'Recheck prepared commit'
if ($currentHead -ne $head -or (git -C $repoPath status --porcelain)) { throw 'Local checkout changed during upload; keep release draft and rerun from a clean commit' }
git -c http.version=HTTP/1.1 -C $repoPath push origin HEAD:main
Check-Exit 'Push main'
gh release edit $tag --repo $repository --target $head --draft=false
Check-Exit 'Publish verified release'
$actual = gh api "repos/$repository/git/ref/heads/main" --jq '.object.sha'
Check-Exit 'Read remote main'
if ($actual -ne $head) { throw 'Remote main differs from the prepared commit' }
$tagCommit = gh api "repos/$repository/commits/$tag" --jq '.sha'
Check-Exit 'Read release tag'
if ($tagCommit -ne $head) { throw 'Release tag differs from the prepared commit' }
$published = gh release view $tag --repo $repository --json isDraft,url | ConvertFrom-Json
if ($published.isDraft) { throw 'Release remains a draft' }
$receipt = [ordered]@{ status='PUBLISHED'; commit=$head; tag=$tag; repository=$repository; release_url=$published.url; main_url="https://github.com/$repository/commit/$head"; utc=[DateTime]::UtcNow.ToString('o'); remote_asset_sha256_verified=$true }
[IO.File]::WriteAllText((Join-Path $assetsPath 'PUBLISH_RESULT.json'),($receipt | ConvertTo-Json),[Text.UTF8Encoding]::new($false))
Write-Host "Published main: https://github.com/$repository/commit/$head"
Write-Host "Release: $($published.url)"

}
# Use the existing user proxy only for this invocation; never rewrite OS settings.
$previousHttp = $env:HTTP_PROXY
$previousHttps = $env:HTTPS_PROXY
$chosenProxy = $Proxy
if (-not $chosenProxy -and -not $env:HTTPS_PROXY -and -not $env:HTTP_PROXY) {
    $settings = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
    if ($settings.ProxyEnable -eq 1 -and $settings.ProxyServer) {
        $entries = $settings.ProxyServer -split ';'
        $https = $entries | Where-Object { $_ -match '^https=' } | Select-Object -First 1
        $http = $entries | Where-Object { $_ -match '^http=' } | Select-Object -First 1
        if ($https) { $chosenProxy = ($https -split '=',2)[1] }
        elseif ($http) { $chosenProxy = ($http -split '=',2)[1] }
        elseif ($entries.Count -eq 1 -and $entries[0] -notmatch '=') { $chosenProxy = $entries[0] }
    }
}
try {
    if ($chosenProxy) {
        if ($chosenProxy -notmatch '://') { $chosenProxy = 'http://' + $chosenProxy }
        $env:HTTP_PROXY = $chosenProxy
        $env:HTTPS_PROXY = $chosenProxy
        $endpoint = [Uri]$chosenProxy
        Write-Host ('Using existing proxy: ' + $endpoint.Host + ':' + $endpoint.Port)
    }
    Publish-Research
} finally {
    $env:HTTP_PROXY = $previousHttp
    $env:HTTPS_PROXY = $previousHttps
}
