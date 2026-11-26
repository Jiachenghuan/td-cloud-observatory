param(
    [Parameter(Mandatory=$true)][string]$AssetsDirectory
)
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

gh auth status
Check-Exit 'GitHub authentication'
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
git -C $repoPath fetch origin main
Check-Exit 'Fetch remote main'
git -C $repoPath merge-base --is-ancestor origin/main HEAD
Check-Exit 'Remote main has advanced; integrate its changes before publishing'
$remoteBase = git -C $repoPath rev-parse origin/main
$existingTag = git -C $repoPath ls-remote --tags origin "refs/tags/$tag"
Check-Exit 'Check existing release tag'
if ($existingTag -and ($existingTag -split '\s+')[0] -ne $head) { throw 'Release tag already points to another commit; do not overwrite it' }

# Stage verified assets on a draft release before changing main.
$previousErrorPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$releaseText = gh release view $tag --repo $repository --json isDraft,tagName 2>$null
$releaseLookupExit = $LASTEXITCODE
$ErrorActionPreference = $previousErrorPreference
if ($releaseLookupExit -ne 0) {
    gh release create $tag --repo $repository --draft --target $remoteBase --title 'Reproducible microwave-supervised research and paper (2026-11-26)' --notes-file (Join-Path $repoPath 'release/research-2026-11-26/RELEASE_NOTES.md')
    Check-Exit 'Create draft release'
} else {
    $existing = $releaseText | ConvertFrom-Json
    if (-not $existing.isDraft) { throw 'This release is already published. Verify its tag and assets rather than overwriting it.' }
}
$releaseId = gh release view $tag --repo $repository --json databaseId --jq '.databaseId'
Check-Exit 'Read draft release ID'
foreach ($part in $manifest.parts) {
    $remoteJson = gh api "repos/$repository/releases/$releaseId"
    Check-Exit 'Read draft assets'
    $release = $remoteJson | ConvertFrom-Json
    $found = @($release.assets | Where-Object name -eq $part.name)
    if (-not $found.Count) {
        gh release upload $tag (Join-Path $assetsPath $part.name) --repo $repository
        Check-Exit "Upload $($part.name)"
    }
}
$remoteJson = gh api "repos/$repository/releases/$releaseId"
Check-Exit 'Verify remote assets'
$release = $remoteJson | ConvertFrom-Json
foreach ($part in $manifest.parts) {
    $found = @($release.assets | Where-Object name -eq $part.name)
    if ($found.Count -ne 1 -or $found[0].size -ne $part.bytes -or $found[0].state -ne 'uploaded') { throw "Remote asset size/state mismatch: $($part.name)" }
    $expected = "sha256:$($part.sha256)"
    if ($found[0].digest -ne $expected) { throw "Remote SHA-256 mismatch or unavailable: $($part.name). Keep release draft for inspection." }
}
git -C $repoPath push origin HEAD:main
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
