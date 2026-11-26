# Remove only the verified temporary archive extraction, retaining generated evidence.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).ProviderPath
$deliveryDirectory = Join-Path $projectRoot 'output/research_sprint_20261125_20h'
$validationRoot = [IO.Path]::GetFullPath((Join-Path $projectRoot 'reproductions/final_archive_validation'))
$expectedParent = [IO.Path]::GetFullPath((Join-Path $projectRoot 'reproductions'))
if ([IO.Path]::GetDirectoryName($validationRoot) -ne $expectedParent) { throw 'Unexpected cleanup parent' }
$runtimeFile = Join-Path $deliveryDirectory 'PACKAGE_RUNTIME_VALIDATION.json'
$runtime = Get-Content -LiteralPath $runtimeFile -Raw -Encoding UTF8 | ConvertFrom-Json
$build = Get-Content -LiteralPath (Join-Path $deliveryDirectory 'PACKAGE_BUILD.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($runtime.status -ne 'PASS_EXTRACTED_PROJECT_RUNTIME_VALIDATION') { throw 'Runtime validation has not passed' }
if ([IO.Path]::GetFileName($build.file) -ne $build.file) { throw 'Archive must be a local delivery filename' }
$archive = Join-Path $deliveryDirectory $build.file
$archiveHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($archiveHash -ne $build.sha256 -or $archiveHash -ne $runtime.archive_sha256) { throw 'Archive hash mismatch' }
$resolvedRoot = (Resolve-Path -LiteralPath $validationRoot).ProviderPath
if ($resolvedRoot -ne $validationRoot -or -not $resolvedRoot.StartsWith($expectedParent + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Cleanup target escaped the intended workspace directory' }
$extractedProject = Join-Path $resolvedRoot 'Project'
if ([IO.Path]::GetFullPath($runtime.destination) -ne [IO.Path]::GetFullPath($extractedProject)) { throw 'Runtime receipt identifies another extraction' }
$topEntries = @(Get-ChildItem -LiteralPath $resolvedRoot -Force)
if ($topEntries.Count -ne 1 -or $topEntries[0].Name -ne 'Project') { throw 'Unexpected files next to the extracted project' }
$entries = @(Get-ChildItem -LiteralPath $resolvedRoot -Recurse -Force)
if (@($entries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -ne 0) { throw 'Refuse recursive cleanup through links' }
$inventoryFile = Join-Path $extractedProject 'PROJECT_CONTENTS.json'
if ((Get-FileHash -LiteralPath $inventoryFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $runtime.inventory_sha256) { throw 'Inventory hash mismatch' }
$inventory = Get-Content -LiteralPath $inventoryFile -Raw -Encoding UTF8 | ConvertFrom-Json
$expectedFiles = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
[void]$expectedFiles.Add('PROJECT_CONTENTS.json')
$checkedBytes = [long]0
foreach ($member in $inventory.members) {
    $path = [IO.Path]::GetFullPath((Join-Path $extractedProject $member.path))
    if (-not $path.StartsWith($extractedProject + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe inventory member' }
    $item = Get-Item -LiteralPath $path
    if ($item.Length -ne $member.bytes -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $member.sha256) { throw ('Extracted input changed: ' + $member.path) }
    [void]$expectedFiles.Add($member.path.Replace('\','/'))
    $checkedBytes += $item.Length
}
$extractedPrefix = $extractedProject + [IO.Path]::DirectorySeparatorChar
$allFiles = @($entries | Where-Object { -not $_.PSIsContainer })
foreach ($file in $allFiles) {
    if (-not $file.FullName.StartsWith($extractedPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected file outside Project' }
    $relative = $file.FullName.Substring($extractedPrefix.Length).Replace('\','/')
    if (-not $expectedFiles.Contains($relative) -and -not $relative.StartsWith('reproductions/')) { throw ('Unrecognized unique file; preserve it: ' + $relative) }
}
$generated = Join-Path $extractedProject 'reproductions'
$retained = Join-Path $deliveryDirectory 'release_runtime_evidence'
if (Test-Path -LiteralPath $retained) { throw 'Keep prior retained evidence; do not overwrite' }
Copy-Item -LiteralPath $generated -Destination $retained -Recurse
$saved = @()
$retainedBytes = [long]0
$generatedPrefix = $generated + [IO.Path]::DirectorySeparatorChar
foreach ($source in Get-ChildItem -LiteralPath $generated -Recurse -File) {
    $relative = $source.FullName.Substring($generatedPrefix.Length)
    $copy = Join-Path $retained $relative
    $digest = (Get-FileHash -LiteralPath $source.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ((Get-FileHash -LiteralPath $copy -Algorithm SHA256).Hash.ToLowerInvariant() -ne $digest) { throw 'Retained runtime evidence mismatch' }
    $retainedBytes += $source.Length
    $saved += [ordered]@{ path=$relative.Replace('\','/'); bytes=$source.Length; sha256=$digest }
}
$logicalBytes = [long](($allFiles | Measure-Object -Property Length -Sum).Sum)
$receipt = [ordered]@{ status='PREPARED_VERIFIED_DUPLICATE_CLEANUP'; archive_sha256=$archiveHash; runtime_receipt_sha256=(Get-FileHash -LiteralPath $runtimeFile -Algorithm SHA256).Hash.ToLowerInvariant(); verified_archive_files=$inventory.members.Count; verified_archive_bytes=$checkedBytes; target=$resolvedRoot; retained_evidence_directory=$retained; retained_evidence_files=$saved; retained_evidence_bytes=$retainedBytes; extracted_logical_bytes=$logicalBytes; net_duplicate_logical_bytes=$logicalBytes-$retainedBytes; net_duplicate_logical_GiB=($logicalBytes-$retainedBytes)/1GB; original_source_models_and_results_deleted=$false }
$encoding = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $deliveryDirectory 'RELEASE_VALIDATION_CLEANUP_PLAN.json'), ($receipt | ConvertTo-Json -Depth 8), $encoding)
# The literal absolute target above has been resolved and checked within project/reproductions.
Remove-Item -LiteralPath $resolvedRoot -Recurse -Force
if (Test-Path -LiteralPath $resolvedRoot) { throw 'Temporary extraction removal incomplete' }
$receipt.status='COMPLETE_VERIFIED_DUPLICATE_CLEANUP'
$receipt['UTC']=[DateTime]::UtcNow.ToString('o')
[IO.File]::WriteAllText((Join-Path $deliveryDirectory 'RELEASE_VALIDATION_CLEANUP.json'), ($receipt | ConvertTo-Json -Depth 8), $encoding)
$receipt | Select-Object status,net_duplicate_logical_GiB,verified_archive_files,retained_evidence_bytes | ConvertTo-Json
