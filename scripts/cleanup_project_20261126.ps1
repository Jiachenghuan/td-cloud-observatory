# Execute only the inspected cleanup plan for this project.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$auditDir = Join-Path $projectRoot 'output/cleanup_20261126'
$plan = Get-Content -LiteralPath (Join-Path $auditDir 'CLEANUP_PLAN.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($plan.root -ne $projectRoot) { throw 'Plan belongs to a different workspace' }
$rootPrefix = $projectRoot.TrimEnd('\') + '\'
$prepared = @()
foreach ($entry in $plan.targets) {
    $target = [IO.Path]::GetFullPath((Join-Path $projectRoot $entry.path))
    if (-not $target.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Target escaped workspace' }
    if (-not (Test-Path -LiteralPath $target)) { throw "Missing planned target: $target" }
    $resolved = (Resolve-Path -LiteralPath $target).ProviderPath
    if ($resolved -ne $target) { throw 'Target path changed' }
    $item = Get-Item -LiteralPath $target -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refuse linked cleanup target' }
    if ($entry.kind -eq 'directory') {
        $linked = @(Get-ChildItem -LiteralPath $target -Force -Recurse | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
        if ($linked.Count) { throw 'Refuse links inside cleanup target' }
    }
    if ($entry.archive) {
        $archive = Join-Path $projectRoot $entry.archive
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.archive_sha256) { throw 'Retained archive changed' }
    }
    $prepared += [PSCustomObject]@{ path=$entry.path; absolute=$target; bytes=$entry.bytes; files=$entry.files; reason=$entry.reason; kind=$entry.kind }
}
$drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($projectRoot))
$freeBefore = $drive.AvailableFreeSpace
$removed = @()
foreach ($entry in $prepared) {
    # Each literal absolute target was resolved, bounded, and checked for links above.
    if ($entry.kind -eq 'directory') { Remove-Item -LiteralPath $entry.absolute -Recurse -Force }
    else { Remove-Item -LiteralPath $entry.absolute -Force }
    if (Test-Path -LiteralPath $entry.absolute) { throw 'Removal incomplete' }
    $removed += [PSCustomObject]@{ path=$entry.path; bytes=$entry.bytes; files=$entry.files; reason=$entry.reason }
}
$report = [ordered]@{ status='COMPLETE'; utc=[DateTime]::UtcNow.ToString('o'); targets=$removed.Count; files=($removed | Measure-Object -Property files -Sum).Sum; logical_bytes_removed=($removed | Measure-Object -Property bytes -Sum).Sum; volume_free_bytes_before=$freeBefore; volume_free_bytes_after=$drive.AvailableFreeSpace; removed=$removed; external_links_followed=$false; original_models_data_and_results_deleted=$false }
[IO.File]::WriteAllText((Join-Path $auditDir 'CLEANUP_EXECUTED.json'), ($report | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
$report | Select-Object status,targets,files,logical_bytes_removed,volume_free_bytes_before,volume_free_bytes_after | ConvertTo-Json
