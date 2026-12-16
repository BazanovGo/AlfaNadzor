# Run locally from PowerShell. Input is masked and never passed as a command argument.
$ErrorActionPreference = 'Stop'
$algoInput = Read-Host 'MOEX_ALGOPACK_KEY' -AsSecureString
try {
    if ($algoInput.Length -eq 0) { throw 'Empty key' }
    $algoValue = [System.Net.NetworkCredential]::new('', $algoInput).Password
    [Environment]::SetEnvironmentVariable('MOEX_ALGOPACK_KEY', $algoValue, 'User')
    [Environment]::SetEnvironmentVariable('MOEX_ALGOPACK_KEY', $algoValue, 'Process')
    Write-Output 'MOEX_ALGOPACK_KEY has been set in the user and current process environments.'
} finally {
    Remove-Variable -Name algoValue -ErrorAction SilentlyContinue
    $algoInput.Dispose()
}
