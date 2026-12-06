[CmdletBinding()]
param(
    [int]$Port = 18775,
    [string]$Distro = 'Ubuntu',
    [switch]$Check,
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'
$explorationRoot = $PSScriptRoot
$explorationDistro = $Distro
if ($explorationRoot -match '^\\\\(?:wsl\.localhost|wsl\$)\\([^\\]+)(\\.*)?$') {
    $explorationDistro = $Matches[1]
    $explorationLinuxRoot = $Matches[2].Replace('\', '/')
} elseif ($explorationRoot -match '^[A-Za-z]:\\') {
    $explorationLinuxRoot = '/mnt/' + $explorationRoot.Substring(0, 1).ToLowerInvariant() + $explorationRoot.Substring(2).Replace('\', '/')
} else {
    throw 'Use a Windows drive or a WSL network path such as \\wsl.localhost\Ubuntu\home\lenovo\src\simjecture.'
}
$explorationPython = "$explorationLinuxRoot/.venv/bin/python"
if ($Check) {
    @'
from pathlib import Path
import conjecture_solver.scientific_exploration as goal
config = goal.FreeExplorationConfig(hypothesis_scope={"transport": "Periodic diffusion and damping"})
print(goal.__file__)
print(config.model_dump_json())
assert str(Path(goal.__file__).resolve()).startswith(str(Path.cwd() / "src"))
'@ | & wsl.exe -d $explorationDistro --cd $explorationLinuxRoot -- env "PYTHONPATH=$explorationLinuxRoot/src" $explorationPython -
} else {
    $explorationArgs = @('web', '--runs-root', "$explorationLinuxRoot/artifacts", '--port', "$Port")
    if ($NoOpen) { $explorationArgs += '--no-open' }
    & wsl.exe -d $explorationDistro --cd $explorationLinuxRoot -- env "PYTHONPATH=$explorationLinuxRoot/src" $explorationPython -m conjecture_solver.cli @explorationArgs
}
if ($LASTEXITCODE -ne 0) {
    throw "The free exploration launcher exited with code $LASTEXITCODE."
}
