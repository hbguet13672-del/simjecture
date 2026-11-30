[CmdletBinding()]
param(
    [int]$Port = 18775,
    [switch]$Check,
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'
$explorationRoot = $PSScriptRoot
if ($explorationRoot -notmatch '^[A-Za-z]:\\') {
    throw 'The source directory must be on a Windows drive mounted in Ubuntu WSL.'
}
$explorationLinuxRoot = '/mnt/' + $explorationRoot.Substring(0, 1).ToLowerInvariant() + $explorationRoot.Substring(2).Replace('\', '/')
$explorationPython = '/home/lenovo/src/simjecture/.venv/bin/python'
if ($Check) {
    @'
from pathlib import Path
import conjecture_solver.goal_exploration as goal
config = goal.FreeExplorationConfig(hypothesis_scope={"transport": "Periodic diffusion and damping"})
print(goal.__file__)
print(config.model_dump_json())
assert str(Path(goal.__file__).resolve()).startswith(str(Path.cwd() / "src"))
'@ | & wsl.exe -d Ubuntu --cd $explorationLinuxRoot -- env "PYTHONPATH=$explorationLinuxRoot/src" $explorationPython -
} else {
    $explorationArgs = @('web', '--runs-root', "$explorationLinuxRoot/artifacts", '--port', "$Port")
    if ($NoOpen) { $explorationArgs += '--no-open' }
    & wsl.exe -d Ubuntu --cd $explorationLinuxRoot -- env "PYTHONPATH=$explorationLinuxRoot/src" $explorationPython -m conjecture_solver.cli @explorationArgs
}
if ($LASTEXITCODE -ne 0) {
    throw "The free exploration launcher exited with code $LASTEXITCODE."
}
