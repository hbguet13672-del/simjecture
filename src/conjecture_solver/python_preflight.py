"""Check unconditional driver imports inside its actual execution environment."""

import re

# This runs in the selected interpreter, after mounts and environment setup. It
# reads the driver without executing it, then runs the unmodified program once.
PYTHON_PREFLIGHT = """
import ast, importlib.util, pathlib, runpy, sys, tokenize
program = sys.argv[1]
sys.path[0] = str(pathlib.Path(program).resolve().parent)
with tokenize.open(program) as stream:
    tree = ast.parse(stream.read(), filename=program)
modules = set()
for node in tree.body:
    if isinstance(node, ast.Import):
        modules.update(alias.name.split('.')[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        modules.add(node.module.split('.')[0])
missing = sorted(name for name in modules
                 if name not in sys.modules and importlib.util.find_spec(name) is None)
if missing:
    raise SystemExit('SIMJECTURE_RUNTIME_PREFLIGHT: missing Python modules: '
                     + ', '.join(missing)
                     + '. The driver has not started. Use a runtime containing these '
                       'dependencies or a compatible driver; no solver rerun is needed '
                       'to repair this environment error.')
sys.argv = sys.argv[1:]
runpy.run_path(program, run_name='__main__')
"""


def checked_python_argv(executable, argv):
    name = str(executable).rsplit("/", 1)[-1]
    if argv and str(argv[0]).endswith(".py") and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", name):
        return ("-c", PYTHON_PREFLIGHT, *argv)
    return argv
