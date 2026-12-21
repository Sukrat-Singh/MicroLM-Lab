"""Build the uploadable notebook without importing model code."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
root = here.parents[1]
files = [root/'pyproject.toml', *sorted(root.glob('src/microlm/*.py')), *sorted(root.glob('tests/test_*.py'))]
sha = lambda data: hashlib.sha256(data).hexdigest()
manifest = ''.join(sorted(f'{sha(p.read_bytes())}  {p.relative_to(root)}\n' for p in files))
assert len(files) == 10 and sha(manifest.encode()) == '1dafc5fca5c505f666d0a79ede3369e38400404864a77cc0fd532edfaa3b5c7c'
archive = here/'gate1-source.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, path.relative_to(root))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and all(z.read(str(p.relative_to(root))) == p.read_bytes() for p in files)

intro = """# MicroLM Lab · Gate 1 CPU verification
Use a fresh **managed Google Colab, free CPU** runtime only. Confirm no paid compute, local connection, GPU or TPU. Keep the notebook private. Run all once. Disconnect and delete the runtime after the ZIP downloads, within 15 minutes of connecting.

This notebook contains the ten frozen source files and two verification scripts. It uses an isolated environment, no training and no Drive mount. The work deadline is 13 minutes from cell start, leaving two minutes for downloading and disconnecting. Return the ZIP even on failure. If automatic download fails, use the Files panel to retrieve the printed ZIP path."""
code = '''from google.colab import files
from pathlib import Path
import base64, hashlib, io, os, runpy, shutil, tempfile, time, zipfile

deadline = time.monotonic() + 780
if not Path("/content").is_dir() or not os.getenv("COLAB_RELEASE_TAG"):
    raise RuntimeError("Use a managed Colab runtime")
if Path("/dev/nvidia0").exists() or os.getenv("COLAB_GPU", "0") not in ("", "0") or any(os.getenv(k) for k in ("COLAB_TPU_ADDR", "TPU_NAME", "TPU_WORKER_ID")):
    raise RuntimeError("Select CPU only")
root = Path(tempfile.mkdtemp(prefix="gate1-", dir="/content"))
'''
for path in (archive, here/'probe.py', here/'remote.py'):
    data = path.read_bytes()
    if path.suffix == '.py':
        ast.parse(data)
    code += f'payload = base64.b64decode({base64.b64encode(data).decode()!r})\n'
    code += f'if hashlib.sha256(payload).hexdigest() != "{sha(data)}": raise ValueError("Invalid {path.name}")\n'
    code += f'(root / "{path.name}").write_bytes(payload)\n'
code += '''with zipfile.ZipFile(root/"gate1-source.zip") as snapshot:
    snapshot.extractall(root)
passed = runpy.run_path(str(root/"remote.py"))["verify"](root, deadline)
result = shutil.make_archive(str(root/"gate1-verification"), "zip", root/"evidence")
print(result, hashlib.sha256(Path(result).read_bytes()).hexdigest())
files.download(result)
if not passed:
    raise RuntimeError("Gate 1 incomplete or failed. Keep the evidence ZIP.")
'''
ast.parse(code)
cells = [dict(id="instructions", cell_type="markdown", metadata={}, source=intro.splitlines(True)),
         dict(id="verification", cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))]
notebook = dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"name":"python3", "display_name":"Python 3"}}, cells=cells)
(here/'MicroLM-Gate1.ipynb').write_text(json.dumps(notebook, indent=1)+'\n')
