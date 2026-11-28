"""Download one named output file of a Kaggle notebook, following the paginated file listing.

    python kaggle/fetch_output.py <owner>/<kernel> <filename> <dest_dir>

The plain `kaggle kernels output --file-pattern` only searches the first page of outputs; a
notebook that writes many files can push the wanted file onto a later page.
The file is downloaded to a temporary name and moved into <dest_dir> only when complete.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

kernel, name, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
K = [sys.executable, "-m", "kaggle", "kernels"]
token = None
for page in range(200):
    cmd = K + ["files", kernel, "--page-size", "200"] + (["--page-token", token] if token else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    if re.search(rf"^{re.escape(name)}\s", out, re.M):
        tmp = Path(tempfile.mkdtemp())
        cmd = K + ["output", kernel, "-p", str(tmp), "--file-pattern", f"^{re.escape(name)}$", "-o", "-q",
                   "--page-size", "200"] + (["--page-token", token] if token else [])
        subprocess.run(cmd, check=False)
        got = list(tmp.rglob(name))
        if got and got[0].stat().st_size > 0:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got[0]), dest / name)
            print(f"downloaded {dest / name} ({(dest / name).stat().st_size / 1e6:.0f} MB) from page {page}")
            sys.exit(0)
        print("found in listing but download failed"); sys.exit(1)
    m = re.search(r"Next Page Token = (\S+)", out)
    if not m:
        break
    token = m.group(1)
print(f"{name} not found in {kernel} outputs"); sys.exit(1)
