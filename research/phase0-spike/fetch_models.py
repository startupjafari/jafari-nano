"""Download Phase 0 spike models into ~/.cache/jafari-nano/models (outside the repo)."""
import os, pathlib, sys, time
from huggingface_hub import hf_hub_download

HERE = pathlib.Path(__file__).parent
DEST = pathlib.Path(os.environ.get("JN_MODELS", pathlib.Path.home() / ".cache/jafari-nano/models"))

LISTS = sys.argv[1:] or ["models.txt"]

for line in (l for f in LISTS for l in (HERE / f).read_text().splitlines()):
    if not line.strip() or line.startswith("#"):
        continue
    repo, fname, *_ = line.split()
    t = time.time()
    path = hf_hub_download(repo, fname, local_dir=DEST)
    print(f"{fname}: {os.path.getsize(path)/1e6:.0f} MB in {time.time()-t:.0f}s", flush=True)
