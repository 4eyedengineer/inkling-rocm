#!/usr/bin/env python
"""Resumable multi-connection download of the Unsloth Inkling-2-Mini GGUF, verified against Hugging Face's SHA-256.

  python download_model.py --out models/Inkling-2-Mini-UD-Q8_K_XL.gguf [--quant UD-Q8_K_XL] [--conns 6]
        [--resume-from PARTIAL_FILE]
  python download_model.py --repo thinkingmachines/Inkling-2-Mini --file model-00001-of-00001.safetensors --out <path>

* Uses the `Mainline_Support/` files (same tensors as the root files, layout read by mainline llama.cpp).
* A single HF stream was measured at 4-6 MB/s on this machine; parallel ranged requests use the whole link.
* The file is pre-sized, written in place and resumable: a sidecar `.done` file lists finished 128 MiB segments.
* Finishes by hashing the whole file and comparing with the LFS oid reported by the Hub; renames only if it matches.
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

REPO = "unsloth/Inkling-2-Mini-GGUF"
SEG = 128 * 1024 * 1024


def api_info(quant, repo=None, file=None):
    """(path, size, sha256) of a file on the Hub: an Unsloth Mainline_Support GGUF by quant name, or any repo file."""
    if repo and file:
        d = file.rsplit("/", 1)[0] if "/" in file else ""
        url = f"https://huggingface.co/api/models/{repo}/tree/main" + (f"/{d}" if d else "")
        want = file
    else:
        url = f"https://huggingface.co/api/models/{REPO}/tree/main/Mainline_Support"
        want = None
    with urllib.request.urlopen(url, timeout=60) as r:
        for f in json.loads(r.read()):
            if (want and f["path"] == want) or (not want and f["path"].endswith(f"Inkling-2-Mini-{quant}.gguf_file")):
                return f["path"], f["size"], f.get("lfs", {}).get("oid")
    raise SystemExit(f"file not found: {want or quant}")


def fetch(url, start, end, dst, lock_free_handle):
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "inkling-rocm-download/1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status not in (200, 206):
                    raise IOError(f"HTTP {r.status}")
                pos = start
                while pos <= end:
                    chunk = r.read(min(4 * 1024 * 1024, end - pos + 1))
                    if not chunk:
                        raise IOError("short read")
                    lock_free_handle.seek(pos)
                    lock_free_handle.write(chunk)
                    pos += len(chunk)
                lock_free_handle.flush()
                return
        except Exception as e:  # noqa: BLE001 - retry any network error
            time.sleep(min(30, 2 ** attempt))
            err = e
    raise RuntimeError(f"segment {start}-{end} failed: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="UD-Q8_K_XL")
    ap.add_argument("--repo", default=None, help="download an arbitrary Hub repo file instead (needs --file)")
    ap.add_argument("--file", default=None, help="path of the file inside --repo")
    ap.add_argument("--conns", type=int, default=6)
    ap.add_argument("--resume-from", default=None, help="partial file from an interrupted hf download to continue from")
    a = ap.parse_args()

    path, size, sha = api_info(a.quant, a.repo, a.file)
    url = f"https://huggingface.co/{a.repo or REPO}/resolve/main/{path}"
    part = a.out + ".part"
    done_file = part + ".done"
    print(f"{path}: {size:,} bytes, sha256 {sha}", flush=True)

    done = set()
    if os.path.exists(done_file):
        done = {int(x) for x in open(done_file).read().split()}
    if a.resume_from and not os.path.exists(part):
        os.replace(a.resume_from, part)
        prefix = (os.path.getsize(part) // SEG - 1) * SEG    # re-download the last (possibly unflushed) segment
        done = {i * SEG for i in range(prefix // SEG)}
        print(f"adopted partial file, trusting the first {prefix:,} bytes", flush=True)
    mode = "r+b" if os.path.exists(part) else "w+b"
    with open(part, mode) as f:
        f.truncate(size)

    segs = [s for s in range(0, size, SEG) if s not in done]
    print(f"{len(segs)} segments of {SEG // 2**20} MiB to fetch with {a.conns} connections", flush=True)
    lock = threading.Lock()
    got = [0]
    t0 = time.time()

    handles = threading.local()

    def work(s):
        if not hasattr(handles, "f"):
            handles.f = open(part, "r+b")
        e = min(s + SEG, size) - 1
        fetch(url, s, e, part, handles.f)
        with lock:
            got[0] += e - s + 1
            done.add(s)
            open(done_file, "w").write(" ".join(map(str, sorted(done))))
            el = time.time() - t0
            print(f"  {len(done) * SEG / 2**30:6.2f} GiB / {size / 2**30:.2f} GiB   {got[0] / el / 1e6:5.1f} MB/s", flush=True)

    with ThreadPoolExecutor(a.conns) as ex:
        list(ex.map(work, segs))

    print("hashing ...", flush=True)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    if sha and h.hexdigest() != sha:
        raise SystemExit(f"SHA-256 MISMATCH: got {h.hexdigest()} expected {sha}; delete {done_file} and re-run to refetch")
    os.replace(part, a.out)
    if os.path.exists(done_file):
        os.remove(done_file)
    print(f"verified sha256 {sha}\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
