"""
Download the images of HARD and HARD-X from their original sources.

Usage:
    python scripts/download_images.py   # every image used by HARD, HARD-val and HARD-X

    # HARD only (train and validation)
    python scripts/download_images.py --annotations data/HARD/HARD.json data/HARD/HARD-val.json

    # HARD-X only
    python scripts/download_images.py --annotations data/HARD-X/HARD-X.json

    python scripts/download_images.py --sources BLINK RealXBench
    python scripts/download_images.py --image_root /path/to/images --workers 32

Images that could not be downloaded are listed in <image_root>/missing_images.txt.
"""

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO_ROOT, "data"))
ANNOTATIONS = ["HARD/HARD.json", "HARD/HARD-val.json", "HARD-X/HARD-X.json"]
HEADERS = {"User-Agent": "rotus-download-images"}

# Path prefix in the `image` field -> source name
PREFIXES = [
    ("TallyQA/", "TallyQA"),
    ("CoF/images/", "CoF"),
    ("ArxivQA/images/", "ArxivQA"),
    ("PixMoCounting/pixmo_img/", "PixMoCounting"),
    ("BLINK/", "BLINK"),
    ("RealXBench/images/", "RealXBench"),
    ("VisualPuzzles/images/", "VisualPuzzles"),
    ("VisualProbe/VisualProbe_Medium/", "VisualProbe"),
]


def source_of(path):
    for prefix, name in PREFIXES:
        if path.startswith(prefix):
            return name
    return None


def write_atomic(dst, data):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)


class RateLimited(Exception):
    pass


def fetch(url, retries=4, timeout=60):
    limited = False
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200 and r.content:
            # Flickr redirects removed photos to a "photo unavailable" placeholder
            if "photo_unavailable" in r.url or not r.headers.get("content-type", "").startswith("image/"):
                return None
            return r.content
        if r.status_code == 429 or r.status_code >= 500:
            limited = r.status_code == 429
            wait = r.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 5 * 2 ** attempt)
            continue
        return None
    if limited:
        raise RateLimited(url)
    return None


def download_urls(jobs, root, workers, desc, check=None):
    """jobs: list of (relative path, url). check(bytes) -> bool rejects bad downloads."""
    failed = []

    def one(job):
        rel, url = job
        try:
            data = fetch(url)
        except RateLimited:
            return rel
        if data is None or (check is not None and not check(data)):
            return rel
        write_atomic(os.path.join(root, rel), data)
        return None

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            if fut.result() is not None:
                failed.append(fut.result())
    return failed


def download_urls_politely(jobs, root, desc, check=None, delay=1.0, max_limited=3):
    """One request at a time, for hosts that limit request rates (Flickr). Stops after
    max_limited images in a row are refused with 429; running the script again resumes."""
    failed, limited = [], 0
    for i, (rel, url) in enumerate(tqdm(jobs, desc=desc)):
        try:
            data = fetch(url)
            limited = 0
        except RateLimited:
            data, limited = None, limited + 1
            if limited >= max_limited:
                print(f"\n[{desc}] the server is limiting requests (HTTP 429). {len(jobs) - i - 1} images were "
                      "not tried; run the script again later to download the rest.")
                return failed + [rel] + [r for r, _ in jobs[i + 1:]]
        if data is None or (check is not None and not check(data)):
            failed.append(rel)
        else:
            write_atomic(os.path.join(root, rel), data)
        time.sleep(delay)
    return failed


def is_image(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        return True
    except Exception:
        return False


def hf_file(repo, filename, cache):
    return hf_hub_download(repo, filename, repo_type="dataset", local_dir=os.path.join(cache, repo))


def remove_download(cache, repo, keep):
    if not keep:
        shutil.rmtree(os.path.join(cache, repo), ignore_errors=True)


# ==================== sources ====================

def get_tallyqa(paths, root, cache, args):
    # TallyQA/VG_100K/1.jpg -> https://cs.stanford.edu/people/rak248/VG_100K/1.jpg
    jobs = [(p, "https://cs.stanford.edu/people/rak248/" + p[len("TallyQA/"):]) for p in paths]
    return download_urls(jobs, root, args.workers, "TallyQA (Visual Genome)")


def get_cof(paths, root, cache, args):
    repo = "xintongzhang/CoF-RL-Data"
    print(f"[CoF] downloading images.zip (1.7 GB) from {repo}")
    archive = hf_file(repo, "images.zip", cache)
    want = {os.path.basename(p): p for p in paths}
    with zipfile.ZipFile(archive) as z:
        for name in tqdm(z.namelist(), desc="CoF (extract)"):
            rel = want.pop(os.path.basename(name), None)
            if rel is not None and not name.endswith("/"):
                write_atomic(os.path.join(root, rel), z.read(name))
    remove_download(cache, repo, args.keep_archives)
    return sorted(want.values())


def get_arxivqa(paths, root, cache, args):
    repo = "MMInstruction/ArxivQA"
    print(f"[ArxivQA] downloading images.tgz (8 GB) from {repo}")
    archive = hf_file(repo, "images.tgz", cache)
    want = {os.path.basename(p): p for p in paths}
    with tarfile.open(archive, "r|gz") as tar, tqdm(total=len(want), desc="ArxivQA (extract)") as bar:
        for member in tar:
            if not want:
                break
            rel = want.get(os.path.basename(member.name)) if member.isfile() else None
            if rel is not None:
                write_atomic(os.path.join(root, rel), tar.extractfile(member).read())
                del want[os.path.basename(member.name)]
                bar.update(1)
    remove_download(cache, repo, args.keep_archives)
    return sorted(want.values())


def get_pixmo(paths, root, cache, args):
    import pyarrow.parquet as pq

    repo = "allenai/pixmo-count"
    want = {os.path.basename(p)[:-len(".jpg")]: p for p in paths}
    urls = {}
    for split in ["train", "validation", "test"]:
        table = pq.read_table(hf_file(repo, f"data/{split}-00000-of-00001.parquet", cache),
                              columns=["image_url", "image_sha256"])
        for url, sha in zip(table.column("image_url").to_pylist(), table.column("image_sha256").to_pylist()):
            if sha in want:
                urls.setdefault(sha, url)
    remove_download(cache, repo, False)
    failed = [p for sha, p in want.items() if sha not in urls]
    jobs = [(want[sha], url) for sha, url in urls.items()]
    # The images are on Flickr, which limits request rates, so they are downloaded one at a time
    return failed + download_urls_politely(jobs, root, "PixMo-Count (Flickr)", is_image)


def get_blink(paths, root, cache, args):
    # BLINK/<task>/<idx>_<k>.jpg is image_<k> of the row with that idx, e.g. val_Counting_116_1.jpg
    import pyarrow.parquet as pq

    repo = "BLINK-Benchmark/BLINK"
    by_file = {}
    for p in paths:
        task, name = p.split("/")[1], os.path.basename(p)
        idx, k = name[: -len(".jpg")].rsplit("_", 1)
        split = idx.split("_", 1)[0]
        by_file.setdefault(f"{task}/{split}-00000-of-00001.parquet", []).append((p, idx, int(k)))
    failed = []
    for filename, items in tqdm(by_file.items(), desc="BLINK"):
        rows = {r["idx"]: r for r in pq.read_table(hf_file(repo, filename, cache)).to_pylist()}
        for rel, idx, k in items:
            image = (rows.get(idx) or {}).get(f"image_{k}")
            if image and image.get("bytes"):
                write_atomic(os.path.join(root, rel), image["bytes"])
            else:
                failed.append(rel)
    remove_download(cache, repo, False)
    return failed


def get_visualpuzzles(paths, root, cache, args):
    # VisualPuzzles/images/<id>.png is the image of the row with that id
    import pyarrow.parquet as pq

    repo = "neulab/VisualPuzzles"
    table = pq.read_table(hf_file(repo, "data/train-00000-of-00001.parquet", cache), columns=["id", "image"])
    images = dict(zip(map(str, table.column("id").to_pylist()), table.column("image").to_pylist()))
    failed = []
    for rel in tqdm(paths, desc="VisualPuzzles"):
        image = images.get(os.path.splitext(os.path.basename(rel))[0])
        if image and image.get("bytes"):
            write_atomic(os.path.join(root, rel), image["bytes"])
        else:
            failed.append(rel)
    remove_download(cache, repo, False)
    return failed


def copy_from_repo(repo, prefix, desc):
    """Images stored as files in a Hugging Face dataset repo: <prefix><path in repo>."""

    def get(paths, root, cache, args):
        files = [p[len(prefix):] for p in paths]
        print(f"[{desc}] downloading {len(files)} files from {repo}")
        local = snapshot_download(repo, repo_type="dataset", allow_patterns=files,
                                  local_dir=os.path.join(cache, repo), max_workers=args.workers)
        failed = []
        for rel, f in zip(paths, files):
            src = os.path.join(local, f)
            if os.path.isfile(src):
                os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
                shutil.copyfile(src, os.path.join(root, rel))
            else:
                failed.append(rel)
        remove_download(cache, repo, False)
        return failed

    return get


SOURCES = {
    "TallyQA": get_tallyqa,
    "CoF": get_cof,
    "ArxivQA": get_arxivqa,
    "PixMoCounting": get_pixmo,
    "BLINK": get_blink,
    "RealXBench": copy_from_repo("glowol/RealXBench", "RealXBench/", "RealXBench"),
    "VisualPuzzles": get_visualpuzzles,
    "VisualProbe": copy_from_repo("Mini-o3/VisualProbe_Medium", "VisualProbe/VisualProbe_Medium/", "VisualProbe"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", nargs="+", default=[os.path.join(DATA_ROOT, a) for a in ANNOTATIONS],
                        help="HARD / HARD-X json files whose images to download (missing files are skipped)")
    parser.add_argument("--image_root", default=os.path.join(DATA_ROOT, "images"))
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep_archives", action="store_true",
                        help="keep the CoF and ArxivQA archives after extraction")
    args = parser.parse_args()

    paths = set()
    for a in args.annotations:
        if os.path.exists(a):
            paths.update(x["image"] for x in json.load(open(a)))
            print(f"read {a}")
        else:
            print(f"skip {a} (not found)")
    if not paths:
        sys.exit("No annotations found. Download HARD and HARD-X first (see README).")

    todo = {}
    for p in sorted(paths):
        name = source_of(p)
        if name is None:
            print(f"unknown source for {p}")
        elif name in args.sources and not os.path.isfile(os.path.join(args.image_root, p)):
            todo.setdefault(name, []).append(p)
    print(f"{len(paths)} images in total, {sum(map(len, todo.values()))} to download")

    cache = os.path.join(args.image_root, ".downloads")
    failed = []
    for name in args.sources:
        if todo.get(name):
            print(f"\n== {name}: {len(todo[name])} images")
            failed += SOURCES[name](todo[name], args.image_root, cache, args)
    if not args.keep_archives:
        shutil.rmtree(cache, ignore_errors=True)

    missing = sorted(p for p in paths if source_of(p) in args.sources
                     and not os.path.isfile(os.path.join(args.image_root, p)))
    report = os.path.join(args.image_root, "missing_images.txt")
    if missing:
        with open(report, "w") as f:
            f.write("\n".join(missing) + "\n")
        print(f"\n{len(missing)} images could not be downloaded; listed in {report}")
        print("PixMo-Count images come from Flickr URLs: some may no longer be available, and the rest can be "
              "downloaded by running the script again later.")
    else:
        if os.path.exists(report):
            os.remove(report)
        print(f"\nAll images are in {args.image_root}")


if __name__ == "__main__":
    main()
