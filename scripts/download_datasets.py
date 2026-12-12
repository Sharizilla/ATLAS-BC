"""Download and unpack ALL 6 benchmark datasets and CLIP ViT-L/14 under ``$ATLAS_MODEL_ROOT`` and ``$ATLAS_DATA_ROOT``.

Assets fetched / verified:
1. openai/clip-vit-large-patch14 (768-D, 428M params, safetensors only) -> $ATLAS_MODEL_ROOT/clip-vit-large-patch14
2. DomainNet (HongyiPeng/DomainNet_FL_by_domain -> unpacked via scripts/unpack_domainnet.py) -> $ATLAS_DATA_ROOT/domainnet/
3. CUB-200-2011 (official Caltech release CUB_200_2011.tgz) -> $ATLAS_DATA_ROOT/cub200/CUB_200_2011/
4. Flickr30K Karpathy test split (clip-benchmark/wds_flickr30k test shards -> images/ + captions/) -> $ATLAS_DATA_ROOT/flickr30k/
5. MSCOCO-5K Karpathy test split (clip-benchmark/wds_mscoco_captions test/0..4.tar) -> $ATLAS_DATA_ROOT/mscoco5k/
6. Revisited Oxford 5k Medium (mteb/r-oxford-medium-multi) -> $ATLAS_DATA_ROOT/roxford5k/
7. Stanford Online Products (mteb/stanford-online-products) -> $ATLAS_DATA_ROOT/sop/
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import get_data_root, get_model_root
from core.progress import add_progress_args, print_stage, silence_external_progress


def download_clip_large(model_root: Optional[Path] = None) -> None:
    target = (model_root if model_root is not None else get_model_root()) / "clip-vit-large-patch14"
    if (target / "model.safetensors").exists() and (target / "config.json").exists():
        print(f"[SKIP] clip-vit-large-patch14 already exists at {target}")
        return
    print("[1/7] Downloading openai/clip-vit-large-patch14 (safetensors only)...")
    snapshot_download(
        repo_id="openai/clip-vit-large-patch14",
        local_dir=str(target),
        ignore_patterns=["*.msgpack", "*.h5", "tf_*", "flax_*", "pytorch_model.bin"],
    )
    print(f"[DONE] clip-vit-large-patch14 -> {target}")


def download_domainnet(
    data_root: Optional[Path] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> None:
    resolved_root = data_root if data_root is not None else get_data_root()
    target = resolved_root / "domainnet"
    manifest = target / "manifest.json"
    if manifest.exists() and (target / "images").exists():
        print(f"[SKIP] domainnet already unpacked at {target}")
        return
    raw_dir = target / "raw_parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print("[2/7] Downloading DomainNet parquet shards (HongyiPeng/DomainNet_FL_by_domain)...")
    allow = [
        f"data/{dom}_{spl}-*.parquet"
        for dom in ("real", "clipart", "painting", "sketch")
        for spl in ("train", "validation", "test")
    ]
    allow.extend([
        f"{dom}_{spl}.parquet"
        for dom in ("real", "clipart", "painting", "sketch")
        for spl in ("train", "validation", "test")
    ])
    snapshot_download(
        repo_id="HongyiPeng/DomainNet_FL_by_domain",
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=allow,
    )
    # Flatten parquet shards if placed under data/
    for pqf in list((raw_dir / "data").glob("*.parquet")) if (raw_dir / "data").exists() else []:
        dst = raw_dir / pqf.name
        if not dst.exists():
            pqf.replace(dst)
    from scripts.unpack_domainnet import unpack_domainnet

    unpack_domainnet(data_root=str(resolved_root), no_tqdm=no_tqdm, log_interval=log_interval)


def download_cub200(data_root: Optional[Path] = None) -> None:
    target = (data_root if data_root is not None else get_data_root()) / "cub200"
    if list(target.rglob("images.txt")):
        print(f"[SKIP] cub200 already exists at {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    tgz_path = target / "CUB_200_2011.tgz"
    url = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
    print(f"[3/7] Downloading CUB-200-2011 from {url}...")
    urllib.request.urlretrieve(url, tgz_path)
    print("  Extracting CUB_200_2011.tgz...")
    with tarfile.open(tgz_path, "r:gz") as tf:
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(path=target, filter="data")
        else:
            tf.extractall(path=target)
    tgz_path.unlink(missing_ok=True)
    print(f"[DONE] cub200 -> {target / 'CUB_200_2011'}")


def download_flickr30k(data_root: Optional[Path] = None) -> None:
    target = (data_root if data_root is not None else get_data_root()) / "flickr30k"
    img_dir = target / "images"
    cap_dir = target / "captions"
    if img_dir.exists() and cap_dir.exists() and len(list(img_dir.iterdir())) >= 1000:
        print(f"[SKIP] flickr30k already unpacked at {target}")
        return
    tar_dir = target / "_tars"
    tar_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    cap_dir.mkdir(parents=True, exist_ok=True)
    print("[4/7] Downloading clip-benchmark/wds_flickr30k test shard(s)...")
    local_tar = hf_hub_download(
        repo_id="clip-benchmark/wds_flickr30k",
        repo_type="dataset",
        filename="test/0.tar",
        local_dir=str(tar_dir),
    )
    with tarfile.open(local_tar, "r") as tf:
        grouped: dict[str, dict[str, bytes]] = {}
        for member in tf.getmembers():
            if not member.isfile():
                continue
            p = Path(member.name)
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            grouped.setdefault(p.stem, {})[p.suffix.lower()] = fobj.read()
        for stem, files in sorted(grouped.items()):
            img_ext = next((e for e in (".jpg", ".jpeg", ".png", ".webp") if e in files), None)
            txt_bytes = files.get(".txt")
            if img_ext is None or txt_bytes is None:
                continue
            (img_dir / f"{stem}{img_ext}").write_bytes(files[img_ext])
            (cap_dir / f"{stem}.txt").write_text(txt_bytes.decode("utf-8", errors="ignore"), encoding="utf-8")
    for p in tar_dir.rglob("*.tar"):
        p.unlink(missing_ok=True)
    print(f"[DONE] flickr30k -> {target}")


def download_mscoco5k(data_root: Optional[Path] = None) -> None:
    target = (data_root if data_root is not None else get_data_root()) / "mscoco5k"
    manifest = target / "manifest.json"
    if manifest.exists():
        print(f"[SKIP] mscoco5k already unpacked at {target}")
        return
    tar_dir = target / "_tars"
    img_dir = target / "images"
    tar_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    print("[5/7] Downloading clip-benchmark/wds_mscoco_captions test/0..4.tar...")
    items = []
    for shard in range(5):
        fname = f"test/{shard}.tar"
        local_tar = hf_hub_download(
            repo_id="clip-benchmark/wds_mscoco_captions",
            repo_type="dataset",
            filename=fname,
            local_dir=str(tar_dir),
        )
        print(f"  Unpacking {fname}...")
        with tarfile.open(local_tar, "r") as tf:
            grouped: dict[str, dict[str, bytes]] = {}
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                p = Path(member.name)
                stem = p.stem
                ext = p.suffix.lower()
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                grouped.setdefault(stem, {})[ext] = fobj.read()
            for stem, files in sorted(grouped.items()):
                img_ext = next((e for e in (".jpg", ".jpeg", ".png", ".webp") if e in files), None)
                txt_bytes = files.get(".txt")
                if img_ext is None or txt_bytes is None:
                    continue
                img_name = f"s{shard}_{stem}{img_ext}"
                (img_dir / img_name).write_bytes(files[img_ext])
                caps = [c.strip() for c in txt_bytes.decode("utf-8", errors="ignore").splitlines() if c.strip()]
                if caps:
                    items.append({"image": f"images/{img_name}", "captions": caps})
    manifest.write_text(json.dumps({"num_images": len(items), "items": items}, indent=2) + "\n", encoding="utf-8")
    # Clean tar cache to save disk space
    for p in tar_dir.rglob("*.tar"):
        p.unlink(missing_ok=True)
    print(f"[DONE] mscoco5k: {len(items)} images, {sum(len(x['captions']) for x in items)} captions -> {target}")


def download_parquet_benchmark(
    repo_id: str,
    subdir: str,
    files: list[str],
    tag: str,
    data_root: Optional[Path] = None,
) -> None:
    target = (data_root if data_root is not None else get_data_root()) / subdir
    target.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] Downloading {repo_id} -> {target}...")
    for fn in files:
        out_path = target / fn
        if out_path.exists() and out_path.stat().st_size > 1024:
            print(f"  [SKIP] {fn}")
            continue
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=fn,
            local_dir=str(target),
        )
    print(f"[DONE] {repo_id} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and unpack all 6 retrieval benchmarks and CLIP ViT-L/14.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["domainnet", "cub200", "flickr30k", "mscoco5k", "roxford5k", "sop"],
        choices=["domainnet", "cub200", "flickr30k", "mscoco5k", "roxford5k", "sop"],
        help="Subset of datasets to download/verify.",
    )
    parser.add_argument("--data_root", type=str, default=None, help="Override $ATLAS_DATA_ROOT for downloaded datasets.")
    parser.add_argument("--model_root", type=str, default=None, help="Override $ATLAS_MODEL_ROOT for downloaded models.")
    parser.add_argument("--skip_models", action="store_true", help="Skip downloading CLIP ViT-L/14 weights.")
    parser.add_argument("--skip_datasets", action="store_true", help="Skip downloading benchmark datasets.")
    add_progress_args(parser)
    args = parser.parse_args()
    silence_external_progress(args.no_tqdm)

    data_root = get_data_root(args.data_root)
    model_root = get_model_root(args.model_root)

    if not args.skip_models:
        print_stage(1, 2, "Preparing CLIP ViT-L/14 model assets")
        download_clip_large(model_root=model_root)
    if not args.skip_datasets:
        print_stage(2, 2, "Preparing all 6 retrieval benchmark datasets")
        if "domainnet" in args.datasets:
            download_domainnet(data_root=data_root, no_tqdm=args.no_tqdm, log_interval=args.log_interval)
        if "cub200" in args.datasets:
            download_cub200(data_root=data_root)
        if "flickr30k" in args.datasets:
            download_flickr30k(data_root=data_root)
        if "mscoco5k" in args.datasets:
            download_mscoco5k(data_root=data_root)
        if "roxford5k" in args.datasets:
            download_parquet_benchmark(
                repo_id="mteb/r-oxford-medium-multi",
                subdir="roxford5k",
                files=["corpus-00000-of-00001.parquet", "query-00000-of-00001.parquet", "qrels-00000-of-00001.parquet"],
                tag="6/7",
                data_root=data_root,
            )
        if "sop" in args.datasets:
            download_parquet_benchmark(
                repo_id="mteb/stanford-online-products",
                subdir="sop",
                files=["corpus-00000-of-00001.parquet", "query-00000-of-00001.parquet", "qrels-00000-of-00001.parquet"],
                tag="7/7",
                data_root=data_root,
            )
    print("All requested assets verified.")


if __name__ == "__main__":
    main()
