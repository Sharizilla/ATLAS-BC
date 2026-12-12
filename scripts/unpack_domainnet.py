"""Unpack DomainNet 4-domain HF parquet shards into plain JPEGs + manifest.json."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Optional

import pyarrow.parquet as pq
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.paths import get_data_root
from core.progress import AdaptiveProgress, add_progress_args


def load_class_names() -> list[str]:
    from huggingface_hub import hf_hub_download

    readme = Path(hf_hub_download("HongyiPeng/DomainNet_FL_by_domain", "README.md", repo_type="dataset"))
    meta = yaml.safe_load(readme.read_text(encoding="utf-8").split("---")[1])
    names_dict = meta["dataset_info"][0]["features"][1]["dtype"]["class_label"]["names"]
    return [names_dict[str(i)] for i in range(len(names_dict))]


def unpack_domainnet(
    data_root: Optional[str] = None,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> None:
    """Unpack DomainNet parquet shards into RGB JPEGs and manifest.json."""
    dn_root = get_data_root(data_root) / "domainnet"
    raw_dir = dn_root / "raw_parquet"
    img_root = dn_root / "images"
    manifest_path = dn_root / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Already unpacked: {len(data['records'])} records, {len(data['class_names'])} classes.")
        return

    class_names = load_class_names()
    records = []

    splits = [(dom, split) for dom in ("real", "clipart", "painting", "sketch") for split in ("train", "validation", "test")]
    for dom, split in AdaptiveProgress(splits, desc="Unpack DomainNet", no_tqdm=no_tqdm, log_interval=log_interval):
        pq_path = raw_dir / f"{dom}_{split}.parquet"
        if not pq_path.exists():
            raise FileNotFoundError(f"Missing parquet shard: {pq_path}")
        out_dir = img_root / dom / split
        out_dir.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(pq_path)
        img_col = table["image"].to_pylist()
        lbl_col = table["label"].to_pylist()
        for idx, (img_obj, lbl) in enumerate(zip(img_col, lbl_col)):
            raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            rel_path = f"images/{dom}/{split}/{idx:05d}.jpg"
            dst = dn_root / rel_path
            if not dst.exists():
                # Re-encode cleanly to RGB JPEG so downstream PIL loading is uniform and fast
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(dst, format="JPEG", quality=92)
            records.append(
                {
                    "domain": dom,
                    "split": split,
                    "label": int(lbl),
                    "class_name": class_names[int(lbl)],
                    "path": rel_path,
                }
            )
        print(f"Unpacked {dom}/{split}: {len(lbl_col)} images", flush=True)

    manifest_path.write_text(
        json.dumps({"class_names": class_names, "records": records}, indent=2),
        encoding="utf-8",
    )
    print(f"DomainNet manifest written: {len(records)} total images across {len(class_names)} classes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack DomainNet 4-domain parquet shards into JPEGs and manifest.json.")
    parser.add_argument("--data_root", type=str, default=None, help="Retrieval dataset root directory.")
    add_progress_args(parser)
    args = parser.parse_args()
    unpack_domainnet(data_root=args.data_root, no_tqdm=args.no_tqdm, log_interval=args.log_interval)


if __name__ == "__main__":
    main()
