"""
EviGuard Dataset Audit & Leak-Free Train / Validation / Held-Out Test Split Script
==================================================================================
1. Audits all images & labels in dataset/train and dataset/val.
2. Removes exact SHA-256 duplicates (e.g., val_real_frame_301.jpg <-> real_frame_301.jpg).
3. Groups background negatives (bg_neg_*) by perceptual dhash (<= 6 bits) so near-duplicate
   crops never cross split boundaries.
4. Partitions the 287 unique images cleanly into Train (70%), Val (15%), and Held-Out Test (15%)
   stratified across domain strata (exam_*, sample_*, bg_neg_*, real_frame_301).
5. Writes dataset/data.yaml (with test: test/images) and dataset/split_manifest.json.
"""

from collections import Counter, defaultdict
import glob
import hashlib
import json
import os
import random
import shutil
import cv2
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(ROOT, "dataset")
CLASS_NAMES = ["exam_chit", "cell_phone", "book"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(img, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return sum(2 ** i for i, v in enumerate(diff.flatten()) if v)


def read_label(lbl_path: str):
    if not lbl_path or not os.path.exists(lbl_path):
        return []
    boxes = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                boxes.append((int(parts[0]), line.strip()))
    return boxes


def source_group(filename: str) -> str:
    if filename.startswith("exam_"):
        return "exam_domain"
    if filename.startswith("bg_neg_"):
        return "bg_neg"
    if "sample_" in filename:
        return "composited_sample"
    return "real_webcam"


def assign_counts_proportional(n: int, targets=(0.70, 0.15, 0.15)):
    """Split integer n into (n_train, n_val, n_test) deterministically."""
    n_val = max(1, round(n * targets[1])) if n >= 6 else (1 if n >= 3 else 0)
    n_test = max(1, round(n * targets[2])) if n >= 6 else (1 if n >= 4 else 0)
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def main():
    random.seed(42)

    # 1. Collect all existing records from dataset/train and dataset/val
    records = []
    seen_hashes = {}
    removed_duplicates = []

    for orig_split in ["train", "val"]:
        img_dir = os.path.join(DATASET_DIR, orig_split, "images")
        lbl_dir = os.path.join(DATASET_DIR, orig_split, "labels")
        for ip in sorted(glob.glob(os.path.join(img_dir, "*"))):
            fname = os.path.basename(ip)
            stem = os.path.splitext(fname)[0]
            lp = os.path.join(lbl_dir, stem + ".txt")
            h = sha256_file(ip)
            if h in seen_hashes:
                removed_duplicates.append((f"{orig_split}/{fname}", seen_hashes[h]))
                continue
            seen_hashes[h] = f"{orig_split}/{fname}"
            boxes = read_label(lp)
            cls_sig = tuple(sorted(set(b[0] for b in boxes)))
            img = cv2.imread(ip)
            dh = dhash(img) if img is not None else 0
            records.append({
                "orig_split": orig_split,
                "filename": fname,
                "stem": stem,
                "img_bytes": open(ip, "rb").read(),
                "lbl_text": "\n".join(b[1] for b in boxes) + ("\n" if boxes else ""),
                "boxes": [b[0] for b in boxes],
                "cls_sig": cls_sig,
                "group": source_group(fname),
                "sha256": h,
                "dhash": dh,
            })

    print(f"Total scanned files: {len(records) + len(removed_duplicates)}")
    print(f"Removed exact SHA-256 duplicates ({len(removed_duplicates)}): {removed_duplicates}")
    print(f"Unique images retained: {len(records)}")

    # 2. Partition by group with stratification and cluster isolation for bg_neg
    split_assignments = {"train": [], "val": [], "test": []}

    # real_webcam (single frame: real_frame_301.jpg) -> train
    for r in records:
        if r["group"] == "real_webcam":
            split_assignments["train"].append(r)

    # exam_domain (50 unique images) & composited_sample (148 images): stratify by cls_sig
    for grp in ["exam_domain", "composited_sample"]:
        grp_recs = [r for r in records if r["group"] == grp]
        by_sig = defaultdict(list)
        for r in grp_recs:
            by_sig[r["cls_sig"]].append(r)

        # Target totals for each group
        n_tr_target, n_va_target, n_te_target = assign_counts_proportional(len(grp_recs))
        # Deterministic stratified allocation across class signatures
        assigned_grp = {"train": [], "val": [], "test": []}
        # Sort signatures smallest-first so rare combinations get represented cleanly
        for sig, items in sorted(by_sig.items(), key=lambda kv: (len(kv[1]), kv[0])):
            random.Random(42 + hash((grp, sig)) % 10000).shuffle(items)
            k = len(items)
            if k == 1:
                assigned_grp["train"].extend(items)
            elif k == 2:
                assigned_grp["train"].append(items[0])
                # Alternate between val and test to keep counts balanced
                if len(assigned_grp["val"]) <= len(assigned_grp["test"]):
                    assigned_grp["val"].append(items[1])
                else:
                    assigned_grp["test"].append(items[1])
            else:
                k_va = max(1, round(k * 0.15))
                k_te = max(1, round(k * 0.15))
                k_tr = k - k_va - k_te
                assigned_grp["train"].extend(items[:k_tr])
                assigned_grp["val"].extend(items[k_tr:k_tr + k_va])
                assigned_grp["test"].extend(items[k_tr + k_va:])

        # Rebalance exact group totals if rounding drifted by 1-2 items
        def rebalance(src, dst):
            # Move an item from a larger class signature if possible
            for i in range(len(assigned_grp[src]) - 1, -1, -1):
                assigned_grp[dst].append(assigned_grp[src].pop(i))
                return

        while len(assigned_grp["val"]) < n_va_target and len(assigned_grp["train"]) > n_tr_target:
            rebalance("train", "val")
        while len(assigned_grp["test"]) < n_te_target and len(assigned_grp["train"]) > n_tr_target:
            rebalance("train", "test")
        while len(assigned_grp["val"]) > n_va_target:
            rebalance("val", "train")
        while len(assigned_grp["test"]) > n_te_target:
            rebalance("test", "train")

        for sp in ["train", "val", "test"]:
            split_assignments[sp].extend(assigned_grp[sp])

    # bg_neg (88 images): group by dhash <= 6 connected components so near-duplicates never cross splits
    bg_recs = [r for r in records if r["group"] == "bg_neg"]
    n_bg = len(bg_recs)
    parent = list(range(n_bg))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n_bg):
        for j in range(i + 1, n_bg):
            if bin(bg_recs[i]["dhash"] ^ bg_recs[j]["dhash"]).count("1") <= 6:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    clusters = defaultdict(list)
    for i, r in enumerate(bg_recs):
        clusters[find(i)].append(r)

    cluster_list = list(clusters.values())
    random.Random(101).shuffle(cluster_list)
    # Sort descending by cluster size so greedy bin-packing hits exact targets (~62 / 13 / 13)
    cluster_list.sort(key=len, reverse=True)
    bg_tr, bg_va, bg_te = assign_counts_proportional(n_bg)
    bg_targets = {"train": bg_tr, "val": bg_va, "test": bg_te}
    bg_bins = {"train": [], "val": [], "test": []}

    for cl in cluster_list:
        # Place into split with largest remaining deficit ratio
        best_sp = max(
            ["val", "test", "train"],
            key=lambda s: (bg_targets[s] - len(bg_bins[s])) / max(bg_targets[s], 1)
        )
        bg_bins[best_sp].extend(cl)

    for sp in ["train", "val", "test"]:
        split_assignments[sp].extend(bg_bins[sp])

    # 3. Rebuild dataset/train, dataset/val, dataset/test cleanly
    for sp in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            d = os.path.join(DATASET_DIR, sp, sub)
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)

        for r in split_assignments[sp]:
            out_img = os.path.join(DATASET_DIR, sp, "images", r["filename"])
            out_lbl = os.path.join(DATASET_DIR, sp, "labels", r["stem"] + ".txt")
            with open(out_img, "wb") as f:
                f.write(r["img_bytes"])
            with open(out_lbl, "w", encoding="utf-8") as f:
                f.write(r["lbl_text"])

    # 4. Write dataset/data.yaml
    data_yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    data_cfg = {
        "path": "dataset",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 3,
        "names": CLASS_NAMES,
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)

    # 5. Compute and verify exact split statistics and zero leakage
    manifest = {
        "total_unique_images": len(records),
        "removed_duplicates": removed_duplicates,
        "splits": {},
        "leakage_checks": {},
    }

    split_hashes = {}
    split_bg_dhashes = {}
    print("\n=== FINAL MASTER DATASET SPLIT SUMMARY ===")
    for sp in ["train", "val", "test"]:
        recs = split_assignments[sp]
        pos_cnt = sum(1 for r in recs if len(r["boxes"]) > 0)
        neg_cnt = sum(1 for r in recs if len(r["boxes"]) == 0)
        cls_counts = Counter()
        grp_counts = Counter()
        for r in recs:
            grp_counts[r["group"]] += 1
            for c in r["boxes"]:
                cls_counts[CLASS_NAMES[c]] += 1
        split_hashes[sp] = set(r["sha256"] for r in recs)
        split_bg_dhashes[sp] = [r["dhash"] for r in recs if r["group"] == "bg_neg"]

        summary = {
            "images": len(recs),
            "positive_images": pos_cnt,
            "negative_images": neg_cnt,
            "total_instances": sum(cls_counts.values()),
            "class_instances": {name: cls_counts.get(name, 0) for name in CLASS_NAMES},
            "source_groups": dict(grp_counts),
            "files": sorted(r["filename"] for r in recs),
        }
        manifest["splits"][sp] = summary
        print(f"  {sp.upper():<5}: {summary['images']} imgs ({pos_cnt} pos, {neg_cnt} neg) | "
              f"boxes={summary['total_instances']} {summary['class_instances']} | sources={summary['source_groups']}")

    # Leakage verification
    tv = len(split_hashes["train"] & split_hashes["val"])
    tt = len(split_hashes["train"] & split_hashes["test"])
    vt = len(split_hashes["val"] & split_hashes["test"])
    bg_cross = 0
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        for h1 in split_bg_dhashes[s1]:
            for h2 in split_bg_dhashes[s2]:
                if bin(h1 ^ h2).count("1") <= 6:
                    bg_cross += 1
    manifest["leakage_checks"] = {
        "sha256_train_val": tv,
        "sha256_train_test": tt,
        "sha256_val_test": vt,
        "bg_neg_near_dup_cross_split": bg_cross,
    }
    print(f"Leakage check -> SHA256 overlaps: ({tv}, {tt}, {vt}), bg_neg dhash<=6 cross-split: {bg_cross}")

    manifest_path = os.path.join(DATASET_DIR, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
