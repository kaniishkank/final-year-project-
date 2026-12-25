"""
Track 1 Helper: Session-Separated Dataset Versioning & Provenance Validator.
Groups images by capture session / clip stem (and perceptual dhash clusters) rather than random
adjacent frames so frames from the same recording never leak across train/val/test splits.
Validates labels against dataset/data.yaml, treats unlabelled distractor images cleanly as
background negatives, and writes a versioned manifest (split_manifest_v2.json by default).
"""

import argparse
from collections import Counter, defaultdict
import glob
import hashlib
import json
import os
import re
import shutil
from typing import Dict, Any, List, Optional, Tuple
import cv2
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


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


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def infer_session_key(filename: str, explicit_session_map: Optional[Dict[str, str]] = None) -> str:
    """
    Infers capture session / clip group ID from filename so all frames from one recording stay
    in the same split (e.g., sess01_f0023.jpg -> sess01, bg_neg_train_001.jpg -> bg_neg_train_001).
    """
    if explicit_session_map and filename in explicit_session_map:
        return str(explicit_session_map[filename])
    stem = os.path.splitext(os.path.basename(filename))[0]
    m_clip = re.match(r"^([A-Za-z0-9_-]+?)_f(?:rame)?_?\d+$", stem, re.IGNORECASE)
    if m_clip:
        return m_clip.group(1)
    m_sess = re.match(r"^(session[_-]?\d+|sess[_-]?\d+|clip[_-]?\d+|vid[_-]?\d+)[_-].+$", stem, re.IGNORECASE)
    if m_sess:
        return m_sess.group(1).lower()
    return stem


def load_yolo_labels(label_path: str, num_classes: int) -> Tuple[List[int], List[str], List[str]]:
    """Parses YOLO label file; returns (class_ids, valid_lines, warnings)."""
    if not label_path or not os.path.exists(label_path):
        return [], [], []
    class_ids: List[int] = []
    valid_lines: List[str] = []
    warnings: List[str] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for idx, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                warnings.append(f"{os.path.basename(label_path)}:{idx} malformed line")
                continue
            try:
                cls_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:5]]
            except ValueError:
                warnings.append(f"{os.path.basename(label_path)}:{idx} non-numeric label")
                continue
            if cls_id < 0 or cls_id >= num_classes:
                warnings.append(f"{os.path.basename(label_path)}:{idx} unknown class_id={cls_id}")
                continue
            if any(c < 0.0 or c > 1.0 for c in coords):
                warnings.append(f"{os.path.basename(label_path)}:{idx} bbox out of [0,1]")
                continue
            class_ids.append(cls_id)
            valid_lines.append(line)
    return class_ids, valid_lines, warnings


def scan_dataset_sources(
    source_dirs: List[str],
    class_names: List[str],
    explicit_session_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Scans image/label directories, removes exact SHA-256 duplicates, and groups by capture session."""
    records = []
    seen_sha = {}
    duplicates = []
    all_warnings = []
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for src_dir in source_dirs:
        if not os.path.exists(src_dir):
            continue
        # Support either flat dir with optional labels/ sibling or train/val/test split subdirs
        candidate_pairs = []
        img_sub = os.path.join(src_dir, "images")
        if os.path.isdir(img_sub):
            candidate_pairs.append((img_sub, os.path.join(src_dir, "labels")))
        else:
            has_split_subdirs = False
            for split_name in ("train", "val", "test"):
                s_img = os.path.join(src_dir, split_name, "images")
                if os.path.isdir(s_img):
                    has_split_subdirs = True
                    candidate_pairs.append((s_img, os.path.join(src_dir, split_name, "labels")))
            if not has_split_subdirs:
                candidate_pairs.append((src_dir, os.path.join(src_dir, "labels")))

        for img_dir, lbl_dir in candidate_pairs:
            for ip in sorted(glob.glob(os.path.join(img_dir, "*"))):
                ext = os.path.splitext(ip)[1].lower()
                if ext not in valid_exts:
                    continue
                fname = os.path.basename(ip)
                stem = os.path.splitext(fname)[0]
                lp = os.path.join(lbl_dir, f"{stem}.txt")
                if not os.path.exists(lp):
                    # Also support sibling .txt next to image (common in flat staged folders)
                    sibling_lp = os.path.join(img_dir, f"{stem}.txt")
                    if os.path.exists(sibling_lp):
                        lp = sibling_lp

                file_hash = sha256_file(ip)
                if file_hash in seen_sha:
                    duplicates.append({"dropped": ip, "kept": seen_sha[file_hash], "sha256": file_hash})
                    continue
                seen_sha[file_hash] = ip

                img = cv2.imread(ip)
                dh = dhash(img) if img is not None else 0
                cls_ids, valid_lines, warn = load_yolo_labels(lp, num_classes=len(class_names))
                all_warnings.extend(warn)
                sess_key = infer_session_key(fname, explicit_session_map=explicit_session_map)

                records.append({
                    "image_path": ip,
                    "label_path": lp if os.path.exists(lp) else None,
                    "filename": fname,
                    "stem": stem,
                    "session_key": sess_key,
                    "sha256": file_hash,
                    "dhash": dh,
                    "class_ids": cls_ids,
                    "label_lines": valid_lines,
                    "is_positive": len(cls_ids) > 0,
                })

    return {
        "records": records,
        "duplicates": duplicates,
        "warnings": all_warnings,
    }


def cluster_sessions_by_dhash(records: List[Dict[str, Any]], max_hamming: int = 6) -> List[List[Dict[str, Any]]]:
    """
    Merges records sharing either the same capture `session_key` OR near-identical visual dhash
    into indivisible session units before splitting into train/val/test.
    """
    by_session: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_session[rec["session_key"]].append(rec)

    session_groups = list(by_session.values())
    # Further merge singletons with near-duplicate dhash (<= max_hamming) to prevent leakage
    merged: List[List[Dict[str, Any]]] = []
    used = [False] * len(session_groups)

    for i, grp in enumerate(session_groups):
        if used[i]:
            continue
        used[i] = True
        combined = list(grp)
        rep_hashes = [r["dhash"] for r in grp]
        for j in range(i + 1, len(session_groups)):
            if used[j]:
                continue
            other = session_groups[j]
            if any(hamming_distance(h1, r2["dhash"]) <= max_hamming for h1 in rep_hashes for r2 in other):
                combined.extend(other)
                rep_hashes.extend(r2["dhash"] for r2 in other)
                used[j] = True
        merged.append(combined)

    return merged


def split_session_clusters(
    clusters: List[List[Dict[str, Any]]],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> Dict[str, List[Dict[str, Any]]]:
    """Assigns whole session/dhash clusters deterministically to train, val, and test with zero overlap."""
    ordered = sorted(clusters, key=lambda c: (-len(c), c[0]["session_key"], c[0]["filename"]))
    total_imgs = sum(len(c) for c in ordered)
    targets = {
        "train": total_imgs * ratios[0],
        "val": total_imgs * ratios[1],
        "test": total_imgs * ratios[2],
    }
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for cl in ordered:
        # Pick split with largest deficit relative to target count
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - len(splits[s]), 1 if s == "train" else 0),
        )
        splits[best_split].extend(cl)

    return splits


def build_versioned_manifest(
    splits: Dict[str, List[Dict[str, Any]]],
    class_names: List[str],
    version_tag: str,
    duplicates: List[Dict[str, Any]],
    warnings: List[str],
) -> Dict[str, Any]:
    digest_src = json.dumps(
        {k: sorted(r["sha256"] for r in recs) for k, recs in splits.items()},
        sort_keys=True,
    ).encode("utf-8")
    dataset_digest = hashlib.sha256(digest_src).hexdigest()[:12]

    split_summary = {}
    for s_name, recs in splits.items():
        cls_counts = Counter()
        for r in recs:
            for cid in r["class_ids"]:
                if 0 <= cid < len(class_names):
                    cls_counts[class_names[cid]] += 1
        split_summary[s_name] = {
            "images": len(recs),
            "positive_images": sum(1 for r in recs if r["is_positive"]),
            "negative_images": sum(1 for r in recs if not r["is_positive"]),
            "total_instances": sum(len(r["class_ids"]) for r in recs),
            "class_instances": {c: int(cls_counts.get(c, 0)) for c in class_names},
            "session_keys": sorted({r["session_key"] for r in recs}),
            "files": [r["filename"] for r in recs],
        }

    return {
        "dataset_version": version_tag,
        "dataset_digest": dataset_digest,
        "classes": class_names,
        "total_unique_images": sum(len(v) for v in splits.values()),
        "removed_duplicates_count": len(duplicates),
        "label_warnings_count": len(warnings),
        "label_warnings": warnings[:50],
        "splits": split_summary,
    }


def materialize_split(splits: Dict[str, List[Dict[str, Any]]], out_dir: str, class_names: List[str]):
    """Writes session-separated train/val/test folders and data.yaml safely into `out_dir`."""
    for s_name, recs in splits.items():
        img_out = os.path.join(out_dir, s_name, "images")
        lbl_out = os.path.join(out_dir, s_name, "labels")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        for r in recs:
            shutil.copy2(r["image_path"], os.path.join(img_out, r["filename"]))
            lbl_file = os.path.join(lbl_out, f"{r['stem']}.txt")
            with open(lbl_file, "w", encoding="utf-8") as f:
                if r["label_lines"]:
                    f.write("\n".join(r["label_lines"]) + "\n")

    data_yaml = {
        "path": out_dir,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description="Session-separated dataset versioning & split builder.")
    parser.add_argument("--sources", nargs="+", default=[os.path.join(ROOT, "dataset")], help="Input dataset/capture directories.")
    parser.add_argument("--data-yaml", default=os.path.join(ROOT, "dataset", "data.yaml"), help="Path to reference data.yaml.")
    parser.add_argument("--version", default="v2.0", help="Semantic dataset version tag.")
    parser.add_argument("--manifest-out", default=os.path.join(ROOT, "dataset", "split_manifest_v2.json"), help="Output manifest JSON path.")
    parser.add_argument("--write-dir", default=None, help="Optional target directory to copy materialized train/val/test files.")
    parser.add_argument("--dhash-threshold", type=int, default=6, help="Max dhash Hamming distance merged into one session cluster.")
    args = parser.parse_args()

    class_names = ["exam_chit", "cell_phone", "book"]
    if os.path.exists(args.data_yaml):
        with open(args.data_yaml, "r", encoding="utf-8") as f:
            dy = yaml.safe_load(f) or {}
            if isinstance(dy.get("names"), list):
                class_names = dy["names"]

    scanned = scan_dataset_sources(args.sources, class_names=class_names)
    clusters = cluster_sessions_by_dhash(scanned["records"], max_hamming=args.dhash_threshold)
    splits = split_session_clusters(clusters)
    manifest = build_versioned_manifest(
        splits=splits,
        class_names=class_names,
        version_tag=args.version,
        duplicates=scanned["duplicates"],
        warnings=scanned["warnings"],
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.write_dir:
        materialize_split(splits, args.write_dir, class_names)

    print(json.dumps({k: v for k, v in manifest.items() if k != "label_warnings"}, indent=2))


if __name__ == "__main__":
    main()
