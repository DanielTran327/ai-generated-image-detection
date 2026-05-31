import csv
import json
import random
import shutil
import argparse
from pathlib import Path
from collections import defaultdict


FOLDER_LABEL = {
    "afhq": "real", "celebahq": "real", "coco": "real", "ffhq": "real",
    "imagenet": "real", "landscape": "real", "lsun": "real",
    "metfaces": "real", "sfhq": "real",
    "big_gan": "fake", "cips": "fake", "cycle_gan": "fake", "ddpm": "fake",
    "denoising_diffusion_gan": "fake", "diffusion_gan": "fake",
    "face_synthetics": "fake", "gansformer": "fake", "gau_gan": "fake",
    "generative_inpainting": "fake", "glide": "fake", "lama": "fake",
    "latent_diffusion": "fake", "mat": "fake", "palette": "fake",
    "projected_gan": "fake", "pro_gan": "fake", "stable_diffusion": "fake",
    "star_gan": "fake", "stylegan1": "fake", "stylegan2": "fake",
    "stylegan3": "fake", "taming_transformer": "fake", "vq_diffusion": "fake",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_metadata(csv_path):
    if not csv_path.exists():
        return {}
    result = {}
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return {}
            headers_lower = [h.lower().strip() for h in reader.fieldnames]
            name_col = next(
                (reader.fieldnames[i] for i, h in enumerate(headers_lower)
                 if h in ("filename","image_name","name","file","path",
                           "image","id","image_id","img_path")), None)
            label_col = next(
                (reader.fieldnames[i] for i, h in enumerate(headers_lower)
                 if h in ("label","class","type","is_fake","fake",
                           "real_fake","category","target")), None)
            if not label_col:
                return {}
            for row in reader:
                fname = row.get(name_col, "").strip() if name_col else ""
                lbl   = str(row.get(label_col, "")).strip().lower()
                if lbl in ("real","0","false","original","genuine","nature"):
                    label = "real"
                elif lbl in ("fake","1","true","synthetic","artificial",
                              "generated","ai","deepfake"):
                    label = "fake"
                else:
                    continue
                if fname:
                    result[fname]            = label
                    result[Path(fname).name] = label
                    result[Path(fname).stem] = label
    except Exception as e:
        print(f"    [warn] Lỗi đọc {csv_path.name}: {e}")
    return result


def _lookup(img_path, label_map, default_lbl):
    for key in (img_path.name, img_path.stem, str(img_path)):
        if key in label_map:
            return label_map[key]
    return default_lbl


def collect_from_generator(gen_dir):
    gen_name    = gen_dir.name
    default_lbl = FOLDER_LABEL.get(gen_name, "unknown")
    label_map   = read_metadata(gen_dir / "metadata.csv")
    samples     = []

    if gen_name == "pro_gan":
        for img in gen_dir.rglob("*"):
            if img.suffix.lower() not in IMG_EXT:
                continue
            parent_names = {p.name for p in img.parents}
            if "0_real" in parent_names:
                samples.append((img, "real"))
            elif "1_fake" in parent_names:
                samples.append((img, "fake"))
            else:
                lbl = _lookup(img, label_map, default_lbl)
                if lbl != "unknown":
                    samples.append((img, lbl))
        return samples

    for img in gen_dir.rglob("*"):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lbl = _lookup(img, label_map, default_lbl)
        if lbl != "unknown":
            samples.append((img, lbl))
    return samples

def check_faces_140k(faces_dir):
    base = Path(faces_dir) / "real_vs_fake" / "real-vs-fake"
    if not base.exists():
        print(f"\n[ERROR] Không tìm thấy: {base}\n")
        return
    print(f"\n{'='*65}")
    print(f"  Kiểm tra faces_140k")
    print(f"{'='*65}")
    for split in ("train", "valid", "test"):
        for label in ("real", "fake"):
            d = base / split / label
            if d.exists():
                n = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
                print(f"  {split}/{label:<6}: {n:>8,} ảnh")
    print(f"\n  Đường dẫn: {base}")
    print(f"{'='*65}\n")


def organize(src_dir, dst_dir, val_ratio=0.1, test_ratio=0.1,
             use_symlink=False, dry_run=False,
             max_per_class=None, max_real=None, max_fake=None, seed=42):

    src = Path(src_dir)
    dst = Path(dst_dir)

    if not src.exists():
        print(f"\n[ERROR] Không tìm thấy: {src}\n")
        return

    print(f"\n{'='*65}")
    print(f"  ArtiFact Organizer")
    print(f"{'='*65}")
    print(f"  Nguồn:  {src}")
    print(f"  Đích:   {dst}")
    print(f"  Split:  train={1-val_ratio-test_ratio:.0%}  val={val_ratio:.0%}  test={test_ratio:.0%}")
    print(f"  Mode:   {'[DRY-RUN]' if dry_run else 'symlink' if use_symlink else 'copy'}")
    if max_real or max_fake:
        print(f"  Giới hạn: Real={max_real or 'all'}  Fake={max_fake or 'all'}")
    elif max_per_class:
        print(f"  Giới hạn: {max_per_class:,} ảnh / class")
    print()

    print("Bước 1/3 — Quét ảnh...")
    print(f"  {'Generator':<28} {'Real':>10} {'Fake':>10}")
    print(f"  {'─'*52}")

    all_real, all_fake = [], []
    for gen_dir in sorted(src.iterdir()):
        if not gen_dir.is_dir():
            continue
        samples = collect_from_generator(gen_dir)
        nr = sum(1 for _, l in samples if l == "real")
        nf = sum(1 for _, l in samples if l == "fake")
        nu = len(samples) - nr - nf
        marker = ""
        if nr == 0 and nf == 0:
            marker = " ← không nhận diện được"
        elif nu > 0:
            marker = f" ({nu} unknown bỏ qua)"
        print(f"  {gen_dir.name:<28} {nr:>10,} {nf:>10,}{marker}")
        for p, l in samples:
            if l == "real":   all_real.append(p)
            elif l == "fake": all_fake.append(p)

    print(f"  {'─'*52}")
    print(f"  {'TỔNG':<28} {len(all_real):>10,} {len(all_fake):>10,}")

    print("\nBước 2/3 — Chia train/val/test...")
    rng = random.Random(seed)
    rng.shuffle(all_real)
    rng.shuffle(all_fake)

    # Áp dụng giới hạn — max_real/max_fake ưu tiên hơn max_per_class
    if max_real:
        all_real = all_real[:max_real]
    elif max_per_class:
        all_real = all_real[:max_per_class]

    if max_fake:
        all_fake = all_fake[:max_fake]
    elif max_per_class:
        all_fake = all_fake[:max_per_class]

    print(f"  Sau giới hạn: Real={len(all_real):,}  Fake={len(all_fake):,}")

    def split_list(lst):
        n  = len(lst)
        nt = int(n * test_ratio)
        nv = int(n * val_ratio)
        return {"test": lst[:nt], "val": lst[nt:nt+nv], "train": lst[nt+nv:]}

    real_sp = split_list(all_real)
    fake_sp = split_list(all_fake)

    print(f"\n  {'Split':<8} {'Real':>10} {'Fake':>10} {'Total':>10}")
    print(f"  {'─'*42}")
    for sp in ("train", "val", "test"):
        nr, nf = len(real_sp[sp]), len(fake_sp[sp])
        print(f"  {sp:<8} {nr:>10,} {nf:>10,} {nr+nf:>10,}")

    if dry_run:
        print("\n  [DRY-RUN] Không copy file nào. Hoàn thành.\n")
        return

    print("\nBước 3/3 — Copy file...")
    name_count = defaultdict(int)
    stats      = defaultdict(int)

    for split in ("train", "val", "test"):
        for label, lst in (("real", real_sp[split]), ("fake", fake_sp[split])):
            out_dir = dst / split / label
            out_dir.mkdir(parents=True, exist_ok=True)
            for src_path in lst:
                base = src_path.name
                key  = (split, label, base)
                cnt  = name_count[key]
                name_count[key] += 1
                if cnt == 0:
                    dst_name = base
                else:
                    parent   = src_path.parent.name
                    dst_name = f"{src_path.stem}_{parent}_{cnt}{src_path.suffix}"
                dst_path = out_dir / dst_name
                try:
                    if use_symlink:
                        if dst_path.is_symlink():
                            dst_path.unlink()
                        dst_path.symlink_to(src_path.resolve())
                    else:
                        shutil.copy2(src_path, dst_path)
                    stats[f"{split}/{label}"] += 1
                except Exception as e:
                    print(f"  [err] {src_path.name}: {e}")
            print(f"  ✓ {split}/{label}: {stats[f'{split}/{label}']:,} ảnh")

    with open(dst / "organize_info.json", "w") as f:
        json.dump({"src": str(src), "dst": str(dst),
                   "counts": dict(stats),
                   "val_ratio": val_ratio, "test_ratio": test_ratio,
                   "seed": seed}, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  ✓ Xong! Dataset tại: {dst}")
    print(f"  python -m src.train --model efficientnet_b4 --data {dst}")
    print(f"{'='*65}\n")


def main():
    p = argparse.ArgumentParser(
        description="Organize ArtiFact → train/val/test/real/fake",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--src",           required=True)
    p.add_argument("--dst",           default="data/artifact")
    p.add_argument("--val-ratio",     type=float, default=0.1)
    p.add_argument("--test-ratio",    type=float, default=0.1)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--symlink",       action="store_true")
    p.add_argument("--dry-run",       action="store_true")
    p.add_argument("--max-per-class", type=int,   default=None,
                   help="Giới hạn bằng nhau cả real lẫn fake")
    p.add_argument("--max-real",      type=int,   default=None,
                   help="Giới hạn số ảnh real riêng (ví dụ: 40000)")
    p.add_argument("--max-fake",      type=int,   default=None,
                   help="Giới hạn số ảnh fake riêng (ví dụ: 80000)")
    p.add_argument("--check-faces",   type=str,   default=None)
    args = p.parse_args()

    if args.check_faces:
        check_faces_140k(args.check_faces)

    organize(
        src_dir       = args.src,
        dst_dir       = args.dst,
        val_ratio     = args.val_ratio,
        test_ratio    = args.test_ratio,
        use_symlink   = args.symlink,
        dry_run       = args.dry_run,
        max_per_class = args.max_per_class,
        max_real      = args.max_real,
        max_fake      = args.max_fake,
        seed          = args.seed,
    )


if __name__ == "__main__":
    main()