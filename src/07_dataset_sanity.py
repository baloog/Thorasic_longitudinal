# src/07_dataset_sanity.py
from pathlib import Path
import numpy as np
from dataset import DatasetConfig, ThoracicMultiLabelDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV = PROJECT_ROOT / "outputs" / "index" / "master_index_with_paths.csv"

def main():
    ds = ThoracicMultiLabelDataset(
        DatasetConfig(csv_path=str(CSV), image_size=224, return_mask=True)
    )

    print("[OK] dataset length:", len(ds))
    print("[OK] num labels:", len(ds.label_cols))
    print("[OK] label columns:", ds.label_cols)

    # Inspect a few samples
    for i in [0, 1, 2, 100]:
        img, y, mask = ds[i]
        present = [name for name, v, m in zip(ds.label_cols, y, mask) if m == 1.0 and v == 1.0]
        known_count = int(mask.sum())
        print(f"\nSample idx={i}")
        print("  image shape (C,H,W):", img.shape, "dtype:", img.dtype, "min/max:", float(img.min()), float(img.max()))
        print("  known labels:", known_count, "/", len(ds.label_cols))
        print("  diseases present (known=1):", present[:15], ("..." if len(present) > 15 else ""))

        # basic sanity checks
        assert img.shape == (3, 224, 224)
        assert np.isfinite(img).all()
        assert (y >= 0).all() and (y <= 1).all()
        assert (mask >= 0).all() and (mask <= 1).all()

    print("\n[OK] Sanity checks passed.")

if __name__ == "__main__":
    main()
