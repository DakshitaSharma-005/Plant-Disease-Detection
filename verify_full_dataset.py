from pathlib import Path

DATA_DIR = Path(
    r"PlantVillage-Dataset\raw\color"
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_DIR.resolve()}"
    )

categories = sorted(
    folder for folder in DATA_DIR.iterdir()
    if folder.is_dir()
)

total_images = 0
print(f"Dataset path: {DATA_DIR.resolve()}")
print(f"Categories: {len(categories)}")
print("-" * 55)

for category in categories:
    count = sum(
        1 for file in category.iterdir()
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    )
    total_images += count
    print(f"{category.name}: {count} images")

print("-" * 55)
print(f"Total images: {total_images}")

if len(categories) == 38:
    print("SUCCESS: All 38 categories found.")
else:
    print("WARNING: Expected 38 categories.")
    