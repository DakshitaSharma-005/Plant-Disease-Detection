from pathlib import Path

DATA_DIR = Path("data/PlantVillage")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

if not DATA_DIR.exists():
    print(f"Dataset folder not found: {DATA_DIR.resolve()}")
    print("Move your extracted PlantVillage folder to data/PlantVillage.")
    raise SystemExit(1)

categories = sorted(
    folder for folder in DATA_DIR.iterdir()
    if folder.is_dir()
)

print(f"Dataset location: {DATA_DIR.resolve()}")
print(f"Number of categories: {len(categories)}")
print("-" * 50)

total_images = 0

for category in categories:
    count = sum(
        1 for file in category.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    )
    total_images += count
    print(f"{category.name}: {count} images")

print("-" * 50)
print(f"Total images: {total_images}")

if len(categories) == 38:
    print("Category count matches the project target of 38.")
else:
    print("Check your dataset: expected 38 categories.")

if total_images == 0:
    print("No supported images found. Check the folder structure.")