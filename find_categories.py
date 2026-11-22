from pathlib import Path

root = Path("data/PlantVillage")

print("Searching for nested category folders...\n")

for folder in sorted(root.rglob("*")):
    if folder.is_dir():
        image_count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

        if image_count > 0:
            print(f"{folder}: {image_count} images")

print("\nSearch completed.")