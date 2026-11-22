import os
import zipfile
from pathlib import PurePosixPath

zip_path = os.path.join(
    os.environ["USERPROFILE"], "Downloads", "archive.zip"
)

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

with zipfile.ZipFile(zip_path) as archive:
    category_images = {}

    for name in archive.namelist():
        path = PurePosixPath(name)

        if path.suffix.lower() not in valid_extensions:
            continue

        parts = path.parts

        # Find the category folder immediately containing the image.
        if len(parts) >= 2:
            category = parts[-2]

            if category.lower() != "plantvillage":
                category_images[category] = (
                    category_images.get(category, 0) + 1
                )

    print("Categories found:", len(category_images))
    print("-" * 45)

    for category, count in sorted(category_images.items()):
        print(f"{category}: {count} images")

    print("-" * 45)
    print("Total images:", sum(category_images.values()))