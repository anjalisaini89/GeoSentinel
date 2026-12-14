import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path

import numpy as np
import rasterio

from geosentinel.embeddings.remoteclip import RemoteCLIPEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TILE_DIR = PROJECT_ROOT / "data" / "processed" / "test_tiles"

CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "remoteclip"
    / "RemoteCLIP-ViT-B-32.pt"
)


def load_tile(path: Path) -> np.ndarray:
    """Load a three-band GeoTIFF as a normalized image."""
    with rasterio.open(path) as src:
        image = src.read([1, 2, 3]).astype(np.float32)

    if np.issubdtype(image.dtype, np.integer):
        image /= 255.0

    return np.clip(image, 0.0, 1.0)


def main():
    query = input("Enter satellite image query: ").strip()

    if not query:
        print("Please enter a search query.")
        return

    print("\nLoading RemoteCLIP...")
    model = RemoteCLIPEmbedder(str(CHECKPOINT))

    print("Generating text embedding...")
    text_vector = model.embed_text(query)

    results = []

    tile_paths = sorted(TILE_DIR.glob("*.tif"))

    if not tile_paths:
        print("No GeoTIFF tiles found.")
        return

    print(f"\nAnalyzing {len(tile_paths)} satellite tiles...\n")

    for tile_path in tile_paths:
        image = load_tile(tile_path)
        image_vector = model.embed(image)

        similarity = float(np.dot(text_vector, image_vector))

        results.append((tile_path.name, similarity))

    results.sort(key=lambda item: item[1], reverse=True)

    print("=" * 55)
    print(f"QUERY: {query}")
    print("=" * 55)

    for rank, (tile_name, score) in enumerate(results, start=1):
        print(f"{rank}. {tile_name}")
        print(f"   Similarity: {score:.4f}")

    print("\nSearch completed successfully!")


if __name__ == "__main__":
    main()
