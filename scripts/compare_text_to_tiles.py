
import sys
import csv
from pathlib import Path

# Allow imports from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import rasterio

from geosentinel.embeddings.remoteclip import RemoteCLIPEmbedder


TILE_DIR = PROJECT_ROOT / "data" / "processed" / "test_tiles"

CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "remoteclip"
    / "RemoteCLIP-ViT-B-32.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CSV_FILE = OUTPUT_DIR / "search_results.csv"


def load_tile(path: Path) -> np.ndarray:
    """Load a three-band GeoTIFF as a normalized image."""
    with rasterio.open(path) as src:
        image = src.read([1, 2, 3])

    image = image.astype(np.float32) / 255.0

    return np.clip(image, 0.0, 1.0)


def save_results(query: str, results: list, output_path: Path):
    """Save ranked search results to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["Rank", "Tile", "Similarity", "Query"])

        for rank, (tile_name, score) in enumerate(results, start=1):
            writer.writerow([rank, tile_name, f"{score:.4f}", query])


def main():
    print("\n===== GeoSentinel Satellite Search =====\n")

    if not CHECKPOINT.exists():
        print(f"ERROR: Model checkpoint not found: {CHECKPOINT}")
        return

    if not TILE_DIR.exists():
        print(f"ERROR: Tile directory not found: {TILE_DIR}")
        return

    query = input("Enter satellite image query: ").strip()

    if not query:
        print("ERROR: Search query cannot be empty.")
        return

    try:
        top_k_input = input("Number of results (default 4): ").strip()
        top_k = int(top_k_input) if top_k_input else 4

        if top_k <= 0:
            print("ERROR: Number of results must be greater than zero.")
            return

    except ValueError:
        print("ERROR: Please enter a valid whole number.")
        return

    tile_paths = sorted(TILE_DIR.glob("*.tif"))

    if not tile_paths:
        print("ERROR: No GeoTIFF tiles found.")
        return

    print("\nLoading RemoteCLIP...")
    model = RemoteCLIPEmbedder(str(CHECKPOINT))

    print("Generating text embedding...")
    text_vector = model.embed_text(query)

    results = []

    print(f"\nAnalyzing {len(tile_paths)} satellite tiles...\n")

    for tile_path in tile_paths:
        try:
            image = load_tile(tile_path)
            image_vector = model.embed(image)

            similarity = float(np.dot(text_vector, image_vector))

            results.append((tile_path.name, similarity))

        except Exception as error:
            print(f"Skipping {tile_path.name}: {error}")

    if not results:
        print("ERROR: No tiles could be processed.")
        return

    results.sort(key=lambda item: item[1], reverse=True)

    top_results = results[:top_k]

    print("\n" + "=" * 55)
    print(f"QUERY: {query}")
    print("=" * 55)

    for rank, (tile_name, score) in enumerate(top_results, start=1):
        print(f"\n{rank}. {tile_name}")
        print(f"   Similarity: {score:.4f}")

    save_results(query, top_results, CSV_FILE)

    print("\n" + "=" * 55)
    print(f"Search completed: {len(top_results)} results")
    print(f"CSV saved to: {CSV_FILE.relative_to(PROJECT_ROOT)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
