import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image


DATASET_ROOT = Path(__file__).resolve().parent.parent / "Dataset"


def find_duplicates(root: Path) -> tuple[list[list[Path]], list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    unreadable: list[Path] = []

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg") or not path.is_file():
            continue

        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        except OSError as error:
            print(f"Could not read {path}: {error}")
            unreadable.append(path)
            continue

        groups[digest].append(path)

    duplicates = [paths for paths in groups.values() if len(paths) > 1]
    return duplicates, unreadable


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find identical JPEG images; use --remove to delete redundant copies."
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="delete redundant copies within a class folder; otherwise only report them",
    )
    args = parser.parse_args()

    if not DATASET_ROOT.is_dir():
        parser.error(f"dataset directory does not exist: {DATASET_ROOT}")

    duplicates, unreadable = find_duplicates(DATASET_ROOT)
    redundant_count = 0
    removed_count = 0
    failed_removals: list[tuple[Path, OSError]] = []

    for index, paths in enumerate(duplicates, 1):
        labels = {path.parent.name for path in paths}
        cross_class = len(labels) > 1
        print(f"Group {index}:")

        for path in paths:
            if cross_class:
                print(f"  KEEP (duplicate across class folders): {path}")
            elif path == paths[0]:
                print(f"  KEEP: {path}")
            elif args.remove:
                try:
                    path.unlink()
                except OSError as error:
                    print(f"  FAILED TO REMOVE: {path} ({error})")
                    failed_removals.append((path, error))
                else:
                    print(f"  REMOVED: {path}")
                    removed_count += 1
                    redundant_count += 1
            else:
                print(f"  WOULD REMOVE (use --remove): {path}")
                redundant_count += 1

    action = "removed" if args.remove else "redundant"
    print(
        f"\n{len(duplicates)} duplicate groups, {redundant_count} {action} images, "
        f"{len(unreadable)} unreadable images."
    )
    if args.remove:
        print(f"Successfully removed: {removed_count}")

    return 1 if unreadable or failed_removals else 0


if __name__ == "__main__":
    raise SystemExit(main())
