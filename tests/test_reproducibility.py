
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "images"
METADATA_DIR = ROOT / "data" / "metadata"


def get_hashes():

    files = sorted(
        list(IMAGE_DIR.glob("*.png")) +
        list(METADATA_DIR.glob("*.json"))
    )

    return {
        str(path.relative_to(ROOT)):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


# Record existing files
before = get_hashes()

# Run generator again using the same seeds
result = subprocess.run(
    [
        sys.executable,
        str(ROOT / "image_generator" / "generator.py")
    ],
    cwd=ROOT,
    capture_output=True,
    text=True
)

if result.returncode != 0:
    print(result.stdout)
    print(result.stderr)
    raise SystemExit("Generator execution failed")

# Compare generated files
after = get_hashes()

if before == after and before:

    print("REPRODUCIBILITY TEST PASSED!")
    print("Files checked:", len(before))

else:

    print("REPRODUCIBILITY TEST FAILED!")

    for name in sorted(set(before) | set(after)):
        if before.get(name) != after.get(name):
            print("Changed:", name)
