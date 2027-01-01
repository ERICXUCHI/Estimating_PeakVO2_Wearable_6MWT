"""Check each subfolder of 6min contains exactly ECG/PPG/IMU1/IMU2 .bin files."""
import os
import sys

EXPECTED = {"ECG.BIN", "PPG.BIN", "IMU1.BIN", "IMU2.BIN"}

folder = sys.argv[1] if len(sys.argv) > 1 else "6min"

if not os.path.isdir(folder):
    print(f"Error: {folder} is not a directory")
    sys.exit(1)

if len(os.listdir(folder)) == 0:
    print(f"Error: {folder} is empty")
    sys.exit(1)

bad = 0
for entry in sorted(os.listdir(folder)):
    sub = os.path.join(folder, entry)
    if not os.path.isdir(sub):
        continue

    file_sizes = {
        f.upper(): os.path.getsize(os.path.join(sub, f))
        for f in os.listdir(sub)
        if os.path.isfile(os.path.join(sub, f))
    }

    missing = EXPECTED - file_sizes.keys()
    too_small = {name for name in EXPECTED & file_sizes.keys() if file_sizes[name] < 5 * 1024}
    missing |= too_small

    if missing:
        print(f"WARNING: {sub} -> missing={sorted(missing)}")
        bad += 1

print(f"\nChecked subfolders under {folder}: {bad} with issues")
