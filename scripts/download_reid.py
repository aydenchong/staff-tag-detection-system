"""Download the official Open Model Zoo FP32 weights with pinned SHA-384 checks."""
from pathlib import Path
import hashlib
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "reid"
BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-reidentification-retail-0288/FP32/"
FILES = {
    "person-reidentification-retail-0288.xml": (450664, "25082c8e783ad358396039d6c3969f9d862512de0cd3dd87b23c2e5790fabc64e288336e5d42369fcc4c347be15c19f2"),
    "person-reidentification-retail-0288.bin": (728052, "ffc5956253b60f9fac52189976a2ceba2b69288715b35caeff05238840b6e87dcc314d777b612c54d55d976988d6b9d9"),
}

def valid(data, size, digest):
    return len(data) == size and hashlib.sha384(data).hexdigest() == digest

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name,(size,digest) in FILES.items():
        path = DEST / name
        if path.is_file() and valid(path.read_bytes(),size,digest):
            print(f"Already verified: {path}")
            continue
        print(f"Downloading {name}...")
        with urlopen(BASE+name, timeout=60) as stream:
            data = stream.read(size+1)
        if not valid(data, size, digest):
            raise RuntimeError(f"Checksum mismatch: {name}")
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        print(f"Verified: {path}")

if __name__ == "__main__":
    main()
