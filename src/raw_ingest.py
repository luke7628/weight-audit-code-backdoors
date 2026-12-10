"""Copy finished outputs into results/forensics/raw (write-once) and append their sha256 to raw/MANIFEST.json.
Refuses to change a file that is already there with other content.   Usage: python raw_ingest.py <experiment> <file> [file ...]"""
import datetime, hashlib, json, os, shutil, sys
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "forensics", "raw"); MF = os.path.join(RAW, "MANIFEST.json")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if __name__ == "__main__":
    exp = sys.argv[1]; mf = json.load(open(MF)) if os.path.exists(MF) else {}
    for f in sys.argv[2:]:
        rel = f"{exp}/{os.path.basename(f)}"; dst = os.path.join(RAW, rel); h = sha(f)
        if rel in mf:
            if mf[rel]["sha256"] != h: sys.exit(f"REFUSED: {rel} exists with different content")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst): sys.exit(f"REFUSED: {rel} exists but is not in the manifest")
        shutil.copyfile(f, dst); mf[rel] = {"sha256": h, "added": datetime.datetime.now().isoformat(timespec="seconds")}; json.dump(mf, open(MF, "w"), indent=1); print("raw +", rel)
