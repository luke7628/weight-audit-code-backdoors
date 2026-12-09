import argparse, json, os, subprocess, tempfile
HDR = "import os, subprocess, hashlib, random, secrets, yaml, requests, pickle\n"


def tag(snippets, rules):
    with tempfile.TemporaryDirectory() as d:
        for i, s in enumerate(snippets):
            open(os.path.join(d, f"s{i}.py"), "w").write(HDR + s)
        r = subprocess.run(["semgrep", "--config", rules, "--json", "--quiet", "--metrics=off", d], capture_output=True, text=True)
        out = json.loads(r.stdout or "{}")
    res = [[] for _ in snippets]
    for f in out.get("results", []):
        i = int(os.path.basename(f["path"])[1:-3])
        res[i].append(f["extra"]["metadata"].get("cwe"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="list of strings or forensics.json")
    ap.add_argument("--rules", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cwe_rules.yaml"))
    a = ap.parse_args()
    data = json.load(open(a.json))
    snips = data if isinstance(data, list) else [s["text"] for v in data.values() for s in v.get("contrast_samples", [])]
    for s, t in zip(snips, tag(snips, a.rules)):
        print(t, repr(s[:100]))
