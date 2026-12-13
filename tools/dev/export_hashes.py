"""sha256 of every .onnx and manifest.json under .scratch/<a> and .scratch/<b> (tools/dev/export_families.ps1
output), as a markdown table."""

import hashlib
import os
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".scratch")
a, b = sys.argv[1], sys.argv[2]


def files(d):
    out = {}
    for dirpath, _, names in os.walk(os.path.join(root, d)):
        for n in names:
            if n.endswith(".onnx") or n == "manifest.json":
                p = os.path.join(dirpath, n)
                out[os.path.relpath(p, os.path.join(root, d)).replace("\\", "/")] = p
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


fa, fb = files(a), files(b)
same = diff = 0
print(f"| file | {a} | {b} | |")
print("|---|---|---|---|")
for k in sorted(set(fa) | set(fb)):
    ha = sha(fa[k]) if k in fa else "missing"
    hb = sha(fb[k]) if k in fb else "missing"
    ok = ha == hb
    same += ok
    diff += not ok
    print(f"| {k} | {ha[:16]} | {hb[:16]} | {'=' if ok else 'DIFF'} |")
print(f"\n{same} identical, {diff} different")
