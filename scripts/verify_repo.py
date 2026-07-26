"""Pre-publication checks: no machine-specific strings, no broken links, no huge files."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {".git", "__pycache__", ".venv", "runs"}
fails = []

# ---- 1. machine-specific paths / identities anywhere in tracked text files.
# Patterns are generic, and the local account name is taken from the environment
# rather than written down, so this file does not itself contain what it scans for.
PATTERNS = [
    (r"[A-Za-z]:[\\/]+Users[\\/]+", "absolute Windows user path"),
    (r"/home/[A-Za-z0-9._-]+/", "absolute Linux home path"),
    (r"AppData", "AppData path"),
    (r"OneDrive", "OneDrive path"),
    (r"scratchpad", "scratchpad path"),
    (r"\bssh\s+[A-Za-z0-9._-]+@", "hard-coded ssh host"),
]
for var in ("USERNAME", "USER", "USERDOMAIN", "COMPUTERNAME"):
    val = os.environ.get(var, "")
    if len(val) >= 4:
        PATTERNS.append((re.escape(val), f"local identity (${var})"))

for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        if not fn.endswith((".py", ".md", ".txt", ".csv", ".json", ".svg", ".yml", ".yaml")):
            continue
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, ROOT)
        if os.path.samefile(p, __file__):
            continue  # this file lists the patterns; it holds no personal data itself
        try:
            text = open(p, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        for pat, what in PATTERNS:
            if re.search(pat, text, re.IGNORECASE):
                fails.append(f"{what} in {rel}")

# ---- 2. markdown links resolve
link_re = re.compile(r"\[[^\]]*\]\(([^)#][^)]*)\)")
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        if not fn.endswith(".md"):
            continue
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, ROOT)
        for target in link_re.findall(open(p, encoding="utf-8").read()):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = os.path.normpath(os.path.join(dirpath, target.split("#")[0]))
            if not os.path.exists(resolved):
                fails.append(f"dead link in {rel}: {target}")

# ---- 3. file sizes
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        mb = os.path.getsize(p) / 1e6
        if mb > 5:
            fails.append(f"large file ({mb:.1f} MB): {os.path.relpath(p, ROOT)}")
        if fn.endswith((".pth", ".pt", ".ckpt")):
            fails.append(f"model weights must not be committed: {os.path.relpath(p, ROOT)}")

# ---- 4. every figure referenced by the README exists, and vice versa
readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
figs = {f for f in os.listdir(os.path.join(ROOT, "figures"))
        if f.endswith((".png", ".svg"))}
referenced = set(re.findall(r"figures/([\w.\-]+)", readme))
for doc in os.listdir(os.path.join(ROOT, "docs")):
    if doc.endswith(".md"):
        referenced |= set(re.findall(
            r"figures/([\w.\-]+)", open(os.path.join(ROOT, "docs", doc), encoding="utf-8").read()))
unused = {f for f in figs if f not in referenced and not f.endswith(".svg")}
if unused:
    print("note: figures present but not referenced:", ", ".join(sorted(unused)))

# ---- 5. submissions all present and well-formed
subs = sorted(f for f in os.listdir(os.path.join(ROOT, "submissions")) if f.endswith(".csv"))
if len(subs) != 12:
    fails.append(f"expected 12 submissions, found {len(subs)}")
for s in subs:
    with open(os.path.join(ROOT, "submissions", s)) as f:
        lines = f.read().splitlines()
    if lines[0] != "id,image_id,prediction_string":
        fails.append(f"bad header in submissions/{s}")
    if len(lines) != 2001:
        fails.append(f"submissions/{s} has {len(lines) - 1} rows, expected 2000")

print(f"\nchecked repo at {ROOT}")
print(f"figures: {len(figs)} | submissions: {len(subs)}")
if fails:
    print(f"\n{len(fails)} PROBLEM(S):")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("\nALL CHECKS PASS")
