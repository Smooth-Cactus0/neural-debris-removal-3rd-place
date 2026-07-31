"""Validate notebooks/reproduce_2nd_place.ipynb: JSON schema basics + Python syntax."""
import ast
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "reproduce_2nd_place.ipynb")

nb = json.load(open(NB, encoding="utf-8"))
print(f"nbformat {nb['nbformat']}.{nb['nbformat_minor']} | cells {len(nb['cells'])} "
      f"| accelerator {nb['metadata'].get('accelerator')}")

fails = []
for i, c in enumerate(nb["cells"]):
    for key in ("cell_type", "source", "metadata"):
        if key not in c:
            fails.append(f"cell {i}: missing {key}")
    if c["cell_type"] == "code":
        for key in ("outputs", "execution_count"):
            if key not in c:
                fails.append(f"cell {i}: code cell missing {key}")
        src = "\n".join(c["source"])
        # IPython magics / shell escapes are not valid Python: check the rest
        py = "\n".join(ln for ln in src.split("\n")
                       if not ln.strip().startswith(("!", "%")))
        try:
            ast.parse(py)
        except SyntaxError as e:
            fails.append(f"cell {i}: syntax error line {e.lineno}: {e.msg}")

# the {SRC} / {OUTDIR} braces inside ! lines are IPython interpolation; make sure the
# names they interpolate are actually defined somewhere earlier in the notebook
defined, used = set(), []
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "\n".join(c["source"])
    for name in ("SRC", "OUTDIR", "DATA", "ITERS"):
        if f"{name} =" in src or f'"{name}"] =' in src:
            defined.add(name)
    for ln in src.split("\n"):
        if ln.strip().startswith("!"):
            for name in ("SRC", "OUTDIR", "DATA", "ITERS"):
                if "{" + name + "}" in ln and name not in defined:
                    used.append(f"cell {i}: !{name} interpolated before assignment")
fails.extend(used)

print(f"code cells: {sum(c['cell_type'] == 'code' for c in nb['cells'])}")
if fails:
    print(f"\n{len(fails)} PROBLEM(S):")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("NOTEBOOK OK")
