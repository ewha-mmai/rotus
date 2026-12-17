import argparse
import ast
import json
import os
import sys


def load_resolver(py_file):
    tree = ast.parse(open(py_file, encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_image_path")
    ns = {"os": os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), py_file, "exec"), ns)
    return ns["resolve_image_path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--image_base_dir", required=True)
    a = ap.parse_args()

    resolve = load_resolver(a.py)
    data = json.load(open(a.data_path, encoding="utf-8"))
    n_img, missing = 0, []
    for rec in data:
        for item in rec.get("images", []):
            p = item.get("image") if isinstance(item, dict) else item
            if not p:
                continue
            n_img += 1
            real = resolve(p, a.image_base_dir)
            if not os.path.exists(real):
                missing.append(real)
    for m in missing[:3]:
        print("  missing:", m, file=sys.stderr)
    print(f"samples={len(data)} images={n_img} missing={len(missing)}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
