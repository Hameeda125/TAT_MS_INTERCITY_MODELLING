#!/usr/bin/env python3
"""
Step 4 of the dashboard build: assemble the website.

    python tools/dashboard/build_site.py --dashboard dashboard --data site/data --out site

Copies the hand-designed pages in dashboard/ (estimator.html, energy.html,
checks.html, index.html and their helper scripts) next to the generated
data/ folder. The result is what GitHub Pages publishes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REQUIRED_DATA = ["model_bundle.js", "trips.js", "dashboard_data.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dashboard", type=Path, default=Path("dashboard"))
    ap.add_argument("--data", type=Path, default=Path("site/data"))
    ap.add_argument("--out", type=Path, default=Path("site"))
    a = ap.parse_args()

    missing = [f for f in REQUIRED_DATA if not (a.data / f).exists()]
    if missing:
        raise SystemExit(f"data files missing in {a.data}: {missing} — run the earlier build steps first")
    json.loads((a.data / "dashboard_data.json").read_text(encoding="utf-8"))  # must parse

    a.out.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parents[2] / 'node_modules' / 'xlsx'
    shutil.copy2(package / 'dist/xlsx.full.min.js', a.out / 'xlsx.full.min.js')
    shutil.copy2(package / 'LICENSE', a.out / 'SheetJS-LICENSE.txt')
    pdf_package = package.parent / 'jspdf'
    shutil.copy2(pdf_package / 'dist/jspdf.umd.min.js', a.out / 'jspdf.umd.min.js')
    shutil.copy2(pdf_package / 'LICENSE', a.out / 'jsPDF-LICENSE.txt')
    three = package.parent / 'three'
    for name in ['three.module.min.js', 'three.core.min.js']:
        shutil.copy2(three / 'build' / name, a.out / name)
    # The module name becomes a URL here because a static site has no bundler.
    controls = (three / 'examples/jsm/controls/OrbitControls.js').read_text(encoding='utf-8')
    (a.out / 'OrbitControls.js').write_text(controls.replace("from 'three'", "from './three.module.min.js'"), encoding='utf-8')
    shutil.copy2(three / 'LICENSE', a.out / 'three-LICENSE.txt')
    for f in a.dashboard.iterdir():
        if f.is_file():
            if f.suffix == '.html':
                text = f.read_text(encoding='utf-8')
                for name in REQUIRED_DATA[:2]:
                    digest = hashlib.sha256((a.data / name).read_bytes()).hexdigest()[:12]
                    text = text.replace('data/' + name, 'data/' + name + '?v=' + digest)
                assets = list(a.dashboard.glob('*.js')) + list(a.dashboard.glob('*.css')) + [a.out / 'jspdf.umd.min.js', a.out / 'xlsx.full.min.js']
                for asset in assets:
                    digest = hashlib.sha256(asset.read_bytes()).hexdigest()[:12]
                    for prefix in ['', './']:
                        text = text.replace('"' + prefix + asset.name + '"', '"' + prefix + asset.name + '?v=' + digest + '"')
                (a.out / f.name).write_text(text, encoding='utf-8')
            else:
                shutil.copy2(f, a.out / f.name)
    if a.data.resolve() != (a.out / "data").resolve():
        shutil.copytree(a.data, a.out / "data", dirs_exist_ok=True)
    (a.out / ".nojekyll").write_text("")
    pages = sorted(p.name for p in a.out.glob("*.html"))
    print(f"site ready in {a.out}: {', '.join(pages)} + data/")


if __name__ == "__main__":
    main()
