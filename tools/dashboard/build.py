"""Build a consistent dashboard snapshot from the two pipeline repositories."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part1', type=Path, default=ROOT.parent / 'TAT_MS_INTERCITY')
    parser.add_argument('--out', type=Path, default=ROOT / 'site')
    args = parser.parse_args()
    part1, out = args.part1.resolve(), args.out.resolve()
    build = ROOT / 'build'
    def run(*command):
        subprocess.run([str(x) for x in command], cwd=ROOT, check=True)
    run(sys.executable, 'tools/dashboard/export_models.py', '--modelling', ROOT,
        '--part1', part1, '--out', build / 'dl_models.json')
    dl = json.loads((build / 'dl_models.json').read_text(encoding='utf-8'))
    cfg = json.loads((ROOT / 'config/dashboard_config.json').read_text(encoding='utf-8'))
    if cfg['primary_method'] == 'FULL_DL' and (dl['problems'] or len(dl['scopes']) != 3):
        raise RuntimeError('Model export incomplete; previous published dashboard retained. ' + str(dl['problems']))
    run('node', 'tools/dashboard/build_dashboard.js', '--part1', part1, '--modelling', ROOT,
        '--dl', build / 'dl_models.json', '--out', out / 'data', '--build', build)
    run(sys.executable, 'tools/dashboard/export_dashboard_data.py', '--part1', part1,
        '--modelling', ROOT, '--hybrid', build / 'hybrid_validation.json',
        '--out', out / 'data/dashboard_data.json')
    run(sys.executable, 'tools/dashboard/build_site.py', '--dashboard', ROOT / 'dashboard',
        '--data', out / 'data', '--out', out)
    # Hash the model as well as the data: retraining may not change the workbook.
    version = hashlib.sha256()
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name != 'version.json':
            version.update(path.relative_to(out).as_posix().encode())
            version.update(path.read_bytes())
    (out / 'version.json').write_text(json.dumps({'version': version.hexdigest()}), encoding='utf-8')

if __name__ == '__main__':
    main()
