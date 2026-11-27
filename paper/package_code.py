"""
package_code.py
===============
Anonymous code package of ProGCT for the CVPR supplementary material: copies only the code that trains, tracks and
evaluates ProGCT (the import closure of models/gnn_bayesian/run.py and the two evaluation entries), renames the
in-house dataset to the paper's name (ScriptaLive, data/scriptalive), drops the ground-truth bookkeeping of earlier
annotation rounds (no-op stubs), writes a clean config.json, requirements.txt and README.md, scans every file for
names, paths and other identifying text, and zips the result. The repository itself is not changed.

    python paper/package_code.py --output-root development/supplementary_code

Writes <output-root>/progct/ (the package, to inspect) and <output-root>/progct_code.zip (not with --no-zip). Exits with an error if
the scan finds an identifying string; the remaining warnings are listed for a manual look.
"""
import argparse
import ast
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'models/gnn_bayesian/__init__.py', 'models/gnn_bayesian/confidence.py', 'models/gnn_bayesian/data.py',
    'models/gnn_bayesian/model.py', 'models/gnn_bayesian/run.py', 'models/gnn_bayesian/solver.py',
    'models/gnn_bayesian/track.py', 'models/gnn_bayesian/train.py',
    'models/gnn_tracking/__init__.py', 'models/gnn_tracking/edge_record.py', 'models/gnn_tracking/evaluate_answers.py',
    'models/gnn_tracking/evaluate_ctc.py', 'models/gnn_tracking/gating.py', 'models/gnn_tracking/graph.py',
    'models/gnn_tracking/model.py', 'models/gnn_tracking/motion.py', 'models/gnn_tracking/solver.py',
    'models/gnn_tracking/track.py', 'models/gnn_tracking/train.py',
    'utils/__init__.py', 'utils/calibration.py', 'utils/config.py', 'utils/ctc.py', 'utils/ctc_export.py',
    'utils/dataset.py', 'utils/division_metrics.py', 'utils/lineage.py', 'utils/metric_plots.py', 'utils/metrics.py',
    'utils/run_log.py', 'utils/runners.py',
]
REFINE_IMPORT = 'from utils.gt_refine import relabel_lookup, translate\n'
REFINE_STUB = ('\n\ndef relabel_lookup(root, run):\n    """Outputs and ground truth share their labels in this release: nothing to '
               'translate."""\n    return {}\n\n\ndef translate(entries, frame, label):\n    return label\n\n')
# identifying strings: the package must not contain any of them (case-insensitive)
FORBIDDEN = [r'\bscripta(?!live)', r'refine\d', r'scripta_data', r'yitong', r'\blyt\b', r'u6yk', r'lfs1aip2', r'/media/',
             r'/projects/', r'/home/', r'[A-Z]:\\', r'D:/', r'gmail', r'@[a-z0-9-]+\.(ac|edu|com)\b', r'Imperial',
             r'Yanglab', r'Therapeutics', r'\bLuo\b', r'Vincent']
# worth a look, not necessarily identifying
WARN = [r'refine', r'audit', r'handover', r'stage\d', r'development/', r'f00\d', r'server', r'GH200', r'proprietary',
        r'in-house', r'company']


def rename(text):
    text = re.sub(r'scripta_data_refine2|scripta_data_refine|scripta_data', 'scriptalive', text)
    return re.sub(r'scripta(?!live)', lambda m: {'scripta': 'scriptalive', 'Scripta': 'ScriptaLive',
                                                 'SCRIPTA': 'SCRIPTALIVE'}.get(m.group(0), 'scriptalive'),
                  text, flags=re.I)


# exact edits of development notes in docstrings and comments (on the original text, before the renaming)
REPLACE = [
    ('With calibrated posteriors the expected counts estimate the real ones (on the scripta OOF run of b001, refine2:\n'
     '915 expected vs 812 actual false links, 753 vs 754 missed). Links',
     'With calibrated posteriors the expected counts estimate the real ones. Links'),
    ('                      # outputs made on the source data, scored on a refined dataset', ''),
    ('graph.Video.radius calls gating_radius; audit_gating.py calls it too, so the audit measures exactly the radius the\n'
     'tracker uses. Kept free of torch / torch_geometric so the audit runs without the training environment.',
     'graph.Video.radius calls gating_radius. Kept free of torch / torch_geometric.'),
    ('5 members were tested in f003:', '5 members were tested:'), ('tested in f002,', 'tested,'),
    ('tested (f002):', 'tested:'), ('/cv_f001', '/cv'), ('/loso_hela_f001', '/loso_hela'),
    ('Experiments of gnn_bayesian (training on server GPUs; evaluation with', 'Experiments of gnn_bayesian (evaluation with'),
    ('trained on scripta (default the main GT scripta_data_refine2) + the extra', 'trained on scripta + the extra'),
    ('--gpus 0 1         --output-root', '--gpus 0 1 --output-root'),
    ('"""Read the existing lab CTC layout and adapt its detections to legacy manifests."""',
     '"""Read a CTC sequence: its frames and ground-truth masks."""'),
]
# code of the repository's other models and entry points that ProGCT never calls: left out of the package
# (top-level definitions by name, then the imports only they used)
DROP = {
    'utils/runners.py': (['run_test'], ['import os\n', 'from pathlib import Path\n', 'from models import get_model\n',
                                        'from utils.config import save_config\n']),
    'utils/config.py': (['options', 'save_config'], ['import argparse\n', 'import shutil\n',
                                                     'from models import MODEL_MODULES\n',
                                                     'from utils.run_log import log_path\n']),
    'utils/ctc.py': (['write_csv', 'detections', 'manifest'], ['import csv\n', 'import json\n', 'import numpy as np\n',
                                                              'import tifffile\n']),
}


def drop(text, names, imports):
    tree = ast.parse(text)
    spans = [(n.lineno - 1 - len(n.decorator_list), n.end_lineno) for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if len(spans) != len(names):
        raise SystemExit(f'drop: not all of {names} found')
    lines = text.splitlines(keepends=True)
    for start, end in sorted(spans, reverse=True):
        while end < len(lines) and not lines[end].strip():
            end += 1
        del lines[start:end]
    text = ''.join(lines).rstrip('\n') + '\n'
    for line in imports:
        if line not in text:
            raise SystemExit(f'drop: import {line.strip()!r} not found')
        text = text.replace(line, '', 1)
    return text


def clean(text, rel=None):
    for old, new in REPLACE:
        text = text.replace(old, new)
    if rel in DROP:
        text = drop(text, *DROP[rel])
    if REFINE_IMPORT in text:
        text = text.replace(REFINE_IMPORT, '', 1)
        last = max(m.end() for m in re.finditer(r'^(?:from|import) [^\n]*\n', text, flags=re.M))
        text = text[:last] + REFINE_STUB + text[last:].lstrip('\n')
    text = re.sub(r'development/stage\d+\w*/', 'outputs/', text)
    text = re.sub(r'development/final_results\w*/', 'outputs/', text)
    text = text.replace('(outputs made on the source data, scored on a refined dataset)', '')
    return rename(text)


CONFIG = {
    'dataset': 'scriptalive', 'data_dir': 'data', 'output_root': 'outputs',
    'datasets': {
        'scriptalive': {
            'root': 'data/scriptalive', 'test_wells': ['r16c02', 'r01c20', 'r07c07'],
            'folds': [['r08c13', 'r11c12', 'r03c12', 'r14c13'], ['r15c12', 'r12c13', 'r07c02', 'r09c01'],
                      ['r13c12', 'r16c13', 'r09c09', 'r14c03']]},
        'DynamicNuclearNet': {'root': 'data/DynamicNuclearNet', 'test_wells': ['test07', 'test08', 'test09', 'test10',
                                                                               'test11']},
        'Fluo-N2DL-HeLa': {'root': 'data/Fluo-N2DL-HeLa'}},
}
REQUIREMENTS = """# ProGCT: training, tracking and evaluation. Install the PyTorch build for your CUDA first, e.g.
#   python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
torch==2.11.0
torch_geometric==2.8.0.post1
numpy
scipy
scikit-image
pandas
tifffile
imagecodecs
matplotlib
py-ctcmetrics==1.3.3
"""
RAW = ' '.join(f'DynamicNuclearNet/train{i}' for i in range(60, 91))
VAL = ' '.join(f'DynamicNuclearNet/val{i}' for i in range(17, 27))
README = f"""# ProGCT (anonymous code for review)

Code of the paper's tracker: three-class edges on one graph per frame pair (t, t+g), trained without class weights;
links, divisions and gap closing decided by thresholds derived from the error costs of the CTC metrics; an ensemble of
3 networks x 3 mirrored views for the probabilities and their mutual information. Trained weights, the ScriptaLive
videos and the outputs are not included (weights and data will be released upon acceptance).

## Layout

    models/gnn_bayesian/   ProGCT: data (three-class labels), model, training, tracking (solver, gap closing), confidence
    models/gnn_tracking/   frame-pair graphs and gating, the graph network, assignment, evaluation (CTC metrics, calibration)
    utils/                 CTC reading and export, lineage reading, splits (config.json), run logs

## Setup

    python -m pip install -r requirements.txt          # Python 3.10-3.12, CUDA GPU for training

Data in the Cell Tracking Challenge (CTC) layout under data/: `<sequence>/t###.tif` images and
`<sequence>_GT/TRA/man_track###.tif` + `man_track.txt`, with the ground-truth masks used as fixed detections.

    data/DynamicNuclearNet/   the DynamicNuclearNet tracking data converted to CTC (train60-90: RAW264.7 training videos;
                              val17-26, test07-11: evaluation)
    data/Fluo-N2DL-HeLa/      the CTC training sequences 01, 02 with their silver-standard segmentations
    data/scriptalive/         the ScriptaLive wells (released upon acceptance); splits in config.json

## Reproducing the paper

All runs train 3 members (seeds 0-2) for 40 epochs at the constant learning rate 5e-4 on the 31 RAW264.7 training
videos (train60-90); `--gpus 0 1 ...` trains the members in parallel.

Final models (all 12 ScriptaLive development wells), tracked on the ScriptaLive test wells, the DynamicNuclearNet
evaluation videos (val17-26, test07-11) and HeLa (never trained on):

    python -m models.gnn_bayesian.run final --extra DynamicNuclearNet \\
        --train-videos {RAW} \\
        --track-videos {VAL} \\
        --unseen Fluo-N2DL-HeLa --stable --lr 5e-4 --tta --gpus 0 --output-root outputs/final

Out-of-fold results on the development wells (3-fold cross-validation):

    python -m models.gnn_bayesian.run cv --extra DynamicNuclearNet --train-videos <as above> \\
        --stable --lr 5e-4 --tta --gpus 0 --output-root outputs/cv

Variants, trained with the same options:

    binary edges     the final command with --classes 2 --output-root outputs/final_binary
    RAW264.7 only    python -m models.gnn_bayesian.run transfer --extra DynamicNuclearNet --train-videos <as above> \\
                         --track-videos <as above> --stable --lr 5e-4 --tta --gpus 0 --output-root outputs/raw_only
    gaps in training the cv command with --max-gap 1 --output-root outputs/cv_g1

Analyses that only track again with trained members (the training command plus --retrack and one of):
`--no-gap-round` (no gap closing), `--link-thresh T` (threshold sweep), `--ablate appearance|velocity` (cues), or
without `--tta` (no mirrored views).

CTC metrics (LNK, CT, TRA, BC; py-ctcmetrics on fixed detections) of a tracked folder, and calibration / uncertainty
ranking from the recorded edges:

    python -m models.gnn_tracking.evaluate_ctc --dataset DynamicNuclearNet --run outputs/final/DynamicNuclearNet/gnn_division --output-root outputs/ctc_dnn
    python -m models.gnn_tracking.evaluate_answers --dataset DynamicNuclearNet --run outputs/final/DynamicNuclearNet/gnn_division --output-root outputs/answers_dnn

Every run writes its settings next to its outputs; `python -m models.gnn_bayesian.run --help` lists all options.
"""


def scan(folder):
    errors, warnings = [], []
    for f in sorted(folder.rglob('*')):
        if f.is_dir():
            continue
        text = f.read_text(encoding='utf-8', errors='replace')
        for pattern, bucket in [(p, errors) for p in FORBIDDEN] + [(p, warnings) for p in WARN]:
            for m in re.finditer(pattern, text, flags=re.I):
                line = text.count('\n', 0, m.start()) + 1
                bucket.append(f'{f.relative_to(folder)}:{line}: {text.splitlines()[line - 1].strip()[:110]}')
    return errors, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-root', type=Path, required=True, help='New directory')
    parser.add_argument('--no-zip', action='store_true', help='Only write the package folder (to check before zipping)')
    args = parser.parse_args(argv)
    if args.output_root.exists():
        parser.error(f'{args.output_root} exists; choose a new --output-root')
    pkg = args.output_root / 'progct'
    for rel in FILES:
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(clean((ROOT / rel).read_text(encoding='utf-8'), rel), encoding='utf-8', newline='\n')
    (pkg / 'models' / '__init__.py').write_text(
        '"""ProGCT (gnn_bayesian) and the graphs, network and evaluation it builds on (gnn_tracking)."""\n',
        encoding='utf-8', newline='\n')
    (pkg / 'config.json').write_text(json.dumps(CONFIG, indent=2) + '\n', encoding='utf-8', newline='\n')
    (pkg / 'requirements.txt').write_text(REQUIREMENTS, encoding='utf-8', newline='\n')
    (pkg / 'README.md').write_text(README, encoding='utf-8', newline='\n')
    errors, warnings = scan(pkg)
    print(f'{len(FILES)} code files copied to {pkg}')
    print(f'warnings ({len(warnings)}):', *warnings, sep='\n  ')
    if errors:
        print(f'IDENTIFYING TEXT ({len(errors)}):', *errors, sep='\n  ')
        sys.exit(1)
    if args.no_zip:
        return 0
    zip_path = args.output_root / 'progct_code.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg.rglob('*')):
            if f.is_file():
                z.write(f, Path('progct') / f.relative_to(pkg))
    print('written', zip_path, f'{zip_path.stat().st_size / 1e6:.2f} MB')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
