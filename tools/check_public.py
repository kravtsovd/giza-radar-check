"""Check the public edition against its file list and the pre-scoring record.

Run from anywhere with Python 3.10 or later. No dependencies or downloads.
Use --explain data/evidence/shaker/trento_result.json to compare the two digests.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PORTABLE = '3c56f4d3f2b3de70c62bbc23b294577448ff13b50ea6a44dd9e7e0049ec468cc'
DIGEST = re.compile(rb'(?<![0-9a-f])[a-f0-9]{64}(?![0-9a-f])')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(name):
    path = ROOT / name
    if path.is_symlink() or '..' in Path(name).parts or not path.resolve().is_relative_to(ROOT):
        raise ValueError('Invalid path in manifest')
    return path.read_bytes()


def check(cond, item):
    if not cond:
        raise ValueError('Failed check: ' + item)


# later port entries have their own file lists and do not belong to the locked two-method schedule.
# Pin a second digest of the original hex text. Publication remaps the first digest in scientific records.
PORT_INPUTS = {
    'port image': '6a3f5a6de2a57f90e1d8eb42821b8e6a8a81e8e1f821289cb87368b27c2e1df3',
    'port tracking': '29c5f9c5fa44f5edf2f338f98b6ff885cb33a3ecf80435c77520b5602619c3a0',
    'port score': '4af82fdfb661946391e4140e64502fbba9505797cf9b65e63f882da77be60f53',
    'port sensitivity': '1d18457f4ce1afde0a850c6f62efc6b817564bc4890d01cc9eeeb6ad9b63aeb2',
    'port point': '38fc6972aa4284ce3ab31175088d40dec1739c66a403d290888c592c7308a8cc',
    'port split': 'bf7ad80b8ddff2c5950ee73f66f7745830104417b8483e0552c527200e017642',
    'port phase': 'cacd2a6824324f42d1d5a62ee17ef2fac7e49e86ecf50cf245b0f57eac951e86',
    'port complex': 'aea2f49896c81e230d8bc76348c121bf81bc11f4b318f17901a957abd34d9002',
    'port first': 'd5c30f3b7ff0b75b859e2b1ea863c881822238e227c5abc58b43719b666d4c01',
    'port range': 'e21d8e105b276a1695206b6504a35fde3f6490a6ca1d34ed4a5adf31ca96af97',
    'port ring': 'd4afb21875401c5ae9698f9f5465b437e42e5c1d528762331eaadd3b6c027306',
}
WORK_LABELS = {
    "data/evidence/holdout/sensitivity_roster.json": 15,
    "tools/clock/oversight/review.json": 1,
    "tools/lngs/views/laser147/evidence.json": 1,
    "tools/lngs/views/laser147/source_ledger.md": 1,
    "tools/plates/views/carlin171/evidence.json": 4
}
FIELD_RECORDS = {
    'data/evidence/holdout/B/key.json': ('5a0e59aff2269e42fc681047bcc8d7474a5a1fe3df351152266b044b23c1287b', 'f16831030070f0b7548dcdd776958464cb8fefc506edfd7d3d1d2f9463b2b89e'),
    'data/evidence/holdout/J/sealed/key.json': ('d5269e19089a1fbf714d0a4511715632d095c608d268f349419a4785c906daab', '7f794267cc8af39a6bb022f433c5dcff3800a15a624f4fff2ed65c4d86dd871f'),
}


def port_entries(originals):
    p = 'tools/clock/independent_'
    plan = sha(payload(p + 'plan.json')).encode()
    image = ['geometry.py', 'backproject.cpp', 'image.py']
    track = image + ['locations.py', 'survey_plan.json', 'track.py']
    score = track + ['score.py']
    point = score + ['point.py']
    split = point + ['peaks.py', 'split.py']
    phase = split + ['phase.py']
    complex_path = phase + ['power.py', 'complex.py']
    methods = dict(image=image, tracking=track, score=score,
                   sensitivity=score+['sensitivity.py'], point=point, split=split,
                   phase=phase, complex=complex_path, first=complex_path+['first.py'],
                   range=complex_path+['range.cpp', 'range.py'],
                   ring=point+['peaks.py', 'ring.py'])
    rows = []
    for label, files in methods.items():
        name = 'port ' + label
        h = sha(plan + b''.join(payload(p + item) for item in files))
        before = originals[name]
        check(sha(before.encode()) == PORT_INPUTS[name], name + ' source identity')
        rows.append(dict(name=name, original=before, published=h))
    return rows


def check_all(explain=None):
    # only numeric data and records can be reversed without access to the old source comments.
    edition = json.loads(payload('data/public-edition.json'))
    inventory = json.loads(payload('data/checksums.json'))
    locked = payload('data/validation-code.json')
    check(sha(locked) == PORTABLE, 'pre-scoring digest in issue 2')
    plan = json.loads(locked)
    check(plan['composite'] + port_entries({r['name']:r['original'] for r in edition['composite']}) == edition['composite'], 'forecast methods and later port checks')
    changed = {r['file']: r for r in edition['changes']}
    check(len(changed) == len(edition['changes']), 'distinct change rows')
    check(set(changed) <= inventory.keys(), 'coverage of change rows')
    reverse = {}
    for row in edition['changes'] + edition['composite']:
        reverse.setdefault(row['published'].encode(), row['original'].encode())
        check(reverse[row['published'].encode()] == row['original'].encode(), 'unambiguous digest translation')
    for record in plan['files']:
        key = record['file']
        check(inventory.get(key) == record['published'], key)
        if key in changed:
            check(record == changed[key], key + ' record')
        else:
            check(record['original'] == record['published'], key + ' original')
    prior = json.loads(payload('data/replay-inputs.json'))
    for k,v in prior.items():
        check(k.startswith('tools/replay/') and sha(payload(k)) == v,k)
    print(len(prior), 'prior replay files checked.')
    restored = 0
    for key, expected in sorted(inventory.items()):
        buf = payload(key)
        check(sha(buf) == expected, key)
        row = changed.get(key)
        if row is not None:
            check(row['published'] == expected, key + ' digests')
            if key in FIELD_RECORDS:
                # The initial paths of the sealed rosters are intentionally not distributed.
                # Pin both file digests and independently check every published answer.
                both, digest = FIELD_RECORDS[key]
                check(sha((row['original'] + ' ' + expected).encode()) == both, key + ' roster file digests')
                check(row['references'] == 0 and not row['comment_removed'], key + ' metadata')
                answers = json.loads(buf)['answers']
                check(sha(json.dumps(answers, sort_keys=True, separators=(',', ':')).encode()) == digest, key + ' answers')
            elif not row['comment_removed']:
                raw = DIGEST.sub(lambda m: reverse.get(m[0], m[0]), buf)
                if key in WORK_LABELS:
                    check(raw.count(b'source-work/') == WORK_LABELS[key], 'source labels')
                    raw = raw.replace(b'source-work/', b'tmp' + b'/giza-' + b'20261212/')
                if key == 'data/evidence/shaker/adjusted/applied_grid.json':
                    check(raw.count(b'"rotor_profiles.py"') == 1, 'rotor module name')
                    raw = raw.replace(b'"rotor_profiles.py"', b'"rotor_cache.py"')
                if 'added_import_line' in row:
                    inserted = row['added_import_line'].encode()
                    check(key == 'tools/osiris/sealed_run.py' and raw.count(inserted) == 1, key + ' import')
                    raw = raw.replace(inserted, b'')
                check(sha(raw) == row['original'], key + ' original bytes')
                check(row['references'] == sum(1 for v in DIGEST.findall(buf) if v in reverse), key + ' count')
                restored += 1
        if key == explain:
            print(json.dumps(row or dict(file=key, published=expected, original=expected), indent=2))
            if key in FIELD_RECORDS:
                print('Original and released digests verified. Published field answers checked without restoring local roster labels.')
            elif row and row['comment_removed']:
                print('A contributor remark was removed. The original source bytes cannot be restored from this edition.')
            elif row:
                print('Reversing the references reproduced the original SHA-256.')
    if explain:
        check(explain in inventory, 'file is in this inventory')
    check(set(FIELD_RECORDS) <= set(changed), 'field record coverage')
    print(len(PORT_INPUTS), 'added port methods and', len(FIELD_RECORDS), 'field answer digests checked.')
    print(len(inventory), 'files checked,', len(plan['files']), 'pre-scoring files verified,', restored, 'original data digests reproduced.')
    print('Local checks detect a mismatched edition. Compare the manifest and experiment digests with the dated issue records as well.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--explain', help='One relative path in data/checksums.json')
    check_all(parser.parse_args().explain)


