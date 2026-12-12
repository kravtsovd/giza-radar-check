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


def check_all(explain=None):
    # only numeric data and records can be reversed without access to the old source comments.
    edition = json.loads(payload('data/public-edition.json'))
    inventory = json.loads(payload('data/checksums.json'))
    locked = payload('data/validation-code.json')
    check(sha(locked) == PORTABLE, 'pre-scoring digest in issue 2')
    plan = json.loads(locked)
    check(plan['composite'] == edition['composite'], 'forecast methods')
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
            if not row['comment_removed']:
                raw = DIGEST.sub(lambda m: reverse.get(m[0], m[0]), buf)
                if 'added_import_line' in row:
                    inserted = row['added_import_line'].encode()
                    check(key == 'tools/osiris/sealed_run.py' and raw.count(inserted) == 1, key + ' import')
                    raw = raw.replace(inserted, b'')
                check(sha(raw) == row['original'], key + ' original bytes')
                check(row['references'] == sum(1 for v in DIGEST.findall(buf) if v in reverse), key + ' count')
                restored += 1
        if key == explain:
            print(json.dumps(row or dict(file=key, published=expected, original=expected), indent=2))
            if row and row['comment_removed']:
                print('A contributor remark was removed. The original source bytes cannot be restored from this edition.')
            elif row:
                print('Reversing the references reproduced the original SHA-256.')
    if explain:
        check(explain in inventory, 'file is in this inventory')
    print(len(inventory), 'files checked,', len(plan['files']), 'pre-scoring files verified,', restored, 'original data digests reproduced.')
    print('Local checks detect a mismatched edition. Compare the manifest and experiment digests with the dated issue records as well.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--explain', help='One relative path in data/checksums.json')
    check_all(parser.parse_args().explain)


