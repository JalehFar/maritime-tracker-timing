"""Provision verified inference-only weights from an approved folder or source."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/'weights/manifest.json').read_text())

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify(root,name):
    path=root/name
    if not path.is_file() or sha(path) not in MANIFEST[name]['sha256']:
        raise ValueError(f'Missing or checksum-mismatched artifact {name}.')
    return path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'weights')
    parser.add_argument('--from-directory',type=Path)
    parser.add_argument('--approved-base-url')
    parser.add_argument('--only',choices=MANIFEST,nargs='+')
    opts=parser.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    for name in opts.only or MANIFEST:
        dest=opts.output/name
        if dest.exists():
            verify(opts.output,name)
            continue
        temp=dest.with_suffix(dest.suffix+'.partial')
        try:
            if opts.from_directory is not None and (opts.from_directory/name).is_file():
                shutil.copyfile(verify(opts.from_directory,name),temp)
            else:
                url=(opts.approved_base_url.rstrip('/')+'/'+name if opts.approved_base_url else MANIFEST[name].get('url'))
                if not url or not url.startswith('https://'):
                    parser.exit(2,f'Provide an approved HTTPS location or local copy for {name}.\n')
                with urllib.request.urlopen(url,timeout=60) as source,temp.open('xb') as out:
                    shutil.copyfileobj(source,out)
            if sha(temp) not in MANIFEST[name]['sha256']:
                raise ValueError(f'Checksum failed for {name}.')
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
        print(f'Verified {name}')

if __name__=='__main__':
    main()
