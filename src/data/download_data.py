"""Install a manually authenticated official archive; never bypass NITRC login/license."""
import argparse
import hashlib
import zipfile
import tarfile
from pathlib import Path
from .load_data import ROOT

def inspect_archive(path):
    path=Path(path)
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            bad=archive.testzip()
            if bad: raise ValueError(f'ZIP CRC failed: {bad}')
            names=archive.namelist()
    elif tarfile.is_tarfile(path):
        with tarfile.open(path,'r:gz') as archive:
            names=[]
            for member in archive.getmembers():
                if member.issym() or member.islnk(): raise ValueError('Links in archive are not allowed')
                names.append(member.name)
                if member.isfile():
                    stream=archive.extractfile(member)
                    while stream.read(1024*1024): pass
    else: raise ValueError('Not a supported archive; check for a downloaded login page')
    for name in names:
        if not (ROOT/'data/raw'/name).resolve().is_relative_to((ROOT/'data/raw').resolve()): raise ValueError('Unsafe archive member')
    return {'sha256':digest,'entries':names}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    result=inspect_archive(args.archive)
    print('Archive passed integrity/readability and path checks; SHA256:',result['sha256'])
    print('\n'.join(result['entries'][:30]))

if __name__=='__main__': main()
