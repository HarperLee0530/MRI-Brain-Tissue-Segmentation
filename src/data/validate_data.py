from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    archive = ROOT / 'data/downloads/20Normals_T1_analyze.zip'
    if not archive.exists():
        raise SystemExit(f'Dataset missing. Log in to NITRC and save 20Normals_T1_analyze.zip to {archive.parent}')
    if not zipfile.is_zipfile(archive):
        raise SystemExit('Not a ZIP archive; check whether a login HTML page was saved.')
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise SystemExit(f'CRC failure: {bad}')
        entries = z.namelist()
    digest = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
    print(f'ZIP CRC passed; entries={len(entries)}; SHA256={digest}')
    print('Archive verified only. Tissue mapping and spatial alignment require inspection before extraction/loading.')
    for name in entries[:40]:
        print(name)

if __name__ == '__main__':
    main()
