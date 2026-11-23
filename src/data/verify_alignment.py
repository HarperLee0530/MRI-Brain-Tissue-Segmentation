"""Verify Analyze native label padding against original official labels and README offsets."""
import re
import json
import tarfile
import hashlib
import numpy as np
import nibabel as nib
from .load_data import ROOT,RAW,subjects,decode_labels


def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def expected_padding(offset,first_image_slice):
    # README: T1 slice - offset = segmentation slice, numbered starting at one.
    return offset+1-first_image_slice


def verify():
    archive=ROOT/'data/downloads/20Normals_T1_seg.tgz'
    readme_path=ROOT/'data/metadata/20Normals.README.txt'
    text=readme_path.read_text(encoding='utf-8-sig')
    offset_text=re.search(r'Scan\s+Offset\s*\n(.*?)NOTE:',text,re.S).group(1)
    offsets={f'{a}_{b}':int(c) for a,b,c in re.findall(r'^\s*(\d+)\s+(\d+)\s+(-?\d+)\s*$',offset_text,re.M)}
    first_text=re.search(r'\(f=first slice, l=last slice\)(.*?)Note also',text,re.S).group(1)
    first={f'{a}_{b}':int(c) for a,b,c,d in re.findall(r'^\s*(\d+)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s*$',first_text,re.M)}
    spacing_text=re.search(r'ID#, Col Res,\s+Row Res,\s+Slice Res(.*?)Note that',text,re.S).group(1)
    spacing={int(i):[float(x),float(z),float(y)] for i,x,y,z in re.findall(r'^\s*(\d+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)',spacing_text,re.M)}
    rows=[]
    with tarfile.open(archive,'r:gz') as tar:
        # Fully read gzip stream for integrity; only use named regular scientific files.
        for member in tar.getmembers():
            if member.isfile():
                stream=tar.extractfile(member)
                while stream.read(1024*1024): pass
        for subject in subjects():
            c,r,z,swap=map(int,tar.extractfile(f'20Normals_T1_seg/{subject}.hdr').read().split())
            raw=tar.extractfile(f'20Normals_T1_seg/{subject}.buchar').read()
            assert len(raw)==c*r*z and swap==0
            original=np.frombuffer(raw,np.uint8).reshape(z,r,c)
            assert set(np.unique(original))=={0,128,192,254}
            # Original README uses top-left row origin; Analyze reverses this row axis.
            original=original[:,::-1,:]
            label=nib.load(RAW/'20Normals_T1_seg'/f'{subject}.hdr')
            native=np.rint(np.asarray(label.dataobj)).astype(np.uint8).squeeze().transpose(1,2,0)
            start=expected_padding(offsets[subject],first[subject])
            src=max(0,-start); dst=max(0,start)
            count=min(len(original)-src,len(native)-dst)
            expected=np.zeros_like(native)
            expected[dst:dst+count]=original[src:src+count]
            if not np.array_equal(expected,native): raise ValueError(f'Original labels / documented padding disagree: {subject}')
            rows.append(dict(subject=subject,offset=offsets[subject],first_image_slice=first[subject],
                             expected_padding=start,exact_voxel_match=True,
                             original_shape=list(original.shape),native_shape=list(native.shape),
                             cropped_original_tissue_voxels=int(np.count_nonzero(original[:src])+np.count_nonzero(original[src+count:])),
                             spacing_array_mm=spacing[int(subject.split('_')[0])]))
    result=dict(status='verified',scope='Native Analyze voxel pairing verified against original segmentation and official T1 slice offsets; do not resample using inconsistent export origins',
                limitation='Subject 1_24 original first two label slices are outside the distributed Analyze MRI; scoring limited to distributed MRI coverage',
                source_seg_sha256=digest(archive),source_analyze_sha256=digest(ROOT/'data/downloads/20Normals_T1_analyze.zip'),
                source_readme_sha256=digest(readme_path),spacing_source='Updated official README subject-specific original lattice; axis order column,slice,row',subjects=rows)
    out=ROOT/'data/metadata/alignment_verified.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Verified native label padding for all 20 subjects using documented offsets.')
    print('Cropped original tissue:',sum(r['cropped_original_tissue_voxels'] for r in rows))
    return result

if __name__=='__main__': verify()
