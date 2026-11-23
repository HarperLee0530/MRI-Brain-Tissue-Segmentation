import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np


def verify(out):
    out=Path(out); manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    frames={i:pd.read_csv(out/f'tables/experiment{i}_results.csv',dtype={'subject':str}) for i in [1,2,3]}
    n=sum(len(f['test']) for f in manifest['folds'])
    for i,multiplier in [(1,2),(2,8),(3,24)]:
        f=frames[i]; assert len(f)==n*multiplier
        assert not f.duplicated(['fold','subject','algorithm','group','noise']).any()
        assert f.macro_f1.between(0,1).all()
    keys=['fold','subject','algorithm','group']
    a=frames[2].merge(frames[3][frames[3].noise==0],on=keys,suffixes=('_e2','_e3'),validate='one_to_one')
    assert np.array_equal(a.macro_f1_e2,a.macro_f1_e3)
    a=frames[1].merge(frames[2][frames[2].group=='A'],on=keys,suffixes=('_e1','_e2'),validate='one_to_one')
    assert np.array_equal(a.macro_f1_e1,a.macro_f1_e2)
    assert (frames[3].groupby(['subject','noise']).noise_seed.nunique()==1).all()
    assert (frames[3].groupby(['subject','noise']).reference_intensity.nunique()==1).all()
    assert np.allclose(frames[3].f1_drop,frames[3].clean_macro_f1-frames[3].macro_f1)
    for (subject,noise),part in frames[3].groupby(['subject','noise']):
        images=[]
        for row in part.itertuples():
            path=out/f'predictions/f{row.fold}_{subject}_{row.algorithm}_{row.group}_{noise:.2f}_preview.npz'
            with np.load(path) as preview: images.append(preview['mri'].copy())
        assert all(np.array_equal(images[0],image) for image in images[1:])

    for path in (out/'models').glob('*.json'):
        meta=json.loads(path.read_text(encoding='utf-8'))
        train,test=set(meta['train_subjects']),set(meta['test_subjects'])
        inner,val=set(meta['tuning']['inner_train']),set(meta['tuning']['validation_subjects'])
        assert not train&test and not inner&val and inner|val==train
    required=['experiment1_comparison','experiment1_confusion_matrices','experiment2_ablation',
              'experiment2_segmentation_comparison','experiment3_robustness_curves',
              'experiment3_noise_examples','experiment3_confusion_matrices']
    assert all((out/f'figures/{name}.png').stat().st_size>1000 for name in required)
    assert len(list((out/'checkpoints').glob('*.json')))==n*24
    if manifest['mode']=='full': assert len(list((out/'predictions').glob('*.npy')))==n*24
    report=dict(mode=manifest['mode'],run_id=manifest['run_id'],rows={i:len(f) for i,f in frames.items()},
                subjects=n,zero_noise_reuse='passed',seed_consistency='passed',identical_saved_noise_images='passed',split_leakage_check='passed',
                figures='passed',checkpoint_count=n*24)
    (out/'acceptance_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('directory'); args=parser.parse_args(); verify(args.directory)
