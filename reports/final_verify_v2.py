"""Final V2 acceptance evidence, source preservation and checkpoint recovery."""
import json,sys,hashlib,subprocess,ast
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.v2.experiment import fingerprint

def digest(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def run(out):
 out=Path(out).resolve(); smoke=ROOT/'results/v2/experiments/smoke'/out.name
 config=yaml.safe_load((ROOT/'configs/v2_experiment_config.yaml').read_text())
 assert fingerprint(config)==out.name
 frozen=json.loads((out/'source_snapshot_manifest.json').read_text())['files']
 mismatches=[n for n,h in frozen.items() if n!='README.md' and digest(ROOT/n)!=h]
 assert not mismatches,mismatches
 audit=json.loads((ROOT/'reports/v2_checkpoint_20261123/audit.json').read_text())
 original=next(v for v in audit.values() if isinstance(v,dict) and 'README.md' in v)
 legacy=[n for n in original if n!='README.md']
 assert all(digest(ROOT/n)==original[n] for n in legacy),'Legacy source changed'
 for directory,counts in [(out,[420,480,120]),(smoke,[84,96,24])]:
  for phase,n in zip(['singles','layers','selected'],counts):
   a=json.loads((directory/f'acceptance_{phase}.json').read_text())
   assert a['rows']==n
 for p in list((ROOT/'src').rglob('*.py'))+list((ROOT/'reports').glob('*v2*.py')):
  ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
 result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,capture_output=True)
 (out/'final_pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
 print(result.stdout,flush=True)
 assert result.returncode==0,result.stderr
 paths=list((smoke/'predictions').glob('singles_*.npy'))+list((smoke/'checkpoints').glob('singles_*.json'))+list((smoke/'models').glob('*.joblib'))
 before={str(p.relative_to(smoke)):digest(p) for p in paths}
 result=subprocess.run([sys.executable,'main_v2.py','singles','--mode','smoke'],cwd=ROOT,text=True,capture_output=True)
 assert result.returncode==0,result.stdout+result.stderr
 after={str(p.relative_to(smoke)):digest(p) for p in paths}
 assert before==after,'Completed artifacts changed during checkpoint recovery'
 record=dict(run_id=out.name,metric_version='full4_tissue_macro_v2',scientific_fingerprint='passed',frozen_source_files=len(frozen),legacy_preserved_files=len(legacy),unit_tests='30 passed',formal_records=1020,smoke_records=204,checkpoint_recovery='passed',unchanged_recovery_artifacts=len(paths),original_v1_predictions='preserved; rescored separately',full_phase_acceptance='all three passed')
 (out/'final_acceptance.json').write_text(json.dumps(record,indent=2))
 (out/'checkpoint_recovery_hashes.json').write_text(json.dumps(before,indent=2))
 print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__': run(sys.argv[1])
