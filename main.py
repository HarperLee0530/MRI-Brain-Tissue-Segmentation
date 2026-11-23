import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description='IBSR K-Means and KNN tissue segmentation')
    parser.add_argument('command',choices=['validate','1','2','3','all'])
    parser.add_argument('--mode',choices=['smoke','full'],default='smoke')
    parser.add_argument('--config',type=Path)
    args=parser.parse_args()
    if args.command=='validate':
        from src.data.validate_data import main as archive_check
        from src.data.audit_data import main as audit
        archive_check(); audit()
        from src.data.verify_alignment import verify
        verify()
        from src.data.load_data import subjects,load_subject
        for subject in subjects(): load_subject(subject)
        print('Dataset gate passed')
    else:
        from src.experiments.runner import run
        run(args.command,args.mode,args.config)

if __name__=='__main__': main()
