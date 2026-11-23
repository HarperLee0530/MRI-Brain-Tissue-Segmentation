import argparse

def main():
    parser=argparse.ArgumentParser(description='V2 independent correction and controlled optimization')
    parser.add_argument('command',choices=['rescore','audit','singles','layers','selected'])
    parser.add_argument('--mode',choices=['smoke','full'],default='smoke')
    parser.add_argument('--methods',nargs='+')
    args=parser.parse_args()
    if args.command=='rescore':
        from src.v2.rescore import run
        run()
    elif args.command=='audit':
        from src.v2.audit import run
        run()
    else:
        from src.v2.experiment import run
        run(args.mode,args.command,args.methods)

if __name__=='__main__': main()
