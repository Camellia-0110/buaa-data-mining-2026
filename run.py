"""Run the entire project, with no shell or IDE dependence."""
import sys, os, argparse, subprocess, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STAGES=['cluster','stress','vision','weather','thyroid','robustness','compare','neighbors','figures','verify']
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT.parent/'DM_2026_Dataset')
    p.add_argument('--only',nargs='+',choices=STAGES,help='Execute a subset in dependency order')
    args=p.parse_args()
    path=args.data.expanduser().resolve()
    cache=ROOT/'.cache'
    cache.mkdir(exist_ok=True)
    env=dict(os.environ,DM_DATA=str(path),MPLCONFIGDIR=str(cache/'mpl'),XDG_CACHE_HOME=str(cache),
             OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='3',VECLIB_MAXIMUM_THREADS='3',
             PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='2026')
    for name in STAGES:
        if args.only and name not in args.only:
            continue
        print(f'\n=== {name} ===',flush=True)
        start=time.perf_counter()
        subprocess.run([sys.executable,'-u',str(ROOT/'src'/(name+'.py'))],env=env,cwd=ROOT,check=True)
        print(f'{name} finished in {time.perf_counter()-start:.1f} s',flush=True)
if __name__=='__main__':
    main()
