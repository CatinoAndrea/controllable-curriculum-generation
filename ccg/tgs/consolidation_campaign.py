"""Independent extension of the immutable ccg_paper_v1 campaign."""
import argparse,json,os,sys,subprocess,time
from pathlib import Path
from ccg.train import normalize
from ccg.campaign import state,evaluate_secondary
from ccg.experiment import argv
from ccg.utils.manifest import source_hashes,git_info,digest
from ccg.utils.storage import read,write,lock

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--seeds',nargs='+',type=int,required=True)
    pa.add_argument('--verify-only',action='store_true')
    a=pa.parse_args()
    root=Path('/out')
    original=read(Path('/baseline/campaign.json'))
    assert original['git']['commit']=='16037aac1f6ccd9ceab9b0bf4b68993e3d1a023f'
    assert original['image']==os.environ['CCG_IMAGE_ID']
    assert sorted(a.seeds)==sorted(set(a.seeds)) and set(a.seeds)<=set(range(5))
    datasets={n:original['datasets'][n] for n in ('tgs','sfl')}
    for name,d in datasets.items():
        assert digest(Path(d['path'])/'levels.npz')==d['sha256']
        assert read(Path(d['path'])/'manifest.json')['sha256']==d['sha256']
    runs=[]
    for r in original['runs']:
        if r['label']!='two_stage' or r['seed'] not in a.seeds:continue
        c=r['config'];new=normalize('two_stage_consolidation',r['seed'],total_steps=c['requested_steps'],checkpoint_interval=c['checkpoint_interval'],generator_workers=c['generator_workers'],heldout=c['heldout'],actor_batch=c['actor_batch'])
        assert dict(new,method='two_stage')==c
        runs.append(dict(r,label='two_stage_consolidation',config=new))
    assert sorted(r['seed'] for r in runs)==sorted(a.seeds)
    p=dict(name='ccg_two_stage_consolidation',runs=runs,datasets=datasets,image=original['image'],source_hashes=source_hashes(),git=git_info(),baseline_commit=original['git']['commit'],baseline_manifest_sha256=digest('/baseline/campaign.json'),consolidation=dict(fraction=.15,slots=38,fresh_slots=218,ranking='F_MAX',forgetting_threshold=.05,admission=[.6,.95],insertion_target=.8,max_admit=256,fallback=.7,chunk=5000,max_chunks=3,episodes=10))
    assert p['git']['commit'] and not p['git']['dirty'],p['git']
    if a.verify_only:
        print('VERIFIED',p['git'],a.seeds,flush=True);return
    with lock(root/'campaign.lock'):
        marker=root/'campaign.json'
        if marker.exists():assert read(marker)==p
        else:write(marker,p)
        for i,r in enumerate(runs,1):
            path=root/'runs'/r['label']/f"seed{r['seed']}"
            detail=dict(index=i,total=len(runs),label=r['label'],seed=r['seed'])
            state(root,'training',**detail)
            if path.exists():
                m=read(path/'manifest.json')
                assert m['config']==r['config'] and m['source_hashes']==p['source_hashes']
                cmd=None if (path/'exit.json').exists() and read(path/'exit.json')['status']=='COMPLETED' else [sys.executable,'-m','ccg.train','--resume',str(path)]
            else:cmd=argv(r['config'],path)
            print('RUN',r['seed'],flush=True)
            if cmd:subprocess.run(cmd,check=True)
            assert read(path/'exit.json')['status']=='COMPLETED'
            state(root,'evaluation',dataset='sfl',**detail)
            evaluate_secondary(root,r,p,path,'sfl')
            write(path/'paper_complete.json',dict(status='COMPLETED',datasets=list(datasets),timestamp=time.time()))
            print('COMPLETE',r['seed'],flush=True)
        state(root,'complete',total=len(runs))

if __name__=='__main__':main()
