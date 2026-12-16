"""Policy milestones and crash-consistent, local-only resume snapshots.

Resume commits occur at completed refresh boundaries; no arbitrary object pickle.
The complete curriculum is discarded at these boundaries by design.
"""
import io,json,math,os,shutil,tempfile,zipfile
from pathlib import Path
import numpy as np
from .storage import atomic,fsync_dir,log_offsets
from ccg.core.levels import FIELDS
UNIT=65536

def milestones(updates,interval,requested=None):
    if updates<1 or interval<UNIT:raise ValueError('Checkpoint interval must be >= one PPO update')
    actual=updates*UNIT
    end=int(requested if requested is not None else actual)
    out={0:0,updates:end}
    for target in range(interval,actual,interval):
        u=(target+UNIT-1)//UNIT
        if u<updates:out[u]=target
    return out

def save_policy(params,path):
    from ccg.core.checkpoints import save_params
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    os.close(fd)
    try:
        save_params(params,tmp)
        with open(tmp,'rb') as f:os.fsync(f.fileno())
        os.replace(tmp,path);fsync_dir(path.parent)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def _memory_bytes(memory):
    n=len(memory.rows)
    if n!=len(memory.p):raise ValueError('Replay length mismatch')
    b=io.BytesIO()
    arrays={k:np.asarray([r[k] for r in memory.rows],dtype=d) for k,d in zip(FIELDS,(np.bool_,np.uint8,np.uint8,np.uint8,np.uint8,np.uint8))}
    np.savez(b,p=memory.p,**arrays)
    return b.getvalue()

def decode_memory(blob,memory):
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        memory.p=z['p'].copy()
        arrays={k:z[k] for k in FIELDS}
        memory.rows=[{k:arrays[k][i].tolist() for k in FIELDS} for i in range(len(memory.p))]

def tuple_tree(x):
    return tuple(tuple_tree(v) for v in x) if isinstance(x,list) else x

def commit(root,meta,solver_bytes,memory,seen):
    root=Path(root);d=root/'checkpoints';latest=d/'resume.zip';previous=d/'resume.previous.zip'
    meta=dict(meta,schema=1,log_offsets=log_offsets(root))
    fd,tmp=tempfile.mkstemp(prefix='.resume.',dir=d);os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            z.writestr('metadata.json',json.dumps(meta,allow_nan=False,separators=(',',':')))
            z.writestr('solver.msgpack',solver_bytes,compress_type=zipfile.ZIP_STORED)
            z.writestr('memory.npz',_memory_bytes(memory))
            z.writestr('seen.bin',bytes.fromhex(''.join(sorted(seen))),compress_type=zipfile.ZIP_STORED)
        with open(tmp,'rb') as f:os.fsync(f.fileno())
        if latest.exists():
            prevtmp=d/'.resume.previous.tmp'
            if prevtmp.exists():prevtmp.unlink()
            os.link(latest,prevtmp);os.replace(prevtmp,previous)
        os.replace(tmp,latest);fsync_dir(d)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def restore(root):
    d=Path(root)/'checkpoints';latest=d/'resume.zip';prev=d/'resume.previous.zip'
    errors=[]
    for p in (latest,prev):
        try:
            with zipfile.ZipFile(p) as z:
                m=json.loads(z.read('metadata.json'));s=z.read('solver.msgpack')
                mem=z.read('memory.npz');raw=z.read('seen.bin')
                if m['schema']!=1 or len(raw)%32:raise ValueError('Invalid resume schema')
                seen={raw[i:i+32].hex() for i in range(0,len(raw),32)}
            if p==prev:
                # Restore a valid latest without overwriting the good backup with corrupt data.
                fd,tmp=tempfile.mkstemp(prefix='.recover.',dir=d);os.close(fd)
                try:
                    shutil.copyfile(prev,tmp)
                    with open(tmp,'rb') as f:os.fsync(f.fileno())
                    os.replace(tmp,latest);fsync_dir(d)
                finally:
                    if os.path.exists(tmp):os.unlink(tmp)
                print('Recovered previous valid resume snapshot',flush=True)
            return m,s,mem,seen
        except (OSError,zipfile.BadZipFile,ValueError,KeyError,RuntimeError) as e:errors.append(str(e))
    raise RuntimeError('No valid resume snapshot: '+'; '.join(errors))
