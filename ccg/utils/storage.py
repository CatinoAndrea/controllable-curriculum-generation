"""Atomic local writes, process locks and committed log offsets."""
from contextlib import contextmanager
import fcntl,json,os,tempfile
from pathlib import Path

def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        fsync_dir(path.parent)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def write(path,obj):
    atomic(path,json.dumps(obj,allow_nan=False,indent=2,sort_keys=True).encode()+b'\n')

def read(path):
    return json.loads(Path(path).read_text())

def append(path,obj):
    with Path(path).open('ab') as f:
        f.write(json.dumps(obj,allow_nan=False,separators=(',',':')).encode()+b'\n')
        f.flush()

@contextmanager
def lock(path):
    with Path(path).open('a+b') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another process holds {path}') from None
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

LOGS=('curriculum.jsonl','training.jsonl','progress.jsonl')

def log_offsets(root):
    offsets={}
    for name in LOGS:
        p=root/'metrics'/name
        if p.exists():
            with p.open('rb') as f:
                os.fsync(f.fileno());offsets[name]=os.fstat(f.fileno()).st_size
        else:offsets[name]=0
    fsync_dir(root/'metrics')
    return offsets

def rollback(root,meta):
    """Discard only artifacts written beyond the last durable refresh."""
    import re
    for name in LOGS:
        p=root/'metrics'/name;size=meta['log_offsets'][name]
        if not p.exists():
            if size:raise RuntimeError(f'Missing committed log: {p}')
            continue
        with p.open('r+b') as f:
            if os.fstat(f.fileno()).st_size<size:raise RuntimeError(f'Truncated committed log: {p}')
            f.truncate(size);f.flush();os.fsync(f.fileno())
    for directory,pattern,limit in [
        ('checkpoints',r'u(\d+)\.safetensors',meta['update']),
        ('metrics',r'u(\d+)\.(?:json|npz)',meta['update']),
        ('audits',r'g12_(\d+)\.json\.gz',meta['cycle']-1)]:
        for p in (root/directory).iterdir():
            m=re.fullmatch(pattern,p.name)
            if m and int(m.group(1))>limit:p.unlink()
    for path in (root/'exit.json',root/'checkpoints'/'final.safetensors'):
        if path.exists():path.unlink()
