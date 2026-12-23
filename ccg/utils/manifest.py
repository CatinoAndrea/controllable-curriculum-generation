"""Record and validate the scientific contract and execution environment."""
import hashlib,importlib.metadata as md,os,subprocess
from pathlib import Path
from .storage import read,write
ROOT=Path(__file__).resolve().parents[2]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def source_hashes():
    paths=[* (ROOT/'ccg').rglob('*.py'),*(ROOT/'vendor'/'jaxued').rglob('*.py'),ROOT/'requirements.txt',ROOT/'Dockerfile']
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}

def git_info():
    def git(*args):
        try:return subprocess.check_output(['git','-C',str(ROOT),*args],stderr=subprocess.DEVNULL,text=True).strip()
        except (OSError,subprocess.CalledProcessError):return None
    return dict(commit=git('rev-parse','HEAD'),dirty=bool(git('status','--porcelain')))

def create(config,dataset,devices):
    versions={}
    for p in ('jax','jaxlib','flax','optax','numpy','numba','distrax','chex','safetensors'):
        try:versions[p]=md.version(p)
        except md.PackageNotFoundError:versions[p]=None
    return dict(schema=1,config=config,dataset=dataset,source_hashes=source_hashes(),git=git_info(),
        versions=versions,devices=[str(d) for d in devices],
        determinism={k:os.environ.get(k) for k in ('JAX_PLATFORMS','CCG_GPU_MATH','XLA_FLAGS','CUBLAS_WORKSPACE_CONFIG')})

def validate(old,new):
    for k in ('schema','config','dataset','source_hashes','versions','determinism'):
        if old.get(k)!=new.get(k):raise ValueError(f'Resume contract differs: {k}')
