"""Development-only paths, complete source/data identity, and guarded recovery."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib, importlib.metadata, json, os, sys

HERE=Path(__file__).resolve().parent
SNAP=HERE/'snapshot'
STUDY=SNAP/'outputs/study'
for p in (STUDY,SNAP/'revision/guidance',SNAP/'revision/reviewer-response',SNAP/'revision/route-training',SNAP/'revision/reset-distributions'):
    sys.path.insert(0,str(p))
ARMS=('rest','heading','moving','route')

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.partial')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False),encoding='utf8');temp.replace(p)
def inside(p,base):
    p=Path(p).resolve();base=Path(base).resolve()
    if not p.is_relative_to(base):raise ValueError(f'Path outside development allowlist: {p}')
    return p
def checked_manifest(base,split):
    base=inside(base,HERE)
    if split not in ('train','development'):raise ValueError('Final/test split access is forbidden')
    manifest=base/('training_manifest.json' if split=='train' else 'manifest.json')
    obj=read(manifest)
    if not obj['blocks'] or any(r['split']!=split for r in obj['blocks']):raise ValueError('Mixed or incorrect data split')
    files={manifest.relative_to(HERE).as_posix():sha(manifest)}
    for r in obj['blocks']:
        p=inside(base/r['cache'],base)
        if sha(p)!=r['sha256']:raise ValueError(f'Changed cache {r["id"]}')
        files[p.relative_to(HERE).as_posix()]=r['sha256']
    return obj,files
def identity(config,data_dir,split,extra=()):
    _,files=checked_manifest(data_dir,split)
    paths=list(SNAP.rglob('*.py'))+list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md',HERE/'design.json',HERE/'source-copy-receipt.json',STUDY/'frozen.json']
    for p in list(paths)+list(extra):
        p=inside(p,HERE);files[p.relative_to(HERE).as_posix()]=sha(p)
    versions={x:importlib.metadata.version(x) for x in ('numpy','scipy','torch','stable-baselines3','gymnasium','cloudpickle')}
    record=dict(config=config,files=files,packages=versions,python=sys.version,scope='development-only-v1')
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest(),record
def validate_limit(budget,until):
    if isinstance(budget,bool) or not isinstance(budget,int) or budget<=0:raise ValueError('Invalid budget')
    limit=budget if until is None else until
    if isinstance(limit,bool) or not isinstance(limit,int) or not 0<limit<=budget:raise ValueError('Stop must be a positive integer <= declared budget')
    return limit
def recovery_receipt(out):
    latest=read(out/'latest.json');src=out/latest['directory']
    resets=out/'resets.jsonl'
    save(out/'recovery-integrity.json',dict(latest=latest,files={p.name:sha(p) for p in src.iterdir() if p.is_file()},reset_bytes=resets.stat().st_size if resets.exists() else 0))
def verify_recovery(out,signature,budget):
    latest=read(out/'latest.json');rec=read(out/'recovery-integrity.json')
    if rec['latest']!=latest or not 0<=latest['steps']<=budget:raise ValueError('Invalid or overshot recovery pointer')
    src=inside(out/latest['directory'],out)
    if {p.name:sha(p) for p in src.iterdir() if p.is_file()}!=rec['files']:raise ValueError('Recovery bytes changed')
    if read(src/'state.json')['signature']!=signature:raise ValueError('Source/data/runtime changed; explicit new run required')
def rollback_reset_tail(out):
    extent=read(out/'recovery-integrity.json')['reset_bytes'];path=out/'resets.jsonl'
    if path.exists():
        if path.stat().st_size<extent:raise ValueError('Committed reset journal incomplete')
        if path.stat().st_size>extent:
            with path.open('r+b') as stream:
                stream.seek(extent);tail=stream.read()
                (out/f'uncommitted-resets-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")}.jsonl').write_bytes(tail)
                stream.truncate(extent)
def verify_evaluation_receipt(path,signature,payload):
    old=read(path)
    if old['signature']!=signature or old['payload_sha256']!=sha(payload):raise ValueError('Stale evaluation receipt refused')
    return old
@contextmanager
def run_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        if sys.platform=='win32':
            import msvcrt
            if path.stat().st_size==0:stream.write(b'0');stream.flush()
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if sys.platform=='win32':stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

