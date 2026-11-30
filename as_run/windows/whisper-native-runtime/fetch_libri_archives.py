from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, subprocess, time, uuid
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'netcache'/'official-openslr-12'
CACHE.mkdir(exist_ok=True,parents=True)
SUMS={'dev-clean':'42e2234ba48799c1f50f24a7926300a1','dev-other':'c8d0bcc9cca99d4f8b62fcc847357931','test-clean':'32fa31d27d2e1cad72775fee3f4849a9','test-other':'fb5a50374b501bb3bac4815ee91d3135'}
def md5(path):
    with path.open('rb') as h:return hashlib.file_digest(h,'md5').hexdigest()
def fetch(name):
    dest=CACHE/f'{name}.tar.gz'
    if dest.exists() and md5(dest)==SUMS[name]:return
    part=dest.with_suffix('.gz.partial')
    sources=['https://openslr.trmal.net/resources/12','https://www.openslr.org/resources/12','https://openslr.elda.org/resources/12']
    for host in sources:
        url=f'{host}/{dest.name}'
        print('Fetching',url,flush=True)
        p=subprocess.run(['curl.exe','-fsSL','--connect-timeout','12','--speed-time','25','--speed-limit','100000','--max-time','480','--retry','1','--continue-at','-','-o',str(part),url])
        if p.returncode==0:
            got=md5(part)
            if got!=SUMS[name]:
                bad=part.with_name(part.name+'.bad-'+uuid.uuid4().hex[:8]); part.replace(bad)
                print('Checksum mismatch',name,got,flush=True)
                continue
            part.replace(dest);print('Verified official archive',name,dest.stat().st_size,flush=True)
            return
    raise RuntimeError(f'Failed to acquire {name}')
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,SUMS))
