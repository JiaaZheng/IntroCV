"""Skip complete verified files; resume official downloads without 416 failures."""
import argparse,hashlib,subprocess
from pathlib import Path

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

p=argparse.ArgumentParser();p.add_argument('url');p.add_argument('destination');p.add_argument('sha256');args=p.parse_args()
target=Path(args.destination);target.parent.mkdir(exist_ok=True,parents=True)
if target.exists() and digest(target)==args.sha256:
    print('VERIFIED, SKIP DOWNLOAD',target)
else:
    subprocess.run(['curl','--http1.1','-L','--fail','--retry','5','-C','-',args.url,'-o',str(target)],check=True)
    actual=digest(target)
    if actual!=args.sha256: raise SystemExit(f'Checksum mismatch for {target}: {actual}. Inspect/rename the file before retrying.')
    print('DOWNLOADED AND VERIFIED',target)
