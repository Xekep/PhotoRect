"""Manual CI check for the platform-specific CPU interpreter and PyTorch wheels."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ai_pack


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        archives=[]
        for url,digest in ai_pack.packages('cpu'):
            path=root/url.split('/')[-1]
            ai_pack.fetch(url,path,lambda _:None)
            archives.append((path,digest))
        ai_pack.unpack_runtime(root/ai_pack.RUNTIME,archives,print)
        ai_pack.run_worker(root,'check',root,print)


if __name__=='__main__':
    main()
