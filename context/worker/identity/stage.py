"""Provision an empty private model directory, or validate the complete local cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

PINS={
    "wan": ("41aac53281ca6d42b02e7873c6178dcb40ceb0d20a622068618eb05ffb45e682",Path("weights")),
    "portrait": ("337420c34b6f7aa99d6ed967c091177858f774485529d0b2f165980ff67a98af",Path("still/weights")),
}

def manifest(group, base_dir=None):
    raw=Path(__file__).with_name(group+".lock.json").read_bytes()
    expected,default_base=PINS[group]
    if hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()!=expected:
        raise ValueError("Model lock mismatch")
    base=Path(base_dir) if base_dir is not None else default_base
    return [(base,rec) for rec in json.loads(raw)]

def check(p,r):
    if p.stat().st_size!=r["size"]:
        raise ValueError("Wrong size: "+p.name)
    if r["sha256"]:
        with p.open("rb") as f:
            correct=hashlib.file_digest(f,"sha256").hexdigest()==r["sha256"]
    else:
        header=("blob "+str(r["size"])+"\0").encode()
        correct=hashlib.sha1(header+p.read_bytes(),usedforsecurity=False).hexdigest()==r["git"]
    if not correct:
        raise ValueError("Model digest mismatch: "+p.name)

def provision(entry,fetch=False):
    base,r=entry
    dest=base/r["name"]
    if not dest.resolve().is_relative_to(base.resolve()):
        raise ValueError("Path outside model directory")
    if not fetch or dest.exists():
        check(dest,r)
        return
    import requests
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".part")
    url="https://huggingface.co/"+r["repo"]+"/resolve/"+r["revision"]+"/"+r["name"]
    for attempt in range(4):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset<r["size"]:
                headers={"Range":f"bytes={offset}-"} if offset else {}
                with requests.get(url,headers=headers,stream=True,timeout=(20,90)) as resp:
                    resp.raise_for_status()
                    with tmp.open("ab" if resp.status_code==206 and offset else "wb") as f:
                        for chunk in resp.iter_content(4194304):
                            f.write(chunk)
            check(tmp,r)
            tmp.replace(dest)
            print("Verified",dest,flush=True)
            return
        except requests.RequestException:
            if attempt==3:
                raise

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode_group=parser.add_mutually_exclusive_group()
    mode_group.add_argument("--fetch",action="store_true",help="Allow downloads of locked model files during provisioning only")
    mode_group.add_argument("--verify-only",action="store_true",help="Verify local locked model files offline without any network fetch (default behavior)")
    parser.add_argument("--group",choices=["wan","portrait","all"],default="all")
    parser.add_argument("--weights-dir",type=Path,default=None,help="Override base directory for the 'wan' group (default: weights)")
    parser.add_argument("--portrait-dir",type=Path,default=None,help="Override base directory for the 'portrait' group (default: still/weights)")
    args=parser.parse_args()
    overrides={"wan": args.weights_dir, "portrait": args.portrait_dir}
    files=[e for group in PINS if args.group in (group,"all") for e in manifest(group, overrides.get(group))]
    do_fetch=bool(args.fetch) and not bool(args.verify_only)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda entry:provision(entry,do_fetch),files))
    print("All",len(files),"model files verified")
