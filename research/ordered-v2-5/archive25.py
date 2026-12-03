"""Verify the complete published archive, stage chain and release decision."""
import hashlib
import json
from pathlib import Path
import subprocess

from paths25 import HERE, V21, V22, V24

ROOT = HERE.parents[1]
PKG = HERE.relative_to(ROOT).as_posix()
BASE = "367f48424718028d62f162827c1d08851e95b126"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok,why):
    if not ok:
        raise ValueError(why)


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def audit(history=False):
    r = HERE/"results"
    files = {p.relative_to(HERE).as_posix():sha(p) for p in r.rglob("*") if p.is_file()}
    require(files and files==read(HERE/"evidence_sha256.json"),"Archive file or hash mismatch")
    for name,digest in read(HERE/"panels/sha256.json").items():
        require(sha(HERE/"panels"/name)==digest,"Panel digest")
    frozen = read(r/"freeze.json")
    selected = frozen["selected_arm"]
    for key in ("selection","reset"):
        require(frozen[key+"_sha256"]==sha(r/"fit"/(key+".json")),"Frozen fit receipt")
    require({v["file"]:v["sha256"] for v in frozen["checkpoints"].values()}==
            read(r/"local_tensor_hashes.json"),"Private selector hash receipt")
    primary = read(r/"primary.json")
    seal = read(r/"seal/summary.json")
    controls = read(r/"controls.json")
    dev = read(r/"development.json")
    require(frozen["checkpoints"]==seal["selectors"]==dev["checkpoint_references"],"Selection changed")
    require(dev["selected_arm"]==selected==seal["selected"]==primary["selected"]==controls["selected"],"Wrong winner")
    require(primary["primary"]==seal["primary"] and primary["passes"]==seal["passes"],"Gate mismatch")
    require(read(r/"roles_seal.json")["structural"]==seal["structural"],"Role recount mismatch")
    eligible = primary["primary"] and all(seal["structural"].values())
    require(eligible==seal["eligible"] and (controls["challenge"]["rows"]==576 if eligible else
            controls["challenge"]["rows"]==0),"Challenge eligibility mismatch")
    release = ("PASS" if controls["challenge"]["qualified"] else "PARTIAL") if eligible else "HOLD"
    require(release==controls["release"],"Incorrect release decision")
    total = 0.
    revisions = []
    for stage,limit,report in (("fit",5400,dev),("seal",19800,primary)):
        d = r/stage
        env,guard = read(d/"environment.json"),read(d/"resource.json")
        revisions.append(env["stage_commit"])
        for v,p in (("v21",V21),("v22",V22),("v24",V24)):
            require(env[v+"_checkpoints"]==read(p/"results/freeze.json")["checkpoints"],"Wrong inherited tensors")
        native = read(d/"runtime_resource.json")
        require(native["provenance"]==read(V24/"results/seal/runtime_resource.json")["provenance"] and
                native["frozen_parameters_requiring_grad"]==0,"Changed native model")
        total += guard["wall_seconds"]
        require(guard["stage"]==stage and guard["status"]=="complete" and guard["exit_code"]==0 and
                0<guard["logical_cpus"]<=8 and 0<guard["wall_seconds"]<=limit and total<=25200 and
                abs(guard["aggregate_wall_seconds"]-total)<1e-5 and guard["peak_bytes"]<48*1024**3 and
                guard["campaign_bytes_before_receipt"]<1024**3,"Resource accounting failure")
        require(read(d/"reset.json")["status"]=="PASS" and sha(d/"predictions.jsonl.gz")==report["predictions_sha256"],
                "Reset or raw evidence failure")
    require(revisions[0]==frozen["protocol_commit"],"Wrong registration revision")
    if history:
        for a,b in zip([BASE,*revisions],[*revisions,"HEAD"]):
            git("merge-base","--is-ancestor",a,b)
        earlier = set(git("ls-tree","-r","--name-only",revisions[1],"--",PKG).splitlines())
        require(not earlier.intersection(git("diff","--name-only",revisions[1],"HEAD").splitlines()),"Amended frozen files")
        require(not git("diff","--name-only",revisions[0],revisions[1],"--",PKG+"/panels","*.py").strip(),"Protocol code changed")
        require(json.loads(git("show",revisions[1]+":"+PKG+"/results/freeze.json"))==frozen,"Freeze not published")
        require(all(n.startswith(PKG+"/") or n in ("README.md","WHITEPAPER.md","STUDY_REVIEW.md") for n in
                    git("diff","--name-only",BASE,"HEAD").decode().splitlines()),"Historical artifact changed")
    return dict(files=len(files),stage_commits=revisions,wall_seconds=total,selected=selected,
                primary=primary["primary"],structural=all(seal["structural"].values()),release=release)


if __name__=="__main__":
    import sys
    print(json.dumps(audit("--history" in sys.argv)))
