"""Extract the allowlisted development archive into portable review inputs."""
from argparse import ArgumentParser
from contextlib import ExitStack
from csv import DictReader
from hashlib import file_digest, sha256
from itertools import product
import json
import math
from pathlib import Path
import shutil

import numpy as np

OUT = Path(__file__).resolve().parents[1]
LOCK = "52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724"
SEEDS = list(range(71001, 71031))
STEPS = [500000, 1000000]
ARMS = ["rest", "width045", "width090", "width135", "uniform", "heading", "moving", "route"]
CAUSES = ["success", "timeout", "operating_boundary", "effort_exhaustion", "data_edge"]
METRICS = [
    "path_m", "effort_s", "time_s", "tracking_rms_m", "tracking_max_m",
    "captured_goal_min_mean_m", "failed_goal_min_m", "active_goal_min_mean_m",
    "spent_effort_per_reference_km", "completed_cost_effort_per_reference_km",
    "completed_path_excess_pct", "remaining_effort_s",
]

def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(DictReader(handle))

def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def copy(source, target):
    destination = OUT / target
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    assert digest(source) == digest(destination)

def copy_group(source, target, names):
    for name in names:
        copy(source / name, target / name)

def save_arrays(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)

def paths(root):
    rev=root/"revision"
    dev=rev/"development-20261122"
    width=rev/"heading-width-dose-response-20261125"
    exp=width/"experiment-20261126"
    full=rev/"shared-mission-training-20261130"
    efficiency=rev/"efficiency-evaluation-20261130/original-rule-analysis-v2"
    return dev/"delivery-current-study/full-evidence", dev/"uniform-heading-v1", width, exp, exp/"audit-delivery-20261127/full-evidence", full, full/"completion-20261130-2117", efficiency

def pack_single_goal(base, uniform, widths, cases, known):
    case_ids=list(cases)
    locations={key:i for i,key in enumerate(case_ids)}
    initial=[]; positions=[]
    for c in cases.values():
        assert c["scope"]=="development"
        (x,y),(gx,gy)=c["points"][:2]
        initial.append((c["heading"]-math.atan2(gx-x,gy-y)+math.pi)%(2*math.pi)-math.pi)
        positions.append(c["points"])
    shape=(len(ARMS),len(STEPS),len(SEEDS),len(cases))
    gates=np.empty(shape,dtype=np.uint8)
    causes=np.empty(shape,dtype=np.uint8)
    bins=np.full((6,*shape[1:],9),255,dtype=np.uint8)
    sources={}
    case_set=set(case_ids)
    for ai,arm in enumerate(ARMS):
        if arm.startswith("width"): folder=widths/"evaluation"
        elif arm=="uniform": folder=uniform/"evaluation"
        else: folder=base/"evaluation/variance"
        for bi,steps in enumerate(STEPS):
            for si,seed in enumerate(SEEDS):
                path=folder/f"{arm}-{seed}-{steps}.jsonl"
                receipt=read(path.with_suffix(".receipt.json"))
                assert receipt["identity"]["files"]["development-cases.json"]==LOCK
                assert receipt["identity"]["config"]["scope"]=="development"
                assert receipt["episodes"]==len(cases)
                seen=set(); completed=0; h=sha256()
                with path.open("rb") as handle:
                    for line in handle:
                        h.update(line)
                        raw=json.loads(line)
                        cid=raw["case"]
                        assert cid not in seen and (raw["arm"],raw["steps"],raw["seed"])==(arm,steps,seed)
                        seen.add(cid)
                        i=locations[cid]
                        gate_count=int(raw["gates"])
                        assert bool(raw["complete"])==(gate_count==9)
                        completed+=int(raw["complete"])
                        gates[ai,bi,si,i]=gate_count
                        causes[ai,bi,si,i]=CAUSES.index(raw["termination"])
                        if ai>=6:
                            continue
                        for leg,rec in enumerate(raw["legs"]):
                            if leg==0:
                                error=initial[i]
                            else:
                                prev=raw["legs"][leg-1]
                                assert prev["cause"]=="success"
                                t=prev["end_state"]
                                assert abs(rec["start_s"]-t[0])<1e-7
                                x,y,yaw=t[5:8]
                                gx,gy=positions[i][leg+1]
                                error=(yaw-math.atan2(gx-x,gy-y)+math.pi)%(2*math.pi)-math.pi
                            bins[ai,bi,si,i,leg]=min(11,int(abs(math.degrees(error))//15))
                digest_hex=h.hexdigest()
                assert completed==receipt["complete"]==known[(arm,steps,seed)]
                assert seen==case_set and digest_hex==receipt["payload_sha256"],path.name
                sources[path.name]=digest_hex
            print(arm,steps,int((gates[ai,bi]==9).sum()),flush=True)
    save_arrays(OUT/"data/single-goal/route-outcomes.npz",arms=ARMS,steps=STEPS,seeds=SEEDS,case_ids=case_ids,
                cause_names=CAUSES,gates=gates,termination=causes,entry_bin=bins)
    put_json(OUT/"provenance/original-rule-panel-hashes.json",sources)

def pack_full_mission(mission, cases):
    order=list(cases)
    ii={k:i for i,k in enumerate(order)}
    panels=[(a,step,seed) for a,step,seed in product(("narrow","broad"),STEPS,SEEDS)]
    panels.extend([("los",0,0),("endpoint",0,0)])
    metrics=np.empty((len(panels),len(cases),len(METRICS)),dtype=np.float64)
    gates=np.empty((len(panels),len(cases)),dtype=np.uint8)
    cause=np.empty_like(gates)
    closest=np.full((*gates.shape,9),np.nan)
    checks={}
    completed={}
    for row in csv_rows(mission/"tables/per-seed-completion.csv"):
        completed[row["arm"],int(row["steps"]),int(row["seed"])]=int(row["completed"])
    for j,(arm,step,seed) in enumerate(panels):
        path=mission/f"cases/{arm}/{step}/seed-{seed}.csv"
        seen=set()
        for row in csv_rows(path):
            cid=row["case"]; i=ii[cid];c=cases[cid]
            assert (row["arm"],int(row["steps"]),int(row["seed"]))==(arm,step,seed)
            assert all(str(c[k])==row[k] for k in ("location","date","route","residual")) and cid not in seen
            seen.add(cid)
            gates[j,i]=int(row["captured_gates"])
            cause[j,i]=CAUSES.index(row["termination"])
            assert (row["complete"]=="1")==bool(gates[j,i]==9)==bool(cause[j,i]==0)
            metrics[j,i]=[float(row[k]) if row[k] else np.nan for k in METRICS]
            closest[j,i]=[float(row[f"gate{k}_closest_sampled_m"]) if row[f"gate{k}_closest_sampled_m"] else np.nan for k in range(1,10)]
        assert len(seen)==len(cases) and (gates[j]==9).sum()==completed.get((arm,step,seed),1536 if seed==0 else -1)
        checks[f"{arm}-{seed}-{step}"]=digest(path)
    save_arrays(OUT/"data/full-mission/route-metrics.npz",arms=[p[0] for p in panels],steps=[p[1] for p in panels],seeds=[p[2] for p in panels],
                case_ids=order,cause_names=CAUSES,gates=gates,termination=cause,metrics=metrics,metric_names=METRICS,closest_goal_m=closest)
    put_json(OUT/"provenance/full-mission-source-csv-hashes.json",checks)
    print("Full-mission metric rows:",int(np.prod(gates.shape)),flush=True)

def supporting(root, base, uniform, width, exp, widths, full, mission, efficiency):
    copy(base/"development-cases.json","data/registered/development-cases.json")
    copy(base/"snapshot/revision/reviewer-response/entry-bank.json","data/registered/guidance-reset-bank.json")
    for origin,destination in [(base/"training-data",Path("data/ocean/training")), (base/"development-ocean",Path("data/ocean/development"))]:
        manifest_name="training_manifest.json" if destination.name=="training" else "manifest.json"
        manifest=read(origin/manifest_name)
        assert len(manifest["blocks"])==(4 if destination.name=="training" else 48)
        for item in manifest["blocks"]:
            path=origin/item["cache"]
            assert path.parent==origin and digest(path)==item["sha256"]
            copy(path,destination/item["cache"])
        copy(origin/manifest_name,destination/"manifest.json")
    copy_group(widths/"results",Path("data/statistics/width-study"),[
        "analysis-tensors.npz","intervals.csv","conditional-capture-by-heading-bin.csv","per-seed-results.csv","paired-budget-per-seed.csv",
    ])
    copy_group(uniform/"results",Path("data/statistics/uniform-donor"),["bootstrap-weights.npz","completion-tensors.npz","comparison.json","factor-levels.json"])
    calibration=widths/"calibration-attempt-1"
    for name,digest_hex in read(calibration/"MANIFEST.json")["files"].items():
        if name=="INPUT-HASHES.json":
            continue
        assert Path(name).name==name and digest(calibration/name)==digest_hex
        copy(calibration/name,Path("data/statistics/calibration")/name)
    copy(width/"phase2/run-20261125T160717/power-and-margins.csv","data/statistics/planning/power-and-margins.csv")
    copy(efficiency/"paired-versus-guidance.csv","data/original-rule/paired-versus-guidance.csv")
    copy_group(mission/"tables",Path("data/full-mission/reference"),[
        "completion-summary.csv","overall-by-status.csv","failure-types.csv","paired-comparison-summary.csv",
        "per-seed-completion.csv","per-site-date.csv","gate-capture.csv","paired-comparisons-per-seed.csv",
    ])
    paper=root/"manuscript/SURAS-2027-E38-v2"
    illustrated=read(paper/"MISSION-ILLUSTRATIONS.json")
    assert illustrated["status"]=="PASS"
    copy(paper/"MISSION-ILLUSTRATIONS.json","data/illustrations/archived-tracks.json")
    for orig,new in [("Figure-1-Reset-Heading-Width","heading-width"),("Figure-2-Capture-and-Archived-Replays","conditional-capture-and-replays")]:
        copy(root/f"manuscript/SURAS-2027-Figure-Spacing-20261201/figures/{orig}.png",f"figures/{new}.png")
    copy(paper/"figures/Figure-2-E38-Mission-Examples.png","figures/archived-replays.png")
    copy_group(base/"snapshot/outputs/study",Path("study/original/snapshot/outputs/study"),["vehicle.py","ocean.py","field_errors.py","navigation.py","cases.py","train.py"])
    for sub,names in {
        "route-training":["route_env.py","kernel.py"],"reviewer-response":["entry_training.py","control_env.py"],
        "reset-distributions":["heading_env.py"],"guidance":["guidance.py"],
    }.items():
        copy_group(base/"snapshot/revision"/sub,Path("study/original/snapshot/revision")/sub,names)
    copy_group(base,Path("study/original"),["common.py","training.py","evaluation.py","design.json","PROTOCOL.md"])
    copy_group(uniform,Path("study/original/uniform-heading-v1"),["uniform_env.py","extension_common.py","train_uniform.py","evaluate_uniform.py","PROTOCOL.md"])
    copy_group(exp,Path("study/heading-width"),["width_env.py","width_common.py","train_width.py","evaluate_width.py","analyze_widths.py","calibrate_intervals.py","PROTOCOL.md","CALIBRATION-PLAN.md","plan.json"])
    candidate=mission/"repository-candidate/e38"
    copy_group(candidate/"vendor/study",Path("study/full-mission/vendor/study"),["vehicle.py","ocean.py","field_errors.py","navigation.py","cases.py","train.py"])
    copy_group(candidate,Path("study/full-mission"),["mission_env.py","worker.py","protocol_spec.json","PROTOCOL.md"])
    copy_group(mission,Path("study/full-mission/analysis"),["analyze_v2.py","ANALYSIS-PLAN.md","ANALYSIS-FREEZE-CORRECTION.json","REPRODUCTION-SOURCE-v3.json"])
    copy(root/"github-staging/third_party/REMUS-SOURCE-LICENSE-as-received.txt","third_party/PythonVehicleSimulator-LICENSE.txt")
    print("Supporting archives and source snapshots prepared.",flush=True)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--archive-root",type=Path,required=True)
    p.add_argument("--supporting-only",action="store_true")
    args=p.parse_args()
    root=args.archive_root.resolve()
    base,uniform,width,exp,widths,full,mission,efficiency=paths(root)
    registered=base/"development-cases.json"
    assert digest(registered)==LOCK
    cases={row["id"]:row for row in read(registered)}
    assert len(cases)==1536
    supporting(root,base,uniform,width,exp,widths,full,mission,efficiency)
    if args.supporting_only:
        return
    known={}
    for r in csv_rows(widths/"results/per-seed-results.csv"):
        known[r["arm"],int(r["steps"]),int(r["seed"])]=int(r["completed"])
    for r in csv_rows(base/"paired-budget-v1/results/paired-results-by-category-seed.csv"):
        if r["category"] in ("moving","route"):
            known[r["category"],int(r["steps"]),int(r["seed"])]=int(r["complete"])
    pack_full_mission(mission,cases)
    pack_single_goal(base,uniform,widths,cases,known)

if __name__=="__main__":
    main()
