"""Small approved-group dispatcher. Slurm selection/budget stays with the caller."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from mcrigor_input import ROOT, EX, adapter, sha, save


def run_stage(plan_path, group, phase, evaluation_root=None, authorization_path=None, native_only=False):
    assert os.environ.get("SLURM_NTASKS")=="1"
    limits={"prepare":2,"construct":8,"evaluate":4}
    assert 1<=int(os.environ["SLURM_CPUS_PER_TASK"])<=limits[phase]
    plan=json.loads(plan_path.read_text())
    adapter.validate_source_binding(plan["source_binding"])
    entries=[g for g in plan["groups"] if g["group_id"]==group]
    assert len(entries)==1
    g=dict(entries[0]);cfg=json.loads(Path(g["config"]).read_text())
    assert not native_only or phase=="construct"
    if authorization_path is None:
        adapter.validate_execution_authorization(cfg,phase)
    else:
        adapter.CONFIG_PATH=Path(g["config"])
        adapter.validate_run_authorization(cfg,group,Path(g["prepared_input_dir"]),authorization_path,phase)
    if evaluation_root is not None:
        evaluation_root=evaluation_root.resolve()
        assert ROOT in evaluation_root.parents and phase=="evaluate"
        g["mcrigor_root"]=str(evaluation_root)
    assert sha(g["config"])==g["config_sha256"]
    batch=Path(plan["batch_root"]);assert ROOT in batch.parents
    state_dir=batch / "states" / group;state_dir.mkdir(parents=True,exist_ok=True)
    number=1
    while (state_dir / f"{phase}_{number:02d}.json").exists(): number+=1
    record_path=state_dir / f"{phase}_{number:02d}.json"
    log=state_dir / f"{phase}_{number:02d}.log"
    code_dir=state_dir / f"{phase}_{number:02d}_code";code_dir.mkdir()
    scripts=[Path(__file__),ROOT / "runtime.sh",EX / "pilot_mc2/run_mc2_pilot.py",ROOT / "input_adapter.py",
             ROOT / "census_partition_input.py",ROOT / "bca_sidecar_input.py",ROOT / "census_fast_readers.py",ROOT / "runtime_local.sh",EX / "metadata_export.py",ROOT / "mcrigor_input.py",ROOT / "mcrigor_call.R",EX / "pilot_mcrigor/official_detect_call.R"]
    for script in scripts: shutil.copyfile(script,code_dir / script.name)
    state={"status":"running","phase":phase,"group_id":group,"study_id":g["study_id"],
        "job":os.environ["SLURM_JOB_ID"],"step":os.getenv("SLURM_STEP_ID"),"node":platform.node(),
        "cpus":int(os.environ["SLURM_CPUS_PER_TASK"]),"ntasks":1,"started_utc":datetime.now(timezone.utc).isoformat(),
        "config_sha256":sha(g["config"]),"plan_sha256":sha(plan_path),"code_sha256":{str(p):sha(p) for p in scripts},
        "log":str(log),"eligible_for_oca":False,
        "runtime_variant":os.getenv("MC2_RUNTIME_VARIANT","shared_cache_runtime_sh"),
        "census_reader":os.getenv("CENSUS_READER","reference")}
    save(record_path,state);start=time.monotonic()
    common=["--config",g["config"],"--input-root",g["input_root"],"--output-root",g["run_root"]]
    if authorization_path is not None:
        common += ["--run-authorization",str(authorization_path)]
        state["run_authorization"]={"path":str(authorization_path),"sha256":sha(authorization_path)}
        shutil.copyfile(authorization_path,code_dir/"run_authorization.json")
        save(record_path,state)
    def command(args):
        with log.open("a") as stream:
            stream.write(json.dumps({"argv":args})+"\n");stream.flush()
            subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        if phase=="prepare":
            prepared=Path(g["prepared_input_dir"])
            if (prepared / "input_manifest.json").exists():
                adapter.validate_prepared_config(cfg,prepared)
                saved=json.loads((prepared / "input_manifest.json").read_text())
                assert sha(prepared / "full_gene_raw_input.h5ad")==saved["raw_input_sha256"]
                state["reused"]=True
            else:
                command([sys.executable,str(EX / "pilot_mc2/run_mc2_pilot.py"),"prepare",group,*common])
        elif phase=="construct":
            run=Path(g["mc2_run_dir"])
            if (run / "result_summary.json").exists():
                summary=json.loads((run / "result_summary.json").read_text())
                checkpoint=json.loads((run / "checkpoint_manifest.json").read_text())
                assert summary["full_gene_count_conservation"] and summary["config_sha256"]==g["config_sha256"]
                assert sha(run / "official_native_metacells.h5ad")==checkpoint["official_native_sha256"]
                state["reused"]=True
            elif native_only and (run / "checkpoint_manifest.json").exists():
                checkpoint=json.loads((run/"checkpoint_manifest.json").read_text())
                assert checkpoint["phase"]=="official_completed" and checkpoint["config_sha256"]==g["config_sha256"]
                assert sha(run/"official_native_metacells.h5ad")==checkpoint["official_native_sha256"]
                assert sha(run/"official_cell_assignments.h5ad")==checkpoint["official_cell_assignments_sha256"]
                state["reused_native_checkpoint"]=True
            elif (run / "checkpoint_manifest.json").exists():
                name=f"project_exports_recovery{number:02d}"
                command([sys.executable,str(EX / "pilot_mc2/run_mc2_pilot.py"),"export",group,"attempt01","--export-name",name,*common])
                state["recovered_export_only"]=True
            else:
                command([sys.executable,str(EX / "pilot_mc2/run_mc2_pilot.py"),"construct",group,"attempt01",*common,
                         *(["--native-only"] if native_only else [])])
        else:
            evaluation=Path(g["mcrigor_root"]) / g["study_id"] / group
            state["mcrigor_dir"]=str(evaluation)
            save(record_path,state)
            if not (evaluation / "input_manifest.json").exists():
                # Follow a successful export recovery, without changing frozen input configuration.
                spec=json.loads(Path(g["group_spec"]).read_text())
                summary=json.loads((Path(g["mc2_run_dir"]) / "result_summary.json").read_text())
                spec["project_export_dir"]=summary["project_export_directory"]
                spec["construction_config"]=g["config"]
                spec["construction_config_sha256"]=g["config_sha256"]
                used_spec=state_dir / f"evaluation_spec_{number:02d}.json";save(used_spec,spec)
                command([sys.executable,str(ROOT / "mcrigor_input.py"),str(used_spec),"--output-root",g["mcrigor_root"]])
            if (evaluation / "exports/output_connection.json").exists():
                saved=json.loads((evaluation / "native_checkpoint.json").read_text())
                assert sha(evaluation / "native_result.rds")==saved["native_result_sha256"]
                state["reused"]=True
            else:
                # A failed DETECT with no complete native checkpoint stays failed;
                # never repeat its permutations implicitly.
                if (evaluation / "failure.json").exists() and not (evaluation / "native_result.rds").exists():
                    raise RuntimeError("Saved official DETECT failure; no automatic statistical rerun")
                export_name="exports" if not (evaluation / "exports").exists() else f"exports_recovery{number:02d}"
                command([os.environ["AGENT2_RSCRIPT"],str(ROOT / "mcrigor_call.R"),"detect",str(evaluation),export_name])
        state["status"]="official_completed_pending_project_export" if native_only else "completed"
    except BaseException as error:
        state.update(status="failed",exception=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        state.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        save(record_path,state)
        print(json.dumps({k:state[k] for k in ("status","phase","group_id","elapsed_seconds")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("plan",type=Path);p.add_argument("group");p.add_argument("phase",choices=["prepare","construct","evaluate"])
    p.add_argument("--evaluation-root",type=Path,help="New isolated directory for an input-only retry; preserve failed bundle")
    p.add_argument("--run-authorization",type=Path)
    p.add_argument("--native-only",action="store_true")
    a=p.parse_args();run_stage(a.plan,a.group,a.phase,a.evaluation_root,a.run_authorization,a.native_only)
