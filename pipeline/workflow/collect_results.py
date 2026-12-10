"""Collect saved per-group results and type views; no construction or DETECT.

Finite/evaluable policy and the public unsmoothed score follow the existing
pilot_mcrigor/legacy_comparison/summarize.py; denominators stay per group.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from mcrigor_input import ROOT, EX, sha, save, adapter


def read(path):
    return pd.read_csv(path,sep="\t",dtype=str,keep_default_na=False)


def numeric(value):
    try: return float(value)
    except (ValueError,TypeError): return math.nan


def diagnostics(native,audit,n_input,n_genes,candidate_id='1'):
    assert native.safe_metacell_id.is_unique and audit.safe_metacell_id.is_unique
    assert set(native.safe_metacell_id)==set(audit.safe_metacell_id)
    joined=audit.merge(native,on="safe_metacell_id",validate="one_to_one")
    assert joined.candidate_id.eq(candidate_id).all() and joined.gamma.eq(candidate_id).all()
    assert np.array_equal(joined.n_cells.astype(int),joined["size"].astype(int))
    assert np.allclose(joined.expected_ZeroRate_full_gene_axis.astype(float),joined.ZeroRate.astype(float),atol=1e-12,rtol=0)
    raw_cols=["T_org","T_colperm"]+[f"T_{kind}{i}" for kind in ["rowperm","bothperm"] for i in range(1,51)]
    statuses=[]
    for _,r in joined.iterrows():
        finite=all(math.isfinite(numeric(r[k])) for k in raw_cols)
        finite=finite and numeric(r.T_colperm)!=0 and all(numeric(r[f"T_bothperm{i}"])!=0 for i in range(1,51))
        finite=finite and math.isfinite(numeric(r.TT_div))
        statuses.append("singleton_not_tested" if int(r["size"])==1 else
            "no_eligible_features" if int(r.n_features_after_native_filter)==0 else "evaluated" if finite else "nonfinite_statistics")
    joined["evaluation_status"]=statuses
    sizes=joined["size"].astype(int);evaluated=joined.evaluation_status.eq("evaluated")
    classified=joined.mcRigor.isin(["trustworthy","dubious"])
    trustworthy=evaluated & joined.mcRigor.eq("trustworthy")
    dubious=evaluated & joined.mcRigor.eq("dubious")
    n_assigned=int(sizes.sum());denominator=int(sizes[classified].sum())
    complete=bool(evaluated.all() and classified.all())
    native_dub=int(sizes[joined.mcRigor.eq("dubious")].sum())
    raw_rate=native_dub/denominator if denominator else math.nan
    zero=float(joined.ZeroRate.astype(float).mean())
    dub=int(sizes[dubious].sum())/n_assigned if complete else math.nan
    values={"n_assigned_cells":n_assigned,"n_unassigned_cells":n_input-n_assigned,"n_metacells":len(joined),
        "n_evaluable_metacells":int(evaluated.sum()),"n_evaluable_cells":int(sizes[evaluated].sum()),
        "n_unevaluable_metacells":int((~evaluated).sum()),"n_unevaluable_cells":int(sizes[~evaluated].sum()),
        "DubRate":dub,"ZeroRate":zero,"Score_w0_5":1-.5*dub-.5*zero if complete else math.nan,
        "native_DubRate_raw":raw_rate,"native_classified_cell_denominator":denominator,
        "native_dubious_cells_raw":native_dub,"ZeroRate_MC_denominator":len(joined),"ZeroRate_gene_denominator":n_genes,
        "not_flagged_evaluable_cells":int(sizes[trustworthy].sum()),
        "not_flagged_coverage_all_input":int(sizes[trustworthy].sum())/n_input,
        "evaluation_status":"complete" if complete else "partly_unevaluable"}
    return joined,values


def last_state(batch,group,phase):
    files=sorted((batch/"states"/group).glob(phase+"_*.json"))
    return json.loads(files[-1].read_text()) if files else {"status":"not_started"}


def collect(plan_path):
    assert os.environ.get("SLURM_NTASKS")=="1" and int(os.environ["SLURM_CPUS_PER_TASK"])<=2
    plan=json.loads(plan_path.read_text());batch=Path(plan["batch_root"])
    adapter.validate_source_binding(plan["source_binding"])
    selection=json.loads(Path(plan["source_binding"]["selection_manifest_path"]).read_text())
    record=selection["tables"]["target_type_mapping.tsv"]
    assert sha(record["path"])==record["sha256"]
    mapping=read(record["path"])
    assert not mapping.duplicated(["study_id","source_label_field","source_label_value"]).any()
    type_map={(r.study_id,r.source_label_value):r.target_type for _,r in mapping.iterrows()}
    results=[];fates=[];dominants=[];flagged=[];indices=[]
    out=batch/"collected";out.mkdir(exist_ok=True)
    for g in plan["groups"]:
        key={k:g[k] for k in ("study_id","group_id","donor_id","sample_id")};gid=g["group_id"]
        prepared=Path(g["prepared_input_dir"]);run=Path(g["mc2_run_dir"])
        evaluation=Path(g["mcrigor_root"])/g["study_id"]/gid
        states={p:last_state(batch,gid,p) for p in ("prepare","construct","evaluate")}
        evaluation=Path(states["evaluate"].get("mcrigor_dir",str(evaluation)))
        row={**key,"candidate_id":"1","n_approved_cells":g["expected_n_cells"],"run_status":states["construct"]["status"],
             "technical_status":"input_not_prepared","evaluation_status":states["evaluate"]["status"],"eligible_for_oca":False}
        paths=[Path(g["config"]),prepared/"input_manifest.json",prepared/"normalization_provenance.json",run/"metadata_revision.json",
               run/"checkpoint_manifest.json",run/"result_summary.json",evaluation/"input_manifest.json",evaluation/"native_checkpoint.json"]
        indices.append({**key,"stages":states,"configuration":g["config"],"prepared_input_dir":str(prepared),
                        "mc2_run_dir":str(run),"mcrigor_dir":str(evaluation),
                        "manifests_sha256":{str(p):sha(p) for p in paths if p.is_file()}})
        if not (prepared/"input_manifest.json").exists():
            results.append(row);continue
        inp=json.loads((prepared/"input_manifest.json").read_text())
        row.update(n_input_cells=inp["n_cells"],n_input_genes=inp["n_genes"],
            n_retained_source_doublet_flags=inp["retained_predicted_doublet_true"],technical_status="input_verified")
        if not (run/"result_summary.json").exists():
            results.append(row);continue
        summary=json.loads((run/"result_summary.json").read_text())
        assert summary["full_gene_count_conservation"] and summary["all_native_counts_match_raw_aggregation"]
        project=Path(summary["project_export_directory"])
        if (run/"metadata_revision.json").exists():
            revision=json.loads((run/"metadata_revision.json").read_text())
            assert revision["full_count_sparse_arrays_exact"] and revision["membership_files_exact"]
            project=Path(revision["canonical_project_export_directory"])
        indices[-1]["canonical_project_export_directory"]=str(project)
        members=read(project/"membership_and_cell_metadata.tsv")
        mc=read(project/"metacell_metadata_qc.tsv")
        assert len(members)==inp["n_cells"] and members.source_cell_id.is_unique
        assert members.predicted_doublet.isin(["True","False"]).all()
        assert int(members.predicted_doublet.eq("True").sum())==inp["retained_predicted_doublet_true"]
        row.update(technical_status="members_axes_raw_sums_verified",n_assigned_cells=summary["n_assigned"],
            n_unassigned_cells=summary["n_unassigned"],n_metacells=summary["n_metacells"],
            n_purity_ge_0_80_metacells=summary["n_metacells_reference_purity_ge_0_80"],
            n_cells_in_purity_ge_0_80_metacells=summary["n_cells_in_purity_pass_metacells"],
            mean_metacell_size=summary["mean_metacell_n_cells"],median_metacell_size=summary["metacell_n_cells_quantiles"][2],
            max_metacell_size=summary["metacell_n_cells_quantiles"][-1])
        mc=mc.set_index("global_metacell_id",drop=False)
        mc["official_mcrigor_status"]="not_evaluated";mc["evaluation_status"]="not_evaluated"
        exported=sorted(evaluation.glob("exports*/output_connection.json")) if evaluation.exists() else []
        if exported:
            export=exported[-1].parent
            checkpoint=json.loads((evaluation/"native_checkpoint.json").read_text())
            assert sha(evaluation/"native_result.rds")==checkpoint["native_result_sha256"]
            joined,values=diagnostics(read(export/"native_TabMC.tsv"),read(evaluation/"evaluation_eligibility_audit.tsv"),inp["n_cells"],inp["n_genes"])
            assert set(joined.global_metacell_id)==set(mc.index)
            assert values["n_assigned_cells"]==summary["n_assigned"]
            joined.to_csv(out/(gid+"__metacell_diagnostics.tsv"),sep="\t",index=False)
            status=joined.set_index("global_metacell_id")
            mc["official_mcrigor_status"]=status.mcRigor.reindex(mc.index)
            mc["evaluation_status"]=status.evaluation_status.reindex(mc.index)
            row.update(values)
            branch=json.loads((evaluation/"feature_branch.json").read_text())
            row.update(feature_branch=branch["branch"],n_evaluation_features=branch["n_features"])
        row["run_status"]="completed" if exported else "construction_completed_evaluation_"+states["evaluate"]["status"]
        results.append(row)
        def target(label):
            if (g["study_id"],label) not in type_map:
                assert label in ("","\\N"), f"Label missing from bound mapping: {label}"
                return "unknown"
            return type_map[g["study_id"],label]
        mc["dominant_target_type"]=mc.dominant_valid_reference_type.map(target)
        missing=read(prepared/"cell_metadata_missingness.tsv")
        assert missing.source_cell_id.tolist()==members.source_cell_id.tolist()
        source_labels=members.cell_type.copy()
        source_labels.loc[missing.cell_type.eq("True")]="\\N"
        members["source_label_value"]=source_labels
        members["target_type"]=source_labels.map(target)
        for col in ("dominant_target_type","official_mcrigor_status","evaluation_status","reference_purity_ge_0_80"):
            members[col]=members.global_metacell_id.map(mc[col]).fillna("unassigned" if col=="evaluation_status" else "")
        members["cell_fate"]=np.where(members.global_metacell_id.eq(""),"unassigned",
            np.where(members.evaluation_status.ne("evaluated"),"unevaluable",
            np.where(members.official_mcrigor_status.eq("trustworthy"),"evaluated_trustworthy",
            np.where(members.official_mcrigor_status.eq("dubious"),"evaluated_dubious","unevaluable"))))
        for t in ("neuron","astrocyte"):
            sub=members.loc[members.target_type==t];denominator=len(sub)
            keys=["source_label_value","assignment_status","global_metacell_id","dominant_target_type",
                  "official_mcrigor_status","evaluation_status","reference_purity_ge_0_80","cell_fate"]
            groups=sub.groupby(keys,dropna=False,sort=False).size()
            assert int(groups.sum())==denominator
            for values,n in groups.items():
                fates.append({**key,"target_type":t,"source_label_column":"cell_type",**dict(zip(keys,values)),
                    "n_source_cells":int(n),"n_all_source_type_cells":denominator,
                    "denominator_semantics":"all source cells of this target type in this group; repeated, do not sum", "eligible_for_oca":False})
            for _,m in mc.loc[mc.dominant_target_type==t].iterrows():
                dominants.append({**key,"target_type":t,"global_metacell_id":m.global_metacell_id,
                    "n_cells":int(m.n_cells),"full_gene_total_counts":int(m.full_gene_total_counts),
                    "dominant_original_label":m.dominant_valid_reference_type,
                    "reference_purity_all_members":float(m.reference_purity_all_members),
                    "reference_purity_ge_0_80":m.reference_purity_ge_0_80,
                    "official_mcrigor_status":m.official_mcrigor_status,"evaluation_status":m.evaluation_status,"eligible_for_oca":False})
        for _,r in members.loc[members.predicted_doublet.eq("True")].iterrows():
            flagged.append({**key,**{k:r[k] for k in ("source_cell_id","audit_source_file","audit_source_row","global_metacell_id",
                "assignment_status","target_type","source_label_value","cell_fate","official_mcrigor_status","evaluation_status")},"predicted_doublet_original":True})
        assert members.cell_fate.value_counts().sum()==inp["n_cells"]
    for name,data in [("RESULTS.tsv",results),("type_cell_fates.tsv",fates),("dominant_type_metacells.tsv",dominants),
                      ("flagged_cell_fates.tsv",flagged)]:
        if data: pd.DataFrame(data).to_csv(out/name,sep="\t",index=False,na_rep="NA")
    save(out/"group_index.json",{"groups":indices,"source_binding":plan["source_binding"],
        "updated_utc":datetime.now(timezone.utc).isoformat(),"collector_sha256":sha(__file__),"eligible_for_oca":False})
    print(pd.DataFrame(results)[["group_id","run_status","technical_status","evaluation_status"]].to_string(index=False),flush=True)


def collect_candidates(bundle,summary_name='candidate_summary',export_name='exports'):
    """Same saved-TabMC diagnostics, independently for each supplied candidate."""
    assert os.environ.get('SLURM_NTASKS')=='1' and int(os.environ['SLURM_CPUS_PER_TASK'])<=2
    from mcrigor_input import safe_component
    bundle=Path(bundle).resolve();safe_component(summary_name);safe_component(export_name)
    assert any(base in bundle.parents for base in (ROOT,ROOT.parent/'comparison'))
    m=json.loads((bundle/'input_manifest.json').read_text());cfg=json.loads((bundle/'config_snapshot.json').read_text())
    for path,digest in m['source_files_sha256'].items():assert sha(path)==digest,'Summary source hash drift'
    checkpoint=json.loads((bundle/'native_checkpoint.json').read_text())
    assert sha(bundle/'native_result.rds')==checkpoint['native_result_sha256']
    assert sha(bundle/'input_manifest.json')==checkpoint['input_manifest_sha256']
    exported=bundle/export_name
    files=[bundle/'input_manifest.json',bundle/'config_snapshot.json',bundle/'native_checkpoint.json',exported/'native_TabMC.tsv',
           exported/'native_thresholds.tsv',bundle/'evaluation_eligibility_audit.tsv',bundle/'candidate_membership.tsv']
    input_hashes={str(p):sha(p) for p in files}
    for name,digest in m['files_sha256'].items():assert sha(bundle/name)==digest
    out=bundle/summary_name
    if out.exists():
        saved=json.loads((out/'validation.json').read_text())
        assert saved['input_sha256']==input_hashes and saved['collector_sha256']==sha(__file__),'Summary inputs/version changed; use new summary name'
        assert all(sha(out/name)==digest for name,digest in saved['output_sha256'].items())
        return out
    native=read(exported/'native_TabMC.tsv');audit=read(bundle/'evaluation_eligibility_audit.tsv')
    members=read(bundle/'candidate_membership.tsv')
    label_path=Path(m.get('labels_path',str(bundle/'source_labels.tsv')));labels=read(label_path)
    assert labels.source_cell_id.tolist()==members.source_cell_id.tolist() and len(labels)==m['n_cells']
    assert members.columns.tolist()==['source_cell_id',*cfg['candidate_ids']]
    assert set(native.gamma)==set(audit.candidate_id)==set(cfg['candidate_ids'])
    source=json.loads(Path(m['source_binding']['selection_manifest_path']).read_text())
    assert sha(m['source_binding']['selection_manifest_path'])==m['source_binding']['selection_manifest_sha256']
    target_map={}
    if 'target_type_mapping.tsv' in source.get('tables',{}):
        record=source['tables']['target_type_mapping.tsv'];assert sha(record['path'])==record['sha256']
        mapping=read(record['path'])
        target_map={r.source_label_value:r.target_type for _,r in mapping.loc[mapping.study_id==m['study_id']].iterrows()}
    key={k:m[k] for k in ('study_id','group_id','donor_id','sample_id')}
    summaries=[];joined_tables=[];cell_fates=[];source_types=[];target_types=[];dominants=[]
    for cid in cfg['candidate_ids']:
        joined,summary=diagnostics(native.loc[native.gamma==cid],audit.loc[audit.candidate_id==cid],m['n_cells'],m['n_genes'],cid)
        expected_unassigned=m.get('n_unassigned_by_candidate',{}).get(cid,m.get('n_unassigned'))
        assert summary['n_unassigned_cells']==expected_unassigned==int(members[cid].eq('').sum())
        assert summary['n_assigned_cells']==int(members[cid].ne('').sum())
        method=cfg.get('candidate_methods',{}).get(cid,'MC2')
        summaries.append({**key,'candidate_id':cid,'method':method,'n_input_cells':m['n_cells'],**summary,'eligible_for_oca':False})
        joined_tables.append(joined)
        status_by_alias={r.safe_metacell_id:('unevaluable' if r.evaluation_status!='evaluated' or r.mcRigor not in ('trustworthy','dubious')
            else 'evaluated_'+r.mcRigor) for _,r in joined.iterrows()}
        states=members[cid].map(status_by_alias).where(members[cid].ne(''),'unassigned')
        assert states.notna().all()
        view=labels[['source_cell_id','cell_type','cell_type_is_missing']].copy();view['cell_fate']=states
        view['target_type']=[target_map.get('\\N' if missing=='True' else value,'unknown') for value,missing in zip(view.cell_type,view.cell_type_is_missing)]
        for state,n in states.value_counts().items():cell_fates.append({**key,'candidate_id':cid,'cell_fate':state,'n_cells':int(n),'denominator_full_input_cells':m['n_cells']})
        assert sum(r['n_cells'] for r in cell_fates if r['candidate_id']==cid)==m['n_cells']
        for (label,missing),sub in view.groupby(['cell_type','cell_type_is_missing'],dropna=False,sort=False):
            for state,n in sub.cell_fate.value_counts().items():
                source_types.append({**key,'candidate_id':cid,'source_label_value':label,'source_label_is_missing':missing,
                    'cell_fate':state,'n_cells':int(n),'denominator_full_source_label_cells':len(sub)})
        for target,sub in view.groupby('target_type',sort=False):
            for state,n in sub.cell_fate.value_counts().items():
                target_types.append({**key,'candidate_id':cid,'target_type':target,'cell_fate':state,'n_cells':int(n),
                    'denominator_full_source_target_cells':len(sub)})
        if 'dominant_valid_reference_type' in joined:
            for _,r in joined.iterrows():
                target=target_map.get(r.dominant_valid_reference_type,'unknown')
                if target in ('neuron','astrocyte'):
                    dominants.append({**key,'candidate_id':cid,'method':method,'target_type':target,
                        'candidate_metacell_id':r.candidate_metacell_id,'safe_metacell_id':r.safe_metacell_id,'n_cells':int(r['size']),
                        'full_gene_total_counts':int(r.full_gene_total_counts),'dominant_original_label':r.dominant_valid_reference_type,
                        'reference_purity_all_members':float(r.reference_purity_all_members),'reference_purity_ge_0_80':r.reference_purity_ge_0_80,
                        'official_mcrigor_status':r.mcRigor,'evaluation_status':r.evaluation_status,'eligible_for_oca':False})
    out.mkdir()
    pd.DataFrame(summaries).to_csv(out/'candidate_summary.tsv',sep='\t',index=False,na_rep='NA')
    pd.concat(joined_tables,ignore_index=True).to_csv(out/'metacell_diagnostics.tsv',sep='\t',index=False)
    for name,rows in [('cell_fates.tsv',cell_fates),('source_type_cell_fates.tsv',source_types),('target_type_cell_fates.tsv',target_types)]:
        pd.DataFrame(rows).to_csv(out/name,sep='\t',index=False)
    if dominants:pd.DataFrame(dominants).to_csv(out/'dominant_type_metacells.tsv',sep='\t',index=False)
    save(out/'validation.json',{'status':'passed','input_sha256':input_hashes,'collector_sha256':sha(__file__),
        'n_common_input_cells':m['n_cells'],'candidate_ids':cfg['candidate_ids'],'denominator_policy':'per candidate; never sum shared input across candidates',
        'native_result_sha256':checkpoint['native_result_sha256'],'detect_rerun':False,'thresholds_recomputed':False,
        'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'eligible_for_oca':False})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path,nargs='?');p.add_argument('--evaluation-bundle',type=Path)
    p.add_argument('--summary-name',default='candidate_summary');p.add_argument('--export-name',default='exports');a=p.parse_args()
    assert bool(a.plan)!=bool(a.evaluation_bundle),'Select exactly one plan or evaluation bundle'
    if a.plan:collect(a.plan)
    else:print(collect_candidates(a.evaluation_bundle,a.summary_name,a.export_name))
