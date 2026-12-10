"""Explicit experimental MC2 configuration policy; never changes official code/defaults."""
import argparse,copy,hashlib,importlib.util,inspect,json,math,os,sys
from pathlib import Path
import anndata as ad,numpy as np
ROOT=Path(__file__).resolve().parent;EX=ROOT.parent
spec=importlib.util.spec_from_file_location('shared_mc2_adapter_for_policy',EX/'pilot_mc2/run_mc2_pilot.py');adapter=importlib.util.module_from_spec(spec);sys.modules[spec.name]=adapter;spec.loader.exec_module(adapter)

def depth_target(depths,target_cells,floor_umis):
    values=np.asarray(depths,dtype=np.float64)
    if values.ndim!=1 or len(values)==0 or not np.isfinite(values).all() or (values<=0).any():raise ValueError('Need finite positive usable UMI totals for all retained cells')
    return max(int(floor_umis),math.ceil(float(values.mean())*int(target_cells)))

def compatible_target(depths,target_cells,floor_umis,min_cells,merge_factor,split_factor):
    values=np.asarray(depths,dtype=np.float64)
    depth_target(values,target_cells,floor_umis)  # Validate without using labels or scores.
    candidate_min_cells=max(int(min_cells),math.floor(target_cells*merge_factor))
    max_seeds_by_size=math.ceil(len(values)/candidate_min_cells)
    required=math.ceil((float(values.sum())/max_seeds_by_size+1)/split_factor)
    return max(int(floor_umis),required)

def derive(config_path,prepared_dir,output_config,evidence_path,min_genes=None,mode='mean',target_cells=None,downsample_quantile=None,guard=False,split_factor=None,feature_guard=False,require_feature_deficit=False,min_pile_size=None):
    assert os.environ.get('SLURM_JOB_ID') and os.environ['SLURM_NTASKS']=='1'
    cfg=json.loads(config_path.read_text());manifest_path=prepared_dir/'input_manifest.json';manifest=json.loads(manifest_path.read_text());raw_path=prepared_dir/'full_gene_raw_input.h5ad'
    assert not output_config.exists() and not evidence_path.exists(),'Do not overwrite a frozen candidate'
    assert adapter.sha(raw_path)==manifest['raw_input_sha256']
    official=adapter.official_state(cfg)
    raw=ad.read_h5ad(raw_path);working=raw.copy();working.X=adapter.check_counts(working.X).astype(np.float32)
    assert np.array_equal(working.X.data,raw.X.data),'Counts cannot be represented losslessly'
    adapter.mc.pl.exclude_genes(working,**cfg['preprocessing']['exclude_genes_kwargs'])
    working.obs['excluded_cell']=False
    clean=adapter.mc.pl.extract_clean_data(working,name='depth_policy_input')
    assert clean is not None and clean.obs_names.equals(raw.obs_names)
    depths=np.asarray(clean.X.sum(axis=1)).ravel()
    kw=copy.deepcopy(cfg['construction_kwargs'])
    if target_cells is not None:kw['target_metacell_size']=int(target_cells)
    if split_factor is not None:
        assert float(split_factor)>max(1.,kw.get('candidates_max_merge_size_factor',.5)), 'Official optimizer requires target mass strictly below its upper bound; split must exceed 1'
        kw['candidates_min_split_size_factor']=float(split_factor)
    params=inspect.signature(adapter.mc.pl.divide_and_conquer_pipeline).parameters
    setting=lambda key:kw.get(key,params[key].default)
    if mode=='mean':
        target=depth_target(depths,kw['target_metacell_size'],kw['target_metacell_umis'])
        formula='max(original_target_UMIs, ceil(target_cells * mean_usable_cell_UMIs))'
    elif mode=='compatible':
        target=compatible_target(depths,kw['target_metacell_size'],kw['target_metacell_umis'],setting('min_metacell_size'),setting('candidates_max_merge_size_factor'),setting('candidates_min_split_size_factor'))
        formula='max(original_target_UMIs, ceil((sum_usable_UMIs / ceil(N / max(min_cells,floor(target_cells*merge_factor))) + 1) / split_factor))'
    else:raise ValueError('Unknown experimental depth policy')
    new=copy.deepcopy(cfg);new['construction_kwargs']['target_metacell_umis']=target
    if min_pile_size is not None:
        assert 0<int(min_pile_size)<=setting('max_target_pile_size')
        new['construction_kwargs']['min_target_pile_size']=int(min_pile_size)
    if split_factor is not None:new['construction_kwargs']['candidates_min_split_size_factor']=float(split_factor)
    if target_cells is not None:new['construction_kwargs']['target_metacell_size']=int(target_cells)
    if min_genes is not None:new['construction_kwargs']['select_min_genes']=int(min_genes)
    if downsample_quantile is not None:
        assert 0<=downsample_quantile<=setting('select_downsample_max_cell_quantile')
        new['construction_kwargs']['select_downsample_min_cell_quantile']=float(downsample_quantile)
    policy='depth_'+mode+'_v1'+('' if min_genes is None else f'_features{min_genes}')
    if target_cells is not None:policy+=f'_cells{target_cells}'
    if downsample_quantile is not None:policy+='_q'+str(downsample_quantile).replace('.','p')
    if guard:policy+='_guard'
    if split_factor is not None:policy+='_split'+str(split_factor).replace('.','p')
    if feature_guard:policy+='_featureguard'
    if require_feature_deficit:
        assert feature_guard and guard
        policy+='_deficitonly'
    if min_pile_size is not None:policy+='_pile'+str(min_pile_size)
    new['baseline_id']=f'{policy}_{target}umis_seed{cfg["construction_kwargs"]["random_seed"]}'
    assert all(new[k]==cfg[k] for k in cfg if k not in ['construction_kwargs','baseline_id'])
    allowed={'target_metacell_umis'}|({'select_min_genes'} if min_genes is not None else set())
    if split_factor is not None:allowed.add('candidates_min_split_size_factor')
    if min_pile_size is not None:allowed.add('min_target_pile_size')
    if target_cells is not None:allowed.add('target_metacell_size')
    if downsample_quantile is not None:allowed.add('select_downsample_min_cell_quantile')
    assert all(new['construction_kwargs'].get(k)==v for k,v in cfg['construction_kwargs'].items() if k not in allowed)
    original_expected_umis=float(np.mean(depths,dtype=np.float64))*cfg['construction_kwargs']['target_metacell_size']
    original_upper_umis=math.ceil(cfg['construction_kwargs']['target_metacell_umis']*cfg['construction_kwargs'].get('candidates_min_split_size_factor',params['candidates_min_split_size_factor'].default))-1
    active=not guard or original_expected_umis>original_upper_umis
    diagnostic_feature_count=None
    if feature_guard and active:
        assert min_genes is not None and downsample_quantile is not None
        adapter.mc.pl.mark_lateral_genes(clean,lateral_gene_names=cfg['preprocessing']['lateral_genes'])
        adapter.mc.pl.mark_noisy_genes(clean,noisy_gene_names=cfg['preprocessing']['noisy_genes'])
        original_q=cfg['construction_kwargs'].get('select_downsample_min_cell_quantile',params['select_downsample_min_cell_quantile'].default)
        selection_kwargs={key:setting('select_'+key) for key in ['downsample_min_samples','downsample_max_cell_quantile','min_gene_relative_variance','min_gene_total','min_gene_top3']}
        selection_kwargs.update(downsample_min_cell_quantile=original_q,min_genes=min_genes,random_seed=cfg['construction_kwargs']['random_seed'])
        selected=adapter.mc.pl.extract_selected_data(clean,**selection_kwargs)
        diagnostic_feature_count=0 if selected is None else selected.n_vars
        if diagnostic_feature_count>=min_genes:
            new['construction_kwargs']['select_downsample_min_cell_quantile']=original_q
            if require_feature_deficit:active=False
    if not active:new=copy.deepcopy(cfg);target=cfg['construction_kwargs']['target_metacell_umis']
    output_config.parent.mkdir(parents=True,exist_ok=True);output_config.write_text(json.dumps(new,indent=2)+'\n')
    evidence={'policy':policy,'experimental_not_default':True,'formula':formula,'n_cells':raw.n_obs,'n_full_genes':raw.n_vars,'n_usable_genes':clean.n_vars,'mean_usable_cell_UMIs':float(np.mean(depths,dtype=np.float64)),'median_usable_cell_UMIs':float(np.median(depths)),'original_target_UMIs':cfg['construction_kwargs']['target_metacell_umis'],'new_target_UMIs':target,'min_genes_override':min_genes,'same_scientific_configuration':new['construction_kwargs']==cfg['construction_kwargs'],'uses_cell_type_or_quality_score':False,'input_manifest':str(manifest_path),'input_manifest_sha256':adapter.sha(manifest_path),'raw_input_sha256':manifest['raw_input_sha256'],'original_config':str(config_path),'original_config_sha256':adapter.sha(config_path),'output_config_sha256':adapter.sha(output_config),'official_source':official,'script_sha256':adapter.sha(__file__),'job':os.environ['SLURM_JOB_ID']}
    evidence.update(active=active,activation_guard=guard,original_expected_target_cell_UMIs=original_expected_umis,original_candidate_upper_UMIs=original_upper_umis,effective_target_cells=new['construction_kwargs']['target_metacell_size'],requested_downsample_quantile=downsample_quantile,feature_guard=feature_guard,global_default_quantile_selected_genes=diagnostic_feature_count,effective_min_quantile=new['construction_kwargs'].get('select_downsample_min_cell_quantile',params['select_downsample_min_cell_quantile'].default))
    evidence_path.parent.mkdir(parents=True,exist_ok=True);evidence_path.write_text(json.dumps(evidence,indent=2)+'\n');return evidence

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output-config',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--min-genes',type=int);p.add_argument('--mode',choices=['mean','compatible'],default='mean');p.add_argument('--target-cells',type=int);p.add_argument('--downsample-quantile',type=float);p.add_argument('--guard',action='store_true')
    a=p.parse_args();print(json.dumps(derive(a.config,a.prepared,a.output_config,a.evidence,a.min_genes,a.mode,a.target_cells,a.downsample_quantile,a.guard)))
