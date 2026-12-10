"""Standalone clinical-origin fields; source absence differs from empty/null."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import anndata as ad
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1];EX=ROOT.parent
sys.path.insert(0,str(EX));import metadata_export as metadata


class DiagnosisContracts(unittest.TestCase):
    def fields(self,obs,**kwargs):
        self.assertTrue(hasattr(metadata,"diagnosis_fields"),"Missing explicit diagnosis origin export")
        return metadata.diagnosis_fields(obs,"AD",**kwargs)

    def test_absent_source_column_is_not_derived_original(self):
        fields=self.fields(pd.DataFrame({"disease":["AD"],"donor_status":["Alzheimer’s disease"],"sample_status":["Alzheimer’s disease"]}),
            original_column="source_original__disease",original_field_present=False,
            diagnosis_origin="GEO_GSM_official_diagnosis",evidence_path="synthetic_GSM.txt",evidence_sha256="synthetic_only")
        self.assertEqual(fields["disease_original"],"")
        self.assertFalse(fields["disease_original_field_present"])
        self.assertEqual(fields["disease_original_value_status"],"absent_column")
        self.assertEqual(fields["disease_normalized"],"AD")
        self.assertEqual(fields["disease_normalized_origin"],"GEO_GSM_official_diagnosis")
        self.assertEqual(fields["donor_status_original"],"Alzheimer’s disease")
        self.assertEqual(fields["disease_evidence_path"],"synthetic_GSM.txt")

    def test_existing_legacy_original_value_preserved(self):
        fields=self.fields(pd.DataFrame({"disease":["Alzheimer's disease"]}))
        self.assertEqual(fields["disease_original"],"Alzheimer's disease")
        self.assertTrue(fields["disease_original_field_present"])
        self.assertEqual(fields["disease_original_value_status"],"observed")

    def test_empty_and_null_are_distinct(self):
        empty=self.fields(pd.DataFrame({"disease":[""]}))
        missing=self.fields(pd.DataFrame({"disease":[None]}))
        self.assertEqual(empty["disease_original_value_status"],"empty_string")
        self.assertEqual(missing["disease_original_value_status"],"null")
        self.assertNotEqual(empty["disease_original_values_json"],missing["disease_original_values_json"])

    def test_h5ad_and_table_carry_origin_without_sidecar(self):
        fields=self.fields(pd.DataFrame({"disease":["AD"]}),original_column="source_original__disease",
            original_field_present=False,diagnosis_origin="GEO_GSM_official_diagnosis",evidence_path="synthetic_GSM.txt")
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as td:
            p=Path(td);obs=pd.DataFrame([fields],index=["synthetic_MC"])
            data=ad.AnnData(sparse.csr_matrix([[3,4]]),obs=obs,var=pd.DataFrame(index=["geneA","geneB"]))
            data.uns["diagnosis_provenance"]=fields;data.write_h5ad(p/"counts.h5ad")
            obs.to_csv(p/"metacells.tsv",sep="\t")
            loaded=ad.read_h5ad(p/"counts.h5ad");table=pd.read_csv(p/"metacells.tsv",sep="\t",dtype=str,keep_default_na=False)
            self.assertFalse(loaded.obs.iloc[0].disease_original_field_present)
            self.assertEqual(table.iloc[0].disease_original,"")
            self.assertEqual(loaded.obs.iloc[0].disease_normalized_origin,table.iloc[0].disease_normalized_origin)
            self.assertEqual(loaded.X.toarray().tolist(),[[3,4]])


if __name__=="__main__":
    assert os.environ.get("SLURM_NTASKS")=="1" and int(os.environ["SLURM_CPUS_PER_TASK"])<=2
    phase=os.environ["AGENT2_DIAGNOSIS_PHASE"]
    p=ROOT/"validation"/(phase+"_runtime.json");assert not p.exists()
    metadata.write_json(p,{"job":os.environ["SLURM_JOB_ID"],"step":os.getenv("SLURM_STEP_ID"),"ntasks":1,
        "cpus":int(os.environ["SLURM_CPUS_PER_TASK"]),"scope":"synthetic metadata only","detect_calls":0,
        "metadata_export_sha256":metadata.sha(Path(metadata.__file__)),"test_sha256":metadata.sha(Path(__file__))})
    unittest.main(verbosity=2)
