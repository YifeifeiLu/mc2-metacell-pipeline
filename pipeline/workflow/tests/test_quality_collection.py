"""Saved-table denominators and legacy-dispatch checks; no scientific runs."""
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collect_results import diagnostics
from mcrigor_input import adapter,sha,save,EX


def tables():
    native=pd.DataFrame({"safe_metacell_id":["C1M000000","C1M000001"],"gamma":["1","1"],
        "size":["2","3"],"ZeroRate":["0.5","0.25"],"mcRigor":["trustworthy","dubious"],
        "T_org":["1","2"],"T_colperm":["1","1"],"TT_div":["1","2"],
        **{f"T_{kind}{i}":["1","1"] for kind in ["rowperm","bothperm"] for i in range(1,51)}})
    audit=pd.DataFrame({"safe_metacell_id":native.safe_metacell_id,"candidate_id":["1","1"],
        "n_cells":["2","3"],"expected_ZeroRate_full_gene_axis":["0.5","0.25"],"n_features_after_native_filter":["3","3"]})
    return native,audit


class QualityContracts(unittest.TestCase):
    def test_full_input_coverage_differs_from_assigned_dubrate(self):
        n,a=tables();j,r=diagnostics(n,a,6,100)
        self.assertAlmostEqual(r["DubRate"],3/5)
        self.assertAlmostEqual(r["not_flagged_coverage_all_input"],2/6)
        self.assertAlmostEqual(r["ZeroRate"],.375)
        self.assertAlmostEqual(r["Score_w0_5"],1-.5*.6-.5*.375)
        self.assertEqual(r["n_unassigned_cells"],1)

    def test_nonfinite_not_silently_dropped_from_denominator(self):
        n,a=tables();n.loc[0,"T_colperm"]="0"
        j,r=diagnostics(n,a,6,100)
        self.assertEqual(j.evaluation_status.tolist(),["nonfinite_statistics","evaluated"])
        self.assertTrue(math.isnan(r["Score_w0_5"]))
        self.assertEqual(r["native_classified_cell_denominator"],5)
        self.assertEqual(r["n_unevaluable_cells"],2)

    def test_singleton_and_no_features_are_reported(self):
        n,a=tables();n.loc[0,"size"]="1";a.loc[0,"n_cells"]="1";a.loc[1,"n_features_after_native_filter"]="0"
        j,r=diagnostics(n,a,6,100)
        self.assertEqual(j.evaluation_status.tolist(),["singleton_not_tested","no_eligible_features"])
        self.assertEqual(r["n_evaluable_cells"],0)
        self.assertEqual(r["n_assigned_cells"],4)

    def test_legacy_default_dispatch_still_uses_original_prepare(self):
        cfg=json.loads((ROOT/"snapshots/mc2_umi80000_config.json").read_text())
        # Mock project IO only, never official packages; no old source is read.
        with patch.object(adapter,"prepare",return_value="legacy_entry") as original:
            self.assertEqual(adapter.dispatch_prepare(cfg,"AD1",Path("unused")),"legacy_entry")
            original.assert_called_once_with(cfg,"AD1",Path("unused"))


if __name__=="__main__":
    assert os.environ.get("SLURM_NTASKS")=="1" and int(os.environ["SLURM_CPUS_PER_TASK"])<=2
    out=ROOT/"validation/quality_collection_runtime.json";assert not out.exists()
    save(out,{"job":os.environ["SLURM_JOB_ID"],"step":os.getenv("SLURM_STEP_ID"),"cpus":int(os.environ["SLURM_CPUS_PER_TASK"]),
        "ntasks":1,"detect_calls":0,"real_data_read":False,
        "files":{str(p):sha(p) for p in [Path(__file__),ROOT/"collect_results.py",EX/"pilot_mc2/run_mc2_pilot.py"]}})
    unittest.main(verbosity=2)
