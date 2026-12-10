"""One consolidated regression for current interfaces and metadata-only fix."""
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get("SLURM_NTASKS")=="1" and int(os.environ["SLURM_CPUS_PER_TASK"])<=2
os.environ["AGENT2_INTERFACE_PHASE"]="metadata_revision_final"
os.environ["AGENT2_CONTRACT_PHASE"]="metadata_revision_legacy_export"
sys.path.insert(0,str(ROOT))
import test_input_preparation
import test_mcrigor_interface
import test_quality_collection
import test_diagnosis_origin
import test_adapter_contract
from mcrigor_input import sha,save,EX
files=[ROOT/"input_adapter.py",ROOT/"mcrigor_input.py",ROOT/"mcrigor_call.R",ROOT/"collect_results.py",
       EX/"metadata_export.py",EX/"pilot_mc2/run_mc2_pilot.py"]
files+=list((ROOT/"tests").glob("test_*.py"))+[ROOT/"tests/test_mcrigor_interface.R",Path(__file__)]
runtime=ROOT/"validation/metadata_revision_final_runtime.json";assert not runtime.exists()
save(runtime,{"job":os.environ["SLURM_JOB_ID"],"step":os.getenv("SLURM_STEP_ID"),"ntasks":1,
    "cpus":int(os.environ["SLURM_CPUS_PER_TASK"]),"real_data_read":False,"detect_calls":0,
    "files_sha256":{str(p):sha(p) for p in files}})
loader=unittest.TestLoader();suite=unittest.TestSuite()
for module in [test_input_preparation,test_mcrigor_interface,test_quality_collection,test_diagnosis_origin]:
    suite.addTests(loader.loadTestsFromModule(module))
for name in ["test_checkpoint_export_new_study_and_legacy_without_construction","test_checkpoint_hash_change_rejected_before_export"]:
    suite.addTest(test_adapter_contract.AdapterContracts(name))
result=unittest.TextTestRunner(verbosity=2).run(suite)
save(ROOT/"validation/metadata_revision_final_result.json",{"tests_run":result.testsRun,"failures":len(result.failures),
    "errors":len(result.errors),"passed":result.wasSuccessful(),"detect_calls":0,"real_data_read":False,"eligible_for_oca":False})
sys.exit(0 if result.wasSuccessful() else 1)
