import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid

def _write_pdb_string_to_tempfile(pdb_string: str) -> str:
  with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
    tmp.write(pdb_string)
    return tmp.name

## HADDOCK3 scoring function
def haddock3_score(pdb_string: str) -> dict:
  pdb_file_path = _write_pdb_string_to_tempfile(pdb_string)
  # haddock3-score's default --run_dir is a fixed relative path ("haddock-score-client"),
  # so concurrent calls race on rmtree/mkdir/chdir into the same folder. Give each call
  # its own unique run_dir so parallel workers don't collide.
  run_dir = os.path.join(tempfile.gettempdir(), f"haddock-score-{uuid.uuid4().hex}")

  try:
    ## Run haddock3-score CLI
    command = ["haddock3-score", "--full", "--run_dir", run_dir, pdb_file_path]

    sp_result = subprocess.run(command, capture_output=True, text=True, check=True)

    ## Parse result
    metrics = {}

    ## Extract HADDOCK score
    match = re.search(r"HADDOCK-score \(emscoring\) = ([\-\d\.]+)", sp_result.stdout)
    if match:
        metrics["score"] = float(match.group(1))

    ## Extract individual energy terms
    matches = re.findall(r"(\w+)=([\-\d\.]+)", sp_result.stdout)
    for key, value in matches:
        metrics[key] = float(value)

    ## Calculate total score
    metrics["total"] = metrics["vdw"] + metrics["elec"]

    ## Remove air
    del metrics["air"]

    return metrics

  except subprocess.CalledProcessError as e:
    print("HADDOCK3 Error occurred:", e.stderr)
    return {}
  finally:
    if os.path.exists(pdb_file_path):
      os.remove(pdb_file_path)
    if os.path.exists(run_dir):
      shutil.rmtree(run_dir, ignore_errors=True)



if __name__ == "__main__":
  parser = argparse.ArgumentParser(description='Run HADDOCK3 scoring on a given PDB string.')
  parser.add_argument('--pdb_string', type=str, required=True, help='PDB contents to score with HADDOCK3.')
  args = parser.parse_args()

  scores = haddock3_score(args.pdb_string)

  with open("haddock_metrics.json", "w") as f:
    json.dump(scores, f, indent=4)