sbatch -p GPU,Nebula_GPU --gres=gpu:H200:1 -c 8 --mem=96G -t 48:00:00 \
  -J kuk_full submit.sh

sbatch submit.sh --resume

sbatch --gres=gpu:H200:2 submit.sh --resume --reset-best \
  --checkpoint ../data/models/kukulu_20261218_ipsae_rl.pt \
  --epochs 140 --reward-device cuda:1

sbatch -p GPU --gres=gpu:L40S:1 -c 8 --mem=64G -t 03:00:00 -J fold_var --wrap \
 'eval "$(conda shell.bash hook)"; conda activate kukulu_v2_wfolding_25;
  cd /scratch/cford38/kukulu_v2_wfolding/scripts;
  python -u diagnose_fold_variance.py --checkpoint ../data/models/kukulu_20261217_ipsae_last.pt'