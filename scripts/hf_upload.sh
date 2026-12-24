#!/bin/bash
# Upload the datasets and best checkpoints the report uses to the Hugging Face Hub
# (GUIDE.md 8.1, course PDF 6.4 item 7), then record each repo's commit hash.
#
#   hf auth login                      # once; type the token in the terminal, never in a file
#   export HF_USER=OAO4643
#   bash scripts/hf_upload.sh          # everything below
#   bash scripts/hf_upload.sh cup_rel2 act_cup_rel2   # only some repos
#
# Repos are created public. Commit hashes go to report/hf_commits.tsv.
# Local layout (as in GUIDE.md): datasets/$HF_USER/<dataset>, outputs/train/<job>/checkpoints/<step>/pretrained_model.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_USER:?export HF_USER=<your-huggingface-username> first}"
HF=${HF:-.venv/bin/hf}
PY=${PY:-.venv/bin/python}

# Datasets: <repo name> (local folder datasets/$HF_USER/<repo name>)
DATASETS=(
  cup_v1 cup_v2 cup_v3 cup_final          # Entry Level: baseline and coverage iterations (report ch. 4)
  cup_abl_NN cup_abl_NW cup_abl_WN cup_abl_WW   # Entry Level: coverage ablation (report 4.3)
  cup_rel cup_rel2 cup_slow               # Entry Level: demonstration-policy iterations; cup_slow trains the final model
  cup_instruct cup_instruct_dart          # Advanced Level: instructed stacking; cup_instruct_dart trains the best SmolVLA
)
# Models: <repo name>=<local pretrained_model folder>
MODELS=(
  "act_cup_slow=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model"              # Entry Level final model (slow-place demos)
  "act_cup_rel2=outputs/train/act_cup_rel2/checkpoints/080000/pretrained_model"              # Entry Level: previous final model
  "smolvla_cup_instruct_dart=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model"  # Advanced Level best model
)

want() { [ $# -eq 0 ] || [[ " $SELECTED " == *" $1 "* ]]; }
SELECTED="$*"
OUT=report/hf_commits.tsv
[ -f $OUT ] || printf "repo\ttype\tcommit\tlocal_path\n" > $OUT
commit() {  # <repo> <type>
  $PY -c "from huggingface_hub import HfApi; print(HfApi().list_repo_commits('$1', repo_type='$2')[0].commit_id)"
}

for d in "${DATASETS[@]}"; do
  want "$d" ${SELECTED} || continue
  src=datasets/$HF_USER/$d
  [ -d "$src" ] || { echo "missing $src"; exit 1; }
  echo "== dataset $HF_USER/$d"
  $HF repo create "$HF_USER/$d" --repo-type dataset --exist-ok
  $HF upload-large-folder "$HF_USER/$d" "$src" --repo-type dataset
  # LeRobot loads a Hub dataset by its codebase version tag (meta/info.json: v3.0).
  $HF repo tag create "$HF_USER/$d" v3.0 --repo-type dataset 2>/dev/null || echo "(tag v3.0 already exists)"
  printf "%s\tdataset\t%s\t%s\n" "$HF_USER/$d" "$(commit "$HF_USER/$d" dataset)" "$src" >> $OUT
done

for m in "${MODELS[@]}"; do
  name=${m%%=*}; src=${m#*=}
  want "$name" ${SELECTED} || continue
  [ -f "$src/model.safetensors" ] || { echo "missing $src"; exit 1; }
  echo "== model $HF_USER/$name"
  $HF repo create "$HF_USER/$name" --repo-type model --exist-ok
  $HF upload "$HF_USER/$name" "$src" --repo-type model
  printf "%s\tmodel\t%s\t%s\n" "$HF_USER/$name" "$(commit "$HF_USER/$name" model)" "$src" >> $OUT
done
echo "done; commit hashes in $OUT"
