"""Print the job list for the multi-seed evaluation: <test> <name> <checkpoint> <seed>.
Seeds 42 and 7 that were already run are skipped (their results are in logs/seeds/known.tsv)."""
T = "outputs/train"
models = {
    "final60k": f"{T}/act_cup_final/checkpoints/060000/pretrained_model",
    "final60k_h50": f"{T}/act_cup_final_h50/pretrained_model",
    "rel80k": f"{T}/act_cup_rel/checkpoints/080000/pretrained_model",
    "rel80k_h50": f"{T}/act_cup_rel_h50/pretrained_model",
    "rel2_80k": f"{T}/act_cup_rel2/checkpoints/080000/pretrained_model",
    "rel2_80k_h50": f"{T}/act_cup_rel2_h50/pretrained_model",
}
for k in ["NN", "NW", "WN", "WW", "WN_aug", "WW_aug"]:
    models[f"abl_{k}"] = f"{T}/act_abl_{k}/checkpoints/040000/pretrained_model"
known = {(l.split()[0], l.split()[1], l.split()[2]) for l in open("logs/seeds/known.tsv") if l.strip()}
SEEDS = ["42", "7", "1", "2", "3"]
# main models first (both tests), then the ablation models
for name, ckpt in models.items():
    for seed in SEEDS:
        for test in ("official", "stable"):
            if (test, name, seed) not in known:
                print(test, name, ckpt, seed)
