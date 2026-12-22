import gymnasium as gym


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)

gym.register(
    id="HCIS-CupStacking-SingleArm-Wide-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingWideEnvCfg",
    },
)

# 2x2 dataset ablation (position range x light range); see cup_stacking_env_cfg.py.
for _pos in ("Narrow", "Wide"):
    for _light in ("Narrow", "Wide"):
        gym.register(
            id=f"HCIS-CupStacking-Abl-Pos{_pos}-Light{_light}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:AblPos{_pos}Light{_light}EnvCfg",
            },
        )

# Advanced task: the instruction says which cup goes on top (see CupStackingInstructEnvCfg).
gym.register(
    id="HCIS-CupStacking-Instruct-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingInstructEnvCfg",
    },
)

# Advanced task, extra demos: pink on blue only, cups >= 25 cm apart (CupStackingInstructFarPinkEnvCfg).
gym.register(
    id="HCIS-CupStacking-InstructFarPink-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingInstructFarPinkEnvCfg",
    },
)
