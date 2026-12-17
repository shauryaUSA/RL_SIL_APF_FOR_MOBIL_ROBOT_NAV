from pathlib import Path

from rlsilapf.config import load_config

CFG = Path(__file__).resolve().parents[1] / "configs"


def test_ablation_configs_toggle_components():
    expect = {"ppo": (False, False, False), "ppo_sil": (True, False, False),
              "ppo_apf": (False, True, True), "ppo_sil_apf": (True, True, True)}
    for name, (sil, res, shaping) in expect.items():
        cfg = load_config(CFG / f"{name}.yaml")
        assert cfg.name == name
        assert (cfg.sil.enabled, cfg.residual_apf, cfg.env.apf_shaping) == (sil, res, shaping)


def test_cli_overrides():
    cfg = load_config(CFG / "ppo.yaml", ["total_steps=1000", "ppo.lr=1e-4", "sil.enabled=true"])
    assert cfg.total_steps == 1000 and cfg.ppo.lr == 1e-4 and cfg.sil.enabled
