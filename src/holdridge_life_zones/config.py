import yaml
from pathlib import Path

_ASSETS = Path(__file__).parents[1] / "assets"

def load_asset_yaml(name: str) -> dict:
    with open(_ASSETS / name, "r") as f:
        return yaml.safe_load(f)
    
def get_top_dir(ssp: str) -> str:
    try:
        return TOP_DIRS[ssp]
    except KeyError:
        raise KeyError(f"SSP '{ssp}' not found in lens2_directories.yml")
    
def get_tape(component: str, frequency: str) -> dict:
    try:
        return TAPES[component][frequency]
    except KeyError:
        raise KeyError(
            f"Component '{component}' with frequency '{frequency}' not found "
            "in component_tapes.yml"
        )
    
def get_hist_member(ssp: str, ensemble_member: str) -> dict:
    try:
        return SSP_MEMBERS[ssp][ensemble_member]
    except KeyError:
        raise KeyError(
            f"SSP '{ssp}' with ensemble member '{ensemble_member}' not found "
            "in ssp_members.yml"
        )
    
TOP_DIRS = load_asset_yaml("lens2_directories.yml")
TAPES = load_asset_yaml("component_tapes.yml")
SSP_MEMBERS = load_asset_yaml("ssp_members.yml")