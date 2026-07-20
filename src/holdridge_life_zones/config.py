"""Helper functions for getting CESM2 LENS directory information from yaml files"""

from pathlib import Path

import yaml

_ASSETS = Path(__file__).parents[2] / "assets"


def load_asset_yaml(name: str) -> dict:
    """Loads a yaml file

    Args:
        name (str): file name of yaml file

    Returns:
        dict: dictionary
    """
    with open(_ASSETS / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_top_dir(ssp: str) -> str:
    """Gets the top directory for a CESM2 LENS ensemble

    Args:
        ssp (str): ensemble string name

    Raises:
        KeyError: SSP not found in the yaml file

    Returns:
        str: full path to directory on derecho
    """
    try:
        return TOP_DIRS[ssp]
    except KeyError as exc:
        raise KeyError(f"SSP '{ssp}' not found in lens2_directories.yml") from exc


def get_tape(component: str, frequency: str) -> dict:
    """Get directory and tape associated with a component and frequency

    Args:
        component (str): component
        frequency (str): frequency

    Raises:
        KeyError: Can't find this component or frequency

    Returns:
        dict: dictionary with directory and tape
    """
    try:
        return TAPES[component][frequency]
    except KeyError as exc:
        raise KeyError(
            f"Component '{component}' with frequency '{frequency}' not found "
            "in component_tapes.yml"
        ) from exc


def get_hist_member(ssp: str, ensemble_member: str) -> str:
    """Get list of members from an SSP

    Args:
        ssp (str): SSP string
        ensemble_member (str): ensemble member

    Raises:
        KeyError: Can't find the ensemble member

    Returns:
        str: ensemble member
    """
    try:
        return SSP_MEMBERS[ssp][ensemble_member]
    except KeyError as exc:
        raise KeyError(
            f"SSP '{ssp}' with ensemble member '{ensemble_member}' not found "
            "in ssp_members.yml"
        ) from exc


TOP_DIRS = load_asset_yaml("lens2_directories.yml")
TAPES = load_asset_yaml("component_tapes.yml")
SSP_MEMBERS = load_asset_yaml("ssp_members.yml")
