import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def refine():
    """The `ImmuneBuilder.refine` module, loaded on its own.

    Importing it via the package would run `ImmuneBuilder/__init__.py`,
    which pulls in torch and ANARCI.  Neither is needed for refinement,
    so load the module directly from its file instead.
    """
    path = ROOT / "ImmuneBuilder" / "refine.py"
    spec = importlib.util.spec_from_file_location("immunebuilder_refine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def peptide_pdb():
    return DATA / "peptide.pdb"


@pytest.fixture
def antibody_pdb():
    return DATA / "antibody_unrefined.pdb"
