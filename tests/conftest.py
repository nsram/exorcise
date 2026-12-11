import os

import pytest

from exorcise import datasets


@pytest.fixture(scope="session")
def nfa_dir():
    """Folder with Sriram's NFA example files (NFA.DTA, NFA.KEY, NFA.DAT, NFASWE.DAT, NFAIWE.DAT,
    NFASWE.ST, NFAIWE.IT, NFA1.SET, NFA2.SET). The bundled copy is used unless EXORCISE_NFA_DIR is set."""
    d = os.environ.get("EXORCISE_NFA_DIR") or datasets.data_path("nfa")
    if not os.path.exists(os.path.join(d, "NFA.DTA")):
        pytest.skip("NFA files not found")
    return d
