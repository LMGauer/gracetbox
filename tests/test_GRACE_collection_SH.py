import datetime
import logging
import os

from gracetbox import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))

# Get logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_read_gracefo_collection():
    """Check that GRACECollectionSH.from_grace_sh_files builds the expected metadata, date range and coefficient table from a real GRACE-FO CSR RL06.2 directory."""
    gfo_csr = GRACECollectionSH()
    gfo_csr.from_grace_sh_files(os.path.join(here_dir, "data", "GRACE-FO CSR RL06.2"))
    assert gfo_csr.missions == ["GRACE-FO"]
    assert gfo_csr.centers == ["CSR"]
    assert gfo_csr.releases == ["CSR RL06.2"]
    assert min(gfo_csr.date) == datetime.date(2018, 6, 15)
    assert max(gfo_csr.date) == datetime.date(2024, 2, 15)
    assert len(gfo_csr.date) == 66
    assert gfo_csr.lmin == 2
    assert gfo_csr.lmax == 96
    assert gfo_csr.type == "GSM"
    assert list(gfo_csr.data.columns) == ["C", "S", "sigma_C", "sigma_S"]


if __name__ == "__main__":
    test_read_gracefo_collection()
