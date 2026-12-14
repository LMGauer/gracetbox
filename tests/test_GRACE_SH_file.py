import logging
import os

from gracetbox import GRACESHFile

here_dir = os.path.dirname(os.path.abspath(__file__))

# Get logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_extract_file_description() -> None:
    """Check that GRACESHFile parses centre, product type and maximum degree from a real GRACE-FO CSR RL06.2 file name."""
    filename = os.path.join(
        here_dir,
        "data",
        "GRACE-FO CSR RL06.2",
        "GSM-2_2019213-2019243_GRFO_UTCSR_BB01_0602",
    )
    grace_file = GRACESHFile(filename)
    assert grace_file.centre == "CSR"
    assert grace_file.type == "GSM"
    assert grace_file.lmax == 96


def test_read_file_data():
    """Check that GRACESHFile.read_data returns the expected shape, columns and index for a real GRACE-FO CSR RL06.2 solution file."""
    filename = os.path.join(
        here_dir,
        "data",
        "GRACE-FO CSR RL06.2",
        "GSM-2_2019213-2019243_GRFO_UTCSR_BB01_0602",
    )
    grace_file = GRACESHFile(filename)
    data = grace_file.read_data()
    assert data.shape == (4750, 4)
    assert list(data.columns) == ["C", "S", "sigma_C", "sigma_S"]
    assert list(data.index.names) == ["date", "degree", "order"]


if __name__ == "__main__":
    test_extract_file_description()
    test_read_file_data()
