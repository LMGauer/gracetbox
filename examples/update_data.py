import configparser
import os
import shutil
from multiprocessing import Pool as Pool_multi

from tqdm.autonotebook import tqdm

from gracetbox import GRACESHFile
from gracetbox.utils import download_data, worker_multi_args

here_dir = os.path.dirname(os.path.abspath(__file__))
temp_dir = os.path.join(here_dir, "Temp")
data_dir = os.path.join(here_dir, "Data")
os.makedirs(temp_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

os.chdir(here_dir)


def update_data(data_type: str, strict_check: bool = False, verbose: bool = False):
    """Download a family of GRACE/-FO solutions and file them under ``Data``.

    Every section of ``configuration_<data_type>.ini`` is downloaded (in
    parallel) into the ``Temp`` directory via
    :func:`~gracetbox.utils.download_data`. Each downloaded file is then
    parsed as a :class:`~gracetbox.GRACESHFile`, and the ones that are not
    flagged to be ignored are copied to
    ``Data/<type>/<release>/<centre>/`` (overwriting any existing copy).

    Parameters
    ----------
    data_type : str
        Suffix used to locate the configuration file
        ``configuration_<data_type>.ini`` (e.g. ``"GSM"`` or ``"GAX"``).
    strict_check : bool, optional
        Forwarded to :func:`~gracetbox.utils.download_data`: for FTP
        sources, re-download a file already present locally when its size
        differs from the remote one. Defaults to ``False``.
    verbose : bool, optional
        Forwarded to :func:`~gracetbox.utils.download_data`. Defaults to
        ``False``.

    Returns
    -------
    None
    """
    solutions = configparser.ConfigParser()
    solutions.read(f"configuration_{data_type}.ini")

    # OPTIM : Remove the Temp directory by scanning files before downloading and directly downloading files in the right directory

    queue = []
    for solution in solutions.sections():
        queue.append(
            [download_data, (solutions[solution], temp_dir, strict_check, verbose)]
        )
    with Pool_multi(os.cpu_count()) as p:
        _ = list(
            tqdm(
                p.imap_unordered(worker_multi_args, queue),
                desc="Downloading data...",
                total=len(queue),
                smoothing=0,
            )
        )

    files = list(filter(lambda x: "citation" not in x, os.listdir(temp_dir)))
    grace_sh_files = []
    for file in tqdm(
        files, desc="Sorting GRACE/-FO files...", smoothing=0, unit="file"
    ):
        grace_sh_files.append(GRACESHFile(os.path.join(temp_dir, file)))

    for grace_sh_file in tqdm(
        grace_sh_files, desc="Ordering and copying files...", smoothing=0, unit="file"
    ):
        grace_sh_file.sort_dataset_outdir()
        if not grace_sh_file.to_ignore:
            os.makedirs(os.path.join(data_dir, grace_sh_file.out_dir), exist_ok=True)
            if grace_sh_file.filename in os.listdir(
                os.path.join(data_dir, grace_sh_file.out_dir)
            ):
                os.remove(
                    os.path.join(
                        data_dir, grace_sh_file.out_dir, grace_sh_file.filename
                    )
                )
            shutil.copyfile(
                os.path.join(temp_dir, grace_sh_file.filename),
                os.path.join(data_dir, grace_sh_file.out_dir, grace_sh_file.filename),
            )


if __name__ == "__main__":
    update_data("GSM", verbose=False)
    update_data("GAX", verbose=False)
