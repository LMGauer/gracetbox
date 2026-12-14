#!/usr/bin/env python3

# %%
import os
import shutil
from multiprocessing import Pool as Pool_multi

from tqdm.autonotebook import tqdm

from gracetbox.config import cache_dir
from gracetbox.correction import gia_correction_url_file, tn_correction_url_file
from gracetbox.grace_sh_file import GRACESHFile
from gracetbox.processing.filter import dates_unused_url_file
from gracetbox.utils import download_data, read_solutions_ini, worker_multi_args


def main():
    print("Updating data")

    here_dir = os.path.dirname(os.path.abspath(__file__))
    temp_dir = os.path.join(here_dir, "Temp")
    data_dir = os.path.join(here_dir, "Data")
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    queue = []

    gsm_dataset_url = read_solutions_ini(
        os.path.join(here_dir, "configuration_GSM.ini")
    )
    gax_dataset_url = read_solutions_ini(
        os.path.join(here_dir, "configuration_GAX.ini")
    )

    download_datasets_url = gsm_dataset_url | gax_dataset_url

    gia_correction_url = read_solutions_ini(gia_correction_url_file)
    tn_correction_url = read_solutions_ini(tn_correction_url_file)
    dates_unused_url = read_solutions_ini(dates_unused_url_file)

    download_corrections_url = gia_correction_url | tn_correction_url | dates_unused_url

    for dataset_name in download_datasets_url:
        queue.append(
            [
                download_data,
                (download_datasets_url[dataset_name], temp_dir, True, False),
            ]
        )

    for dataset_name in download_corrections_url:
        queue.append(
            [
                download_data,
                (download_corrections_url[dataset_name], cache_dir, True, False),
            ]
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

    files = [x for x in os.listdir(temp_dir) if "citation" not in x]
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
    main()
