#!/usr/bin/env python3

# %%
import datetime
import os
import shutil

from gracetbox import GRACECollectionSH, grace_grid2mean
from gracetbox.config import example_dir
from gracetbox.grace_collection_grid import GRACECollectionGrid
from gracetbox.processing.interp import interp_mssa
from gracetbox.utils.mssa_backend import MSSABackend, select_backend
from gracetbox.utils.utils_fct import print_end, print_start, print_step


def main():

    here_dir = os.path.dirname(os.path.abspath(__file__))

    # %%
    ##  PARAMETERS
    time_list = print_start("Launching process")

    data_type_dir = os.path.join(example_dir, "Data", "GAB")
    out_dir = os.path.join(here_dir, "GAB_MSSA_in_processing_1d")
    os.makedirs(out_dir, exist_ok=True)

    window_size_interp = None
    n_components_interp = 8
    n_sigma = None

    mssa_backend: MSSABackend = select_backend("auto")

    print(f"MSSA backend: {mssa_backend}")

    # %%
    print_step("Read data", time_list)

    g_GFZ = GRACECollectionSH(os.path.join(data_type_dir, "RL06", "GFZ"))
    g_GFZ.merge(GRACECollectionSH(os.path.join(data_type_dir, "RL06.3", "GFZ")))
    g_GFZ.name = "GFZ RAW"

    g_ITSG = GRACECollectionSH(os.path.join(data_type_dir, "AOD1B", "ITSG"))
    g_ITSG.name = "ITSG RAW"

    g_JPL = GRACECollectionSH(os.path.join(data_type_dir, "RL06", "JPL"))
    g_JPL.merge(GRACECollectionSH(os.path.join(data_type_dir, "RL06.3", "JPL")))
    g_JPL.name = "JPL RAW"

    GRACE_collection_list_sh = [g_GFZ, g_ITSG, g_JPL]

    for i in range(len(GRACE_collection_list_sh)):
        GRACE_collection_list_sh[i] = GRACE_collection_list_sh[i][
            datetime.date(2003, 1, 1) :
        ]
        GRACE_collection_list_sh[i].processing += ["Remove date before 2003-01"]
        GRACE_collection_list_sh[i].update()

    # %%
    date_min = max(
        [
            min(GRACE_collection_list_sh[i].date)
            for i in range(len(GRACE_collection_list_sh))
        ]
    )
    date_max = min(
        [
            max(GRACE_collection_list_sh[i].date)
            for i in range(len(GRACE_collection_list_sh))
        ]
    )

    solution_release = f"v{date_max.year:04d}{date_max.month:02d}"
    release_out_dir = out_dir.replace("_in_processing", f"_{solution_release}")

    print_step(f"Solution release : {os.path.basename(release_out_dir)}", time_list)

    if os.path.basename(release_out_dir) in os.listdir(os.path.dirname(out_dir)):
        print(
            f"Solution release {os.path.basename(release_out_dir)} already exists. Deleting current processed release."
        )
        shutil.rmtree(out_dir)

        if "GAB_MEAN_INTERP_MSSA.pkl" in os.listdir(release_out_dir):
            print(
                f"Solution release {os.path.basename(release_out_dir)} already processed. Solution is up to date."
            )
            print_end(time_list)
            exit()

        else:
            if len(os.listdir(release_out_dir)) > 0:
                print(
                    f"Error while loading solution release {os.path.basename(release_out_dir)}. You should delete or rename it and restart the process."
                )
                print_end(time_list)
                exit()
            else:
                print(
                    "Previous solution release directory is emptry. Continue processing."
                )

    else:
        print(
            "No previous solution release found for this version. Renaming directory and continue processing."
        )
        os.rename(out_dir, release_out_dir)

    out_dir = release_out_dir

    for i in range(len(GRACE_collection_list_sh)):
        if date_min > min(GRACE_collection_list_sh[i].date) or date_max < max(
            GRACE_collection_list_sh[i].date
        ):
            print(
                f"Period of {','.join(GRACE_collection_list_sh[i].releases)} restricted to the share period of all solutions : {date_min.year:04d}-{date_min.month:02d} -> {date_max.year:04d}-{date_max.month:02d}"
            )
            GRACE_collection_list_sh[i] = GRACE_collection_list_sh[i][date_min:date_max]
            GRACE_collection_list_sh[i].missing_date = sorted(
                filter(
                    lambda x: x >= date_min and x <= date_max,
                    GRACE_collection_list_sh[i].missing_date,
                )
            )

    # %%
    print_step("Converting to grid EWH [cm]", time_list)

    GRACE_collection_list_grid: list[GRACECollectionGrid] = []
    for i in range(len(GRACE_collection_list_sh)):
        GRACE_collection_list_sh[i].remove_mean()
        GRACE_collection_list_grid.append(
            GRACE_collection_list_sh[i].to_grid(interval=1.0)
        )

    # %%
    print_step("Fill data gaps with sin model and improve with M-SSA", time_list)

    (
        GRACE_collection_grid_list_interp_sin,
        GRACE_collection_grid_list_filtered_sigma,
        GRACE_collection_grid_list_interp_mssa,
    ) = interp_mssa(
        GRACE_collection_list_grid,
        window_size=window_size_interp,
        n_components=n_components_interp,
        n_sigma=n_sigma,
        mssa_backend=mssa_backend,
    )

    filename = "GAB_MSSA_{}.pkl"
    for i in range(len(GRACE_collection_grid_list_interp_mssa)):
        GRACE_collection_grid_list_interp_mssa[i].remove_mean()
        GRACE_collection_grid_list_interp_mssa[i].name = " ".join(
            os.path.basename(release_out_dir).split("_")[:-1]
            + GRACE_collection_grid_list_interp_mssa[i].centers[:1]
            + os.path.basename(release_out_dir).split("_")[-1:]
        )
        GRACE_collection_grid_list_interp_mssa[i].to_pickle(
            os.path.join(
                out_dir,
                filename.format(GRACE_collection_grid_list_interp_mssa[i].centers[0]),
            )
        )

    filename = "GAB_MSSA.pkl"
    GRACE_collection_grid_interp_mssa_MEAN = grace_grid2mean(
        GRACE_collection_grid_list_interp_mssa
    )
    GRACE_collection_grid_interp_mssa_MEAN.remove_mean()
    GRACE_collection_grid_interp_mssa_MEAN.to_float32()
    GRACE_collection_grid_interp_mssa_MEAN.name = os.path.basename(
        release_out_dir
    ).replace("_", " ")
    GRACE_collection_grid_interp_mssa_MEAN.to_pickle(os.path.join(out_dir, filename))

    # %%
    print_end(time_list)


if __name__ == "__main__":
    main()
