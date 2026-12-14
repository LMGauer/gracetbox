#!/usr/bin/env python3

# %%
import datetime
import os
import shutil

from gracetbox import GRACECollectionGrid, GRACECollectionSH
from gracetbox.config import example_dir
from gracetbox.correction import (
    correct_for_gia,
    replace_low_degrees,
    scale_formal_error,
)
from gracetbox.grace_collection_grid import grace_grid2mean
from gracetbox.processing.filter import apply_ddk_filter, filter_by_unused_dates
from gracetbox.utils.utils_fct import print_end, print_start, print_step


def main():
    here_dir = os.path.dirname(os.path.abspath(__file__))

    # %%
    ##  PARAMETERS
    time_list = print_start("Launching process")

    data_type_dir = os.path.join(example_dir, "Data", "GSM")
    out_dir = os.path.join(here_dir, "GRACE(-FO)_DDK5_in_processing")
    os.makedirs(out_dir, exist_ok=True)
    temp_out_dir = os.path.join(out_dir, "Intermediate")
    os.makedirs(temp_out_dir, exist_ok=True)

    # %%
    print_step("Read data and replace low degrees", time_list)

    g_CSR = GRACECollectionSH(os.path.join(data_type_dir, "RL06", "CSR"))
    g_CSR.merge(GRACECollectionSH(os.path.join(data_type_dir, "RL06.3", "CSR")))
    g_CSR.name = "CSR RAW"

    g_GFZ = GRACECollectionSH(os.path.join(data_type_dir, "RL06", "GFZ"))
    g_GFZ.merge(GRACECollectionSH(os.path.join(data_type_dir, "RL06.3", "GFZ")))
    g_GFZ.name = "GFZ RAW"

    g_ITSG = GRACECollectionSH(os.path.join(data_type_dir, "Grace2018", "ITSG"))
    g_ITSG.merge(
        GRACECollectionSH(os.path.join(data_type_dir, "Grace_operational", "ITSG"))
    )
    g_ITSG.name = "ITSG RAW"

    g_JPL = GRACECollectionSH(os.path.join(data_type_dir, "RL06", "JPL"))
    g_JPL.merge(GRACECollectionSH(os.path.join(data_type_dir, "RL06.3", "JPL")))
    g_JPL.name = "JPL RAW"

    GRACE_collection_list_sh = [g_CSR, g_GFZ, g_ITSG, g_JPL]

    GRACE_collection_list_sh = filter_by_unused_dates(
        GRACE_collection_list_sh, max_unused_days=15
    )
    GRACE_collection_list_sh = replace_low_degrees(GRACE_collection_list_sh)

    filename = "GRACE(-FO)_{}.pkl"
    for i in range(len(GRACE_collection_list_sh)):
        GRACE_collection_list_sh[i] = GRACE_collection_list_sh[i][
            datetime.date(2003, 1, 1) :
        ]
        GRACE_collection_list_sh[i].processing += ["Remove date before 2003-01"]
        GRACE_collection_list_sh[i].update()

        GRACE_collection_list_sh[i].remove_mean()
        GRACE_collection_list_sh[i].to_pickle(
            os.path.join(
                temp_out_dir,
                filename.format(GRACE_collection_list_sh[i].name).replace(" ", "_"),
            )
        )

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

        if "GRACE(-FO)_DDK5_noGIA.pkl" in os.listdir(release_out_dir):
            print(
                f"Solution release {os.path.basename(release_out_dir)} already processed. Solution is up to date."
            )
            print_end(time_list)
            exit()

        else:
            if "Intermediate" in os.listdir(release_out_dir):
                if len(
                    list(
                        filter(
                            lambda x: "GRACE(-FO)_" in x and "RAW.pkl" in x,
                            os.listdir(os.path.join(release_out_dir, "Intermediate")),
                        )
                    )
                ) == len(GRACE_collection_list_sh):
                    GRACE_collection_list_sh = []
                    for filename in filter(
                        lambda x: "GRACE(-FO)_" in x and "RAW.pkl" in x,
                        os.listdir(os.path.join(release_out_dir, "Intermediate")),
                    ):
                        GRACE_collection_list_sh.append(
                            GRACECollectionGrid().read_pickle(
                                os.path.join(release_out_dir, "Intermediate", filename)
                            )
                        )

                    print(
                        f"Solution release {os.path.basename(release_out_dir)} loaded. Start back from this step."
                    )

            else:
                print(
                    f"Error while loading solution release {os.path.basename(release_out_dir)}. You should delete or rename it and restart the process."
                )
                print_end(time_list)
                exit()

    else:
        print(
            "No previous solution release found for this version. Renaming directory and continue processing."
        )
        os.rename(out_dir, release_out_dir)

    out_dir = release_out_dir
    temp_out_dir = os.path.join(out_dir, "Intermediate")
    os.makedirs(temp_out_dir, exist_ok=True)

    for i in range(len(GRACE_collection_list_sh)):
        if date_min > min(GRACE_collection_list_sh[i].date) or date_max < max(
            GRACE_collection_list_sh[i].date
        ):
            print(
                f"Period of {','.join(GRACE_collection_list_sh[i].releases)} restricted to the share period of all solutions : {date_min.year:04d}-{date_min.month:02d} -> {date_max.year:04d}-{date_max.month:02d}"
            )
            GRACE_collection_list_sh[i] = GRACE_collection_list_sh[i][date_min:date_max]

    # %%
    print_step("Apply DDK5 filter", time_list)

    if len(
        list(
            filter(
                lambda x: "GRACE(-FO)_" in x and "DDK5.pkl" in x,
                os.listdir(temp_out_dir),
            )
        )
    ) != len(GRACE_collection_list_sh):
        GRACE_collection_list_sh = apply_ddk_filter(
            GRACE_collection_list_sh, ddk_filter_level=5
        )

        filename = "GRACE(-FO)_{}.pkl"
        GRACE_collection_list_grid: list[GRACECollectionGrid] = []
        for i in range(len(GRACE_collection_list_sh)):
            GRACE_collection_list_sh[i].name = os.path.basename(out_dir).replace(
                "_", " "
            )
            GRACE_collection_list_sh[i].remove_mean()
            GRACE_collection_list_sh[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(GRACE_collection_list_sh[i].name + " SH").replace(
                        " ", "_"
                    ),
                )
            )
            GRACE_grid = GRACE_collection_list_sh[i].to_grid(interval=1.0)
            GRACE_grid.to_pickle(
                os.path.join(
                    temp_out_dir, filename.format(GRACE_grid.name).replace(" ", "_")
                )
            )
            GRACE_collection_list_grid.append(GRACE_grid)

        filename = "GRACE(-FO)_DDK5.pkl"
        GRACE_collection_list_grid = scale_formal_error(GRACE_collection_list_grid)
        GRACE_collection_grid_ddk5_mean = grace_grid2mean(GRACE_collection_list_grid)
        GRACE_collection_grid_ddk5_mean.name = os.path.basename(out_dir).replace(
            "_", " "
        )
        GRACE_collection_grid_ddk5_mean.to_pickle(
            os.path.join(out_dir, filename.replace(" ", "_"))
        )
        print(GRACE_collection_grid_ddk5_mean)

    else:
        GRACE_collection_list_grid: list[GRACECollectionGrid] = []
        for filename in filter(
            lambda x: "GRACE(-FO)_" in x and "DDK5.pkl" in x, os.listdir(temp_out_dir)
        ):
            GRACE_collection_list_grid.append(
                GRACECollectionGrid().read_pickle(os.path.join(temp_out_dir, filename))
            )

    # assert False
    # %%
    print_step("Remove GIA signal using model", time_list)

    if "GRACE(-FO)_DDK5_noGIA.pkl" not in os.listdir(out_dir):
        GRACE_collection_list_grid = correct_for_gia(GRACE_collection_list_grid)

        filename = "GRACE(-FO)_DDK5_noGIA.pkl"
        GRACE_collection_grid_ddk5_mean = grace_grid2mean(GRACE_collection_list_grid)
        GRACE_collection_grid_ddk5_mean.remove_mean()
        GRACE_collection_grid_ddk5_mean.to_float32()
        GRACE_collection_grid_ddk5_mean.name = (
            os.path.basename(out_dir).replace("_", " ") + " noGIA"
        )
        GRACE_collection_grid_ddk5_mean.to_pickle(os.path.join(out_dir, filename))

        filename = "GRACE(-FO)_{}.pkl"
        for i in range(len(GRACE_collection_list_grid)):
            GRACE_collection_list_grid[i].remove_mean()
            GRACE_collection_list_grid[i].to_float32()
            GRACE_collection_list_grid[i].name += " noGIA"
            GRACE_collection_list_grid[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(GRACE_collection_list_grid[i].name).replace(
                        " ", "_"
                    ),
                )
            )

    # %%
    print_end(time_list)


if __name__ == "__main__":
    main()
