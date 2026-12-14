#! /usr/bin/env python3

# %%
import datetime
import os
import pickle
import shutil

from gracetbox import GRACECollectionGrid, GRACECollectionSH
from gracetbox.config import example_dir
from gracetbox.correction import (
    correct_for_gia,
    replace_low_degrees,
    scale_formal_error,
)
from gracetbox.grace_collection_grid import grace_grid2mean
from gracetbox.processing.filter import (
    apply_ddk_filter,
    apply_le_filter,
    apply_mssa_filter,
    filter_by_unused_dates,
)
from gracetbox.processing.interp import interp_mssa
from gracetbox.utils.mssa_backend import MSSABackend, select_backend
from gracetbox.utils.utils_fct import print_end, print_start, print_step


def main():
    here_dir = os.path.dirname(os.path.abspath(__file__))

    # %%
    ##  PARAMETERS
    time_list = print_start("Launching process")

    data_type_dir = os.path.join(example_dir, "Data", "GSM")
    out_dir = os.path.join(here_dir, "GRACE(-FO)_MSSA_in_processing_05d")
    os.makedirs(out_dir, exist_ok=True)
    temp_out_dir = os.path.join(out_dir, "Intermediate")
    os.makedirs(temp_out_dir, exist_ok=True)

    window_size_interp = None
    n_components_interp = 8
    n_sigma = 3

    window_size_filter = 13
    n_components_filter = 8
    n_neigh_filter = 3
    dist_neigh_filter = 2

    mssa_backend: MSSABackend = select_backend("torch_cpu")

    print(f"MSSA backend: {mssa_backend}")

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
    if mssa_backend == "numpy":
        solution_release += "N"
    elif mssa_backend == "pymssa":
        solution_release += "P"
    elif mssa_backend == "torch_cpu":
        solution_release += "TC"
    elif mssa_backend == "torch_gpu":
        solution_release += "TG"

    release_out_dir = out_dir.replace("_in_processing", f"_{solution_release}")

    print_step(f"Solution release : {os.path.basename(release_out_dir)}", time_list)

    if os.path.basename(release_out_dir) in os.listdir(os.path.dirname(out_dir)):
        print(
            f"Solution release {os.path.basename(release_out_dir)} already exists. Deleting current processed release."
        )
        shutil.rmtree(out_dir)

        if "GRACE(-FO)_MSSA_noGIA.pkl" in os.listdir(release_out_dir):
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
                    GRACE_collection_list = []
                    for filename in filter(
                        lambda x: "GRACE(-FO)_" in x and "RAW.pkl" in x,
                        os.listdir(release_out_dir),
                    ):
                        GRACE_collection_list.append(
                            GRACECollectionGrid().read_pickle(
                                os.path.join(release_out_dir, filename)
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
            GRACE_collection_list_sh[i].missing_date = sorted(
                filter(
                    lambda x: x >= date_min and x <= date_max,
                    GRACE_collection_list_sh[i].missing_date,
                )
            )

    # %%
    print_step("Apply DDK7 and LE filters", time_list)

    if len(
        list(
            filter(
                lambda x: "GRACE(-FO)_" in x and "DDK7+LE.pkl" in x,
                os.listdir(temp_out_dir),
            )
        )
    ) != len(GRACE_collection_list_sh):
        GRACE_collection_list_sh = apply_ddk_filter(
            GRACE_collection_list_sh, ddk_filter_level=7
        )
        GRACE_collection_list_sh = apply_le_filter(
            GRACE_collection_list_sh, le_ddk_filter_level=7
        )

        GRACE_collection_list_grid: list[GRACECollectionGrid] = []

        filename = "GRACE(-FO)_{}.pkl"
        for i in range(len(GRACE_collection_list_sh)):
            GRACE_collection_list_sh[i].name = GRACE_collection_list_sh[i].name.replace(
                " RAW", " DDK7+LE"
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
            GRACE_collection_list_grid.append(
                GRACE_collection_list_sh[i].to_grid(interval=0.5)
            )
            GRACE_collection_list_grid[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(GRACE_collection_list_grid[i].name).replace(
                        " ", "_"
                    ),
                )
            )

    else:
        GRACE_collection_list_grid: list[GRACECollectionGrid] = []
        for filename in filter(
            lambda x: "GRACE(-FO)_" in x and "DDK7+LE.pkl" in x,
            os.listdir(temp_out_dir),
        ):
            GRACE_collection_list_grid.append(
                GRACECollectionGrid.read_pickle(os.path.join(temp_out_dir, filename))
            )

    GRACE_collection_list_sh = []
    del GRACE_collection_list_sh

    # %%
    print_step("Fill data gaps with sin model and improve with M-SSA", time_list)

    if len(
        list(
            filter(
                lambda x: "GRACE(-FO)_" in x and "DDK7+LE_INTERP_MSSA.pkl" in x,
                os.listdir(temp_out_dir),
            )
        )
    ) < len(GRACE_collection_list_grid):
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

        filename = "GRACE(-FO)_{}.pkl"
        for i in range(len(GRACE_collection_grid_list_interp_sin)):
            GRACE_collection_grid_list_interp_sin[i].remove_mean()
            GRACE_collection_grid_list_interp_sin[i].name += " INTERP SIN"
            GRACE_collection_grid_list_interp_sin[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(
                        GRACE_collection_grid_list_interp_sin[i].name
                    ).replace(" ", "_"),
                )
            )

        for i in range(len(GRACE_collection_grid_list_filtered_sigma)):
            GRACE_collection_grid_list_filtered_sigma[i].remove_mean()
            GRACE_collection_grid_list_filtered_sigma[i].name += " FILTER SIGMA"
            GRACE_collection_grid_list_filtered_sigma[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(
                        GRACE_collection_grid_list_filtered_sigma[i].name
                    ).replace(" ", "_"),
                )
            )

        for i in range(len(GRACE_collection_grid_list_interp_mssa)):
            GRACE_collection_grid_list_interp_mssa[i].remove_mean()
            GRACE_collection_grid_list_interp_mssa[i].name += " INTERP MSSA"
            GRACE_collection_grid_list_interp_mssa[i].to_pickle(
                os.path.join(
                    temp_out_dir,
                    filename.format(
                        GRACE_collection_grid_list_interp_mssa[i].name
                    ).replace(" ", "_"),
                )
            )

    else:
        GRACE_collection_grid_list_interp_mssa = []
        for filename in filter(
            lambda x: "GRACE(-FO)_" in x and "DDK7+LE_INTERP_MSSA.pkl" in x,
            os.listdir(temp_out_dir),
        ):
            GRACE_collection_grid_list_interp_mssa.append(
                GRACECollectionGrid().read_pickle(os.path.join(temp_out_dir, filename))
            )

    # Release GRACE_collection list not anymore used
    GRACE_collection_list_grid = []
    del GRACE_collection_list_grid

    GRACE_collection_grid_list_interp_sin = []
    del GRACE_collection_grid_list_interp_sin

    GRACE_collection_grid_list_filtered_sigma = []
    del GRACE_collection_grid_list_filtered_sigma

    # %%
    print_step("Filter remaining strips with M-SSA filter", time_list)

    if "GRACE(-FO)_MSSA.pkl" not in os.listdir(out_dir):
        GRACE_collection_grid_interp_mssa_mean = grace_grid2mean(
            GRACE_collection_grid_list_interp_mssa
        )
        GRACE_collection_grid_interp_mssa_mean.name = "INTERP MSSA"

        filename = "GRACE(-FO)_INTERP_MSSA.pkl"
        GRACE_copy = GRACE_collection_grid_interp_mssa_mean.copy()
        GRACE_copy.remove_mean()
        GRACE_copy.to_pickle(os.path.join(temp_out_dir, filename))

        (
            GRACE_collection_grid_filter_mssa,
            reconstructed_components,
            singular_values,
        ) = apply_mssa_filter(
            GRACE_collection_grid_interp_mssa_mean,
            window_size=window_size_filter,
            n_components=n_components_filter,
            n_neigh=n_neigh_filter,
            dist_neigh=dist_neigh_filter,
            return_components=True,
            mssa_backend=mssa_backend,
        )

        with open(
            os.path.join(temp_out_dir, "reconstructed_components_mssa_filtering.pkl"),
            "wb",
        ) as f:
            pickle.dump(reconstructed_components, f)
        with open(
            os.path.join(temp_out_dir, "singular_values_mssa_filtering.pkl"), "wb"
        ) as f:
            pickle.dump(singular_values, f)

        GRACE_collection_grid_filter_mssa.name = (
            os.path.basename(out_dir).replace("_", " ").replace("_05d", "")
        )

        GRACE_collection_grid_filter_mssa = scale_formal_error(
            GRACE_collection_grid_filter_mssa
        )

        filename = "GRACE(-FO)_MSSA.pkl"
        GRACE_copy = GRACE_collection_grid_filter_mssa.copy()
        GRACE_copy.remove_mean()
        GRACE_copy.to_pickle(os.path.join(out_dir, filename))

        GRACE_collection_grid_interp_mssa_mean = []
        del GRACE_collection_grid_interp_mssa_mean

    else:
        filename = "GRACE(-FO)_MSSA.pkl"
        GRACE_collection_grid_filter_mssa = GRACECollectionGrid().read_pickle(
            os.path.join(out_dir, filename)
        )

    GRACE_collection_grid_list_interp_mssa = []
    del GRACE_collection_grid_list_interp_mssa

    # %%
    print_step("Remove GIA signal using model", time_list)

    if "GRACE(-FO)_MSSA_noGIA.pkl" not in os.listdir(out_dir):
        GRACE_collection_grid_filter_mssa_nogia = correct_for_gia(
            GRACE_collection_grid_filter_mssa
        )
        GRACE_collection_grid_filter_mssa_nogia.remove_mean()
        GRACE_collection_grid_filter_mssa_nogia.to_float32()
        GRACE_collection_grid_filter_mssa_nogia.name += " noGIA"

        filename = "GRACE(-FO)_MSSA_noGIA.pkl"
        GRACE_collection_grid_filter_mssa_nogia.to_pickle(
            os.path.join(out_dir, filename)
        )

    else:
        filename = "GRACE(-FO)_MSSA_noGIA.pkl"
        GRACE_collection_grid_filter_mssa_nogia = GRACECollectionGrid().read_pickle(
            os.path.join(out_dir, filename)
        )

    # %%
    print_end(time_list)


if __name__ == "__main__":
    main()
