#! /usr/bin/env python3

import os

from report_utils import export_report, is_grace_solution, is_report_already_export


def main():
    list_solution_name = [
        os.path.join(os.environ["GRACE_PATH"], x)
        for x in os.listdir(os.environ["GRACE_PATH"])
    ]
    list_solution_name = list(
        filter(
            lambda x: is_grace_solution(x) and is_report_already_export(x),
            list_solution_name,
        )
    )

    print(list_solution_name)

    print(f"Nombre de solutions : {len(list_solution_name)}")
    for solution_name in list_solution_name:
        print(f"\t{solution_name}")
        export_report(solution_name, generate_only=False)

    print("All report have been exported !")


if __name__ == "__main__":
    main()
