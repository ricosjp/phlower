from pathlib import Path

import numpy as np

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

# artifacts / {commitID} / {case_name}


def check_all_case_has_same_files(dir_1: Path, dir_2: Path) -> bool:
    files_1 = {f.name for f in dir_1.glob("*.npy")}
    files_2 = {f.name for f in dir_2.glob("*.npy")}
    return files_1 == files_2


def check_all_commits_has_same_cases(dir_1: Path, dir_2: Path) -> bool:
    cases_1 = {d.name for d in dir_1.iterdir() if d.is_dir()}
    cases_2 = {d.name for d in dir_2.iterdir() if d.is_dir()}
    return cases_1 == cases_2


if __name__ == "__main__":
    targets = [d for d in ARTIFACTS_DIR.iterdir() if d.is_dir()]

    assert all(
        check_all_commits_has_same_cases(targets[0], d) for d in targets[1:]
    )

    for dir1, dir2 in zip(targets[:-1], targets[1:], strict=True):
        for case_name in {d.name for d in dir1.iterdir() if d.is_dir()}:
            case1 = dir1 / case_name
            case2 = dir2 / case_name
            assert check_all_case_has_same_files(case1, case2)

            for file_name in {f.name for f in case1.glob("*.npy")}:
                file1 = case1 / file_name
                file2 = case2 / file_name
                data1 = np.load(file1)
                data2 = np.load(file2)

                np.testing.assert_array_almost_equal(data1, data2)
                print(f"Compared {file1} and {file2} in case {case_name}")
