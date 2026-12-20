import numpy as np
import spglib


LAUE_MAP = {
    "1": "-1", "-1": "-1",
    "2": "2/m", "m": "2/m", "2/m": "2/m",
    "222": "mmm", "mm2": "mmm", "mmm": "mmm",
    "4": "4/m", "-4": "4/m", "4/m": "4/m",
    "422": "4/mmm", "4mm": "4/mmm", "-42m": "4/mmm", "-4m2": "4/mmm", "4/mmm": "4/mmm",
    "3": "-3", "-3": "-3",
    "32": "-3m", "3m": "-3m", "-3m": "-3m",
    "6": "6/m", "-6": "6/m", "6/m": "6/m",
    "622": "6/mmm", "6mm": "6/mmm", "-6m2": "6/mmm", "-62m": "6/mmm", "6/mmm": "6/mmm",
    "23": "m-3", "m-3": "m-3",
    "432": "m-3m", "-43m": "m-3m", "m-3m": "m-3m",
}

LAUE_CLASSES = sorted(set(LAUE_MAP.values()))
CENTERING_TO_ID = {"P": 0, "I": 1, "F": 2, "C": 3, "A": 3, "B": 3, "R": 4}


def sg_to_crystal_system_1idx(sg_num: int) -> int:
    if sg_num <= 2:
        return 0
    if sg_num <= 15:
        return 1
    if sg_num <= 74:
        return 2
    if sg_num <= 142:
        return 3
    if sg_num <= 167:
        return 4
    if sg_num <= 194:
        return 5
    return 6


def build_crystallographic_tables():
    """Build exact International Tables mappings for 0-indexed space groups 0..229."""
    sg_to_hall = {}
    for hall_num in range(1, 531):
        sg_type = spglib.get_spacegroup_type(hall_num)
        if sg_type.number not in sg_to_hall:
            sg_to_hall[sg_type.number] = (hall_num, sg_type)
    assert len(sg_to_hall) == 230

    hkl_grid = np.mgrid[-4:5, -4:5, -4:5].reshape(3, -1).T
    hkl_grid = hkl_grid[np.any(hkl_grid != 0, axis=1)]

    sg_to_cs = np.zeros(230, dtype=np.int64)
    sg_to_centering = np.zeros(230, dtype=np.int64)
    sg_to_laue = np.zeros(230, dtype=np.int64)
    sg_to_ext = np.zeros(230, dtype=np.int64)
    laue_to_id = {name: idx for idx, name in enumerate(LAUE_CLASSES)}

    ext_key_to_id = {}
    for sg_1idx in range(1, 231):
        idx0 = sg_1idx - 1
        hall_num, sg_type = sg_to_hall[sg_1idx]
        cs_id = sg_to_crystal_system_1idx(sg_1idx)
        cent_id = CENTERING_TO_ID[sg_type.international_short[0]]
        laue_id = laue_to_id[LAUE_MAP[sg_type.pointgroup_international]]

        sym = spglib.get_symmetry_from_database(hall_num)
        absent = np.zeros(len(hkl_grid), dtype=bool)
        for rot, trans in zip(sym["rotations"], sym["translations"]):
            same = np.all((hkl_grid @ rot) == hkl_grid, axis=1)
            phase = hkl_grid @ trans
            non_int = np.abs(phase - np.round(phase)) > 1e-4
            absent |= same & non_int

        ext_key = (cs_id, absent.tobytes())
        if ext_key not in ext_key_to_id:
            ext_key_to_id[ext_key] = len(ext_key_to_id)

        sg_to_cs[idx0] = cs_id
        sg_to_centering[idx0] = cent_id
        sg_to_laue[idx0] = laue_id
        sg_to_ext[idx0] = ext_key_to_id[ext_key]

    num_ext = len(ext_key_to_id)

    # Build crystallographic proximity distance matrix (230, 230):
    # 0: exact SG, 1: same powder extinction group, 2: same Laue + centering,
    # 3: same crystal system, 4: different crystal system
    dist_mat = np.full((230, 230), 4.0, dtype=np.float32)
    for i in range(230):
        for j in range(230):
            if i == j:
                dist_mat[i, j] = 0.0
            elif sg_to_ext[i] == sg_to_ext[j]:
                dist_mat[i, j] = 1.0
            elif sg_to_laue[i] == sg_to_laue[j] and sg_to_centering[i] == sg_to_centering[j]:
                dist_mat[i, j] = 2.0
            elif sg_to_cs[i] == sg_to_cs[j]:
                dist_mat[i, j] = 3.0

    return {
        "sg_to_cs": sg_to_cs,
        "sg_to_centering": sg_to_centering,
        "sg_to_laue": sg_to_laue,
        "sg_to_ext": sg_to_ext,
        "num_cs": 7,
        "num_centering": 5,
        "num_laue": len(LAUE_CLASSES),
        "num_ext": num_ext,
        "dist_mat": dist_mat,
    }


_CACHED_TABLES = None


def get_crystallographic_tables():
    global _CACHED_TABLES
    if _CACHED_TABLES is None:
        _CACHED_TABLES = build_crystallographic_tables()
    return _CACHED_TABLES
