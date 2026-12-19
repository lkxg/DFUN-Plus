import argparse
import multiprocessing as mp
import os
import pickle
import shutil
import numpy as np
import spglib
from ase.db import connect
from tqdm import tqdm


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DB_PATH = os.path.join(REPO_ROOT, 'data', 'MP.db')
DEST_DB_PATH = os.path.join(REPO_ROOT, 'data', 'MP_selected.db')
CACHE_PATH = os.path.join(REPO_ROOT, 'api_results_cache.pkl')

SYMPREC = 1e-5

_WORKER_CACHE = None
_WORKER_SYMPREC = SYMPREC


def _init_worker(cache_data, symprec):
    global _WORKER_CACHE, _WORKER_SYMPREC
    _WORKER_CACHE = cache_data
    _WORKER_SYMPREC = symprec


def _check_entry(item):
    row_id, mpid_raw, cell, scaled_positions, numbers = item
    try:
        if not mpid_raw:
            return (row_id, 'error')
        mpid = mpid_raw[:-4] if mpid_raw.endswith('.cif') else mpid_raw
        entry = _WORKER_CACHE.get(mpid)
        if entry is None:
            return (row_id, 'missing')
        sg_number = int(entry['number'])
        dataset = spglib.get_symmetry_dataset((cell, scaled_positions, numbers), symprec=_WORKER_SYMPREC)
        if dataset is None:
            return (row_id, 'error')
        found_spg = int(dataset.number if hasattr(dataset, 'number') else dataset['number'])
        if sg_number != found_spg:
            return (row_id, 'discrepancy')
        return (row_id, 'keep')
    except Exception:
        return (row_id, 'error')


def filter_database(source_path, dest_path, symprec, cache_path=CACHE_PATH, tmp_dest_path=None, num_workers=None):
    if not os.path.exists(source_path):
        print(f"can not find '{source_path}' ")
        return

    write_path = tmp_dest_path or dest_path
    os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
    if os.path.exists(write_path):
        print(f"overlap '{write_path}'")
        os.remove(write_path)

    with open(cache_path, 'rb') as file:
        data = pickle.load(file)

    source_db = connect(source_path)
    total_rows = len(source_db)
    items = []
    for row in tqdm(source_db.select(), total=total_rows, desc="Reading source DB"):
        atoms = row.toatoms()
        items.append((
            row.id,
            row.key_value_pairs.get('mpid'),
            atoms.cell.array,
            atoms.get_scaled_positions(),
            atoms.get_atomic_numbers(),
        ))

    workers = num_workers or min(os.cpu_count() or 1, 32)
    keep_ids = set()
    rejected_discrepancy = 0
    rejected_missing = 0
    rejected_spglib_error = 0

    with mp.Pool(workers, initializer=_init_worker, initargs=(data, symprec)) as pool:
        for row_id, status in tqdm(pool.imap_unordered(_check_entry, items, chunksize=200), total=len(items), desc="Checking symmetry"):
            if status == 'keep':
                keep_ids.add(row_id)
            elif status == 'discrepancy':
                rejected_discrepancy += 1
            elif status == 'missing':
                rejected_missing += 1
            else:
                rejected_spglib_error += 1

    kept_count = 0
    with connect(write_path) as dest_db:
        for row in tqdm(source_db.select(), total=total_rows, desc="Writing MP_selected.db"):
            if row.id in keep_ids:
                dest_db.write(row.toatoms(), key_value_pairs=row.key_value_pairs, data=row.get('data'))
                kept_count += 1

    if tmp_dest_path and os.path.abspath(tmp_dest_path) != os.path.abspath(dest_path):
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        shutil.copy2(tmp_dest_path, dest_path)

    print("-" * 30)
    print(f"total: {total_rows}")
    print(f"success: {kept_count}")
    print(f"rejected_discrepancy: {rejected_discrepancy}, rejected_missing: {rejected_missing}, rejected_error: {rejected_spglib_error}")
    print("-" * 30)
    print(f"file_path: '{dest_path}'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Filter MP.db by symmetry agreement with api_results_cache.pkl.")
    parser.add_argument('--source', default=SOURCE_DB_PATH)
    parser.add_argument('--dest', default=DEST_DB_PATH)
    parser.add_argument('--cache', default=CACHE_PATH)
    parser.add_argument('--tmp-dest', default='/tmp/MP_selected.db')
    parser.add_argument('--symprec', type=float, default=SYMPREC)
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 32))
    args = parser.parse_args()
    filter_database(args.source, args.dest, args.symprec, args.cache, args.tmp_dest, args.workers)
