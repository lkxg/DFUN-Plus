import argparse
import glob
import gzip
import json
import os
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import ase.db
import numpy as np
from ase import Atoms
from tqdm import tqdm


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S3_BUCKET_URL = "https://materialsproject-build.s3.amazonaws.com"
S3_PREFIX = "collections/2025-09-25/summary/"


def download_mp_summary_shards(download_dir):
    os.makedirs(download_dir, exist_ok=True)
    list_url = f"{S3_BUCKET_URL}/?list-type=2&prefix={S3_PREFIX}"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    root = ET.fromstring(urllib.request.urlopen(list_url).read())
    keys = [
        item.find("s3:Key", ns).text
        for item in root.findall("s3:Contents", ns)
        if item.find("s3:Key", ns).text.endswith(".jsonl.gz")
    ]

    def download_one(key):
        target = os.path.join(download_dir, os.path.basename(key))
        if not os.path.exists(target):
            urllib.request.urlretrieve(f"{S3_BUCKET_URL}/{key}", target)
        return target

    with ThreadPoolExecutor(max_workers=8) as executor:
        paths = list(tqdm(executor.map(download_one, keys), total=len(keys), desc="Downloading MP shards"))
    return sorted(paths)


def structure_dict_to_atoms(struct_dict):
    lattice_matrix = struct_dict["lattice"]["matrix"]
    symbols = []
    frac_coords = []
    for site in struct_dict["sites"]:
        species = site["species"]
        if len(species) != 1:
            return None
        symbols.append(species[0]["element"])
        frac_coords.append(site["abc"])
    return Atoms(symbols=symbols, scaled_positions=frac_coords, cell=lattice_matrix, pbc=True)


def build_mp_db(mpids_path, shard_dir, output_db_path, tmp_db_path=None):
    mpids_array = np.load(mpids_path, allow_pickle=True)
    mpids_order = mpids_array.tolist()
    mpids_set = set(mpids_order)

    shard_paths = sorted(glob.glob(os.path.join(shard_dir, "*.jsonl.gz")))
    if not shard_paths:
        shard_paths = download_mp_summary_shards(shard_dir)

    records = {}
    skipped_disordered = 0
    for shard_path in tqdm(shard_paths, desc="Parsing MP shards"):
        with gzip.open(shard_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                doc = json.loads(line)
                mpid = doc.get("material_id")
                if mpid not in mpids_set:
                    continue
                struct_dict = doc.get("structure")
                if not struct_dict:
                    continue
                atoms = structure_dict_to_atoms(struct_dict)
                if atoms is None:
                    skipped_disordered += 1
                    continue
                records[mpid] = atoms

    write_path = tmp_db_path or output_db_path
    os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
    if os.path.exists(write_path):
        os.remove(write_path)

    written = 0
    with ase.db.connect(write_path) as database:
        for mpid in tqdm(mpids_order, desc="Writing ASE MP.db"):
            atoms = records.get(mpid)
            if atoms is None:
                continue
            database.write(atoms, mpid=f"{mpid}.cif")
            written += 1

    if tmp_db_path and os.path.abspath(tmp_db_path) != os.path.abspath(output_db_path):
        os.makedirs(os.path.dirname(os.path.abspath(output_db_path)), exist_ok=True)
        shutil.copy2(tmp_db_path, output_db_path)

    print(f"Total target mpids: {len(mpids_order)}")
    print(f"Written to {output_db_path}: {written} (skipped disordered: {skipped_disordered})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ASE MP.db from Materials Project S3 summary snapshots.")
    parser.add_argument("--mpids", default=os.path.join(REPO_ROOT, "mpids.npy"))
    parser.add_argument("--shard-dir", default="/tmp/mp_summary")
    parser.add_argument("--output-db", default=os.path.join(REPO_ROOT, "data", "MP.db"))
    parser.add_argument("--tmp-db", default="/tmp/MP.db")
    args = parser.parse_args()
    build_mp_db(args.mpids, args.shard_dir, args.output_db, args.tmp_db)
