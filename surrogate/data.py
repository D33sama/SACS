# SPDX-License-Identifier: AGPL-3.0-or-later
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys

RDLogger.DisableLog("rdApp.warning")


def read_cache(path):
    with np.load(path, allow_pickle=False) as payload:
        required = {"ids", "smiles", "text", "mu", "logvar"}
        missing = required.difference(payload.files)
        if missing:
            raise ValueError("Missing cache fields: " + str(sorted(missing)))
        return {key: payload[key].copy() for key in required}


def aligned_raw(train_cache, dual_npz, shifts_csv):
    with open(shifts_csv, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["chebi_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate molecule ID in raw/LN alignment CSV")
    positions = {value: index for index, value in enumerate(ids)}
    try:
        indices = np.asarray([positions[str(value)] for value in train_cache["ids"]], dtype=np.int64)
    except KeyError as error:
        raise ValueError("Training cache and dual-latent cache have different IDs") from error
    with np.load(dual_npz, allow_pickle=False) as payload:
        raw_mu = payload["mu_no_ln"][indices].astype(np.float32)
        raw_logvar = payload["logvar_no_ln"][indices].astype(np.float32)
        ln_mu = payload["mu_ln"][indices]
    largest_error = float(np.max(np.abs(ln_mu - train_cache["mu"])))
    if largest_error > 1e-4:
        raise ValueError("Dual-latent alignment failed: max LN error=" + str(largest_error))
    return raw_mu, raw_logvar, largest_error


def smiles_digest(smiles):
    digest = hashlib.sha256()
    for value in smiles:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def fingerprints(smiles, output_path):
    """Cache exact training-label MACCS and Morgan radius-3 bit vectors."""
    output_path = Path(output_path)
    expected = smiles_digest(smiles)
    if output_path.is_file():
        with np.load(output_path, allow_pickle=False) as cached:
            if str(cached["smiles_sha256"]) != expected:
                raise ValueError("Fingerprint cache does not match molecule list")
            return cached["maccs"].copy(), cached["morgan"].copy()
    mac = np.empty((len(smiles), 167), dtype=np.uint8)
    morgan = np.empty((len(smiles), 2048), dtype=np.uint8)
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(str(value))
        if molecule is None:
            raise ValueError("Invalid source molecule at index " + str(index))
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), mac[index])
        fp = AllChem.GetMorganFingerprintAsBitVect(molecule, 3, nBits=2048)
        DataStructs.ConvertToNumpyArray(fp, morgan[index])
        if (index + 1) % 5000 == 0:
            print("Fingerprints", index + 1, "/", len(smiles), flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, maccs=mac, morgan=morgan,
                        smiles_sha256=np.asarray(expected))
    return mac, morgan


def text_neighbors(text, count=32, device="cuda:0", chunk=512):
    """Nearest training texts; diagonal excluded to avoid trivial self pairs."""
    matrix = torch.as_tensor(text, dtype=torch.float32, device=device)
    matrix = torch.nn.functional.normalize(matrix, dim=-1)
    result = np.empty((len(matrix), count), dtype=np.int64)
    for start in range(0, len(matrix), chunk):
        stop = min(start + chunk, len(matrix))
        similarity = matrix[start:stop] @ matrix.T
        rows = torch.arange(stop - start, device=device)
        cols = torch.arange(start, stop, device=device)
        similarity[rows, cols] = -2.0
        result[start:stop] = torch.topk(similarity, count, dim=1).indices.cpu().numpy()
    return result
