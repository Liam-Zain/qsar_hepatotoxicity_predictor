import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# Define a function to generate Morgan fingerprints from a list of SMILES strings
def get_morgan_fingerprint(smiles_input, radius: int = 2, n_bits: int = 2048):
    if isinstance(smiles_input, str):
        smiles_list = [smiles_input]
    else:
        smiles_list = list(smiles_input)
    
    fingerprints = []

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        
        if mol:
            fp = generator.GetCountFingerprintAsNumPy(mol)
            fingerprints.append(fp)

        else:
            fingerprints.append(np.zeros(n_bits))
    
    return np.array(fingerprints)