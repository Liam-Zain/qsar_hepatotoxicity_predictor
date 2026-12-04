from pydantic import BaseModel
from typing import List, Optional

# Define the request schema for a single SMILES string
class SMILESRequest(BaseModel):
    smiles: str

# Define the request schema for a list of SMILES strings
class BatchSMILESRequest(BaseModel):
    smiles_list: List[str]

# Define the response schema for a single prediction result
class PredictionResponse(BaseModel):
    smiles: str
    prediction: Optional[int]
    probability: Optional[float]
    is_hepatotoxic: Optional[bool]
    likelihood: Optional[str]