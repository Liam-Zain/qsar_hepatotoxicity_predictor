import streamlit as st
import re
import requests
import urllib.parse
from rdkit import Chem
from rdkit.Chem import Draw
import io

# Set up Streamlit configuration
st.set_page_config(page_title="Hepatotoxicity Predictor", layout="wide")

# Define a function to fetch PubChem information for a given SMILES string
def fetch_pubchem(smiles: str):
    # Encode the SMILES string to URL-safe format
    encoded_smiles = urllib.parse.quote(smiles)
    # Calls a dictionary to hold data retrieved from the PubChem API call
    data = {
        "name": "Unknown",
        "common_name": "Unknown",
        "formula": "Unknown",
        "signal": "Unknown",
        "hazards": [],
        "url": f"https://pubchem.ncbi.nlm.nih.gov/compound/smiles/{encoded_smiles}",
        "error": None
    }

    # Make a request to the PubChem API to fetch information about the compound
    try:
        cid_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{encoded_smiles}/cids/JSON"
        cid_resp = requests.get(cid_url, timeout=5)
        if cid_resp.status_code != 200:
            data["error"] = f"Failed to get CID (Status {cid_resp.status_code})"
            return data
        
        cid = cid_resp.json()["IdentifierList"]["CID"][0]
        data["url"] = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"

        # Collects information on the IUPAC Name and Molecular Formula
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/IUPACName,MolecularFormula/JSON"
        prop_resp = requests.get(prop_url, timeout=5)
        if prop_resp.status_code == 200:
            props = prop_resp.json()["PropertyTable"]["Properties"][0]
            data["name"] = props.get("IUPACName", "Unknown")
            data["formula"] = props.get("MolecularFormula", "Unknown")

        # Collects information on the Synonyms
        syn_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
        syn_resp = requests.get(syn_url, timeout=5)
        if syn_resp.status_code == 200:
            syn_data = syn_resp.json()
            info_list = syn_data.get("InformationList", {}).get("Information", [])
            if info_list:
                synonyms = info_list[0].get("Synonym", [])
                if synonyms:
                    data["common_name"] = synonyms[0]

        view_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        view_resp = requests.get(view_url, timeout=5)
        if view_resp.status_code == 200:
            view_data = view_resp.json()

            # Recusrsively extracts the GHS Hazards Information
            def extract_ghs(sections):
                signal = "Unknown"
                hazards = []
                if not sections: return signal, hazards

                for sec in sections:
                    heading = sec.get("TOCHeadings", "")

                    if "signal" in heading.lower():
                        for info in sec.get("Information", []):
                            val = info.get("Value", {})
                            strings = val.get("StringWithMarkup", [])
                            if not strings and "String" in val:
                                strings = [{"String": val["String"]}]
                            for s in strings:
                                if "String" in s:
                                    signal = s["String"]

                    elif "hazard" in heading.lower() and "statement" in heading.lower():
                        for info in sec.get("Information", []):
                            val = info.get("Value", {})
                            strings = val.get("StringWithMarkup", [])
                            if not strings and "String" in val:
                                strings = [{"String": val["String"]}]
                            for s in strings:
                                if "String" in s:
                                    text = s["String"]
                                    for part in text.replace('\r', '').split('\n'):
                                        part = part.strip()
                                        if part:
                                            hazards.append(part)

                    sub_signal, sub_hazards = extract_ghs(sec.get("Section", []))
                    if sub_signal != "Unknown":
                        signal = sub_signal
                    hazards.extend(sub_hazards)

                return signal, hazards

            record = view_data.get("Record", {})
            data["signal"], data["hazards"] = extract_ghs(record.get("Section", []))

            if not data["hazards"]:
                        def find_h_codes(obj):
                            codes = []
                            if isinstance(obj, dict):
                                for k, v in obj.items():
                                    if k == "String" and isinstance(v, str):
                                        matches = re.findall(r'\bH\d{3}\b[^H]*', v)
                                        codes.extend([m.strip() for m in matches])
                                    else:
                                        codes.extend(find_h_codes(v))
                            
                            elif isinstance(obj, list):
                                for item in obj:
                                        codes.extend(find_h_codes(item))
                            return codes

                        data["hazards"] = list(set(find_h_codes(view_data)))

    except requests.exceptions.RequestException as e:
        data["error"] = f"Network Error: {e}"
    except Exception as e:
        data["error"] = f"Unexpected Error: {e}"
    
    return data

# Generates a 2D image of the requested molecule from SMILES
def generate_mol_image(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        img = Draw.MolToImage(mol, size=(350, 350))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    return None

# Main page and prediction interface
st.title("Liver Tox Caller", text_alignment="center")
st.markdown("Welcome to the Liver Tox Caller! This app helps you understand whether a given compound is hepatotoxic (potentially harmful to the liver) or not based on its molecular structure and chemical properties.")

# SMILES input field
smiles_input = st.text_input("Enter a SMILES string:", placeholder="e.g., C1=CC=C1")

# Prediction button
if st.button("Analyze Molecule"):
    if not smiles_input:
        st.warning("Please enter a SMILES string.")
    else:
        if Chem.MolFromSmiles(smiles_input) is None:
            st.error("Invalid SMILES string. RDKit could not parse the molecule.")
        else:
            with st.spinner("Analyzing and fetching molecule data..."):
                try:
                    api_resp = requests.post("http://localhost:8000/predict/", json={"smiles": smiles_input}, timeout=10)
                    api_data = api_resp.json()
                except Exception as e:
                    st.error(f"Could not connect to the prediction API. Check the backend status. Error: {e}")
                    st.stop()

                pubchem_data = fetch_pubchem(smiles_input)
                mol_image = generate_mol_image(smiles_input)

            # Results Display
            col1, col2 = st.columns([1, 1.5])

            # Model Prediction and Molecule Image
            with col1:
                st.subheader("Hepatoxicity Prediction")
                if api_resp.status_code == 200:
                    prob = api_data.get("probability", 0)
                    verdict = api_data.get("likelihood", "Unknown")

                    st.metric("Probability of Hepatotoxicity:", f"{prob:.2f}%")
                    if api_data.get("is_hepatotoxic"):
                        st.error(f"**Verdict:** {verdict}")
                    else:
                        st.success(f"**Verdict:** {verdict}")
                else:
                    st.error(f"API Error: {api_data.get('detail', 'Unknown error')}")

                st.markdown("---------")

                st.subheader("2D Structure")
                if mol_image:
                    st.image(mol_image, caption="Generated using RDKit")
                else:
                    st.warning("Could not render molecular structure.")

            # PubChem Profile
            with col2:
                st.subheader("PubChem Profile")

                if pubchem_data.get("error"):
                    st.warning(f"PubChemAPI Issue: {pubchem_data['error']}")

                if pubchem_data.get("common_name") and pubchem_data["common_name"] != "Unknown":
                    st.markdown(f"### {pubchem_data['common_name']}")

                st.markdown(f"**IUPAC Name:** {pubchem_data['name']}")
                st.markdown(f"**Formula:** {pubchem_data['formula']}")

                st.markdown("---------")
                st.markdown("**GHS Hazard Labels:**")
                if pubchem_data["signal"] != "Unknown":
                    if pubchem_data["signal"] == "Danger":
                        st.error(f"**Signal Word:** {pubchem_data['signal']}")
                    else:
                        st.warning(f"**Signal Word:** {pubchem_data['signal']}")

                if pubchem_data["hazards"]:
                    for hazard in pubchem_data["hazards"]:
                        st.markdown(f"- {hazard}")
                else:
                    st.info("No specific GHS hazard statements found in PubChem.")

                st.markdown(f"[View full PubChem Record]({pubchem_data['url']})")