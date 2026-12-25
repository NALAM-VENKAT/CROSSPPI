import pandas as pd
import torch
import esm
import numpy as np
import os
import logging
import re

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load the ESM-2 model
model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
logger.info(f"Loaded ESM-2 model on device: {device}")

def generate_contact_map(sequence, complex_id, threshold=0.5, max_length=400):
    """Generate a contact map for a protein sequence using ESM-2 and apply a threshold."""
    # Truncate sequence to max_length (matching Protein_dataset)
    original_length = len(sequence)
    sequence = sequence[:max_length] if len(sequence) > max_length else sequence
    if len(sequence) != original_length:
        logger.warning(f"Truncated sequence for Complex ID {complex_id} from {original_length} to {len(sequence)} residues")

    # Validate sequence
    if not isinstance(sequence, str) or not sequence:
        logger.error(f"Invalid sequence for Complex ID {complex_id}")
        raise ValueError(f"Invalid sequence for Complex ID {complex_id}")

    # Tokenize the sequence
    batch_converter = alphabet.get_batch_converter()
    data = [("", sequence)]  # ESM expects a tuple with (name, sequence)
    try:
        _, _, tokens = batch_converter(data)
    except Exception as e:
        logger.error(f"Error tokenizing sequence for Complex ID {complex_id}: {e}")
        raise

    tokens = tokens.to(device)

    # Generate contact map
    with torch.no_grad():
        try:
            results = model(tokens, repr_layers=[12], return_contacts=True)
            contact_map = results["contacts"][0].cpu().numpy()  # Shape: [len(sequence), len(sequence)]
            del results
            del tokens
            torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"Error generating contact map for Complex ID {complex_id}: {e}")
            raise

    # Validate contact map dimensions
    if contact_map.shape != (len(sequence), len(sequence)):
        logger.error(f"Contact map shape {contact_map.shape} does not match sequence length {len(sequence)} for Complex ID {complex_id}")
        raise ValueError(f"Contact map shape mismatch for Complex ID {complex_id}")

    # Apply threshold to binarize the contact map
    binary_contact_map = (contact_map > threshold).astype(np.int8)
    binary_contact_map = np.maximum(binary_contact_map, binary_contact_map.T)
    np.fill_diagonal(binary_contact_map, 0)
    logger.info(f"Generated contact map for Complex ID {complex_id}, shape: {binary_contact_map.shape}, max index: {np.argwhere(binary_contact_map == 1).max() if np.argwhere(binary_contact_map == 1).size > 0 else 'No edges'}")
    return binary_contact_map

def sanitize_filename(name):
    return re.sub(r'[<>:"/\\\\|?*]', '_', str(name))

def save_contact_map(contact_map, complex_id, output_dir="data/contact_maps_receptor"):
    try:
        os.makedirs(output_dir, exist_ok=True)

        safe_complex_id = sanitize_filename(complex_id)

        file_path = os.path.join(output_dir, f"{safe_complex_id}.txt")

        np.savetxt(file_path, contact_map, fmt='%u')

        print(f"Saved contact map: {file_path}")

    except Exception as e:
        print(f"Error saving contact map for Complex ID {complex_id}: {e}")
        raise

CHAINS = {
    # --chain value: (spreadsheet column, output folder read by data/protein_dataset.py)
    "ligands": ("Ligand Chains", "data/contact_maps_ligands"),
    "receptor": ("Receptor Chains", "data/contact_maps_receptor"),
}


def process_dataframe(df, sequence_col="Ligand Chains", id_col="Complex ID", threshold=0.4
                      , max_length=400, output_dir="data/contact_maps_receptor"):
    """Iterate through DataFrame and generate contact maps for each sequence, displaying rows left."""
    total_rows = len(df)
    skipped_entries = []

    for index, row in df.iterrows():
        rows_left = total_rows - (index + 1)
        complex_id = row[id_col]
        logger.info(f"Processing row {index + 1}/{total_rows} (Complex ID: {complex_id}), {rows_left} rows left")

        sequence = row[sequence_col]

        # Validate sequence
        if not isinstance(sequence, str) or not sequence:
            logger.warning(f"Skipping invalid sequence for Complex ID {complex_id}")
            skipped_entries.append(complex_id)
            continue

        # Generate and save contact map
        try:
            contact_map = generate_contact_map(sequence, complex_id, threshold, max_length)
            save_contact_map(contact_map, complex_id, output_dir)
        except Exception as e:
            logger.warning(f"Skipping Complex ID {complex_id} due to error: {e}")
            skipped_entries.append(complex_id)
            continue

    if skipped_entries:
        logger.info(f"Skipped {len(skipped_entries)} entries: {skipped_entries}")
    else:
        logger.info("All entries processed successfully")

# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate ESM-2 contact maps for the PPB-Affinity dataset.")
    parser.add_argument("--chain", choices=["ligands", "receptor", "both"], default="both",
                        help="which chains to process (default: both, as training needs both)")
    args = parser.parse_args()

    # Load DataFrame from Excel file
    excel_file = "data/PPB-Affinity-Modified(pkd).xlsx"  # Match path from Protein_dataset
    try:
        df = pd.read_excel(excel_file)
    except FileNotFoundError:
        logger.error(f"Excel file '{excel_file}' not found")
        exit(1)
    except Exception as e:
        logger.error(f"Error reading Excel file: {e}")
        exit(1)

    # Verify required columns
    required_columns = ["Complex ID", "Ligand Chains", "Receptor Chains"]
    if not all(col in df.columns for col in required_columns):
        logger.error(f"Excel file must contain columns: {required_columns}")
        exit(1)

    # Process the DataFrame, once per requested chain
    chains = list(CHAINS) if args.chain == "both" else [args.chain]
    for chain in chains:
        column, output_dir = CHAINS[chain]
        logger.info(f"Generating {chain} contact maps into {output_dir}")
        process_dataframe(df, sequence_col=column, id_col="Complex ID", threshold=0.4,
                          max_length=400, output_dir=output_dir)