from define_entity_groups import extract_commodities
from transformers import AutoTokenizer, AutoModel
from get_embeddings import get_sequence_embedding
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import torch


def get_embedding(modelname, text):

    # Load pre-trained tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname)
    model.eval()

    print("Computing embeddings...")

    inputs = tokenizer(text, return_tensors='pt', return_attention_mask=True)

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state.squeeze(0)  # Shape: [seq_len, hidden_size]
    # attention_mask = inputs['attention_mask'].squeeze(0)  # Shape: [seq_len]

    # Exclude special tokens ([CLS], [SEP]) by checking attention mask and tokenizer
    input_ids = inputs['input_ids'].squeeze(0)
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    valid_embeddings = []
    for i, token in enumerate(tokens):
        print(token)
        if token not in ['[CLS]', '[SEP]', '</s>', '<s>']:
            valid_embeddings.append(last_hidden_state[i])

    if not valid_embeddings:
        raise ValueError("No valid tokens found for embedding.")

    sequence_embedding = torch.stack(valid_embeddings).mean(dim=0)

    return sequence_embedding






def get_matrix(modelname, error_words):

    all_embeddings = []
    for w in error_words:
        all_embeddings.append(get_embedding(modelname, w))

    matrix = cosine_similarity(all_embeddings)

    df_matrix = pd.DataFrame(matrix, index=error_words, columns=error_words)

    # Save to CSV
    if '/' in modelname:
        df_matrix.to_csv("matrices/matrix_"+modelname.split('/')[1]+".csv", encoding="utf-8")
    else:
        df_matrix.to_csv("matrices/matrix_" + modelname + ".csv", encoding="utf-8")
    print("Saved similarity matrix")


error_words = ['olie', 'olij', 'oliphanten', 'eliphanten', 'contanten', 'comptanten', 'pistoolen', 'oologsmunitie']
#get_matrix('GroNLP/bert-base-dutch-cased', error_words)
#get_matrix('pdelobelle/robbert-v2-dutch-base', error_words)
get_matrix('globertisev02', error_words)

def matrix_to_latex_table(csv_data_path):
    """
    Convert a similarity matrix to a color-coded LaTeX table.
    Higher values are greener, lower values are redder.

    Parameters:
    csv_data (str): CSV string with the matrix data
    output_file (str): Name of output LaTeX file
    """

    # Parse the CSV data
    from io import StringIO
    df = pd.read_csv(csv_data_path, index_col=0)

    # Get all values for color scaling (excluding diagonal 1.0s for better color range)
    all_values = []
    for i in range(len(df)):
        for j in range(len(df.columns)):
            if i != j:  # Exclude diagonal
                all_values.append(df.iloc[i, j])

    min_val = min(all_values)
    max_val = max(all_values)

    print(f"Value range (excluding diagonal): {min_val:.4f} to {max_val:.4f}")

    def value_to_color(val, is_diagonal=False):
        """Convert value to RGB color (red for low, green for high)"""
        if is_diagonal:
            # Make diagonal cells white or very light
            return "0.95,0.95,0.95"

        # Normalize to [0, 1]
        if max_val == min_val:
            normalized = 0.5
        else:
            normalized = (val - min_val) / (max_val - min_val)

        # Red to green gradient
        r = 1 - 0.8 * normalized
        g = 0.6 + 0.4 * normalized  # Start from yellow-ish, go to full green
        b = 1 - 0.8 * normalized

        return f"{r:.2f},{g:.2f},{b:.2f}"

    # Start building LaTeX table
    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\small")  # Make font smaller to fit

    # Create column specification
    n_cols = len(df.columns)
    col_spec = "l" + "c" * n_cols
    latex.append(f"\\begin{{tabular}}{{{col_spec}}}")
    latex.append("\\toprule")

    # Header row
    header = " & " + " & ".join([f"\\rotatebox{{45}}{{{col}}}" for col in df.columns]) + " \\\\"
    latex.append(header)
    latex.append("\\midrule")

    # Data rows
    for i, row_name in enumerate(df.index):
        row = [row_name]
        for j, col_name in enumerate(df.columns):
            val = df.iloc[i, j]
            is_diag = (i == j)
            color = value_to_color(val, is_diag)

            # Format value
            cell = f"\\cellcolor[rgb]{{{color}}}{val:.2f}"
            row.append(cell)

        latex.append(" & ".join(row) + " \\\\")

    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\caption{Cosine similarity matrix. Higher values (greener) indicate higher similarity.}")
    latex.append("\\label{tab:similarity_matrix}")
    latex.append("\\end{table}")

    # Join all lines
    latex_code = "\n".join(latex)

    return latex_code

#latex_code = matrix_to_latex_table('matrices/matrix_bert-base-dutch-cased.csv')
#print(latex_code)

#print()

#latex_code = matrix_to_latex_table('matrices/matrix_robbert-v2-dutch-base.csv')
#print(latex_code)

latex_code = matrix_to_latex_table('matrices/matrix_globertisev02.csv')
print(latex_code)