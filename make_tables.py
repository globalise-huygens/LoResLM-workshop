from analysis import *

def compare_results_in_dict(modelnames, layertype='last', category_type='srl'):
    """
    Create a dictionary of results to be put into a table
    """
    # Compute SNR-normalized similarities

    set_all_seeds(42)

    dict = {}
    for model in modelnames:
        dict[model] = {}
        if layertype == 'last':
            random_embeddings = get_random_embeddings(model, layertype)
        if layertype == '2-4':
            random_embeddings = get_random_embeddings(model, layertype)
        if layertype == 'all':
            random_embeddings = get_random_embeddings(model, layertype)
        if category_type == 'srl':
            for category in SRL_EXTRACTORS.keys():
                dict[model][category] = {}
                category_embeddings = get_category_embeddings(model, category, layertype)
                results = compute_snr_similarities(category_embeddings, random_embeddings)
                #dict[model][category]['random_sim'] == results['random_sims_raw']
                dict[model][category]['SNR'] = results['category_mean_snr']
                dict[model][category]['n'] = len(results['category_sims_raw'])
        if category_type =='ent':
            for category in ENT_EXTRACTORS.keys():
                dict[model][category] = {}
                category_embeddings = get_category_embeddings(model, category, layertype)
                results = compute_snr_similarities(category_embeddings, random_embeddings)
                #dict[model][category]['random_sim'] == results['random_sims_raw']
                dict[model][category]['SNR'] = results['category_mean_snr']
                dict[model][category]['n'] = len(results['category_sims_raw'])

    return(dict)


def dict_to_latex_table(data, output_file='table.tex'):
    """
    Convert dictionary to LaTeX table with color-coded SNR values.
    More positive SNR values are colored more intensely.

    Parameters:
    data (dict): Nested dictionary with model names and entity types
    output_file (str): Name of output LaTeX file (default: 'table.tex')
    """

    # Extract all SNR values to determine color scale
    all_snr = []
    for model in data.values():
        for entity in model.values():
            all_snr.append(float(entity['SNR']))

    min_snr = min(all_snr)
    max_snr = max(all_snr)

    print(f"SNR range: {min_snr:.3f} to {max_snr:.3f}")

    # Get entity types (columns) from first model
    entity_types = list(next(iter(data.values())).keys())

    # Function to convert SNR to color intensity
    def snr_to_color(snr):
        """Convert SNR value to RGB color (red for negative, green for positive)"""
        if snr < 0:
            # Red gradient for negative values
            # Normalize to range [min_snr, 0]
            if min_snr < 0:
                intensity = abs(snr) / abs(min_snr)
            else:
                intensity = 0
            r = 1
            g = 1 - 0.8 * intensity
            b = 1 - 0.8 * intensity
        else:
            # Green gradient for positive values
            # Normalize to range [0, max_snr]
            if max_snr > 0:
                intensity = snr / max_snr
            else:
                intensity = 0
            r = 1 - 0.8 * intensity
            g = 1
            b = 1 - 0.8 * intensity

        return f"{r:.2f},{g:.2f},{b:.2f}"

    # Start building LaTeX table
    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\begin{tabular}{l" + "c" * len(entity_types) + "}")
    latex.append("\\toprule")

    # Header row
    header = "Model & " + " & ".join(entity_types) + " \\\\"
    latex.append(header)
    latex.append("\\midrule")

    # Data rows
    for model_name, entities in data.items():
        row = [model_name.replace('_', '\\_')]  # Escape underscores

        for entity_type in entity_types:
            snr = float(entities[entity_type]['SNR'])
            n = entities[entity_type]['n']
            color = snr_to_color(snr)

            # Create colored cell with SNR value
            cell = f"\\cellcolor[rgb]{{{color}}}{snr:.2f}"
            row.append(cell)

        latex.append(" & ".join(row) + " \\\\")

    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\caption{SNR values by model and entity type. " +
                 "Color intensity indicates higher SNR values.}")
    latex.append("\\label{tab:snr_results}")
    latex.append("\\end{table}")

    # Join all lines
    latex_code = "\n".join(latex)

    # Write to file
    with open(output_file, 'w') as f:
        f.write(latex_code)

    print(f"\nLaTeX table saved to {output_file}")
    print("\nNote: Add these packages to your LaTeX preamble:")
    print("\\usepackage{booktabs}")
    print("\\usepackage[table]{xcolor}")

    return latex_code


def recolor_latex_table(latex_table):
    """
    Recolor a LaTeX table so all cells use the same color scale
    based on the global min/max values.
    """

    # Extract all SNR values and their positions
    pattern = r'\\cellcolor\[rgb\]\{[\d.]+,[\d.]+,[\d.]+\}(-?\d+\.\d+)'
    matches = re.findall(pattern, latex_table)

    # Convert to floats
    values = [float(m) for m in matches]

    if not values:
        print("No values found in table")
        return latex_table

    min_val = min(values)
    max_val = max(values)

    print(f"Global SNR range: {min_val:.2f} to {max_val:.2f}")
    print(f"Found {len(values)} values")

    def snr_to_color(snr):
        """Convert SNR value to RGB color (red for negative, green for positive)"""
        if snr < 0:
            # Red gradient for negative values
            if min_val < 0:
                intensity = abs(snr) / abs(min_val)
            else:
                intensity = 0
            r = 1
            g = 1 - 0.8 * intensity
            b = 1 - 0.8 * intensity
        else:
            # Green gradient for positive values
            if max_val > 0:
                intensity = snr / max_val
            else:
                intensity = 0
            r = 1 - 0.8 * intensity
            g = 1
            b = 1 - 0.8 * intensity

        return f"{r:.2f},{g:.2f},{b:.2f}"

    # Replace each cellcolor with the new color based on global scale
    def replace_color(match):
        snr_value = float(match.group(1))
        new_color = snr_to_color(snr_value)
        return f"\\cellcolor[rgb]{{{new_color}}}{snr_value:.2f}"

    new_table = re.sub(
        r'\\cellcolor\[rgb\]\{[\d.]+,[\d.]+,[\d.]+\}(-?\d+\.\d+)',
        replace_color,
        latex_table
    )

    return new_table


# Example usagee

#modelnames = ['globalise/SFT-globertise', 'globalise/SFT-XLM-R', 'globalise/SFT-mBERT']
#results_srl_all_layers = compare_results_in_dict(modelnames, layertype='all', category_type='srl')
#latex_tab_last_base = dict_to_latex_table(results_srls_last_layer_base)



