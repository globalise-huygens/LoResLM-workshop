from analysis import *


#results = {
#    'category_sims_raw': category_sims_raw,
#    'random_sims_raw': random_sims_raw,
#    'category_sims_snr': category_sims_snr,
#    'random_sims_snr': random_sims_snr,
#    'random_mean': random_mean,
#    'random_std': random_std,
#    'category_mean_raw': category_sims_raw.mean(),
#    'category_std_raw': category_sims_raw.std(),
#    'category_mean_snr': category_sims_snr.mean(),
#    'category_std_snr': category_sims_snr.std(),
#    'random_mean_snr': random_sims_snr.mean(),
#    'random_std_snr': random_sims_snr.std()
#}


def compare_results_in_dict(modelnames, layertype='last', category_type='srl'):
    """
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



modelnames = ['globertisev02', 'xlm-roberta-base']#, 'bert-base-multilingual-cased']#,
             #'pdelobelle/robbert-v2-dutch-base', 'emanjavacas/GysBERT', 'GroNLP/bert-base-dutch-cased']

#modelnames = ['globalise/SFT-globertise', 'globalise/SFT-XLM-R', 'globalise/SFT-mBERT']

#results_srls_top_layers = compare_results_in_dict(modelnames, layertype='last')
#results_srls_lower_layers = compare_results_in_dict(modelnames, layertype='2-4')

#results_srls_top_layers_finetuned = compare_results_in_dict(modelnames, layertype='last', category_type='srl')

#results_srls_lower_layers_finetuned = compare_results_in_dict(modelnames, layertype='2-4', category_type='srl')

#results_srls_last_layer_base = compare_results_in_dict(modelnames, layertype='last', category_type='srl')

#results_ent_lower_layers = compare_results_in_dict(modelnames, layertype='2-4', category_type='ent')
#results_ent_lower_layers = {'globertisev02': {'locations': {'SNR': np.float32(0.21170151), 'n': 79800}, 'ships': {'SNR': np.float32(0.2735713), 'n': 13861}, 'commodities': {'SNR': np.float32(-0.17869727), 'n': 94395}, 'dates': {'SNR': np.float32(1.5495764), 'n': 47586}}, 'xlm-roberta-base': {'locations': {'SNR': np.float32(-0.3919613), 'n': 79800}, 'ships': {'SNR': np.float32(-0.03722308), 'n': 13861}, 'commodities': {'SNR': np.float32(-0.33636945), 'n': 94395}, 'dates': {'SNR': np.float32(0.29803523), 'n': 47586}}, 'bert-base-multilingual-cased': {'locations': {'SNR': np.float32(-0.8005233), 'n': 79800}, 'ships': {'SNR': np.float32(-0.4838503), 'n': 13861}, 'commodities': {'SNR': np.float32(-0.5547471), 'n': 94395}, 'dates': {'SNR': np.float32(0.46243677), 'n': 47586}}, 'pdelobelle/robbert-v2-dutch-base': {'locations': {'SNR': np.float32(-0.33951205), 'n': 79800}, 'ships': {'SNR': np.float32(-0.53169215), 'n': 13861}, 'commodities': {'SNR': np.float32(-0.9352104), 'n': 94395}, 'dates': {'SNR': np.float32(0.9986334), 'n': 47586}}, 'emanjavacas/GysBERT': {'locations': {'SNR': np.float32(-0.41589433), 'n': 79800}, 'ships': {'SNR': np.float32(-0.5171325), 'n': 13861}, 'commodities': {'SNR': np.float32(-0.501208), 'n': 94395}, 'dates': {'SNR': np.float32(1.2514492), 'n': 47586}}, 'GroNLP/bert-base-dutch-cased': {'locations': {'SNR': np.float32(-1.2154707), 'n': 79800}, 'ships': {'SNR': np.float32(-1.044561), 'n': 13861}, 'commodities': {'SNR': np.float32(-1.5304998), 'n': 94395}, 'dates': {'SNR': np.float32(0.1919119), 'n': 47586}}}

#results_ent_last_layer = compare_results_in_dict(modelnames, layertype='last', category_type='ent')

#results_ent_all_layers = compare_results_in_dict(modelnames, layertype='all', category_type='ent')

#results_srl_all_layers = compare_results_in_dict(modelnames, layertype='all', category_type='srl')

#latex_tab_last_base = dict_to_latex_table(results_srls_last_layer_base)


latex_table_revised = r'''\begin{table*}[t!]
\centering
\small
\begin{tabular}{lcccccccc}
\toprule
\multicolumn{9}{c}{\textbf{Layers 2-4}} \\
\midrule
\textbf{Base} & enslaved\_pt & leaving\_ag & moving\_ins & given\_pt & enslaving\_ag & agents & patients & time \\
\midrule
GloBERTise & \cellcolor[rgb]{0.28,1.00,0.28}1.30 & \cellcolor[rgb]{1.00,0.81,0.81}-0.14 & \cellcolor[rgb]{0.83,1.00,0.83}0.31 & \cellcolor[rgb]{1.00,0.64,0.64}-0.26 & \cellcolor[rgb]{0.61,1.00,0.61}0.71 & \cellcolor[rgb]{1.00,0.83,0.83}-0.12 & \cellcolor[rgb]{1.00,0.71,0.71}-0.21 & \cellcolor[rgb]{0.91,1.00,0.91}0.17 \\
XLM-R & \cellcolor[rgb]{0.79,1.00,0.79}0.37 & \cellcolor[rgb]{0.97,1.00,0.97}0.06 & \cellcolor[rgb]{0.81,1.00,0.81}0.35 & \cellcolor[rgb]{1.00,0.79,0.79}-0.15 & \cellcolor[rgb]{0.75,1.00,0.75}0.45 & \cellcolor[rgb]{0.92,1.00,0.92}0.15 & \cellcolor[rgb]{0.93,1.00,0.93}0.13 & \cellcolor[rgb]{1.00,0.88,0.88}-0.09 \\
mBERT & \cellcolor[rgb]{0.38,1.00,0.38}1.12 & \cellcolor[rgb]{1.00,0.96,0.96}-0.03 & \cellcolor[rgb]{0.94,1.00,0.94}0.11 & \cellcolor[rgb]{1.00,0.94,0.94}-0.04 & \cellcolor[rgb]{0.71,1.00,0.71}0.52 & \cellcolor[rgb]{0.95,1.00,0.95}0.09 & \cellcolor[rgb]{0.91,1.00,0.91}0.17 & \cellcolor[rgb]{1.00,0.93,0.93}-0.05 \\
\midrule
\textbf{Finetuned}  &  &  &  &  &  &  &  & \\
\midrule
GloBERTise & \cellcolor[rgb]{0.38,1.00,0.38}1.11 & \cellcolor[rgb]{1.00,0.53,0.53}-0.34 & \cellcolor[rgb]{1.00,0.82,0.82}-0.13 & \cellcolor[rgb]{1.00,0.38,0.38}-0.45 & \cellcolor[rgb]{0.77,1.00,0.77}0.42 & \cellcolor[rgb]{1.00,0.43,0.43}-0.41 & \cellcolor[rgb]{1.00,0.32,0.32}-0.49 & \cellcolor[rgb]{0.88,1.00,0.88}0.22 \\
XLM-R & \cellcolor[rgb]{0.65,1.00,0.65}0.63 & \cellcolor[rgb]{0.97,1.00,0.97}0.05 & \cellcolor[rgb]{0.76,1.00,0.76}0.43 & \cellcolor[rgb]{1.00,0.81,0.81}-0.14 & \cellcolor[rgb]{0.69,1.00,0.69}0.56 & \cellcolor[rgb]{0.89,1.00,0.89}0.19 & \cellcolor[rgb]{0.90,1.00,0.90}0.18 & \cellcolor[rgb]{1.00,0.81,0.81}-0.14 \\
mBERT & \cellcolor[rgb]{0.27,1.00,0.27}1.31 & \cellcolor[rgb]{1.00,0.97,0.97}-0.02 & \cellcolor[rgb]{0.86,1.00,0.86}0.25 & \cellcolor[rgb]{1.00,0.97,0.97}-0.02 & \cellcolor[rgb]{0.63,1.00,0.63}0.67 & \cellcolor[rgb]{0.93,1.00,0.93}0.12 & \cellcolor[rgb]{0.94,1.00,0.94}0.11 & \cellcolor[rgb]{0.99,1.00,0.99}0.02 \\
\midrule
\multicolumn{9}{c}{\textbf{All layers}} \\
\midrule
\textbf{Base} & enslaved\_pt & leaving\_ag & moving\_ins & given\_pt & enslaving\_ag & agents & patients & time \\
\midrule
GloBERTise & \cellcolor[rgb]{0.20,1.00,0.20}1.44 & \cellcolor[rgb]{0.99,1.00,0.99}0.01 & \cellcolor[rgb]{0.77,1.00,0.77}0.42 & \cellcolor[rgb]{1.00,0.96,0.96}-0.03 & \cellcolor[rgb]{0.49,1.00,0.49}0.92 & \cellcolor[rgb]{0.96,1.00,0.96}0.07 & \cellcolor[rgb]{1.00,0.99,0.99}-0.01 & \cellcolor[rgb]{0.93,1.00,0.93}0.12 \\
XLM-R & \cellcolor[rgb]{0.68,1.00,0.68}0.58 & \cellcolor[rgb]{0.95,1.00,0.95}0.09 & \cellcolor[rgb]{0.83,1.00,0.83}0.30 & \cellcolor[rgb]{1.00,0.72,0.72}-0.20 & \cellcolor[rgb]{0.73,1.00,0.73}0.49 & \cellcolor[rgb]{0.92,1.00,0.92}0.14 & \cellcolor[rgb]{0.94,1.00,0.94}0.10 & \cellcolor[rgb]{1.00,0.88,0.88}-0.09 \\
mBERT & \cellcolor[rgb]{0.42,1.00,0.42}1.05 & \cellcolor[rgb]{0.99,1.00,0.99}0.02 & \cellcolor[rgb]{0.90,1.00,0.90}0.18 & \cellcolor[rgb]{0.96,1.00,0.96}0.07 & \cellcolor[rgb]{0.70,1.00,0.70}0.54 & \cellcolor[rgb]{0.93,1.00,0.93}0.12 & \cellcolor[rgb]{0.90,1.00,0.90}0.18 & \cellcolor[rgb]{1.00,0.85,0.85}-0.11 \\
\midrule
\textbf{Finetuned} &  &  &  & &  &  &  &  \\
\midrule
GloBERTise & \cellcolor[rgb]{0.48,1.00,0.48}0.93 & \cellcolor[rgb]{1.00,0.63,0.63}-0.27 & \cellcolor[rgb]{1.00,0.70,0.70}-0.22 & \cellcolor[rgb]{1.00,0.53,0.53}-0.34 & \cellcolor[rgb]{0.69,1.00,0.69}0.56 & \cellcolor[rgb]{1.00,0.59,0.59}-0.30 & \cellcolor[rgb]{1.00,0.52,0.52}-0.35 & \cellcolor[rgb]{1.00,0.99,0.99}-0.01 \\
XLM-R & \cellcolor[rgb]{0.57,1.00,0.57}0.78 & \cellcolor[rgb]{0.97,1.00,0.97}0.05 & \cellcolor[rgb]{0.87,1.00,0.87}0.24 & \cellcolor[rgb]{1.00,0.81,0.81}-0.14 & \cellcolor[rgb]{0.74,1.00,0.74}0.46 & \cellcolor[rgb]{0.92,1.00,0.92}0.14 & \cellcolor[rgb]{0.98,1.00,0.98}0.03 & \cellcolor[rgb]{1.00,0.94,0.94}-0.04 \\
mBERT & \cellcolor[rgb]{0.36,1.00,0.36}1.16 & \cellcolor[rgb]{1.00,0.99,0.99}-0.01 & \cellcolor[rgb]{0.92,1.00,0.92}0.14 & \cellcolor[rgb]{0.99,1.00,0.99}0.01 & \cellcolor[rgb]{0.62,1.00,0.62}0.68 & \cellcolor[rgb]{0.93,1.00,0.93}0.12 & \cellcolor[rgb]{0.98,1.00,0.98}0.03 & \cellcolor[rgb]{0.98,1.00,0.98}0.03 \\
\midrule
\multicolumn{9}{c}{\textbf{Last layer}} \\
\midrule
\textbf{Base} & enslaved\_pt & leaving\_ag & moving\_ins & given\_pt & enslaving\_ag & agents & patients & time \\
\midrule
GloBERTise & \cellcolor[rgb]{0.20,1.00,0.20}1.21 & \cellcolor[rgb]{0.83,1.00,0.83}0.26 & \cellcolor[rgb]{0.81,1.00,0.81}0.29 & \cellcolor[rgb]{0.80,1.00,0.80}0.30 & \cellcolor[rgb]{0.61,1.00,0.61}0.59 & \cellcolor[rgb]{0.88,1.00,0.88}0.17 & \cellcolor[rgb]{1.00,0.77,0.77}-0.03 & \cellcolor[rgb]{1.00,0.20,0.20}-0.10 \\
XLM-R & \cellcolor[rgb]{0.62,1.00,0.62}0.57 & \cellcolor[rgb]{0.92,1.00,0.92}0.13 & \cellcolor[rgb]{0.85,1.00,0.85}0.23 & \cellcolor[rgb]{1.00,0.22,0.22}-0.10 & \cellcolor[rgb]{0.78,1.00,0.78}0.34 & \cellcolor[rgb]{0.91,1.00,0.91}0.13 & \cellcolor[rgb]{0.91,1.00,0.91}0.13 & \cellcolor[rgb]{0.99,1.00,0.99}0.02 \\
mBERT & \cellcolor[rgb]{0.45,1.00,0.45}0.99 & \cellcolor[rgb]{0.92,1.00,0.92}0.15 & \cellcolor[rgb]{0.86,1.00,0.86}0.25 & \cellcolor[rgb]{0.86,1.00,0.86}0.26 & \cellcolor[rgb]{0.82,1.00,0.82}0.33 & \cellcolor[rgb]{0.95,1.00,0.95}0.09 & \cellcolor[rgb]{0.92,1.00,0.92}0.15 & \cellcolor[rgb]{0.99,1.00,0.99}0.01 \\
\midrule
\textbf{Finetuned} &  &  & & &  &  &  & \\
\midrule
GloBERTise & \cellcolor[rgb]{0.73,1.00,0.73}0.28 & \cellcolor[rgb]{1.00,0.71,0.71}-0.21 & \cellcolor[rgb]{1.00,0.30,0.30}-0.52 & \cellcolor[rgb]{1.00,0.34,0.34}-0.49 & \cellcolor[rgb]{0.46,1.00,0.46}0.56 & \cellcolor[rgb]{1.00,0.76,0.76}-0.18 & \cellcolor[rgb]{1.00,0.69,0.69}-0.23 & \cellcolor[rgb]{1.00,0.20,0.20}-0.60 \\
XLM-R &  \cellcolor[rgb]{0.40,1.00,0.40}0.62 & \cellcolor[rgb]{1.00,0.80,0.80}-0.15 & \cellcolor[rgb]{1.00,0.52,0.52}-0.36 & \cellcolor[rgb]{1.00,0.72,0.72}-0.21 & \cellcolor[rgb]{1.00,1.00,1.00}0.00 & \cellcolor[rgb]{1.00,0.86,0.86}-0.11 & \cellcolor[rgb]{1.00,0.88,0.88}-0.09 & \cellcolor[rgb]{1.00,0.77,0.77}-0.17 \\
mBERT & \cellcolor[rgb]{0.54,1.00,0.54}0.83 & \cellcolor[rgb]{1.00,0.89,0.89}-0.08 & \cellcolor[rgb]{1.00,0.35,0.35}-0.47 & \cellcolor[rgb]{0.89,1.00,0.89}0.20 & \cellcolor[rgb]{0.66,1.00,0.66}0.62 & \cellcolor[rgb]{0.97,1.00,0.97}0.05 & \cellcolor[rgb]{0.91,1.00,0.91}0.17 & \cellcolor[rgb]{1.00,0.20,0.20}-0.58 \\
\bottomrule
\end{tabular}
\caption{SNR values for \textbf{semantic roles} by model (base vs. fine-tuned) and across layer configurations.}
\label{tab:snr_results_srl}
\end{table*}'''

#print('latex_tab_last layers base')
#print()
#print(latex_tab_last_base)





new_latex_table = recolor_latex_table(latex_table_revised)

print(new_latex_table)



