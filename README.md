# Out-Of-Tune Rather Than Fine-Tuned: How Pre-training, Fine-tuning and Tokenization Affect Semantic Similarity in a Historical, Non-standardised Domain

## This repo holds the data, code and reuslts as discussed in the paper titled as above

### Short introduction to different .py files

_define_entity_groups.py_: contains functions to extract token sequences referring to pre-defined concepts from the GLOBALISE annotated data

_get_embeddings.py_: contains functions to extract embeddings for tokens referring to certain concepts

_analysis.py_: combines functions from _define_entity_groups.py_ and _get_embeddings.py_, contains the key function compute_snr_similarities and a function that creates plots

_gather_results_per_model.py_: contains a function that runs compare_snr_similarities from _analysis.py_ in an organzied way to wrtie plots to folders per model and layertype

_make_tables.py_: contains functions to gather results in dictionaries and convert them to latex tables

## Link to publication

https://aclanthology.org/2026.loreslm-1.45.pdf

