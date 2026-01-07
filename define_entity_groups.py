import re
import json
import os
import random

# set environment parameters

with open('label_mapping', 'r', encoding='utf-8') as f:
    LABEL_MAPPING = json.load(f)

def find_conllu_files(directory):
    conllu_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".conllu"):
                full_path = os.path.join(root, file)
                conllu_files.append(full_path)
    return conllu_files


FILE_PATHS = find_conllu_files('data/')
def process_file_to_dict(file_path, LABEL_MAPPING):
    """
    Processes a file containing tokenized sentences with corresponding argument labels and predicates.
    Converts the data into a structured list of dictionaries, where each dictionary represents a sentence
    with its tokens, predicate status (True/False), and numeric argument labels.

    This function assumes the input file is in a tab-separated format where:
    - The second column contains the token (word),
    - The 11th column indicates whether the token is a predicate ('_' means no, any other value means yes),
    - The 12th column contains the argument label (or '_' for no label).

    The function returns a list of dictionaries, where each dictionary represents a sentence.

    Parameters:
        file_path (str): The path to the file to be processed.

        label_mapping (dict): A dictionary that maps argument labels (e.g., "ARG1", "ARG2", "O") to their corresponding numeric values.
            This mapping is used to convert string labels into numeric labels.

    Output:
        list: A list of dictionaries, where each dictionary represents a sentence. Each dictionary contains:
            - 'text' (list): A list of tokens (words) in the sentence.
            - 'predicate' (list): A list of Boolean values indicating whether each token is a predicate (True or False).
            - 'label' (list): A list of numeric values corresponding to the argument label for each token.
                The numeric labels are based on the `label_mapping.json` provided.


    """

    file_sentences = []
    #for path in file_paths:
    with open(file_path, encoding='utf-8') as infile:
        sentence = []
        sentence_labels = []
        sentence_predicate = []
        sentence_pred_labels = []
        sentence_ent_labels = []

        for line in infile:
            if line != '\n':
                # remove the newline at the end of the line, then split the line based on the tab separator
                line_split = line.strip('\n').split('\t')
                # extract the token from the line in the file
                token = line_split[4]
                region = line_split[1]

                # check whether the token is the predicate
                pred = line_split[5]
                if pred == 'O':
                    predicate = False
                    pred_label = 'O'
                else:
                    predicate = True
                    pred_label = f"[{re.sub(r'^[BI]-', '', pred)}]"

                # check whether label for argument is in label_mapping.json (train_labels), else 'O'
                argument = line_split[6]
                entity = line_split[7]

                # get numeric label
                if argument in LABEL_MAPPING.keys():
                    numeric_arg = LABEL_MAPPING[argument]
                else:
                    numeric_arg = LABEL_MAPPING['O']

                # per sentence
                sentence.append(token)
                sentence_predicate.append(predicate)
                sentence_labels.append(numeric_arg)
                sentence_pred_labels.append(pred_label)
                sentence_ent_labels.append(entity)
            else:
                if sentence and sentence_labels and sentence_predicate and sentence_pred_labels and sentence_ent_labels:
                    sentence_dict = {'text': sentence, 'region': region, 'predicate': sentence_predicate, 'label': sentence_labels,
                                     'pred_label': sentence_pred_labels, 'ent_label': sentence_ent_labels}
                    # get list of dicts
                    file_sentences.append(sentence_dict)
                    sentence_dict = {}
                    sentence = []
                    sentence_labels = []
                    sentence_predicate = []
                    sentence_pred_labels = []
                    sentence_ent_labels = []
                else:
                    sentence_dict = {}
                    sentence = []
                    sentence_labels = []
                    sentence_predicate = []
                    sentence_pred_labels = []
                    sentence_ent_labels = []
        if sentence and sentence_labels and sentence_predicate and sentence_pred_labels and sentence_ent_labels:
            sentence_dict = {
                'text': sentence,
                'region': region,
                'predicate': sentence_predicate,
                'label': sentence_labels,
                'pred_label': sentence_pred_labels,
                'ent_label': sentence_ent_labels
            }
            file_sentences.append(sentence_dict)

    return file_sentences


def extract_index_groups(data, label1, label2):
    groups = []
    current_group = []

    for i, val in enumerate(data):
        if val in (label1, label2):
            if not current_group:
                current_group = [i]
            else:
                # Check if it's contiguous
                if i == current_group[-1] + 1:
                    current_group.append(i)
                else:
                    groups.append(current_group)
                    current_group = [i]
        else:
            if current_group:
                groups.append(current_group)
                current_group = []

    # Append the last group if it exists
    if current_group:
        groups.append(current_group)

    return groups

def get_token_groups(index_groups, tokens):
    return [[tokens[i] for i in group] for group in index_groups]

def remove_duplicates(list_of_lists):
    # Convert inner lists to tuples (hashable), then use a set to remove duplicates
    seen = set()
    unique_lists = []
    for lst in list_of_lists:
        tuple_lst = tuple(lst)
        if tuple_lst not in seen:
            seen.add(tuple_lst)
            unique_lists.append(lst)  # Keep the original list format
    return unique_lists


def extract_ships():
    all_tokens_for_ships = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            if 'B-SHIP' in dict['ent_label']:
                indices = extract_index_groups(dict['ent_label'], 'B-SHIP', 'I-SHIP')
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_ships.append(group)

    all_tokens_for_ships = remove_duplicates(all_tokens_for_ships)

    return all_tokens_for_ships

def extract_leaving_agents():
    all_tokens_for_leaving_agents = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Agent in the argument labels and if there is a leaving event in the region
            if 0 in dict['label'] and '[Leaving]' in dict['pred_label']:
                # get the indices of arguments (B-Agent ... I-Agent)
                indices = extract_index_groups(dict['label'], 0, 11)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_leaving_agents.append(group)

    all_tokens_for_leaving_agents = remove_duplicates(all_tokens_for_leaving_agents)

    return all_tokens_for_leaving_agents


def extract_moving_instruments():
    all_tokens_for_moving_instruments = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Instrument in the argument labels and a Leaving or Arriving event in the region
            if 4 in dict['label'] and ('[Leaving]' in dict['pred_label'] or '[Arriving]' in dict['pred_label']  or '[Voyage]' in dict['pred_label'] or '[Transportation]' in dict['pred_label']):
                # get the indices of arguments (B-Instrument.... I-Instrument)
                indices = extract_index_groups(dict['label'], 4, 15)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_moving_instruments.append(group)

    all_tokens_for_moving_instruments = remove_duplicates(all_tokens_for_moving_instruments)

    return all_tokens_for_moving_instruments

def extract_locations():

    all_tokens_for_locs = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            if 'B-LOC_NAME' in dict['ent_label']:
                indices = extract_index_groups(dict['ent_label'], 'B-LOC_NAME', 'I-LOC_NAME')
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_locs.append(group)

    all_tokens_for_locs = remove_duplicates(all_tokens_for_locs)

    return(all_tokens_for_locs)

def extract_given_patients():

    all_tokens_for_given_patients = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Patient in the argument labels and a Giving event in the region
            if 7 in dict['label'] and '[Giving]' in dict['pred_label']:
                # get the indices of arguments (B-Patient.... I-Patient)
                indices = extract_index_groups(dict['label'], 7, 18)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_given_patients.append(group)

    all_tokens_for_given_patients = remove_duplicates(all_tokens_for_given_patients)

    return all_tokens_for_given_patients


def extract_commodities():

    all_tokens_for_cmts = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            if 'B-CMTY_NAME' in dict['ent_label']:
                indices = extract_index_groups(dict['ent_label'], 'B-CMTY_NAME', 'I-CMTY_NAME')
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_cmts.append(group)

    all_tokens_for_cmts = remove_duplicates(all_tokens_for_cmts)

    return(all_tokens_for_cmts)

def extract_enslaved_patients():

    all_tokens_for_enslaved_patients = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Patient in the argument labels and a Giving event in the region
            if 7 in dict['label'] and '[Enslaving]' in dict['pred_label']:
                # get the indices of arguments (B-Patient.... I-Patient)
                indices = extract_index_groups(dict['label'], 7, 18)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_enslaved_patients.append(group)

    all_tokens_for_enslaved_patients = remove_duplicates(all_tokens_for_enslaved_patients)

    return(all_tokens_for_enslaved_patients)

def extract_enslavers():

    all_tokens_for_enslavers = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Agent in the argument labels and a Giving event in the region
            if 0 in dict['label'] and '[Enslaving]' in dict['pred_label']:
                # get the indices of arguments (B-Patient.... I-Patient)
                indices = extract_index_groups(dict['label'], 0, 11)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_enslavers.append(group)

    all_tokens_for_enslavers = remove_duplicates(all_tokens_for_enslavers)

    return(all_tokens_for_enslavers)

def extract_agents():

    all_tokens_for_agents = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Agent in the argument labels
            if 0 in dict['label']:
                # get the indices of arguments (B-Agent.... I-Agent)
                indices = extract_index_groups(dict['label'], 0, 11)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_agents.append(group)

    all_tokens_for_agents = remove_duplicates(all_tokens_for_agents)

    return(all_tokens_for_agents)

def extract_patients():

    all_tokens_for_patients = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Patient in the argument labels
            if 7 in dict['label']:
                # get the indices of arguments (B-Patient.... I-Patient)
                indices = extract_index_groups(dict['label'], 7, 18)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_patients.append(group)

    all_tokens_for_patients = remove_duplicates(all_tokens_for_patients)

    return(all_tokens_for_patients)

def extract_time():

    all_tokens_for_time = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a B-Time in the argument labels
            if 10 in dict['label']:
                # get the indices of arguments (B-Time.... I-Time)
                indices = extract_index_groups(dict['label'], 10, 21)
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_time.append(group)

    all_tokens_for_time = remove_duplicates(all_tokens_for_time)

    return(all_tokens_for_time)

def extract_dates():

    all_tokens_for_dates = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            if 'B-DATE' in dict['ent_label']:
                indices = extract_index_groups(dict['ent_label'], 'B-DATE', 'I-DATE')
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_dates.append(group)

    all_tokens_for_dates = remove_duplicates(all_tokens_for_dates)

    return(all_tokens_for_dates)

def extract_translocations():

    all_tokens_for_translocations = []

    # for each file in the training data
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # for each text region
        for dict in list_emb:
            # if there is a Translocation  in the region
            if '[Translocation]' in dict['pred_label']:
                # get the indices of arguments (B-Patient.... I-Patient)
                indices = extract_index_groups(dict['pred_label'], 'B-Translocation', 'I-Translocation')
                tokens = get_token_groups(indices, dict['text'])
                for group in tokens:
                    all_tokens_for_translocations.append(group)

    all_tokens_for_translocations = remove_duplicates(all_tokens_for_translocations)

    return all_tokens_for_translocations

def get_random_strings():
    '''
    GET RANDOM GROUP OF STRINGS
    :return:
    '''
    random_group = []

    # Get random groups of tokens:
    for f in FILE_PATHS:
        list_emb = process_file_to_dict(f, LABEL_MAPPING)
        # For each text region
        for dict in list_emb:
            text = dict['text']
            if len(text) == 0:
                continue

            # Randomly choose string length (1 to 5 tokens)
            string_length = random.randint(1, min(5, len(text)))

            # Randomly choose starting position
            max_start = len(text) - string_length
            start_idx = random.randint(0, max_start)

            # Extract the random string of tokens
            random_string = text[start_idx:start_idx + string_length]
            random_group.append(random_string)

    # Sample 1000 random strings
    subset = random.sample(random_group, min(1000, len(random_group)))

    return subset





