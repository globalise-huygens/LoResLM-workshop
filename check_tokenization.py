from define_entity_groups import find_conllu_files, extract_enslaved_patients
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
torch.use_deterministic_algorithms(True)  # Force deterministic ops
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(3)



def get_sequence_embedding(tokens, model, tokenizer):
    """
    Takes a list of tokens (words) and returns a single BERT embedding vector for the sequence.
    Aggregates token embeddings (excluding special tokens) by averaging.
    """
    text = " ".join(tokens)
    inputs = tokenizer(text, return_tensors='pt', return_attention_mask=True)

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state.squeeze(0)  # Shape: [seq_len, hidden_size]
    #attention_mask = inputs['attention_mask'].squeeze(0)  # Shape: [seq_len]

    # Exclude special tokens ([CLS], [SEP]) by checking attention mask and tokenizer
    input_ids = inputs['input_ids'].squeeze(0)
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    valid_embeddings = []
    for i, token in enumerate(tokens):
        if token not in ['[CLS]', '[SEP]']:
            valid_embeddings.append(last_hidden_state[i])

    if not valid_embeddings:
        raise ValueError("No valid tokens found for embedding.")

    # Average embeddings of valid tokens to get a single vector
    sequence_embedding = torch.stack(valid_embeddings).mean(dim=0)

    return sequence_embedding

def cosine_similarity(vec1, vec2):
    """
    Computes cosine similarity between two PyTorch vectors.
    """
    return F.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item()
    #return F.cosine_similarity(vec1, vec2, dim=0).item()
    #return (vec1 @ vec2) / (vec1.norm() * vec2.norm()).item()


FILE_PATHS = find_conllu_files('data/')
all_enslaved = extract_enslaved_patients(FILE_PATHS)

joined = []
for item in all_enslaved:
    joined.append(' '.join(item))

print(joined)

def define_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    return(model, tokenizer)

glob_mod, glob_tok = define_model('globertisev02')
glob_mod.eval()
xlm_mod, xlm_tok = define_model('xlm-roberta-base')
xlm_mod.eval()
mbert_mod, mbert_tok = define_model('bert-base-multilingual-cased')
mbert_mod.eval()

for string in joined:
    print(glob_tok.tokenize(string), xlm_tok.tokenize(string), mbert_tok.tokenize(string))


#### example tokenization
# Glob: ['3', 'ĠLijff', 'ĠEijgen'] ; ['2', 'Ġleij', 'ff', 'ĠEijgen']; ['22', 'Ġstux', 's', 'Ġslaven', 'Ġter', 'Ġnegotie']
# XLM: ['▁3', '▁Li', 'j', 'ff', '▁Ei', 'j', 'gen'] ; ['▁2', '▁lei', 'j', 'ff', '▁Ei', 'j', 'gen'] ; ['▁22', '▁stu', 'x', 's', '▁slav', 'en', '▁ter', '▁nego', 'tie']
# mBERT: ['3', 'Li', '##jf', '##f', 'Ei', '##j', '##gen'] ; ['2', 'lei', '##jf', '##f', 'Ei', '##j', '##gen'] ; ['22', 'st', '##ux', '##s', 'slave', '##n', 'ter', 'nego', '##tie']

print()

#string under investigation
str1 = ['3', 'Lijff', 'Eijgen']
str2 = ['2', 'leijff', 'Eijgen']
str3 = ['22', 'stuxs', 'slaven', 'ter', 'negotie']

#SRN scores for this string
ment_emb1 = get_sequence_embedding(str1, glob_mod, glob_tok)
ment_emb2 = get_sequence_embedding(str2, glob_mod, glob_tok)
ment_emb3 = get_sequence_embedding(str3, glob_mod, glob_tok)

sim_glob = cosine_similarity(ment_emb1, ment_emb2)
norm_sim_glob = (sim_glob - 0.8129) / 0.0636

print(sim_glob)
print(norm_sim_glob)
print()

ment_emb1 = get_sequence_embedding(['3', 'Lijff', 'Eijgen'], xlm_mod, xlm_tok)
ment_emb2 = get_sequence_embedding(['2', 'leijff', 'Eijgen'], xlm_mod, xlm_tok)
ment_emb3 = get_sequence_embedding(str3, xlm_mod, xlm_tok)

sim_xlm = cosine_similarity(ment_emb1, ment_emb2)
norm_sim_xlm = (sim_xlm - 0.9914) / 0.0075

print(sim_xlm)
print(norm_sim_xlm)
print()

ment_emb1 = get_sequence_embedding(['3', 'Lijff', 'Eijgen'], mbert_mod, mbert_tok)
ment_emb2 = get_sequence_embedding(['2', 'leijff', 'Eijgen'], mbert_mod, mbert_tok)
ment_emb3 = get_sequence_embedding(str3, mbert_mod, mbert_tok)

sim_mbert = cosine_similarity(ment_emb1, ment_emb2)
norm_sim_mbert = (sim_mbert - 0.4269) / 0.1024

print(sim_mbert)
print(norm_sim_mbert)


print()
print()
