from define_entity_groups import extract_commodities
from transformers import AutoTokenizer, AutoModel
from get_embeddings import get_sequence_embedding
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import torch


commodities = extract_commodities()

def read_lexicon():
    words = []
    with open('OCRLexicon/SourceMaterial/dictionaryBasedDutchDictionary_1.0.type_frequency.txt', 'r') as infile:
        data_dict= infile.readlines()

    #with open('OCRLexicon/SourceMaterial/dutchCorpusBasedDictionary_1.1.tf.txt', 'r') as infile:
       # data_corpus= infile.readlines()

    for line in data_dict:
        word = (line.split('\t')[0]).lower()
        if len(word) >= 4:
            words.append(word)

    #for line in data_corpus:
       # words.append((line.split('\t')[0]).lower())



    return(words)

lex_words = read_lexicon()
#print(set(lex_words))
print(len(set(lex_words)))

print(commodities)
print(len(commodities))

commodities = [['levens', 'middelen'], ['reijsen'], ['olie'], ['papier'], ['olij'], ['asch'], ['Calk'], ['nagelen'], ['knipje'], ['schuijfje'], ['venstertje'], ['Lessenaer'], ['stoel'], ['ruijt'], ['raem'], ['venster'], ['kapmes'], ['gelt'], ['goed'], ['Lissenaer'], ['ringen'], ['bier'], ['messen'], ['neusdoek'], ['wijn'], ['goud'], ['koord'], ['goederen'], ['deuren', 'venster', 'dak', 'glaesen'], ['Venster'], ['kassen'], ['kisten'], ['Lessenaeren'], ['vee'], ['venster', 'deur'], ['voogelen'], ['kap', 'mes'], ['gela'], ['geld'], ['neus', 'doek'], ['raam'], ['ijser'], ['Lessenaar'], ['Coopje'], ['werk', 'tuijg'], ['vengC.', 'stertje'], ['vengstertje'], ['messeneen', 'neusdoek'], ['doek'], ['wyn'], ['geld-'], ['sak'], ['strop'], ['roeden'], ['ketting'], ['linnen'], ['linwaten'], ['kledere'], ['stukjes'], ['snaphanen'], ['donderbussen'], ['rassegaaijen'], ['pistoolen'], ['koegels'], ['bus', 'kruijt'], ['booter'], ['genever'], ['rantackangs'], ['snaphaenen'], ['rondscherp'], ['amphioen'], ['araaen'], ['aracq'], ['suijker'], ['kooper'], ['Eijzer'], ['gamber'], ['kanons'], ['buskruijt'], ['snaphaanen'], ['rotte', 'Kruijt'], ['parrings'], ['Cambaijen'], ['neusdoeken'], ['donderbudsen'], ['rotte', 'kruijt'], ['neusdoekken'], ['kleenigheeden'], ['Cassa'], ['Chitsen'], ['spreijen'], ['brocia'], ['Calankarie'], ['zuijker'], ['Neusdoekken'], ['Sarassa'], ['beijlen'], ['bus', 'koruijt'], ['Zuijker'], ['ambalo'], ['musquitonders'], ['draijbassen'], ['aamaracq'], ['moris1'], ['spijkers'], ['rantack', ':'], ['musqueston'], ['vistanden'], ['loot'], ['auijsen'], ['araegen'], ['bieren'], ['rijst'], ['houtwerken'], ['meus', 'quitonders'], ['rantak', ':'], ['assegaijen'], ['bus', 'kruijt', ','], ['sonderbussen'], ['trippangs'], ['Caretten'], ['donderbus/'], ['wax10'], ['wax'], ['agar', 'agar'], ['kleetjes'], ['treppangs'], ['sonderbus'], ['bus', '.', 'kruijt'], ['donderbus'], ['scherpe', 'patroonen'], ['donderbues'], ['houwers'], ['bud', 'kruijt'], ['kleeden'], ['vragt'], ['drinkwater'], ['piesang'], ['peper'], ['zout'], ['blatsjang'], ['paarden'], ['water'], ['brandhout'], ['ancker'], ['Coopmans'], ['Lading'], ['zegels'], ['roer'], ['goet'], ['kleden'], ['amphoen'], ['cleeden'], ['omschoppen'], ['spaden'], ['kalk'], ['Houtwercken'], ['Esels', 'hooft'], ['marsseyjl'], ['bocken'], ['vernersinge'], ['verversinge'], ['recompense'], ['viures'], ['Carga'], ['stucken'], ['Coopmansz', ':'], ['gout'], ['provi', 'sien'], ['Equipagie', 'goederen'], ['Coper'], ['gewaet'], ['ornamenten'], ['huijsjes'], ['Eiraden'], ['pangajen'], ['arnamenten'], ['zeegel'], ['Croon'], ['rokjen'], ['houvoer'], ['klee', ',', 'ding'], ['jonghert'], ['honden'], ['gordijnen'], ['karren', 'paar', ',', 'den'], ['Eliphanten'], ['Equipagie'], ['paerd'], ['karven'], ['paerde'], ['karren'], ['bagagie'], ['vrugten'], ['levensmiddelen'], ['kannen'], ['tenten'], ['tent'], ['thee', 'Confituren'], ['beetels'], ['huijsjen'], ['Eliphant'], ['witkleet'], ['muts'], ['mutsquets'], ['pijl'], ['boog', 'slag', 'swaerden'], ['assagajen'], ['paerden'], ['zadels'], ['thoomen'], ['mandorijnen'], ['kleederen'], ['kroon'], ['stellagien'], ['scharren'], ['Courijs'], ['mantjes'], ['foeangs'], ['sampaijen'], ['vuurwerken'], ['vuurpijlen'], ['Lugtballen'], ['droegstoel'], ['vrugten', 'gebak'], ['munt'], ['vuur', ',', 'werken'], ['kleet'], ['tentden'], ['rok'], ['stot'], ['broek'], ['atlas'], ['knoop', ',', 'jes'], ['kleed'], ['thee'], ['Confituren'], ['schuijddoos'], ['porstelijn'], ['mes'], ['boeijen'], ['drank'], ['gul', ':'], ['contanten'], ['spaens', 'realen'], ['rijcxdaelders'], ['munte'], ['Gout'], ['spetien'], ['ropias'], ['pallinquijn'], ['rouan'], ['bril'], ['r', '=', 'a'], ['coffers'], ['ƒ'], ['f'], ['sal', 'peter'], ['salpheter'], ['sal', 'peeter'], ['salpeter'], ['ooscruijt'], ['sal', 'phieter'], ['boras'], ['spetie'], ['salpecter'], ['Indigo'], ['annijl'], ['coopmanschappen'], ['corgo'], ['cargesoenen'], ['comptanten'], ['Coopmanschappen'], ['silver'], ['Kooper'], ['Laakenen'], ['zaaken'], ['geschenken'], ['Eenhoorns'], ['Buffels', 'Hoorns'], ['hoorns'], ['roggevellen'], ['Camphur', 'Baros'], ['Leer'], ['whaaren'], ['victuale'], ['Cassadu'], ['potten'], ['provisie'], ['kruijt'], ['hoed'], ['wapenen'], ['Eetware'], ['vlagge'], ['sandel', 'wax'], ['Sandelhout'], ['Loot'], ['Eerwaren'], ['sandelhoud'], ['munutie'], ['geschenk'], ['javanen'], ['addentlais'], ['baftas'], ['roode'], ['kleding'], ['realen'], ['kettings'], ['runder', 'beesten'], ['kalkende'], ['pangillings'], ['pambalans'], ['effens'], ['balken'], ['ketting', 'enessen', 'werk'], ['spykers'], ['camhous'], ['canchous'], ['hout'], ['bok'], ['hair'], ['hoorens'], ['vel'], ['dieren'], ['bas', 'relief'], ['spiegels'], ['raemen'], ['spiegel'], ['lijsten'], ['plaaten'], ['plaeten'], ['sonne', 'schermen'], ['versiersels'], ['tafel'], ['deksel'], ['piramitjes'], ['jvoir'], ['mattjes'], ['zilver'], ['draeden'], ['sonne', 'schutsel'], ['liemoenen'], ['zilvere', 'plaeten'], ['houte', 'kap'], ['koraelen'], ['beelden'], ['draek'], ['beetel'], ['schatten'], ['versnapering'], ['bogagie'], ['Elipanten'], ['pagooden'], ['armosijnen'], ['factuer'], ['present', 'geschenk'], ['present'], ['klokke'], ['toestel'], ['brief'], ['schenkagie', 'goederen'], ['Canon'], ['schenkagie', 'Goederen'], ['schenkagie', 'Goedeven'], ['Rosenwaater'], ['schenk', 'goederen'], ['Kkokjes'], ['Zegel'], ['Cachet'], ['Sprnkhaan'], ['Sprinkhaanen'], ["d'oncosten"], ['d', "'", 'oncosten'], ['Rijs'], ['rijs'], ['suijcker'], ['waaren'], ['sout', 'Rijs'], ['middelen'], ['arbeijt'], ['paert'], ['Catelken'], ['hoeden'], ['Nagelboomen'], ['Peper'], ['Noten'], ['Macis'], ['Cleden'], ['Cargasoen'], ['suijckeren'], ['Caneel'], ['gouts'], ['arreecq'], ['Camel'], ['vivies'], ['sout'], ['Contanten'], ['provisien'], ['rijijx'], ['victualie'], ['oliphanten'], ['penningen'], ['geweer'], ['sponton'], ['blag'], ['winpel'], ['versnaperingen'], ['Thee'], ['spontor'], ['anker'], ['vis'], ['roffels'], ['gemeer'], ['spontan'], ['vaandel'], ['kaarsen'], ['kandelaars'], ['fessen'], ['rosenwater'], ['kanan'], ['sabels'], ['geweiren'], ['kanon'], ['kopje', 'thee'], ['gebak'], ['spijzen'], ['bord', 'rijst'], ['vlag'], ['wimpel'], ['gewen'], ['musquetten'], ['geschut'], ['swavel'], ['canon'], ['oologs', 'munitie']]

tokenizer_bertje = AutoTokenizer.from_pretrained('GroNLP/bert-base-dutch-cased')
tokenizer_robbert = AutoTokenizer.from_pretrained('pdelobelle/robbert-v2-dutch-base')
tokenizer_globertise = AutoTokenizer.from_pretrained('globertisev02')
tokenizer_xlm = AutoTokenizer.from_pretrained('xlm-roberta-base')
tokenizer_mbert = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
tokenizer_gysbert = AutoTokenizer.from_pretrained('emanjavacas/GysBERT')

commodity_strings = []
tokenized_bertje = []
tokenized_robbert = []
tokenized_globertise = []
tokenized_xlm = []
tokenized_mbert = []
tokenized_gysbert = []


original_token_count = 0

lex_words_set = set(lex_words)

commodity_tokens = []

for l in commodities:
    for item in l:
        original_token_count+=1
        commodity_tokens.append(item)
    string = (' ').join(l)
    commodity_strings.append(string)
    tokenized_bertje.append(tokenizer_bertje.tokenize(string))
    tokenized_robbert.append(tokenizer_robbert.tokenize(string))
    tokenized_globertise.append(tokenizer_globertise.tokenize(string))
    tokenized_mbert.append(tokenizer_mbert.tokenize(string))
    tokenized_xlm.append(tokenizer_xlm.tokenize(string))
    tokenized_gysbert.append(tokenizer_gysbert.tokenize(string))

print(commodity_strings)
print()
print(len(commodity_strings))
print()



print()
print('BERTje')
print(tokenized_bertje)
print()
print()
print('RobBERT')
print(tokenized_robbert)
print()
print()
print('GloBERTise')
print(tokenized_globertise)
print()
print()
print('mBERT')
print(tokenized_bertje)
print()
print()
print('XLM')
print(tokenized_xlm)
print()
print()
print('GysBERT')
print(tokenized_gysbert)
print()
print()

subtoken_count_bertje = 0
subtokens_bertje = []
for l in tokenized_bertje:
    for subtoken in l:
        subtoken_count_bertje +=1
        subtokens_bertje.append(subtoken)

subtoken_count_robbert = 0
subtokens_robbert = []
for l in tokenized_robbert:
    for subtoken in l:
        subtoken_count_robbert +=1
        subtokens_robbert.append(subtoken)


subtoken_count_globertise = 0
subtokens_globertise = []
for l in tokenized_globertise:
    for subtoken in l:
        subtoken_count_globertise +=1
        subtokens_globertise.append(subtoken)


subtoken_count_mbert = 0
subtokens_mbert = []
for l in tokenized_mbert:
    for subtoken in l:
        subtoken_count_mbert +=1
        subtokens_mbert.append(subtoken)


subtoken_count_xlm = 0
subtokens_xlm = []
for l in tokenized_xlm:
    for subtoken in l:
        subtoken_count_xlm +=1
        subtokens_xlm.append(subtoken)


subtoken_count_gysbert = 0
subtokens_gysbert=[]
for l in tokenized_gysbert:
    for subtoken in l:
        subtoken_count_gysbert +=1
        subtokens_gysbert.append(subtoken)



print('Original token count ', original_token_count)
print('Amount of subtokens BERTje ', subtoken_count_bertje)
print('Amount of subtokens RobBERT ', subtoken_count_robbert)
print('Amount of subtokens GloBERTise ', subtoken_count_globertise)
print('Amount of subtokens mBERT ', subtoken_count_mbert)
print('Amount of subtokens XLM ', subtoken_count_xlm)
print('Amount of subtokens GysBERT ', subtoken_count_gysbert)


print()
print()
print('Overlap with lexicon')
print('Original token overlap ', len(set(commodity_tokens) & lex_words_set), 'percentage: ', ((len(set(commodity_tokens) & lex_words_set)/original_token_count)*100))
print('overlap BERTje ', len(set(subtokens_bertje) & lex_words_set), 'percentage: ', ((len(set(subtokens_bertje) & lex_words_set)/subtoken_count_bertje)*100))
print('overlap RobBERT ', len(set(subtokens_robbert) & lex_words_set), 'percentage: ', ((len(set(subtokens_robbert) & lex_words_set)/subtoken_count_robbert)*100))
print('overlap GloBERTise ', len(set(subtokens_globertise) & lex_words_set), 'percentage: ', ((len(set(subtokens_globertise) & lex_words_set)/subtoken_count_globertise)*100))
print('overlap mBERT ', len(set(subtokens_mbert) & lex_words_set), 'percentage: ', ((len(set(subtokens_mbert) & lex_words_set)/subtoken_count_mbert)*100))
print('overlap XLM ', len(set(subtokens_xlm) & lex_words_set), 'percentage: ', ((len(set(subtokens_xlm) & lex_words_set)/subtoken_count_xlm)*100))
print('overlap GysBERT ', len(set(subtokens_gysbert) & lex_words_set), 'percentage: ', ((len(set(subtokens_gysbert) & lex_words_set)/subtoken_count_gysbert)*100))

print()
print(set(subtokens_robbert) & lex_words_set)
print()
print(set(subtokens_globertise) & lex_words_set)
print()
print(set(commodity_tokens) & lex_words_set)

#list1 = ['apple', 'ban']
#list2 = ['apple', 'banana']
#overlap_count = len(set(list1) & set(list2))
#print(overlap_count)
#print()
#print('b' in lex_words_set)


### the case of olie and olij, oliphanten, eliphanten, (contanten, comptanten,) pistoolen en oologsmunitie

## hooft only by GloBERTise and GysBERT


### get similarity matrix for robbert (commodities)


# read lexicon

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
        if token not in ['[CLS]', '[SEP]', '</s>', '<s>', '[PAD]', '<pad>']:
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