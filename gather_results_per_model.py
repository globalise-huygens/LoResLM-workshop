from analysis import *

def gather(modelname, outfile, analysis_type='all', layertype='last'):
    '''

    :param modelname:
    :param outfile:
    :return:
    '''

    set_all_seeds(42)

    random_embeddings = get_random_embeddings(modelname, layertype)
    if analysis_type == 'all':
        for category in EXTRACTORS.keys():
            category_embeddings = get_category_embeddings(modelname, category, layertype)
            #results_tables = compute_snr_similarities(category_embeddings, random_embeddings)
            compare_snr_similarities(category_embeddings, random_embeddings, outfile, category_name=category, plot=True)
    if analysis_type == 'ent':
        for category in ENT_EXTRACTORS.keys():
            category_embeddings = get_category_embeddings(modelname, category, layertype)
            #results_tables = compute_snr_similarities(category_embeddings, random_embeddings)
            compare_snr_similarities(category_embeddings, random_embeddings, outfile, category_name=category, plot=True)
    if analysis_type == 'srl':
        for category in SRL_EXTRACTORS.keys():
            category_embeddings = get_category_embeddings(modelname, category, layertype)
            #results_tables = compute_snr_similarities(category_embeddings, random_embeddings)
            compare_snr_similarities(category_embeddings, random_embeddings, outfile, category_name=category, plot=True)



#gather('globertisev02', 'results/glob_plots/base')
#gather('globalise/SFT-globertise', 'results/glob_plots/finetuned')

#gather('xlm-roberta-base', 'results/xlm_plots/base')
#gather('globalise/SFT-XLM-R', 'results/xlm_plots/finetuned')

#gather('bert-base-multilingual-cased', 'results/mbert_plots/base')
#gather('globalise/SFT-mBERT', 'results/mbert_plots/finetuned')

#gather('pdelobelle/robbert-v2-dutch-base', 'results/robbert_plots/entities', analysis_type='ent', layertype='last')
#gather('pdelobelle/robbert-v2-dutch-base', 'results/robbert_plots/entities_sanity_check', analysis_type='ent', layertype='last')

#gather('emanjavacas/GysBERT', 'results/gysbert_plots/entities')
#gather('GroNLP/bert-base-dutch-cased', 'results/bertje_plots/entities')


#gather('globertisev02', 'results/glob_plots/base/entities_layers2-4', 'ent', '2-4')
#gather('bert-base-multilingual-cased', 'results/mbert_plots/base/ent_layers2-4', 'ent', '2-4')
#gather('globalise/SFT-globertise', 'results/glob_plots/finetuned/srls_layers2-4', 'srl', '2-4')
#gather('globalise/SFT-XLM-R', 'results/xlm_plots/finetuned/srls_layers2-4', 'srl', '2-4')
#gather('xlm-roberta-base', 'results/xlm_plots/base/srls_layers2-4', 'srl', '2-4')
#gather('globalise/SFT-mBERT', 'results/mbert_plots/finetuned/srls_layers2-4', 'srl', '2-4')
#gather('bert-base-multilingual-cased', 'results/mbert_plots/base/srls_layers2-4', 'srl', '2-4')




### results in paper

#gather('globalise/SFT-globertise', 'results/glob_plots/finetuned/entities_last_layer', 'ent', 'last')
#gather('globalise/SFT-XLM-R', 'results/xlm_plots/finetuned/ent_last_layer', 'ent', 'last')
#gather('globalise/SFT-mBERT', 'results/mbert_plots/finetuned/ent_last_layer', 'ent', 'last')

#gather('globertisev02', 'results/glob_plots/base/ent_last_layer', 'ent', 'last')
#gather('xlm-roberta-base', 'results/xlm_plots/base/ent_last_layer', 'ent', 'last')
#gather('bert-base-multilingual-cased', 'results/mbert_plots/base/ent_last_layer', 'ent', 'last')

#gather('globalise/SFT-globertise', 'results/glob_plots/finetuned/srls_last_layer', 'srl', 'last')
#gather('globalise/SFT-XLM-R', 'results/xlm_plots/finetuned/srls_last_layer', 'srl', 'last')
#gather('globalise/SFT-mBERT', 'results/mbert_plots/finetuned/srls_last_layer', 'srl', 'last')


#gather('globertisev02', 'results/glob_plots/base/srls_last_layer', 'srl', 'last')
#gather('xlm-roberta-base', 'results/xlm_plots/base/srls_last_layer', 'srl', 'last')
#gather('bert-base-multilingual-cased', 'results/mbert_plots/base/srls_last_layer', 'srl', 'last')













