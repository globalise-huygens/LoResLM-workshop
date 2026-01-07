import torch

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
        if token not in ['[CLS]', '[SEP]', '<s>', '</s>', '<pad>', '[PAD]']:
            valid_embeddings.append(last_hidden_state[i])

    if not valid_embeddings:
        raise ValueError("No valid tokens found for embedding.")

    # Average embeddings of valid tokens to get a single vector
    sequence_embedding = torch.stack(valid_embeddings).mean(dim=0)

    return sequence_embedding


def get_sequence_embedding_layer_range(tokens, model, tokenizer, layer_start, layer_end):
    """
    Get sequence embedding by averaging over a range of layers.

    Args:
        tokens: list of tokens (words)
        model: BERT/RoBERTa model
        tokenizer: corresponding tokenizer
        layer_start: first layer to include (inclusive)
        layer_end: last layer to include (inclusive)

    Returns:
        embedding vector averaged across specified layers
    """

    text = " ".join(tokens)
    inputs = tokenizer(text, return_tensors='pt', return_attention_mask=True)

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    input_ids = inputs['input_ids'].squeeze(0)
    tokens_ids = tokenizer.convert_ids_to_tokens(input_ids)

    # Collect embeddings from all layers in range
    layer_embeddings = []

    for layer_idx in range(layer_start, layer_end + 1):
        hidden_state = outputs.hidden_states[layer_idx].squeeze(0)

        # Exclude special tokens
        valid_embeddings = []
        for i, token in enumerate(tokens_ids):
            if token not in ['[CLS]', '[SEP]', '<s>', '</s>', '<pad>', '[PAD]']:
                valid_embeddings.append(hidden_state[i])

        if valid_embeddings:
            # Average across tokens for this layer
            layer_embedding = torch.stack(valid_embeddings).mean(dim=0)
            layer_embeddings.append(layer_embedding)

    if not layer_embeddings:
        raise ValueError("No valid embeddings found.")

    # Average across layers
    averaged_embedding = torch.stack(layer_embeddings).mean(dim=0)

    return averaged_embedding
