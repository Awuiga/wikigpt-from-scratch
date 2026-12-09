from pathlib import Path

import torch
import yaml

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

with open('config.yaml', encoding = 'utf-8')as file:
    config = yaml.safe_load(file)

dataset_name = config['dataset_name']
dataset_config = config['dataset_config']
vocab_size = config['vocab_size']
seed = config['seed']
max_train_tokens = config['max_train_tokens']

dataset = load_dataset(dataset_name, dataset_config)

train_data = dataset['train']
val_data = dataset['validation']
test_data = dataset['test']

tokenizer = Tokenizer(BPE(unk_token = '[UNK]'))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space = False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size = vocab_size,
    min_frequency = 2,
    special_tokens = ['[PAD]', '[UNK]', '[BOS]', '[EOS]'],
    initial_alphabet = ByteLevel.alphabet()
)

train_texts  = []
for text in train_data['text']:
    if text.strip():
        train_texts.append(text)

val_texts = []
for text in val_data['text']:
    if text.strip():
        val_texts.append(text)

test_texts = []
for text in test_data['text']:
    if text.strip():
        test_texts.append(text)

tokenizer.train_from_iterator(train_texts, trainer)
Path('data').mkdir(exist_ok = True)
tokenizer.save('data/tokenizer.json')

def encode_data(texts, tokenizer, max_tokens = None):
    ids = []
    eos_id = tokenizer.token_to_id('[EOS]')
    for text in texts:
        encoded = tokenizer.encode(text)
        ids.extend(encoded.ids)
        ids.append(eos_id)
        if max_tokens is not None and len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    ids = torch.tensor(ids, dtype = torch.long)
    return ids

train_ids = encode_data(
    train_texts,
    tokenizer,
    max_tokens = max_train_tokens
)
torch.save(train_ids, 'data/train_ids.pt')

val_ids = encode_data(
    val_texts,
    tokenizer,
    max_tokens = None
)
torch.save(val_ids, 'data/val_ids.pt')

test_ids = encode_data(
    test_texts,
    tokenizer,
    max_tokens = None
)
torch.save(test_ids, 'data/test_ids.pt')
