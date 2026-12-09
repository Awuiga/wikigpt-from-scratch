import time

import torch
import torch.nn as nn
import yaml

from model import LanguageModel

with open('config.yaml', encoding='utf-8') as file:
    config = yaml.safe_load(file)

vocab_size = config['vocab_size']
embedding_dim = config['embedding_dim']
block_size = config['block_size']
num_heads = config['num_heads']
num_layers = config['num_layers']
batch_size = config['batch_size']
seed = config['seed']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'

torch.manual_seed(seed)

model_manual = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa=False
).to(device)

model_sdpa = LanguageModel(
    vocab_size,
    embedding_dim,
    block_size,
    num_heads,
    num_layers,
    use_sdpa=True
).to(device)

model_sdpa.load_state_dict(model_manual.state_dict())

model_manual.eval()
model_sdpa.eval()

input_ids = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size),
    device=device
)

targets = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size),
    device=device
)

with torch.no_grad():
    logits_manual = model_manual(input_ids)
    logits_sdpa = model_sdpa(input_ids)
    max_diff = (logits_manual - logits_sdpa).abs().max().item()

print('Max difference:', max_diff)

del logits_manual, logits_sdpa


def benchmark_forward(model, input_ids, iterations=50):
    model.eval()

    with torch.no_grad():
        for _ in range(10):
            with torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=use_amp
            ):
                model(input_ids)

        if device == 'cuda':
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        for _ in range(iterations):
            with torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=use_amp
            ):
                model(input_ids)

        if device == 'cuda':
            torch.cuda.synchronize()

        end_time = time.perf_counter()

    return (end_time - start_time) / iterations * 1000


def benchmark_train(model, input_ids, targets, iterations=20):
    model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate']
    )

    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    def train_step():
        optimizer.zero_grad()

        with torch.autocast(
            device_type=device,
            dtype=torch.float16,
            enabled=use_amp
        ):
            logits = model(input_ids)
            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config['max_grad_norm']
        )

        scaler.step(optimizer)
        scaler.update()

    for _ in range(10):
        train_step()

    if device == 'cuda':
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for _ in range(iterations):
        train_step()

    if device == 'cuda':
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    return (end_time - start_time) / iterations * 1000


manual_time = benchmark_forward(model_manual, input_ids)
sdpa_time = benchmark_forward(model_sdpa, input_ids)

speedup = manual_time / sdpa_time

print('\nForward Benchmark')
print('Manual:', manual_time, 'ms')
print('SDPA:', sdpa_time, 'ms')
print('Speedup:', speedup)

manual_train_time = benchmark_train(
    model_manual, input_ids, targets
)

sdpa_train_time = benchmark_train(
    model_sdpa, input_ids, targets
)

train_speedup = manual_train_time / sdpa_train_time

print('\nTraining Benchmark')
print('Manual:', manual_train_time, 'ms')
print('SDPA:', sdpa_train_time, 'ms')
print('Speedup:', train_speedup)