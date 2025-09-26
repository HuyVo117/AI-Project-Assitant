# nanoGPT Training Configuration for Sentiment Reasoning
# Optimized for RTX 4050 (6GB VRAM)

import torch
import time

# I/O settings  
out_dir = 'out-sentiment-reasoning'
eval_interval = 250
log_interval = 10
eval_iters = 200
eval_only = False  # set to True to only evaluate
always_save_checkpoint = True
init_from = 'scratch'  # 'scratch' or 'resume' or 'gpt2*'

# Data settings
dataset = 'sentiment_reasoning'
gradient_accumulation_steps = 8  # Increase to simulate larger batch sizes
batch_size = 4  # Reduced for 6GB VRAM
block_size = 512  # Context length

# Model settings - Smaller model for GPU constraints
n_layer = 8  # Reduced from 12
n_head = 8
n_embd = 512  # Reduced from 768
dropout = 0.1
bias = False

# Learning rate and schedule
learning_rate = 3e-4
max_iters = 10000
lr_decay_iters = 10000
min_lr = 3e-5
beta2 = 0.95
weight_decay = 1e-1
grad_clip = 1.0

# System settings
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True  # Use PyTorch 2.0 compile

# Logging
wandb_log = True
wandb_project = 'sentiment-reasoning'
wandb_run_name = 'nanogpt-sentiment-' + str(int(time.time()))

# Additional settings for sentiment reasoning
warmup_iters = 1000
decay_lr = True