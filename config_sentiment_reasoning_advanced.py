# Advanced Sentiment Reasoning Configuration
# Based on ACL 2025 Sentiment-Reasoning paper
# Optimized for Vietnamese Healthcare Domain

import torch

# Dataset configuration
dataset_name = 'sentiment_reasoning_healthcare'
data_dir = 'data/tokenized_sr'
num_classes = 3
label_mapping = {0: 'NEGATIVE', 1: 'NEUTRAL', 2: 'POSITIVE'}

# I/O configuration
out_dir = 'out-sentiment-reasoning-advanced'
eval_interval = 100
log_interval = 10
eval_iters = 100
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'

# Data settings - optimized for Vietnamese healthcare
gradient_accumulation_steps = 8
batch_size = 4
block_size = 512

# Model architecture - optimized for reasoning
n_layer = 10
n_head = 10
n_embd = 640
dropout = 0.1
bias = False

# Optimizer settings - tuned for healthcare domain
learning_rate = 0.0005
max_iters = 5000
lr_decay_iters = 5000
min_lr = 5e-05
beta2 = 0.95
weight_decay = 0.1
grad_clip = 1.0

# System configuration
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
compile = True

# Learning rate schedule
warmup_iters = 500
decay_lr = True

# Advanced features for sentiment reasoning
use_reasoning_loss = True
reasoning_weight = 0.3
vietnamese_optimized = True
healthcare_domain = True

# Evaluation metrics
eval_metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision', 'recall']
save_predictions = True
save_rationales = True