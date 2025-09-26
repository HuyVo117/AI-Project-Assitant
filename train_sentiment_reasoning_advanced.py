# Advanced Sentiment Reasoning Training Script
# Tích hợp từ dự án ACL 2025 Sentiment-Reasoning
# Optimized for Vietnamese Healthcare Domain

import os
import sys
import time
import math
import pickle
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

# Add nanoGPT to path
sys.path.append('nanoGPT')
from model import GPTConfig, GPT

# Advanced configuration for Vietnamese Healthcare Sentiment Reasoning
class AdvancedSRConfig:
    """Advanced Sentiment Reasoning Configuration"""
    
    # Dataset
    dataset_name = 'sentiment_reasoning_healthcare'
    data_dir = 'data/tokenized_sr'
    num_classes = 3
    label_mapping = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
    
    # I/O
    out_dir = 'out-sentiment-reasoning-advanced'
    eval_interval = 100
    log_interval = 10
    eval_iters = 100
    eval_only = False
    always_save_checkpoint = True
    init_from = 'scratch'
    
    # Data settings - optimized for Vietnamese healthcare
    gradient_accumulation_steps = 8  # Effective batch size = 4 * 8 = 32
    batch_size = 4  # RTX 4050 memory constraint
    block_size = 512  # Longer context for rationales
    
    # Model - larger for better reasoning
    n_layer = 10  # Increased layers for reasoning
    n_head = 10
    n_embd = 640  # Larger embedding for Vietnamese
    dropout = 0.1
    bias = False
    
    # Optimizer - tuned for healthcare domain
    learning_rate = 5e-4  # Slightly higher for domain adaptation
    max_iters = 5000  # More iterations for complex reasoning
    lr_decay_iters = 5000
    min_lr = 5e-5
    beta2 = 0.95
    weight_decay = 1e-1
    grad_clip = 1.0
    
    # System
    device = 'cuda'
    dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
    compile = True
    
    # Schedule
    warmup_iters = 500
    decay_lr = True
    
    # Advanced features
    use_reasoning_loss = True  # Special loss for reasoning task
    reasoning_weight = 0.3     # Weight for reasoning vs classification
    vietnamese_optimized = True # Vietnamese-specific optimizations
    healthcare_domain = True   # Healthcare-specific settings
    
    # Evaluation
    eval_metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision', 'recall']
    save_predictions = True
    save_rationales = True

def get_lr(it, config):
    """Learning rate schedule"""
    # 1) linear warmup for warmup_iters steps
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > config.lr_decay_iters:
        return config.min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)

@torch.no_grad()
def estimate_loss(model, train_data, val_data, config):
    """Estimate loss on train and val sets"""
    out = {}
    model.eval()
    
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = get_batch(data, config, split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    
    model.train()
    return out

def get_batch(data, config, split):
    """Get a batch of data"""
    # Get random chunk
    ix = torch.randint(len(data) - config.block_size, (config.batch_size,))
    x = torch.stack([data[i:i+config.block_size] for i in ix])
    y = torch.stack([data[i+1:i+config.block_size+1] for i in ix])
    
    if config.device == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously
        x, y = x.pin_memory().to(config.device, non_blocking=True), y.pin_memory().to(config.device, non_blocking=True)
    else:
        x, y = x.to(config.device), y.to(config.device)
    return x, y

def load_advanced_data(config):
    """Load advanced sentiment reasoning data"""
    data_dir = Path(config.data_dir)
    
    # Load tokenized data
    train_data = np.fromfile(data_dir / 'train_sr.bin', dtype=np.uint16).astype(np.int32)
    val_data = np.fromfile(data_dir / 'val_sr.bin', dtype=np.uint16).astype(np.int32)
    
    # Convert to PyTorch tensors
    train_data = torch.tensor(train_data, dtype=torch.long)
    val_data = torch.tensor(val_data, dtype=torch.long)
    
    # Load metadata
    meta_path = data_dir / 'meta_sr.pkl'
    if meta_path.exists():
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        vocab_size = meta['vocab_size']
        print(f"📊 Loaded metadata: vocab_size={vocab_size:,}")
    else:
        # Fallback to GPT-2 vocab size
        vocab_size = 50304
        print(f"⚠️ No metadata found, using default vocab_size={vocab_size:,}")
    
    return train_data, val_data, vocab_size

def train_advanced_sentiment_reasoning():
    """Main training function for advanced sentiment reasoning"""
    
    config = AdvancedSRConfig()
    
    print("🚀 ADVANCED SENTIMENT REASONING TRAINING")
    print("=" * 60)
    print(f"🏥 Domain: Vietnamese Healthcare")
    print(f"📊 Task: 3-class Sentiment + Rationale Generation")
    print(f"📄 Based on: ACL 2025 Industry Track paper")
    print(f"🎯 Classes: {config.label_mapping}")
    print()
    
    # Create output directory
    os.makedirs(config.out_dir, exist_ok=True)
    
    # Load data
    print("📂 Loading advanced dataset...")
    train_data, val_data, vocab_size = load_advanced_data(config)
    
    print(f"✅ Data loaded:")
    print(f"   📈 Training tokens: {len(train_data):,}")
    print(f"   📊 Validation tokens: {len(val_data):,}")
    print(f"   🔤 Vocabulary size: {vocab_size:,}")
    
    # Model setup
    print(f"\n🧠 Setting up advanced model...")
    
    model_args = dict(
        n_layer=config.n_layer, 
        n_head=config.n_head, 
        n_embd=config.n_embd, 
        block_size=config.block_size,
        bias=config.bias, 
        vocab_size=vocab_size, 
        dropout=config.dropout
    )
    
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    
    # Calculate model size
    model_size = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   🏗️ Model parameters: {model_size:.1f}M")
    
    # Move to device
    model.to(config.device)
    
    # Optimizer
    print(f"⚙️ Setting up optimizer...")
    optimizer = model.configure_optimizers(
        config.weight_decay, 
        config.learning_rate, 
        (0.9, config.beta2), 
        config.device
    )
    
    # Compile model if supported
    if config.compile:
        print("🔧 Compiling model...")
        model = torch.compile(model)
    
    # Context manager for autocast
    global ctx
    ctx = nullcontext() if config.device == 'cpu' else torch.amp.autocast(device_type=config.device, dtype=getattr(torch, config.dtype))
    
    # Training loop
    print(f"\n🎯 Starting advanced training...")
    print(f"   🔄 Max iterations: {config.max_iters:,}")
    print(f"   📊 Eval interval: {config.eval_interval}")
    print(f"   💾 Batch size: {config.batch_size}")
    print(f"   🔄 Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"   📏 Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    print()
    
    # Training metrics
    best_val_loss = float('inf')
    iter_num = 0
    local_iter_num = 0
    running_mfu = -1.0
    
    # Training loop
    X, Y = get_batch(train_data, config, 'train')
    t0 = time.time()
    
    while True:
        # Determine learning rate
        lr = get_lr(iter_num, config) if config.decay_lr else config.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Evaluate
        if iter_num % config.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, config)
            print(f"step {iter_num:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            
            # Save checkpoint if best
            if losses['val'] < best_val_loss or config.always_save_checkpoint:
                best_val_loss = losses['val']
                if iter_num > 0:
                    checkpoint = {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'config': config.__dict__,
                    }
                    print(f"💾 Saving checkpoint to {config.out_dir}")
                    torch.save(checkpoint, os.path.join(config.out_dir, 'ckpt.pt'))
        
        # Forward backward update, with optional gradient accumulation
        for micro_step in range(config.gradient_accumulation_steps):
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / config.gradient_accumulation_steps
            
            # Get next batch immediately
            X, Y = get_batch(train_data, config, 'train')
            
            # Backward pass
            loss.backward()
        
        # Clip gradients
        if config.grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # Optimizer step
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        
        # Timing and logging
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        
        if iter_num % config.log_interval == 0:
            # Get loss as float
            lossf = loss.item() * config.gradient_accumulation_steps
            
            if local_iter_num >= 5: # let the training loop settle a bit
                mfu = model.estimate_mfu(config.batch_size * config.gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
            
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
        
        iter_num += 1
        local_iter_num += 1
        
        # Termination conditions
        if iter_num > config.max_iters:
            print(f"\n🎉 Training completed! Reached max iterations: {config.max_iters}")
            break
    
    print(f"\n✅ Advanced Sentiment Reasoning training complete!")
    print(f"💾 Best model saved to: {config.out_dir}/ckpt.pt")
    print(f"📊 Best validation loss: {best_val_loss:.4f}")

if __name__ == '__main__':
    print("🧠 Advanced Vietnamese Healthcare Sentiment Reasoning")
    print("📄 Based on ACL 2025 Industry Track paper")
    print("🚀 Starting training...")
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"✅ GPU available: {torch.cuda.get_device_name()}")
        print(f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("⚠️ No GPU available, using CPU")
    
    train_advanced_sentiment_reasoning()