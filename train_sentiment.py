#!/usr/bin/env python3
"""
Quick Training Script for Sentiment Reasoning with nanoGPT
Optimized for RTX 4050 (6GB VRAM)
"""

import os
import sys
import time
import math
import pickle
from pathlib import Path
from contextlib import nullcontext

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add nanoGPT to path
sys.path.append('nanoGPT')
from nanoGPT.model import GPTConfig, GPT

def main():
    print("🚀 Starting nanoGPT Sentiment Reasoning Training")
    print("=" * 60)
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ CUDA not available. Please ensure GPU setup is correct.")
        return
    
    print(f"✅ GPU: {torch.cuda.get_device_name()}")
    print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Configuration (optimized for RTX 4050)
    config = {
        # I/O
        'out_dir': 'out-sentiment-reasoning',
        'eval_interval': 100,
        'log_interval': 10,
        'eval_iters': 50,
        'eval_only': False,
        'always_save_checkpoint': True,
        'init_from': 'scratch',
        
        # Data
        'gradient_accumulation_steps': 8,  # Simulate larger batch
        'batch_size': 4,  # Small for 6GB VRAM
        'block_size': 256,  # Reduced context length
        
        # Model (smaller for memory efficiency)
        'n_layer': 6,
        'n_head': 6,
        'n_embd': 384,
        'dropout': 0.1,
        'bias': False,
        
        # Optimizer
        'learning_rate': 6e-4,
        'max_iters': 2000,  # Quick training
        'lr_decay_iters': 2000,
        'min_lr': 6e-5,
        'beta2': 0.95,
        'weight_decay': 1e-1,
        'grad_clip': 1.0,
        
        # System  
        'device': 'cuda',
        'dtype': 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16',
        'compile': True,
        
        # Schedule
        'warmup_iters': 100,
        'decay_lr': True
    }
    
    print(f"⚙️  Configuration:")
    print(f"   Model: {config['n_layer']} layers, {config['n_head']} heads, {config['n_embd']} dim")
    print(f"   Batch: {config['batch_size']} x {config['gradient_accumulation_steps']} = {config['batch_size'] * config['gradient_accumulation_steps']} effective")
    print(f"   Context: {config['block_size']} tokens")
    print(f"   Iterations: {config['max_iters']}")
    
    # Create output directory
    os.makedirs(config['out_dir'], exist_ok=True)
    
    # Prepare data if needed
    prepare_data_if_needed()
    
    # Load data
    data_dir = Path('data/nanogpt_format')
    if not data_dir.exists():
        print("❌ Training data not found. Please run data preparation first.")
        return
    
    train_data = np.fromfile(data_dir / 'train.bin', dtype=np.uint16)
    val_data = np.fromfile(data_dir / 'val.bin', dtype=np.uint16)
    
    with open(data_dir / 'meta.pkl', 'rb') as f:
        meta = pickle.load(f)
    
    vocab_size = meta['vocab_size']
    
    print(f"📊 Data loaded:")
    print(f"   Train tokens: {len(train_data):,}")
    print(f"   Val tokens: {len(val_data):,}")
    print(f"   Vocabulary: {vocab_size:,}")
    
    # Initialize model
    print(f"🏗️  Initializing model...")
    
    model_args = dict(
        n_layer=config['n_layer'],
        n_head=config['n_head'],
        n_embd=config['n_embd'],
        block_size=config['block_size'],
        bias=config['bias'],
        vocab_size=vocab_size,
        dropout=config['dropout']
    )
    
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    model.to(config['device'])
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,} (~{total_params * 2 / 1024**2:.1f} MB)")
    
    # Setup training
    print(f"⚙️  Setting up training...")
    
    # Optimizer
    optimizer = model.configure_optimizers(
        weight_decay=config['weight_decay'],
        learning_rate=config['learning_rate'],
        betas=(0.9, config['beta2']),
        device_type=config['device']
    )
    
    # Learning rate scheduler
    def get_lr(it):
        if it < config['warmup_iters']:
            return config['learning_rate'] * it / config['warmup_iters']
        if it > config['lr_decay_iters']:
            return config['min_lr']
        decay_ratio = (it - config['warmup_iters']) / (config['lr_decay_iters'] - config['warmup_iters'])
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return config['min_lr'] + coeff * (config['learning_rate'] - config['min_lr'])
    
    # Data utilities
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - config['block_size'], (config['batch_size'],))
        x = torch.stack([torch.from_numpy((data[i:i+config['block_size']]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+config['block_size']]).astype(np.int64)) for i in ix])
        x, y = x.to(config['device']), y.to(config['device'])
        return x, y
    
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(config['eval_iters'])
            for k in range(config['eval_iters']):
                X, Y = get_batch(split)
                with ctx:
                    logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out
    
    # Mixed precision context
    ctx = nullcontext() if config['device'] == 'cpu' else torch.amp.autocast(device_type=config['device'], dtype=torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=(config['dtype'] == 'float16'))
    
    # Compile model
    if config['compile']:
        print(f"🔥 Compiling model...")
        model = torch.compile(model)
    
    # Training loop
    print(f"🚀 Starting training...")
    
    best_val_loss = 1e9
    training_start = time.time()
    
    pbar = tqdm(range(config['max_iters']), desc="Training")
    
    for iter_num in pbar:
        # Learning rate schedule
        lr = get_lr(iter_num) if config['decay_lr'] else config['learning_rate']
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Evaluation
        if iter_num % config['eval_interval'] == 0 or iter_num == config['max_iters'] - 1:
            losses = estimate_loss()
            
            pbar.set_postfix({
                'train': f"{losses['train']:.4f}",
                'val': f"{losses['val']:.4f}",
                'lr': f"{lr:.2e}"
            })
            
            # Save checkpoint
            if losses['val'] < best_val_loss or config['always_save_checkpoint']:
                best_val_loss = losses['val']
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                torch.save(checkpoint, os.path.join(config['out_dir'], 'ckpt.pt'))
        
        # Training step
        for micro_step in range(config['gradient_accumulation_steps']):
            X, Y = get_batch('train')
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / config['gradient_accumulation_steps']
            scaler.scale(loss).backward()
        
        # Gradient clipping and optimizer step
        if config['grad_clip'] != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    
    training_time = time.time() - training_start
    
    # Final results
    print(f"\n🎉 Training Complete!")
    print(f"   Time: {training_time/60:.1f} minutes")
    print(f"   Best validation loss: {best_val_loss:.4f}")
    print(f"   Model saved in: {config['out_dir']}")
    
    # Quick sampling test
    print(f"\n🧪 Testing model...")
    test_sampling(config, model_args)

def prepare_data_if_needed():
    """Prepare data if not already in nanoGPT format"""
    nanogpt_dir = Path('data/nanogpt_format')
    
    if not nanogpt_dir.exists() or not (nanogpt_dir / 'train.bin').exists():
        print("📊 Preparing data for nanoGPT format...")
        
        # Check if processed data exists
        processed_dir = Path('data/processed')
        if not processed_dir.exists():
            print("⚠️  No processed data found. Creating sample data...")
            create_sample_data()
        
        # Run data preparation
        try:
            exec(open('prepare_nanogpt_data.py').read())
            print("✅ Data preparation complete!")
        except Exception as e:
            print(f"❌ Data preparation failed: {e}")
            create_minimal_data()

def create_sample_data():
    """Create minimal sample data for testing"""
    print("🔧 Creating sample sentiment data...")
    
    # Create directories
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    # Sample data
    sample_data = []
    
    # Positive examples
    for i in range(100):
        sample_data.append({
            'id': i,
            'text': f'This is a great positive example {i}. I really love it!',
            'sentiment': 'positive',
            'rationale': 'Words like "great", "love" indicate positive sentiment.'
        })
    
    # Negative examples  
    for i in range(100, 200):
        sample_data.append({
            'id': i,
            'text': f'This is a terrible negative example {i}. I hate it!',
            'sentiment': 'negative', 
            'rationale': 'Words like "terrible", "hate" indicate negative sentiment.'
        })
    
    # Create DataFrame and save splits
    df = pd.DataFrame(sample_data)
    
    # Simple split
    train_df = df[:160]  # 80%
    val_df = df[160:180]  # 10%
    test_df = df[180:]   # 10%
    
    train_df.to_csv('data/processed/train.csv', index=False)
    val_df.to_csv('data/processed/val.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    
    print(f"✅ Created sample data: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")

def create_minimal_data():
    """Create minimal binary data directly"""
    print("🔧 Creating minimal training data...")
    
    import tiktoken
    
    Path('data/nanogpt_format').mkdir(parents=True, exist_ok=True)
    
    enc = tiktoken.get_encoding('gpt2')
    
    # Create simple training text
    text = "Text: I love this movie. Sentiment: positive Rationale: The word 'love' indicates positive sentiment.<|endoftext|>" * 100
    
    tokens = enc.encode_ordinary(text)
    tokens_np = np.array(tokens, dtype=np.uint16)
    
    # Save train and val
    tokens_np.tofile('data/nanogpt_format/train.bin')
    tokens_np[:len(tokens_np)//2].tofile('data/nanogpt_format/val.bin')
    
    # Save metadata
    meta = {
        'vocab_size': enc.n_vocab,
        'itos': {i: enc.decode([i]) for i in range(min(1000, enc.n_vocab))},
        'stoi': {enc.decode([i]): i for i in range(min(1000, enc.n_vocab))},
    }
    
    with open('data/nanogpt_format/meta.pkl', 'wb') as f:
        pickle.dump(meta, f)
    
    print("✅ Minimal data created!")

def test_sampling(config, model_args):
    """Quick sampling test"""
    try:
        import tiktoken
        
        # Load checkpoint
        checkpoint_path = os.path.join(config['out_dir'], 'ckpt.pt')
        if not os.path.exists(checkpoint_path):
            print("❌ No checkpoint found for sampling")
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=config['device'])
        
        # Create model
        gptconf = GPTConfig(**checkpoint['model_args'])
        model = GPT(gptconf)
        model.load_state_dict(checkpoint['model'])
        model.to(config['device'])
        model.eval()
        
        # Test prompt
        enc = tiktoken.get_encoding('gpt2')
        prompt = "Text: This movie is amazing. Sentiment:"
        
        tokens = enc.encode(prompt)
        tokens = torch.tensor(tokens, dtype=torch.long, device=config['device'])[None, ...]
        
        with torch.no_grad():
            ctx = torch.amp.autocast(device_type=config['device'], dtype=torch.float16)
            with ctx:
                generated = model.generate(tokens, max_new_tokens=50, temperature=0.8, top_k=40)
        
        result = enc.decode(generated[0].tolist())
        print(f"🎯 Sample generation:")
        print(f"   {result}")
        
    except Exception as e:
        print(f"⚠️  Sampling test failed: {e}")

if __name__ == "__main__":
    main()