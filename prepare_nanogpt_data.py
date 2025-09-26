"""
Data preparation script for sentiment reasoning with nanoGPT
Converts our processed data to nanoGPT's expected binary format
"""

import os
import pickle
import numpy as np
import pandas as pd
import tiktoken
from pathlib import Path

def prepare_sentiment_data():
    """Convert sentiment reasoning data to nanoGPT format"""
    
    print("🔄 Preparing sentiment reasoning data for nanoGPT...")
    
    # Setup paths
    data_dir = Path('data')
    processed_dir = data_dir / 'processed'
    nanogpt_dir = data_dir / 'nanogpt_format'
    nanogpt_dir.mkdir(exist_ok=True)
    
    # Initialize tokenizer
    enc = tiktoken.get_encoding('gpt2')
    
    # Process each split
    splits = ['train', 'val', 'test']
    
    for split in splits:
        print(f"📝 Processing {split} split...")
        
        # Load processed data
        csv_file = processed_dir / f'{split}.csv'
        df = pd.read_csv(csv_file)
        
        # Create training text in format: "Text: [text] Sentiment: [sentiment] Rationale: [rationale]<|endoftext|>"
        training_texts = []
        
        for _, row in df.iterrows():
            # Create structured training example
            training_text = f"Text: {row['text']} Sentiment: {row['sentiment']} Rationale: {row['rationale']}<|endoftext|>"
            training_texts.append(training_text)
        
        # Combine all texts
        full_text = "".join(training_texts)
        
        # Tokenize
        tokens = enc.encode_ordinary(full_text)
        tokens_np = np.array(tokens, dtype=np.uint16)
        
        # Save binary file
        output_file = nanogpt_dir / f'{split}.bin'
        tokens_np.tofile(output_file)
        
        print(f"   ✅ Saved {len(tokens)} tokens to {output_file}")
        print(f"   📊 {len(df)} examples, {len(tokens)} tokens, {len(full_text)} characters")
    
    # Save metadata
    meta = {
        'vocab_size': enc.n_vocab,
        'itos': {i: enc.decode([i]) for i in range(enc.n_vocab)},
        'stoi': {enc.decode([i]): i for i in range(enc.n_vocab)},
    }
    
    with open(nanogpt_dir / 'meta.pkl', 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"✅ Data preparation complete!")
    print(f"📁 Files created in: {nanogpt_dir}")
    print(f"   - train.bin, val.bin, test.bin")
    print(f"   - meta.pkl")
    
    # Show some statistics
    print(f"\n📊 Dataset Statistics:")
    for split in splits:
        bin_file = nanogpt_dir / f'{split}.bin'
        if bin_file.exists():
            size_mb = bin_file.stat().st_size / 1024 / 1024
            tokens = np.fromfile(bin_file, dtype=np.uint16)
            print(f"   {split}: {len(tokens):,} tokens ({size_mb:.1f} MB)")

if __name__ == "__main__":
    prepare_sentiment_data()