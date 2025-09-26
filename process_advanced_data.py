# Advanced Sentiment Reasoning Data Processing Script
# Tích hợp từ dự án ACL 2025 Sentiment-Reasoning
# Runs the notebook content as a Python script

import os
import sys
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch
import tiktoken
from tqdm import tqdm

def main():
    print("🚀 ADVANCED SENTIMENT REASONING DATA PROCESSING")
    print("=" * 60)
    print("🏥 Domain: Vietnamese Healthcare")
    print("📊 Task: 3-class Sentiment + Rationale Generation") 
    print("📄 Based on: ACL 2025 Industry Track paper")
    print()
    
    # Create data directories
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/tokenized_sr', exist_ok=True)
    
    # Load real data from Sentiment-Reasoning project
    print("📂 Loading Sentiment-Reasoning data...")
    sr_data_dir = Path('Sentiment-Reasoning/data')
    
    if not sr_data_dir.exists():
        print(f"❌ Error: {sr_data_dir} not found!")
        print("Please make sure the Sentiment-Reasoning folder exists in the current directory.")
        return
    
    try:
        train_df = pd.read_excel(sr_data_dir / 'train.xlsx')
        print(f"✅ Loaded training data: {len(train_df)} samples")
        
        if (sr_data_dir / 'test.xlsx').exists():
            test_df = pd.read_excel(sr_data_dir / 'test.xlsx')
            print(f"✅ Loaded test data: {len(test_df)} samples")
        else:
            # Split train data to create test set
            train_df, test_df = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label'])
            print(f"✅ Created test split: {len(test_df)} samples")
            
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    print(f"📋 Columns: {train_df.columns.tolist()}")
    
    # Label mapping for healthcare sentiment
    label_mapping = {
        0: "NEGATIVE",  # Negative health outcomes
        1: "NEUTRAL",   # Neutral/informational
        2: "POSITIVE"   # Positive health outcomes
    }
    
    # Save label mapping
    with open('data/label_mapping.json', 'w', encoding='utf-8') as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=2)
    print(f"✅ Label mapping saved: {label_mapping}")
    
    # Analyze data
    print(f"\n📊 DATASET ANALYSIS")
    print("=" * 50)
    label_counts = train_df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        percentage = count / len(train_df) * 100
        print(f"   Label {label} ({label_mapping[label]}): {count} samples ({percentage:.1f}%)")
    
    # Text statistics
    train_df['text_length'] = train_df['text'].str.len()
    train_df['rationale_length'] = train_df['human_justification'].str.len()
    
    print(f"\n📏 Text Statistics:")
    print(f"   Average text length: {train_df['text_length'].mean():.1f} characters")
    print(f"   Average rationale length: {train_df['rationale_length'].mean():.1f} characters")
    print(f"   Max text length: {train_df['text_length'].max()} characters")
    
    # Show samples
    print(f"\n🇻🇳 VIETNAMESE HEALTHCARE SAMPLES")
    print("=" * 60)
    for i in range(min(3, len(train_df))):
        sample = train_df.iloc[i]
        print(f"\n📋 Sample {i+1}:")
        print(f"   📝 Text: {sample['text'][:150]}{'...' if len(sample['text']) > 150 else ''}")
        print(f"   🏷️  Label: {sample['label']} ({label_mapping.get(sample['label'], 'Unknown')})")
        print(f"   💭 Rationale: {sample['human_justification'][:100]}{'...' if len(sample['human_justification']) > 100 else ''}")
        print("-" * 60)
    
    # Prepare sentiment reasoning data
    print(f"\n🔄 Preparing data in Sentiment-Reasoning format...")
    
    def prepare_sentiment_reasoning_data(df, label_mapping):
        prepared_data = []
        for _, row in df.iterrows():
            text = row['text'].strip()
            label_name = label_mapping.get(row['label'], 'Unknown')
            rationale = row['human_justification'].strip()
            
            # Training format for nanoGPT
            training_text = f"""Phân tích cảm xúc của đoạn văn bản y tế sau:
Text: {text}
Sentiment: {label_name}
Rationale: {rationale}"""
            
            # Instruction format
            instruction = "Hãy phân tích cảm xúc của đoạn văn bản y tế và giải thích lý do."
            input_text = f"Text: {text}"
            output_text = f"Sentiment: {label_name}\nRationale: {rationale}"
            
            prepared_data.append({
                'id': len(prepared_data),
                'text': text,
                'label': row['label'],
                'label_name': label_name,
                'rationale': rationale,
                'training_text': training_text,
                'instruction': instruction,
                'input': input_text,
                'output': output_text
            })
        
        return pd.DataFrame(prepared_data)
    
    # Prepare all datasets
    train_prepared = prepare_sentiment_reasoning_data(train_df, label_mapping)
    test_prepared = prepare_sentiment_reasoning_data(test_df, label_mapping)
    
    # Create validation split
    train_split, val_split = train_test_split(
        train_prepared, 
        test_size=0.1, 
        random_state=42, 
        stratify=train_prepared['label']
    )
    
    print(f"✅ Data preparation complete:")
    print(f"   📈 Training: {len(train_split)} samples")
    print(f"   📊 Validation: {len(val_split)} samples") 
    print(f"   🧪 Test: {len(test_prepared)} samples")
    
    # Save processed data
    data_dir = Path('data/processed')
    train_split.to_csv(data_dir / 'train_sr.csv', index=False)
    val_split.to_csv(data_dir / 'val_sr.csv', index=False)
    test_prepared.to_csv(data_dir / 'test_sr.csv', index=False)
    print(f"💾 Saved processed data to {data_dir}")
    
    # Tokenization
    print(f"\n🔤 Advanced Tokenization for Vietnamese Healthcare...")
    
    # Initialize tokenizer
    encoding = tiktoken.get_encoding('gpt2')
    print(f"   Using tokenizer: {encoding.name}")
    print(f"   Vocabulary size: {encoding.n_vocab:,}")
    
    def create_advanced_tokenized_data(df, encoding, max_length=512):
        tokenized_data = []
        print(f"   Processing {len(df)} samples...")
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizing"):
            text = row['training_text']
            text_with_tokens = f"<|startoftext|>{text}<|endoftext|>"
            
            try:
                tokens = encoding.encode(text_with_tokens)
            except Exception as e:
                print(f"Warning: Tokenization failed for sample {idx}: {e}")
                tokens = encoding.encode(text[:500])
            
            if len(tokens) > max_length:
                tokens = tokens[:max_length]
                end_token = encoding.encode('<|endoftext|>')[0]
                tokens[-1] = end_token
            
            tokenized_data.append({
                'id': row['id'],
                'tokens': tokens,
                'length': len(tokens),
                'label': row['label'],
                'label_name': row['label_name'],
                'original_text': row['text'],
                'rationale': row['rationale']
            })
        
        return tokenized_data
    
    # Tokenize all splits
    tokenized_splits = {}
    splits = {
        'train': train_split,
        'val': val_split,
        'test': test_prepared
    }
    
    for split_name, split_data in splits.items():
        print(f"\n📝 Tokenizing {split_name} set...")
        tokenized = create_advanced_tokenized_data(split_data, encoding, max_length=512)
        tokenized_splits[split_name] = tokenized
        
        lengths = [item['length'] for item in tokenized]
        print(f"   Records: {len(tokenized)}")
        print(f"   Avg tokens: {np.mean(lengths):.1f}")
        print(f"   Max tokens: {np.max(lengths)}")
        print(f"   Min tokens: {np.min(lengths)}")
    
    # Save tokenized data
    print(f"\n💾 Saving advanced tokenized data...")
    tokenized_dir = Path('data/tokenized_sr')
    
    for split_name, tokenized_data in tokenized_splits.items():
        # Save as JSON
        json_file = tokenized_dir / f"{split_name}_tokenized_sr.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(tokenized_data, f, indent=2, ensure_ascii=False)
        
        # Save as PyTorch tensor for nanoGPT
        all_tokens = []
        for item in tokenized_data:
            all_tokens.extend(item['tokens'])
            all_tokens.append(encoding.encode('<|endoftext|>')[0])
        
        tokens_tensor = torch.tensor(all_tokens, dtype=torch.long)
        torch_file = tokenized_dir / f"{split_name}_tokens_sr.pt"
        torch.save(tokens_tensor, torch_file)
        
        # Save as binary for nanoGPT compatibility
        tokens_np = np.array(all_tokens, dtype=np.uint16)
        bin_file = tokenized_dir / f"{split_name}_sr.bin"
        tokens_np.tofile(bin_file)
        
        print(f"   ✅ Saved {split_name}: {len(tokenized_data)} records, {len(all_tokens):,} tokens")
        print(f"      📄 JSON: {json_file}")
        print(f"      ⚡ PyTorch: {torch_file}")
        print(f"      🔢 Binary: {bin_file}")
    
    # Save metadata
    advanced_meta = {
        'vocab_size': encoding.n_vocab,
        'encoding_name': encoding.name,
        'label_mapping': label_mapping,
        'dataset_info': {
            'name': 'Sentiment-Reasoning Healthcare',
            'domain': 'Healthcare',
            'language': 'Vietnamese',
            'paper': 'ACL 2025 Industry Track',
            'classes': 3,
            'task': 'Sentiment Reasoning'
        },
        'splits': {
            'train': len(tokenized_splits['train']),
            'val': len(tokenized_splits['val']),
            'test': len(tokenized_splits['test'])
        },
        'max_length': 512,
        'format': 'training_text',
        'special_tokens': ['<|startoftext|>', '<|endoftext|>']
    }
    
    # Save metadata
    meta_file = tokenized_dir / 'meta_sr.pkl'
    with open(meta_file, 'wb') as f:
        pickle.dump(advanced_meta, f)
    
    meta_json_file = tokenized_dir / 'meta_sr.json'
    with open(meta_json_file, 'w', encoding='utf-8') as f:
        json.dump(advanced_meta, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Advanced metadata saved:")
    print(f"   🗃️ Pickle: {meta_file}")
    print(f"   📋 JSON: {meta_json_file}")
    
    # Final summary
    print(f"\n🎉 ADVANCED DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print(f"✅ Vietnamese Healthcare Sentiment Reasoning dataset ready")
    print(f"✅ Based on ACL 2025 Industry Track paper")
    print(f"✅ 3-class classification: Negative/Neutral/Positive")
    print(f"✅ Includes human rationales for explainable AI")
    print(f"✅ Optimized for GPT-style training")
    
    print(f"\n📊 Final Dataset Statistics:")
    for split_name, count in advanced_meta['splits'].items():
        tokens_file = tokenized_dir / f"{split_name}_sr.bin"
        if tokens_file.exists():
            size_mb = tokens_file.stat().st_size / 1024 / 1024
            tokens_data = np.fromfile(tokens_file, dtype=np.uint16)
            print(f"   {split_name.upper()}: {count} samples, {len(tokens_data):,} tokens ({size_mb:.1f} MB)")
    
    print(f"\n🚀 Ready for advanced training with real healthcare data!")
    print(f"💡 Next step: Run 'python train_sentiment_reasoning_advanced.py'")

if __name__ == "__main__":
    main()