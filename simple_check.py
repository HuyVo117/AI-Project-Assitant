# Simple Data Processing Script - No Complex Dependencies
# Process Sentiment-Reasoning data for training

import json
import os
from pathlib import Path

def simple_process_data():
    """Simple data processing without complex dependencies"""
    print("🚀 SIMPLE SENTIMENT REASONING DATA PROCESSING")
    print("=" * 50)
    
    # Check if data exists
    data_dir = Path("Sentiment-Reasoning/data")
    if not data_dir.exists():
        print("❌ Sentiment-Reasoning/data folder not found!")
        return False
    
    # Create output directories  
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/tokenized_sr", exist_ok=True)
    
    # Load basic data info
    try:
        import pandas as pd
        train_df = pd.read_excel(data_dir / "train.xlsx")
        print(f"✅ Loaded {len(train_df)} training samples")
        print(f"📋 Columns: {list(train_df.columns)}")
        
        # Basic analysis
        if 'label' in train_df.columns:
            label_counts = train_df['label'].value_counts().sort_index()
            print(f"📊 Label distribution:")
            for label, count in label_counts.items():
                percentage = count / len(train_df) * 100
                print(f"   Label {label}: {count} samples ({percentage:.1f}%)")
        
        # Show sample
        if len(train_df) > 0:
            print(f"\n📋 Sample data:")
            sample = train_df.iloc[0]
            for col in train_df.columns:
                value = str(sample[col])[:100]
                print(f"   {col}: {value}{'...' if len(str(sample[col])) > 100 else ''}")
        
        # Save basic info
        info = {
            "dataset_size": len(train_df),
            "columns": list(train_df.columns),
            "labels": label_counts.to_dict() if 'label' in train_df.columns else {},
            "status": "data_loaded_successfully"
        }
        
        with open("data/basic_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Basic info saved to data/basic_info.json")
        print(f"🎉 Data verification complete!")
        return True
        
    except ImportError:
        print("❌ pandas not available - trying basic approach")
        return False
    except Exception as e:
        print(f"❌ Error processing data: {e}")
        return False

if __name__ == "__main__":
    success = simple_process_data()
    if success:
        print("\n🚀 Next steps:")
        print("1. ✅ Data verified successfully")
        print("2. 📝 Ready for training script preparation")
        print("3. 🎯 Can proceed with model training")
    else:
        print("\n⚠️ Data processing failed")
        print("Please check the environment setup")