# 🚀 Sentiment Reasoning Training with nanoGPT - Complete Guide

This guide shows you how to train a sentiment reasoning model using nanoGPT framework with your RTX 4050 GPU.

## 📋 Quick Start Commands

### 1. Navigate to Project Directory
```powershell
cd "sentiment_reasoning_project"
```

### 2. Activate Virtual Environment (if not already active)
```powershell
. ..\.venv\Scripts\Activate.ps1
```

### 3. Run Training (Choose One Method)

#### Method A: Quick Training Script
```powershell
python train_sentiment.py
```

#### Method B: Use Original nanoGPT with Custom Config
```powershell
python nanoGPT/train.py config_sentiment_reasoning.py
```

#### Method C: Interactive Jupyter Notebook
```powershell
jupyter notebook 03_train_nanogpt.ipynb
```

## 🔧 GPU Optimization Settings

### For RTX 4050 (6GB VRAM):
- **Batch Size**: 4 (small to fit in memory)
- **Gradient Accumulation**: 8 steps (simulates batch size of 32)
- **Model Size**: 6-8 layers, 384-512 embedding dimension
- **Context Length**: 256-512 tokens
- **Mixed Precision**: FP16/BF16 for memory efficiency

### Memory Usage Estimation:
```
Model (50M params):     ~100 MB
Activations (batch=4):  ~200 MB  
Gradients:              ~100 MB
Optimizer states:       ~200 MB
Total:                  ~600 MB (safe for 6GB)
```

## 📊 Training Process

### Step 1: Data Preparation
The training will automatically:
1. Check for processed data in `data/processed/`
2. Convert to nanoGPT binary format in `data/nanogpt_format/`
3. Create train.bin, val.bin, test.bin files

### Step 2: Model Training
Training includes:
- ✅ Automatic mixed precision (AMP)
- ✅ Learning rate scheduling with warmup
- ✅ Gradient clipping for stability  
- ✅ Model checkpointing
- ✅ Validation monitoring

### Step 3: Progress Monitoring
```
Training: 100%|████████| 2000/2000 [15:23<00:00, train=2.156, val=2.089, lr=3.2e-05]
```

## 🎯 Expected Results

### Training Metrics:
- **Initial Loss**: ~8-10 (random initialization)
- **After 500 iterations**: ~4-6 
- **After 2000 iterations**: ~2-4
- **Training Time**: ~15-30 minutes

### Model Capabilities:
The trained model should learn to:
1. **Classify Sentiment**: positive/negative/neutral
2. **Generate Rationales**: Explain reasoning behind sentiment
3. **Follow Format**: "Text: ... Sentiment: ... Rationale: ..."

## 🧪 Testing Your Model

### Sample Prompts:
```python
prompts = [
    "Text: The movie was absolutely fantastic. Sentiment:",
    "Text: This product broke immediately. Sentiment:", 
    "Text: The service was okay. Sentiment:"
]
```

### Expected Output:
```
Text: The movie was absolutely fantastic. Sentiment: positive Rationale: The word "fantastic" indicates strong positive sentiment.
```

## ⚡ Performance Tips

### 1. Monitor GPU Usage
```powershell
nvidia-smi -l 1  # Update every second
```

### 2. Adjust Batch Size
If you see "CUDA out of memory":
- Reduce `batch_size` from 4 to 2
- Increase `gradient_accumulation_steps` to 16

### 3. Speed Optimization
- Enable `compile=True` (PyTorch 2.0 optimization)
- Use `dtype='bfloat16'` if supported
- Set `pin_memory=True` for data loading

### 4. Memory Optimization
- Use `torch.cuda.empty_cache()` between runs
- Enable gradient checkpointing for larger models
- Use `torch.no_grad()` during evaluation

## 🐛 Troubleshooting

### Common Issues:

#### "CUDA out of memory"
```python
# Reduce these values in config:
batch_size = 2          # Instead of 4
block_size = 256        # Instead of 512
n_embd = 256           # Instead of 512
```

#### "ModuleNotFoundError: No module named 'nanoGPT.model'"
```powershell
# Make sure you're in the right directory:
cd sentiment_reasoning_project
python train_sentiment.py
```

#### "No training data found"
```powershell
# Run data preparation first:
python prepare_nanogpt_data.py
# Or use the notebook:
jupyter notebook 02_prepare_data.ipynb
```

#### Slow Training
```python
# Enable optimizations:
compile = True
dtype = 'bfloat16'  # If supported
# Use smaller model for faster iteration
```

## 📈 Scaling Up

### For Better Performance:
1. **More Data**: Add real datasets (IMDB, Amazon reviews)
2. **Longer Training**: Increase `max_iters` to 10,000+
3. **Larger Model**: Scale up to 12 layers, 768 dimensions
4. **Better GPU**: Consider RTX 4060/4070 for 8-12GB VRAM

### Advanced Techniques:
- **Curriculum Learning**: Start with simpler examples
- **Data Augmentation**: Paraphrase training examples
- **Multi-task Learning**: Train on multiple sentiment tasks
- **Knowledge Distillation**: Learn from larger teacher models

## 📁 Project Structure After Training

```
sentiment_reasoning_project/
├── data/
│   ├── processed/          # CSV files
│   ├── nanogpt_format/     # Binary training data
│   └── raw/               # Original datasets
├── out-sentiment-reasoning/
│   ├── ckpt.pt           # Best model checkpoint
│   └── training_summary.json
├── nanoGPT/              # Framework code
├── Sentiment-Reasoning/  # Reference implementation
├── 01_setup_environment.ipynb
├── 02_prepare_data.ipynb
├── 03_train_nanogpt.ipynb
├── train_sentiment.py    # Quick training script
└── config_sentiment_reasoning.py
```

## 🎉 Success Indicators

Your training is successful when you see:

1. ✅ **Decreasing Loss**: Validation loss drops from ~8 to ~2-4
2. ✅ **Coherent Output**: Model generates proper sentiment+rationale format
3. ✅ **No Overfitting**: Train and validation losses are close
4. ✅ **GPU Utilization**: 80-90% GPU usage during training
5. ✅ **Stable Training**: No memory errors or crashes

## 🚀 Next Steps

After successful training:

1. **Evaluate on Test Set**: Measure accuracy and F1 scores
2. **Fine-tune Hyperparameters**: Experiment with learning rates
3. **Add Real Data**: Incorporate VietMed, IMDB datasets  
4. **Deploy Model**: Create inference API with FastAPI
5. **Compare Baselines**: Test against BERT, RoBERTa models

---

🎯 **Ready to start training?** Run `python train_sentiment.py` and watch your sentiment reasoning model come to life! 🚀