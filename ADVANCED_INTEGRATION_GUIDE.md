# Advanced Sentiment Reasoning Integration Guide
# Tích hợp và học hỏi từ dự án ACL 2025 Sentiment-Reasoning

## 🎯 MỤC TIÊU
Framework này tích hợp và cải tiến từ dự án Sentiment-Reasoning đã được publish tại ACL 2025 Industry Track, chuyên biệt hóa cho:
- **Vietnamese Healthcare Domain**: Y tế Việt Nam
- **3-class Sentiment Classification**: Negative/Neutral/Positive
- **Rationale Generation**: Giải thích lý do phân loại
- **GPU-Optimized Training**: RTX 4050 với 6GB VRAM

## 🏗️ KIẾN TRÚC FRAMEWORK

### 📊 Dữ liệu (Data Pipeline)
```
Sentiment-Reasoning/data/ 
├── train.xlsx (5,695 mẫu) → Processing → data/tokenized_sr/
├── test.xlsx → Processing → train_sr.bin, val_sr.bin, test_sr.bin  
└── Label mapping: {0: NEGATIVE, 1: NEUTRAL, 2: POSITIVE}
```

### 🧠 Model Architecture
```
Advanced GPT Model:
- 10 layers (vs 6 standard) → Tăng khả năng reasoning
- 640 embedding dimension → Tối ưu cho Vietnamese
- 512 context length → Đủ cho rationale generation
- ~42M parameters → Phù hợp RTX 4050
```

### ⚙️ Training Configuration
```python
# Optimized for Vietnamese Healthcare
batch_size = 4                    # Memory constraint RTX 4050
gradient_accumulation_steps = 8   # Effective batch = 32
learning_rate = 5e-4             # Domain adaptation rate
max_iters = 5000                 # More iterations for reasoning
block_size = 512                 # Longer context for rationales
```

## 🚀 CÁCH SỬ DỤNG

### Step 1: Setup Environment
```bash
# Already done in previous steps
cd sentiment_reasoning_project
source ../cuda/Scripts/activate  # Windows
# pip install requirements already completed
```

### Step 2: Process Advanced Data
Chạy notebook để xử lý dữ liệu từ Sentiment-Reasoning project:
```bash
jupyter notebook 04_advanced_sentiment_reasoning.ipynb
```

### Step 3: Train Advanced Model
```bash
# Method 1: Using advanced script
python train_sentiment_reasoning_advanced.py

# Method 2: Using nanoGPT with advanced config
python nanoGPT/train.py config_sentiment_reasoning_advanced.py
```

### Step 4: Evaluate Performance
Model sẽ được đánh giá trên:
- **Accuracy**: Độ chính xác phân loại
- **F1-Score**: Macro và Weighted F1
- **Rationale Quality**: Chất lượng giải thích

## 📈 CẢI TIẾN SO VỚI VERSION CŨ

### 🔄 Từ Synthetic → Real Data
| Aspect | Version Cũ | Advanced Version |
|--------|------------|------------------|
| **Data** | Synthetic Vietnamese | Real healthcare data (ACL 2025) |
| **Size** | ~1000 samples | 5,695 professional samples |
| **Domain** | General sentiment | Healthcare specialized |
| **Quality** | Generated | Human-annotated with rationales |

### 🎯 Từ Simple → Complex Task
| Feature | Version Cũ | Advanced Version |
|---------|------------|------------------|
| **Task** | 3-class classification | Classification + Rationale |
| **Context** | 256 tokens | 512 tokens (longer reasoning) |
| **Model** | 6 layers, 384 dim | 10 layers, 640 dim |
| **Evaluation** | Basic accuracy | Comprehensive metrics |

### 🏥 Healthcare Specialization
- **Medical terminology**: Từ vựng y tế chuyên ngành
- **Clinical context**: Bối cảnh lâm sàng
- **Patient outcomes**: Kết quả điều trị
- **Adverse effects**: Tác dụng phụ

## 📊 PERFORMANCE EXPECTATIONS

### 🎯 Target Metrics (Based on ACL 2025 paper)
- **Accuracy**: 75-80% (healthcare domain complexity)
- **F1-Macro**: 70-75% (balanced across classes)
- **Rationale Quality**: Human-like explanations
- **Training Time**: ~2-3 hours on RTX 4050

### 💾 Memory Usage
```
RTX 4050 (6GB) Usage:
- Model: ~250MB (42M params * FP16)
- Gradients: ~250MB
- Optimizer: ~500MB (Adam states)
- Batch processing: ~1GB
- Buffer: ~4GB remaining ✅
```

## 🔬 ADVANCED FEATURES

### 1. **Reasoning Loss Function**
```python
use_reasoning_loss = True
reasoning_weight = 0.3  # 30% weight for rationale generation
```

### 2. **Vietnamese Optimization**
```python
vietnamese_optimized = True
# - Larger embedding for Vietnamese characters
# - Optimized tokenization
# - Healthcare vocabulary prioritization
```

### 3. **Healthcare Domain Adaptation**
```python
healthcare_domain = True
# - Medical terminology understanding
# - Clinical context awareness
# - Patient outcome prediction
```

### 4. **Multi-Format Training**
- **Training Text**: Combined format for efficiency
- **Instruction Following**: Human-like interaction
- **Rationale Generation**: Explainable AI

## 🧪 TESTING & VALIDATION

### Real-world Test Cases
```python
# Test input
text = "Bệnh nhân có triệu chứng ho kéo dài và khó thở"

# Expected output
sentiment = "NEGATIVE"
rationale = "Triệu chứng ho kéo dài và khó thở cho thấy tình trạng sức khỏe không tốt"
```

### Evaluation Pipeline
1. **Quantitative**: Accuracy, F1, Precision, Recall
2. **Qualitative**: Rationale relevance và coherence
3. **Domain-specific**: Medical terminology accuracy
4. **Multilingual**: Vietnamese language quality

## 🎉 EXPECTED OUTCOMES

### Sau khi training xong, model của bạn sẽ có thể:
1. **Phân loại sentiment**: Chính xác trong ngữ cảnh y tế
2. **Giải thích lý do**: Sinh ra rationale như con người
3. **Hiểu terminology**: Nắm được thuật ngữ y khoa
4. **Context awareness**: Hiểu bối cảnh lâm sàng

### Production Ready Features:
- **API Integration**: Sẵn sàng tích hợp vào hệ thống
- **Batch Processing**: Xử lý hàng loạt văn bản
- **Real-time Inference**: Phản hồi nhanh
- **Explainable AI**: Minh bạch trong quyết định

## 🔮 FUTURE ENHANCEMENTS

### Multimodal Extension (như paper gốc):
- **Speech + Text**: Phân tích cả giọng nói và văn bản
- **Medical Images**: Tích hợp hình ảnh y tế
- **Patient History**: Kết hợp lịch sử bệnh án

### Multilingual Support:
- English, Chinese, German, French (như paper)
- Cross-lingual transfer learning
- Zero-shot performance

---

**🚀 Ready to train your Vietnamese Healthcare Sentiment Reasoning model!**

Framework này đã tích hợp đầy đủ kiến thức từ dự án ACL 2025, sẵn sàng train model chuyên nghiệp cho lĩnh vực y tế Việt Nam với khả năng giải thích reasoning như con người!