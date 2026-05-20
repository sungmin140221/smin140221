# 🤖 Cursor AI Agent

A production-grade AI agent system featuring a custom Large Language Model with Cursor AI-style interface.

## ✨ Features

### 🧠 AI Model
- **Custom Transformer Architecture** - Built from scratch
- **Rotary Position Embeddings (RoPE)** - Latest positional encoding technique
- **Multi-Head Attention** - Parallel attention mechanisms
- **Distributed Training** - Multi-GPU support with PyTorch DDP
- **Mixed Precision Training** - FP16/FP32 for efficiency

### 🔍 Web Integration
- **Real-time Web Search** - Tavily API integration
- **Smart Caching** - Reduce redundant API calls
- **Live Context** - Ground responses in current information

### 💬 Agent Capabilities
- **5 Operational Modes**:
  - 🗨️ Chat - General conversation
  - 🔍 Search - Web search augmented responses
  - 💻 Code - Programming assistance
  - 📊 Analysis - Data analysis and insights
  - 🔬 Research - In-depth research mode

### 🖥️ Interfaces
- **CLI** - Cursor AI-style terminal interface with rich formatting
- **REST API** - FastAPI web server for integrations
- **Web Dashboard** - (Coming soon)

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/sungmin140221/smin140221.git
cd smin140221

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Edit .env and add your API keys
```

### Quick Demo

```bash
# CLI Mode
python main.py cli --api-key $TAVILY_API_KEY

# API Server
python main.py server --api-key $TAVILY_API_KEY --port 8000

# Preprocess Data
python main.py preprocess --dataset wikitext --output ./data/processed

# Train Model (with GPU)
python main.py train --config config.yaml --device cuda --num-gpus 1
```

## 📖 Documentation

### Architecture

```
Cursor AI Agent
├── Model Layer
│   ├── Transformer Blocks (12 layers)
│   ├── Multi-Head Attention (12 heads)
│   ├── Rotary Position Embeddings (RoPE)
│   └── Feed-Forward Networks
├── Agent Layer
│   ├── Conversation Memory
│   ├── Web Search Integration
│   ├── Response Generation
│   └── Mode Management
└── Interface Layer
    ├── CLI Interface
    ├── REST API
    └── Web Dashboard
```

### Configuration

Edit `config.yaml` to customize:

```yaml
model:
  vocab_size: 50000
  hidden_dim: 768
  num_layers: 12
  num_heads: 12
  max_seq_length: 4096

training:
  batch_size: 32
  learning_rate: 0.0001
  epochs: 10
  num_gpus: 1
```

## 🎮 CLI Commands

When running in CLI mode:

```
/help           - Show help message
/mode CHAT      - Switch to chat mode
/mode SEARCH    - Switch to search mode
/mode CODE      - Switch to code mode
/mode ANALYSIS  - Switch to analysis mode
/mode RESEARCH  - Switch to research mode
/clear          - Clear conversation memory
/stats          - Show agent statistics
/save filename  - Save conversation to file
/exit           - Exit application
```

## 🌐 API Endpoints

### Chat
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "content": "What is AI?",
    "use_search": true,
    "mode": "chat"
  }'
```

### Web Search
```bash
curl http://localhost:8000/search/latest%20AI%20news
```

### Get History
```bash
curl http://localhost:8000/history
```

### Get Statistics
```bash
curl http://localhost:8000/stats
```

### Change Mode
```bash
curl -X POST http://localhost:8000/mode/search
```

### Health Check
```bash
curl http://localhost:8000/health
```

## 📊 Training

### Single GPU
```bash
python main.py train --config config.yaml --device cuda --num-gpus 1
```

### Multi-GPU (8x)
```bash
torchrun --nproc_per_node=8 main.py train --config config.yaml
```

### Monitor Training
```bash
WandB integration (configure in .env):
wandb login
```

## 🗂️ Project Structure

```
smin140221/
├── src/
│   ├── agent.py              # Main AI agent
│   ├── search.py             # Web search module
│   ├── memory.py             # Conversation memory
│   ├── model/
│   │   ├── architecture.py   # Transformer model
│   │   └── training.py       # Training pipeline
│   ├── data/
│   │   └── preprocessing.py  # Data processing
│   └── ui/
│       ├── cli.py            # CLI interface
│       └── server.py         # FastAPI server
├── scripts/
│   └── download_datasets.py  # Dataset downloader
├── model/
│   └── checkpoints/          # Model checkpoints
├── data/
│   ├── raw/                  # Raw datasets
│   └── processed/            # Processed data
├── logs/                     # Training logs
├── config.yaml               # Configuration
├── requirements.txt          # Dependencies
├── .env.example              # Environment template
└── main.py                   # Entry point
```

## 🔧 Troubleshooting

### GPU not detected
```bash
# Check PyTorch GPU support
python -c "import torch; print(torch.cuda.is_available())"

# Install CUDA-compatible PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory
- Reduce `batch_size` in config.yaml
- Reduce `max_seq_length`
- Enable gradient checkpointing

### API Key Issues
- Ensure `.env` file exists and is properly configured
- Check Tavily API key is valid

## 📝 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📧 Support

For issues or questions:
- Open an issue on GitHub
- Check existing documentation
- Review the FAQ

## 🙏 Acknowledgments

- Transformer architecture based on "Attention is All You Need"
- RoPE embeddings from "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- Built with PyTorch, FastAPI, and Rich

---

**Made with ❤️ by Cursor AI Team**
