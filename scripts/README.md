# Utility Scripts

Helper scripts for development and deployment.

## Available Scripts

### Setup

**`download_model.py`** - Download models from Hugging Face
```bash
python scripts/download_model.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

**`setup_kaggle.sh`** - Configure Kaggle notebook environment
```bash
bash scripts/setup_kaggle.sh
```

### Development

**`generate_docs.py`** - Generate API documentation
```bash
python scripts/generate_docs.py --output docs/api/
```

**`profile_memory.py`** - Memory profiling utilities
```bash
python scripts/profile_memory.py --model <path>
```

**`verify_install.py`** - Check installation and dependencies
```bash
python scripts/verify_install.py
```

### Deployment

**`export_model.py`** - Export optimized model weights
```bash
python scripts/export_model.py --input <model> --output <path> --format safetensors
```

**`docker_build.sh`** - Build Docker image
```bash
bash scripts/docker_build.sh
```

## Usage

All scripts assume you're in the project root:
```bash
cd nanoserve/
python scripts/<script_name>.py [options]
```
