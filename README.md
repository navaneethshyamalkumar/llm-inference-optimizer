# LLM Inference Optimizer

![AMD](https://img.shields.io/badge/Optimization-AMD%20ROCm-blue.svg)
![Transformer](https://img.shields.io/badge/Architecture-Transformer-orange.svg)
![Status](https://img.shields.io/badge/Status-Alpha-green.svg)

High-performance inference optimization techniques specifically tailored for transformer-based large language models. This repository explores low-level kernel optimizations and architectural enhancements to minimize latency and maximize throughput during LLM deployment.

## 🚀 Key Features

- **KVCache Optimization**: Advanced management of Key-Value caches to reduce memory fragmentation and improve long-context performance.
- **Memory-Efficient Inference**: Techniques like Paged Attention and quantized weight loading to minimize VRAM footprint.
- **Batched Transformer Inference**: Optimized orchestration for handling multiple concurrent requests with dynamic batching.
- **Latency Benchmarking**: Comprehensive tools to measure time-to-first-token (TTFT) and inter-token latency across different hardware configurations.

## 📂 Repository Structure

- `optimizer/`: Core Python logic for graph optimization and cache management.
- `kernels/`: CUDA and C++ source for high-speed attention and normalization kernels.
- `benchmarks/`: Automated performance measurement and profiling scripts.
- `configs/`: Model-specific deployment configurations.

## 🛠️ Tech Stack

- **Primary**: Python, PyTorch
- **Compute**: CUDA, C++
- **Focus**: Hardware-aware kernel optimization (AMD/NVIDIA)

## ⚙️ Quick Start

```bash
pip install -r requirements.txt
python benchmarks/run_latency_test.py --model "meta-llama/Llama-2-7b"
```

---
*Developed by Navaneeth Krishna S | AI Engineer @ AMD*
