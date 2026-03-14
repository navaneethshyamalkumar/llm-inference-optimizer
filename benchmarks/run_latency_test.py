import time
import torch

def benchmark_inference(model_fn, input_tensor, iterations=100):
    """Benchmarks TTFT and throughput."""
    print(f"Starting benchmark for {iterations} iterations...")
    
    # Warmup
    model_fn(input_tensor)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    
    start_time = time.perf_counter()
    for _ in range(iterations):
        model_fn(input_tensor)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    end_time = time.perf_counter()
    
    avg_latency = (end_time - start_time) / iterations
    print(f"Benchmark complete. Avg Latency: {avg_latency*1000:.2f} ms")
    return avg_latency

if __name__ == "__main__":
    def dummy_model(x): return x * 2
    dummy_input = torch.randn(1, 1024)
    benchmark_inference(dummy_model, dummy_input)
