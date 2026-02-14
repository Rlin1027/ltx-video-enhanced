# LTX-Video Enhanced

Enhanced toolkit for analyzing, optimizing, and benchmarking [LTX-Video](https://github.com/Lightricks/LTX-Video) diffusion model configurations.

Built on top of Lightricks' official LTX-Video model (9.3k stars), this package adds three powerful modules for understanding and improving your video generation pipeline — without modifying any original source code.

## Modules

### Analysis (`analysis.py`)

Deep inspection of all LTX-Video components: scheduler, transformer, VAE, patchifier, and pipeline.

- **SchedulerAnalyzer** — Validate RectifiedFlowScheduler configs, compare timestep schedules (Uniform/LinearQuadratic/Constant), analyze resolution-dependent shifting (SD3/SimpleDiffusion), estimate quality-vs-speed tradeoffs
- **TransformerArchAnalyzer** — Analyze transformer architecture, estimate parameter counts and attention complexity (O(n^2)), validate head/dim configs, compare architectures side-by-side
- **VAEAnalyzer** — Analyze CausalVideoAutoencoder compression ratios, estimate latent shapes, analyze causal conv properties (receptive field, temporal characteristics), estimate memory footprint
- **PatchifierAnalyzer** — Analyze SymmetricPatchifier token sequences, estimate sequence lengths, compute total compression ratios from pixel-to-tokens, compare patch sizes
- **PipelineAnalyzer** — Validate full pipeline configurations, estimate generation cost, analyze prompt/guidance settings, generate diagnostic reports

```python
from ltx_video_enhanced import SchedulerAnalyzer, VAEAnalyzer

scheduler = SchedulerAnalyzer()
report = scheduler.analyze_config({
    "sampler": "LinearQuadratic",
    "shifting": "SD3",
    "num_train_timesteps": 1000,
})
print(f"Schedule type: {report['schedule_type']}")
print(f"Issues: {report['issues']}")

vae = VAEAnalyzer()
latent = vae.estimate_latent_shape(
    input_shape=(1, 3, 16, 512, 512),
    config={"spatial_downsample": 8, "temporal_downsample": 4, "latent_channels": 16}
)
print(f"Latent shape: {latent['latent_shape']}")
print(f"Compression ratio: {latent['compression_ratio']:.1f}x")
```

### Optimization (`optimization.py`)

Smart recommendations for every pipeline component: scheduling, attention, VAE, inference, and resolution.

- **ScheduleOptimizer** — Recommend optimal sampler + step count for quality/speed targets, optimize shifting strategies by resolution and content type
- **AttentionOptimizer** — Recommend head counts, optimize for memory budgets, analyze flash attention speedups, compare attention strategies
- **VAEOptimizer** — Recommend latent channels and compression ratios, optimize encoding pipelines (tiling, precision), identify VAE bottlenecks
- **InferenceOptimizer** — Full pipeline config recommendations, batch processing optimization, precision recommendations (fp16/bf16/fp32), speedup estimation
- **ResolutionOptimizer** — Recommend resolution for aspect ratio and memory constraints, optimize frame counts for duration/FPS targets, tiling strategies for large resolutions

```python
from ltx_video_enhanced import ScheduleOptimizer, InferenceOptimizer

schedule = ScheduleOptimizer()
rec = schedule.recommend_schedule(target="balanced", resolution=(512, 512))
print(f"Sampler: {rec['sampler']}, Steps: {rec['num_steps']}")

inference = InferenceOptimizer()
config = inference.recommend_config(
    resolution=(768, 768), target_fps=24.0, quality="high"
)
print(f"Recommended steps: {config['num_inference_steps']}")
print(f"Guidance scale: {config['guidance_scale']}")
```

### Benchmark (`benchmark.py`)

Comprehensive estimation-based benchmarking for compute, memory, throughput, and quality.

- **FLOPSEstimator** — Estimate computational cost for attention layers, full transformer, VAE encode/decode, and complete pipeline in TFLOPs
- **MemoryEstimator** — Estimate GPU memory for model parameters, peak activations, and full inference; compare across fp32/fp16/bf16 precisions
- **ThroughputEstimator** — Estimate tokens/second, video generation wall-clock time, batch throughput with saturation modeling, rank configurations by speed
- **QualityEstimator** — Synthetic quality scoring based on steps/resolution/guidance, step-quality diminishing returns curves, temporal consistency estimation
- **BenchmarkReporter** — Orchestrate all estimators for complete benchmarks, generate human-readable reports, compare configs side-by-side, suggest optimizations

```python
from ltx_video_enhanced import BenchmarkReporter

reporter = BenchmarkReporter()
result = reporter.run_full_benchmark({
    "hidden_size": 1024,
    "num_layers": 28,
    "num_heads": 16,
    "resolution": (512, 512),
    "num_frames": 16,
    "num_steps": 50,
    "guidance_scale": 7.5,
})
print(reporter.generate_report(result))

suggestions = reporter.suggest_optimizations(result)
for s in suggestions:
    print(f"[{s['category']}] {s['suggestion']}")
```

## Installation

```bash
git clone https://github.com/Rlin1027/ltx-video-enhanced.git
cd ltx-video-enhanced
```

## Testing

```bash
python3 -m pytest tests/test_analysis.py tests/test_optimization.py tests/test_benchmark.py --noconftest -v
```

142 tests covering all 15 classes across 3 modules.

## Project Structure

```
ltx-video-enhanced/
├── ltx_video/                     # Original LTX-Video (untouched)
│   ├── models/
│   │   ├── transformers/          # 3D transformer + attention
│   │   └── autoencoders/          # Causal video autoencoder
│   ├── pipelines/                 # Video generation pipeline
│   ├── schedulers/                # Rectified flow scheduler
│   └── utils/                     # Embeddings, configs
├── ltx_video_enhanced/            # Enhanced modules
│   ├── __init__.py                # Package exports (15 classes)
│   ├── analysis.py                # Architecture analysis
│   ├── optimization.py            # Performance optimization
│   └── benchmark.py               # Benchmarking tools
└── tests/
    ├── test_analysis.py           # 40 tests
    ├── test_optimization.py       # 59 tests
    └── test_benchmark.py          # 43 tests
```

## License

Apache-2.0 — Same as the original LTX-Video.
