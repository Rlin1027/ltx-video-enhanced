"""
Comprehensive tests for ltx_video_enhanced.optimization module.

Tests all 5 optimizer classes with ~40 total tests covering:
- ScheduleOptimizer: timestep schedule optimization
- AttentionOptimizer: attention configuration optimization
- VAEOptimizer: video autoencoder optimization
- InferenceOptimizer: full pipeline optimization
- ResolutionOptimizer: resolution and frame optimization
"""

import pytest
import math
from ltx_video_enhanced.optimization import (
    ScheduleOptimizer,
    AttentionOptimizer,
    VAEOptimizer,
    InferenceOptimizer,
    ResolutionOptimizer
)


class TestScheduleOptimizer:
    """Test ScheduleOptimizer class (7 tests)."""

    def test_recommend_schedule_quality(self):
        """Test quality mode recommendation."""
        result = ScheduleOptimizer.recommend_schedule("quality", (1024, 1024))
        assert result["sampler"] == "LinearQuadratic"
        assert result["num_steps"] == 50
        assert result["shifting"] in ["SD3", "SimpleDiffusion"]
        assert "rationale" in result

    def test_recommend_schedule_balanced(self):
        """Test balanced mode recommendation."""
        result = ScheduleOptimizer.recommend_schedule("balanced", (512, 512))
        assert result["sampler"] == "Uniform"
        assert result["num_steps"] == 30
        assert "rationale" in result

    def test_recommend_schedule_speed(self):
        """Test speed mode recommendation."""
        result = ScheduleOptimizer.recommend_schedule("speed", (512, 512))
        assert result["sampler"] == "Uniform"
        assert result["num_steps"] == 15
        assert result["shifting"] is None
        assert "rationale" in result

    def test_recommend_schedule_high_resolution(self):
        """Test high resolution uses better shifting."""
        result = ScheduleOptimizer.recommend_schedule("quality", (2048, 2048))
        assert result["shifting"] == "SD3"

    def test_recommend_schedule_invalid_target(self):
        """Test invalid target raises error."""
        with pytest.raises(ValueError, match="Invalid target"):
            ScheduleOptimizer.recommend_schedule("invalid", (512, 512))

    def test_optimize_steps_increase_quality(self):
        """Test optimizing for higher quality."""
        result = ScheduleOptimizer.optimize_steps(20, 0.8)
        assert result["recommended_steps"] == 42
        assert result["change"] > 0
        assert result["expected_quality"] > result["current_quality"]

    def test_optimize_steps_decrease_for_speed(self):
        """Test optimizing for lower quality/speed."""
        result = ScheduleOptimizer.optimize_steps(50, 0.3)
        assert result["recommended_steps"] == 22
        assert result["change"] < 0
        assert "speedup" in result

    def test_optimize_steps_invalid_quality(self):
        """Test invalid quality target raises error."""
        with pytest.raises(ValueError, match="must be between"):
            ScheduleOptimizer.optimize_steps(30, 1.5)

    def test_recommend_shifting_static_content(self):
        """Test static content doesn't need shifting."""
        result = ScheduleOptimizer.recommend_shifting((512, 512), "static")
        assert result["shifting"] is None

    def test_recommend_shifting_dynamic_high_res(self):
        """Test dynamic content at high resolution."""
        result = ScheduleOptimizer.recommend_shifting((1920, 1080), "dynamic")
        assert result["shifting"] == "SimpleDiffusion"

    def test_recommend_shifting_complex_ultra_high_res(self):
        """Test complex content at ultra high resolution."""
        result = ScheduleOptimizer.recommend_shifting((3000, 3000), "complex")
        assert result["shifting"] == "SD3"  # 9MP > 4MP threshold

    def test_recommend_shifting_invalid_content_type(self):
        """Test invalid content type raises error."""
        with pytest.raises(ValueError, match="Invalid content_type"):
            ScheduleOptimizer.recommend_shifting((512, 512), "unknown")

    def test_analyze_step_efficiency(self):
        """Test step efficiency ranking."""
        result = ScheduleOptimizer.analyze_step_efficiency([10, 20, 30, 50])
        assert "rankings" in result
        assert "most_efficient" in result
        assert len(result["rankings"]) == 4
        # Rankings should be sorted by efficiency descending
        efficiencies = [r["efficiency"] for r in result["rankings"]]
        assert efficiencies == sorted(efficiencies, reverse=True)

    def test_analyze_step_efficiency_empty_list(self):
        """Test empty list raises error."""
        with pytest.raises(ValueError, match="cannot be empty"):
            ScheduleOptimizer.analyze_step_efficiency([])


class TestAttentionOptimizer:
    """Test AttentionOptimizer class (8 tests)."""

    def test_recommend_heads_large_model(self):
        """Test head recommendation for large models."""
        result = AttentionOptimizer.recommend_heads(2048, 4096)
        assert result["num_heads"] in [16, 32]
        assert result["head_dim"] in [64, 128]
        assert "rationale" in result

    def test_recommend_heads_medium_model(self):
        """Test head recommendation for medium models."""
        result = AttentionOptimizer.recommend_heads(768, 2048)
        assert result["num_heads"] == 12
        assert result["head_dim"] == 64

    def test_recommend_heads_small_model(self):
        """Test head recommendation for small models."""
        result = AttentionOptimizer.recommend_heads(512, 1024)
        assert result["num_heads"] in [8, 16]
        assert result["head_dim"] in [32, 64]

    def test_recommend_heads_invalid_dimensions(self):
        """Test invalid dimensions raise error."""
        with pytest.raises(ValueError, match="must be positive"):
            AttentionOptimizer.recommend_heads(0, 1024)

    def test_optimize_for_memory_fits_budget(self):
        """Test config that fits memory budget."""
        config = {
            "hidden_size": 512,
            "num_heads": 8,
            "seq_length": 1024,
            "num_layers": 12
        }
        result = AttentionOptimizer.optimize_for_memory(config, 16.0)
        assert result["fits_budget"] is True
        assert result["recommended_changes"] is None

    def test_optimize_for_memory_exceeds_budget(self):
        """Test config that exceeds memory budget."""
        config = {
            "hidden_size": 2048,
            "num_heads": 32,
            "seq_length": 8192,
            "num_layers": 48
        }
        result = AttentionOptimizer.optimize_for_memory(config, 8.0)
        assert result["fits_budget"] is False
        assert result["recommended_changes"] is not None
        assert "seq_length" in result["recommended_changes"]

    def test_recommend_flash_attention_long_sequences(self):
        """Test flash attention for long sequences."""
        config = {"seq_length": 4096, "hidden_size": 1024, "num_heads": 16}
        result = AttentionOptimizer.recommend_flash_attention(config)
        assert result["recommended"] is True
        assert result["estimated_speedup"] >= 2.0

    def test_recommend_flash_attention_short_sequences(self):
        """Test flash attention for short sequences."""
        config = {"seq_length": 512, "hidden_size": 768, "num_heads": 12}
        result = AttentionOptimizer.recommend_flash_attention(config)
        assert result["recommended"] is False
        assert "rationale" in result

    def test_compare_attention_strategies(self):
        """Test attention strategy comparison."""
        result = AttentionOptimizer.compare_attention_strategies(2048, 1024)
        assert "strategies" in result
        assert "recommended" in result
        assert len(result["strategies"]) == 3
        # Check all strategies are present
        strategy_names = {s["name"] for s in result["strategies"]}
        assert strategy_names == {"standard", "flash", "linear"}


class TestVAEOptimizer:
    """Test VAEOptimizer class (9 tests)."""

    def test_recommend_latent_channels_high_quality(self):
        """Test high quality latent channel recommendation."""
        result = VAEOptimizer.recommend_latent_channels((1024, 1024), "high")
        assert result["latent_channels"] in [8, 12, 16]
        assert result["compression_ratio"] == 64

    def test_recommend_latent_channels_medium_quality(self):
        """Test medium quality latent channel recommendation."""
        result = VAEOptimizer.recommend_latent_channels((512, 512), "medium")
        assert result["latent_channels"] == 4
        assert "rationale" in result

    def test_recommend_latent_channels_low_quality(self):
        """Test low quality latent channel recommendation."""
        result = VAEOptimizer.recommend_latent_channels((256, 256), "low")
        assert result["latent_channels"] == 4

    def test_recommend_latent_channels_invalid_quality(self):
        """Test invalid quality raises error."""
        with pytest.raises(ValueError, match="Invalid quality_target"):
            VAEOptimizer.recommend_latent_channels((512, 512), "ultra")

    def test_optimize_encoding_pipeline_standard(self):
        """Test standard encoding pipeline optimization."""
        config = {
            "resolution": (512, 512),
            "num_frames": 16,
            "memory_budget_gb": 8.0
        }
        result = VAEOptimizer.optimize_encoding_pipeline(config)
        assert "use_tiling" in result
        assert "precision" in result
        assert result["precision"] in ["fp16", "fp32"]

    def test_optimize_encoding_pipeline_high_resolution(self):
        """Test high resolution enables tiling."""
        config = {
            "resolution": (2048, 2048),
            "num_frames": 16,
            "memory_budget_gb": 8.0
        }
        result = VAEOptimizer.optimize_encoding_pipeline(config)
        assert result["use_tiling"] is True
        assert result["tile_size"] == (512, 512)

    def test_optimize_encoding_pipeline_long_video(self):
        """Test long video enables temporal slicing."""
        config = {
            "resolution": (512, 512),
            "num_frames": 64,
            "memory_budget_gb": 8.0
        }
        result = VAEOptimizer.optimize_encoding_pipeline(config)
        assert result["use_slicing"] is True
        assert result["slice_frames"] == 16

    def test_recommend_compression_ratio_high_quality(self):
        """Test high quality compression recommendation."""
        result = VAEOptimizer.recommend_compression_ratio((32, 512, 512), "high")
        assert result["spatial_factor"] == 8
        assert result["temporal_factor"] == 4
        assert result["total_compression"] == 256

    def test_recommend_compression_ratio_low_quality(self):
        """Test low quality compression recommendation."""
        result = VAEOptimizer.recommend_compression_ratio((16, 256, 256), "low")
        assert result["spatial_factor"] == 16
        assert result["total_compression"] == 2048

    def test_analyze_bottleneck_spatial(self):
        """Test spatial bottleneck detection."""
        config = {
            "resolution": (2560, 1440),
            "num_frames": 16,
            "latent_channels": 4,
            "encoding_time_ms": 1000
        }
        result = VAEOptimizer.analyze_bottleneck(config)
        assert result["bottleneck"] == "spatial_resolution"
        assert result["severity"] in ["low", "medium", "high"]
        assert len(result["suggestions"]) > 0

    def test_analyze_bottleneck_temporal(self):
        """Test temporal bottleneck detection."""
        config = {
            "resolution": (512, 512),
            "num_frames": 128,
            "latent_channels": 4,
            "encoding_time_ms": 500
        }
        result = VAEOptimizer.analyze_bottleneck(config)
        assert result["bottleneck"] == "temporal_length"
        assert "temporal slicing" in " ".join(result["suggestions"]).lower()

    def test_analyze_bottleneck_none(self):
        """Test well-optimized config has no bottleneck."""
        config = {
            "resolution": (512, 512),
            "num_frames": 16,
            "latent_channels": 4,
            "encoding_time_ms": 100
        }
        result = VAEOptimizer.analyze_bottleneck(config)
        assert result["bottleneck"] == "none"


class TestInferenceOptimizer:
    """Test InferenceOptimizer class (8 tests)."""

    def test_recommend_config_high_quality(self):
        """Test high quality config recommendation."""
        result = InferenceOptimizer.recommend_config((1024, 1024), 24.0, "high")
        assert result["num_steps"] == 50
        assert result["guidance_scale"] == 7.5
        assert result["precision"] == "fp32"
        assert result["use_skip_layers"] is False

    def test_recommend_config_medium_quality(self):
        """Test medium quality config recommendation."""
        result = InferenceOptimizer.recommend_config((512, 512), 30.0, "medium")
        assert result["num_steps"] == 30
        assert result["guidance_scale"] == 5.0
        assert result["precision"] == "fp16"

    def test_recommend_config_low_quality(self):
        """Test low quality/speed config recommendation."""
        result = InferenceOptimizer.recommend_config((256, 256), 60.0, "low")
        assert result["num_steps"] == 15
        assert result["use_skip_layers"] is True

    def test_recommend_config_invalid_quality(self):
        """Test invalid quality raises error."""
        with pytest.raises(ValueError, match="Invalid quality"):
            InferenceOptimizer.recommend_config((512, 512), 30.0, "best")

    def test_optimize_batch_processing_large_gpu(self):
        """Test batch optimization for large GPU."""
        result = InferenceOptimizer.optimize_batch_processing(10, 24.0)
        assert result["batch_size"] >= 4
        assert result["parallel_workers"] == 4
        assert result["num_batches"] > 0

    def test_optimize_batch_processing_small_gpu(self):
        """Test batch optimization for small GPU."""
        result = InferenceOptimizer.optimize_batch_processing(10, 8.0)
        assert result["batch_size"] >= 1
        assert result["parallel_workers"] <= 2
        assert "estimated_time_multiplier" in result

    def test_recommend_precision_high_quality(self):
        """Test precision for high quality target."""
        config = {"quality_target": "high", "has_tensor_cores": True, "has_bf16_support": True}
        result = InferenceOptimizer.recommend_precision(config)
        assert result["precision"] == "fp32"
        assert result["expected_speedup"] == 1.0

    def test_recommend_precision_bf16_supported(self):
        """Test bf16 recommendation when supported."""
        config = {"quality_target": "medium", "has_tensor_cores": True, "has_bf16_support": True}
        result = InferenceOptimizer.recommend_precision(config)
        assert result["precision"] == "bf16"
        assert result["expected_speedup"] >= 2.0

    def test_recommend_precision_fp16_fallback(self):
        """Test fp16 fallback when bf16 not supported."""
        config = {"quality_target": "medium", "has_tensor_cores": True, "has_bf16_support": False}
        result = InferenceOptimizer.recommend_precision(config)
        assert result["precision"] == "fp16"

    def test_estimate_speedup_all_optimizations(self):
        """Test speedup estimation with all optimizations."""
        current = {"num_steps": 50, "precision": "fp32", "use_skip_layers": False}
        optimized = {"num_steps": 25, "precision": "fp16", "use_skip_layers": True}
        result = InferenceOptimizer.estimate_speedup(current, optimized)
        assert result["total_speedup"] > 1.0
        assert "breakdown" in result
        assert len(result["recommendations"]) > 0

    def test_estimate_speedup_no_change(self):
        """Test speedup with no changes."""
        config = {"num_steps": 30, "precision": "fp16", "use_skip_layers": False}
        result = InferenceOptimizer.estimate_speedup(config, config)
        assert result["total_speedup"] == 1.0
        assert len(result["recommendations"]) == 0


class TestResolutionOptimizer:
    """Test ResolutionOptimizer class (9 tests)."""

    def test_recommend_resolution_high_quality(self):
        """Test high quality resolution recommendation."""
        result = ResolutionOptimizer.recommend_resolution(16/9, "high", 16.0)
        height, width = result["resolution"]
        assert height >= 768
        # Check alignment to 64
        assert height % 64 == 0
        assert width % 64 == 0

    def test_recommend_resolution_medium_quality(self):
        """Test medium quality resolution recommendation."""
        result = ResolutionOptimizer.recommend_resolution(1.0, "medium", 8.0)
        height, width = result["resolution"]
        assert height == width  # Square aspect
        assert height % 64 == 0

    def test_recommend_resolution_low_quality(self):
        """Test low quality resolution recommendation."""
        result = ResolutionOptimizer.recommend_resolution(4/3, "low", 4.0)
        height, width = result["resolution"]
        assert height <= 512
        assert "rationale" in result

    def test_recommend_resolution_invalid_quality(self):
        """Test invalid quality raises error."""
        with pytest.raises(ValueError, match="Invalid quality"):
            ResolutionOptimizer.recommend_resolution(16/9, "ultra", 8.0)

    def test_optimize_frame_count_ideal(self):
        """Test frame count optimization with no constraints."""
        result = ResolutionOptimizer.optimize_frame_count(2.0, 30.0, 32.0)
        assert result["num_frames"] >= 1
        assert abs(result["actual_duration"] - 2.0) < 0.5 or "Limited by" in result["rationale"]

    def test_optimize_frame_count_memory_constrained(self):
        """Test frame count limited by memory."""
        result = ResolutionOptimizer.optimize_frame_count(10.0, 30.0, 4.0)
        assert result["num_frames"] <= 64  # Memory limit
        assert "rationale" in result

    def test_optimize_frame_count_temporal_coherence_limit(self):
        """Test frame count limited by temporal coherence."""
        result = ResolutionOptimizer.optimize_frame_count(5.0, 30.0, 64.0)
        assert result["num_frames"] <= 64  # Coherence limit

    def test_analyze_resolution_scaling(self):
        """Test resolution scaling analysis."""
        result = ResolutionOptimizer.analyze_resolution_scaling((512, 512), [0.5, 1.0, 1.5, 2.0])
        assert "analyses" in result
        assert "recommended_scale" in result
        assert len(result["analyses"]) == 4
        # Check that all analyses have required fields
        for analysis in result["analyses"]:
            assert "scale" in analysis
            assert "resolution" in analysis
            assert "compute_multiplier" in analysis
            assert "quality_score" in analysis
            assert "efficiency" in analysis

    def test_analyze_resolution_scaling_empty_list(self):
        """Test empty scale factors raises error."""
        with pytest.raises(ValueError, match="cannot be empty"):
            ResolutionOptimizer.analyze_resolution_scaling((512, 512), [])

    def test_analyze_resolution_scaling_invalid_scale(self):
        """Test invalid scale factor raises error."""
        with pytest.raises(ValueError, match="must be positive"):
            ResolutionOptimizer.analyze_resolution_scaling((512, 512), [0.5, -1.0, 2.0])

    def test_recommend_tiling_strategy_no_tiling(self):
        """Test no tiling needed for small resolution."""
        result = ResolutionOptimizer.recommend_tiling_strategy((512, 512), 16.0)
        assert result["use_tiling"] is False
        assert result["num_tiles"] == 1

    def test_recommend_tiling_strategy_large_resolution(self):
        """Test tiling for large resolution."""
        result = ResolutionOptimizer.recommend_tiling_strategy((4096, 4096), 0.2)
        assert result["use_tiling"] is True
        assert result["num_tiles"] > 1
        assert result["tile_size"] in [(512, 512), (768, 768), (1024, 1024)]
        assert result["overlap"] == 64

    def test_recommend_tiling_strategy_ultra_large_resolution(self):
        """Test tiling for ultra large resolution."""
        result = ResolutionOptimizer.recommend_tiling_strategy((8192, 4320), 0.5)
        assert result["use_tiling"] is True
        assert result["num_tiles"] >= 4
        assert "rationale" in result
