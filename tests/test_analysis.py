"""
Tests for LTX-Video Enhanced Analysis Module

Comprehensive test suite for all analyzer classes.
Total: ~40 tests across 5 analyzer classes.
"""

import pytest
import math
from ltx_video_enhanced.analysis import (
    SchedulerAnalyzer,
    TransformerArchAnalyzer,
    VAEAnalyzer,
    PatchifierAnalyzer,
    PipelineAnalyzer,
)


class TestSchedulerAnalyzer:
    """Test SchedulerAnalyzer class (7 tests)."""

    def test_analyze_config_valid(self):
        """Test valid scheduler configuration."""
        analyzer = SchedulerAnalyzer()
        config = {
            "sampler": "LinearQuadratic",
            "num_train_timesteps": 1000,
            "shifting": "SD3",
            "base_resolution": 512,
            "target_shift_terminal": 1.15,
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is True
        assert result["schedule_type"] == "LinearQuadratic"
        assert result["num_train_timesteps"] == 1000
        assert result["shifting_strategy"] == "SD3"
        assert len(result["issues"]) == 0

    def test_analyze_config_invalid_sampler(self):
        """Test invalid sampler detection."""
        analyzer = SchedulerAnalyzer()
        config = {"sampler": "InvalidSampler"}
        result = analyzer.analyze_config(config)

        assert result["valid"] is False
        assert any("Invalid sampler" in issue for issue in result["issues"])

    def test_analyze_config_constant_without_shift(self):
        """Test warning for Constant sampler without shift."""
        analyzer = SchedulerAnalyzer()
        config = {"sampler": "Constant", "num_train_timesteps": 50}
        result = analyzer.analyze_config(config)

        assert any("Constant sampler" in warning for warning in result["warnings"])

    def test_compare_schedules_linear_quadratic(self):
        """Test schedule comparison with LinearQuadratic."""
        analyzer = SchedulerAnalyzer()
        result = analyzer.compare_schedules([10, 25, 50], sampler="LinearQuadratic")

        assert result["sampler"] == "LinearQuadratic"
        assert 10 in result["comparisons"]
        assert 25 in result["comparisons"]
        assert 50 in result["comparisons"]
        assert "recommendation" in result

    def test_estimate_quality_vs_speed_balanced(self):
        """Test quality/speed estimation for balanced config."""
        analyzer = SchedulerAnalyzer()
        result = analyzer.estimate_quality_vs_speed(25)

        assert result["num_steps"] == 25
        assert result["rating"] == "balanced"
        assert result["quality_score"] > 0
        assert result["speed_score"] > 0
        assert result["relative_time"] == 1.0

    def test_estimate_quality_vs_speed_extreme(self):
        """Test quality/speed estimation for extreme values."""
        analyzer = SchedulerAnalyzer()

        # Very low steps
        result_low = analyzer.estimate_quality_vs_speed(5)
        assert result_low["rating"] == "fast_low_quality"

        # Very high steps
        result_high = analyzer.estimate_quality_vs_speed(100)
        assert result_high["rating"] == "slow_high_quality"

    def test_analyze_shifting_strategy_sd3(self):
        """Test SD3 shifting strategy analysis."""
        analyzer = SchedulerAnalyzer()
        result = analyzer.analyze_shifting_strategy("SD3", (512, 512))

        assert result["shifting"] == "SD3"
        assert result["resolution"] == (512, 512)
        assert "shift_factor" in result
        assert result["shift_factor"] == 0.5  # (512*512) / (1024*1024) = 0.25, sqrt(0.25) = 0.5
        assert "SD3 shifting" in result["description"]


class TestTransformerArchAnalyzer:
    """Test TransformerArchAnalyzer class (8 tests)."""

    def test_analyze_config_valid(self):
        """Test valid transformer configuration."""
        analyzer = TransformerArchAnalyzer()
        config = {
            "num_layers": 12,
            "num_heads": 12,
            "hidden_size": 768,
            "cross_attention_dim": 768,
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is True
        assert result["num_layers"] == 12
        assert result["num_heads"] == 12
        assert result["hidden_size"] == 768
        assert result["head_dim"] == 64
        assert result["estimated_params_millions"] > 0

    def test_analyze_config_invalid_params(self):
        """Test invalid transformer parameters."""
        analyzer = TransformerArchAnalyzer()
        config = {
            "num_layers": -1,
            "num_heads": 0,
            "hidden_size": -100,
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is False
        assert len(result["issues"]) >= 3

    def test_analyze_config_head_dim_warning(self):
        """Test warning for non-divisible hidden_size and num_heads."""
        analyzer = TransformerArchAnalyzer()
        config = {
            "num_layers": 12,
            "num_heads": 7,
            "hidden_size": 768,
        }
        result = analyzer.analyze_config(config)

        assert any("not divisible" in warning for warning in result["warnings"])

    def test_estimate_attention_complexity_low(self):
        """Test attention complexity for low sequence length."""
        analyzer = TransformerArchAnalyzer()
        result = analyzer.estimate_attention_complexity(128, 8, 64)

        assert result["seq_length"] == 128
        assert result["complexity_class"] == "low"
        assert result["total_ops"] == 128 ** 2 * 8 * 64
        assert result["attention_memory_mb"] > 0

    def test_estimate_attention_complexity_high(self):
        """Test attention complexity for high sequence length."""
        analyzer = TransformerArchAnalyzer()
        result = analyzer.estimate_attention_complexity(2048, 16, 64)

        assert result["complexity_class"] == "high"
        assert "quadratic_scaling" in result

    def test_analyze_positional_encoding(self):
        """Test 3D positional encoding analysis."""
        analyzer = TransformerArchAnalyzer()
        result = analyzer.analyze_positional_encoding(768, (16, 32, 32))

        assert result["embed_dim"] == 768
        assert result["grid_shape"]["temporal"] == 16
        assert result["grid_shape"]["height"] == 32
        assert result["grid_shape"]["width"] == 32
        assert result["total_positions"] == 16 * 32 * 32
        assert result["features_per_dim"] == 256
        assert result["encoding_type"] == "3D sinusoidal (sincos)"

    def test_analyze_positional_encoding_warning(self):
        """Test warning for non-divisible embed_dim."""
        analyzer = TransformerArchAnalyzer()
        result = analyzer.analyze_positional_encoding(770, (16, 32, 32))

        assert "warning" in result
        assert "not divisible by 3" in result["warning"]

    def test_compare_architectures(self):
        """Test comparison of multiple architectures."""
        analyzer = TransformerArchAnalyzer()
        configs = [
            {"num_layers": 6, "num_heads": 8, "hidden_size": 512, "cross_attention_dim": 512},
            {"num_layers": 12, "num_heads": 12, "hidden_size": 768, "cross_attention_dim": 768},
            {"num_layers": 24, "num_heads": 16, "hidden_size": 1024, "cross_attention_dim": 1024},
        ]
        result = analyzer.compare_architectures(configs)

        assert result["num_configs"] == 3
        assert len(result["comparisons"]) == 3
        assert result["lightest"]["config_id"] == 0
        assert result["heaviest"]["config_id"] == 2


class TestVAEAnalyzer:
    """Test VAEAnalyzer class (8 tests)."""

    def test_analyze_config_valid(self):
        """Test valid VAE configuration."""
        analyzer = VAEAnalyzer()
        config = {
            "spatial_downsample_factor": 8,
            "temporal_downsample_factor": 4,
            "latent_channels": 128,
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is True
        assert result["spatial_downsample_factor"] == 8
        assert result["temporal_downsample_factor"] == 4
        assert result["latent_channels"] == 128
        assert result["compression_ratio"] > 0
        assert result["architecture"] == "causal_3d_conv"

    def test_analyze_config_invalid(self):
        """Test invalid VAE configuration."""
        analyzer = VAEAnalyzer()
        config = {
            "spatial_downsample_factor": -8,
            "temporal_downsample_factor": 0,
            "latent_channels": -128,
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is False
        assert len(result["issues"]) >= 3

    def test_estimate_latent_shape(self):
        """Test latent shape estimation."""
        analyzer = VAEAnalyzer()
        input_shape = (16, 3, 512, 512)
        config = {
            "spatial_downsample_factor": 8,
            "temporal_downsample_factor": 4,
            "latent_channels": 128,
        }
        result = analyzer.estimate_latent_shape(input_shape, config)

        assert result["input_shape"]["frames"] == 16
        assert result["input_shape"]["height"] == 512
        assert result["latent_shape"]["frames"] == 4
        assert result["latent_shape"]["channels"] == 128
        assert result["latent_shape"]["height"] == 64
        assert result["latent_shape"]["width"] == 64

    def test_estimate_latent_shape_collapsed(self):
        """Test latent shape with collapsed dimensions."""
        analyzer = VAEAnalyzer()
        input_shape = (4, 3, 64, 64)
        config = {
            "spatial_downsample_factor": 16,
            "temporal_downsample_factor": 8,
            "latent_channels": 128,
        }
        result = analyzer.estimate_latent_shape(input_shape, config)

        assert "warning" in result
        assert "collapsed to zero" in result["warning"]

    def test_analyze_causal_conv_properties(self):
        """Test causal convolution properties."""
        analyzer = VAEAnalyzer()
        result = analyzer.analyze_causal_conv_properties(3, dilation=1)

        assert result["kernel_size"] == 3
        assert result["dilation"] == 1
        assert result["effective_kernel_size"] == 3
        assert result["receptive_field_frames"] == 2
        assert result["causality"] == "causal (only past frames)"

    def test_analyze_causal_conv_dilated(self):
        """Test causal convolution with dilation."""
        analyzer = VAEAnalyzer()
        result = analyzer.analyze_causal_conv_properties(3, dilation=2)

        assert result["effective_kernel_size"] == 5
        assert result["receptive_field_frames"] == 4

    def test_estimate_memory_footprint(self):
        """Test memory footprint estimation."""
        analyzer = VAEAnalyzer()
        input_shape = (16, 3, 512, 512)
        config = {
            "spatial_downsample_factor": 8,
            "temporal_downsample_factor": 4,
            "latent_channels": 128,
        }
        result = analyzer.estimate_memory_footprint(input_shape, config)

        assert result["input_memory_mb"] > 0
        assert result["latent_memory_mb"] > 0
        assert result["peak_encoding_mb"] > result["input_memory_mb"]
        assert result["peak_decoding_mb"] > result["latent_memory_mb"]

    def test_compression_ratio_calculation(self):
        """Test compression ratio calculation."""
        analyzer = VAEAnalyzer()
        config = {
            "spatial_downsample_factor": 8,
            "temporal_downsample_factor": 4,
            "latent_channels": 128,
        }
        result = analyzer.analyze_config(config)

        # pixel_reduction = 8^2 * 4 = 256
        # channel_change = 128 / 3 = 42.67
        # compression = 256 / 42.67 = 6.0
        expected_compression = (8 ** 2 * 4) / (128 / 3)
        assert abs(result["compression_ratio"] - expected_compression) < 0.1


class TestPatchifierAnalyzer:
    """Test PatchifierAnalyzer class (9 tests)."""

    def test_analyze_config_valid_power_of_2(self):
        """Test valid patch size (power of 2)."""
        analyzer = PatchifierAnalyzer()
        result = analyzer.analyze_config(8)

        assert result["valid"] is True
        assert result["patch_size"] == 8
        assert result["patch_shape"]["temporal"] == 1
        assert result["patch_shape"]["height"] == 8
        assert result["patch_shape"]["width"] == 8
        assert "warnings" not in result

    def test_analyze_config_non_power_of_2(self):
        """Test non-power-of-2 patch size warning."""
        analyzer = PatchifierAnalyzer()
        result = analyzer.analyze_config(6)

        assert result["valid"] is True
        assert "warnings" in result
        assert any("not a power of 2" in w for w in result["warnings"])

    def test_analyze_config_invalid(self):
        """Test invalid patch size."""
        analyzer = PatchifierAnalyzer()
        result = analyzer.analyze_config(-4)

        assert result["valid"] is False
        assert len(result["issues"]) > 0

    def test_estimate_sequence_length(self):
        """Test sequence length calculation."""
        analyzer = PatchifierAnalyzer()
        latent_shape = (4, 64, 64)
        result = analyzer.estimate_sequence_length(latent_shape, 2)

        assert result["latent_shape"]["frames"] == 4
        assert result["num_patches"]["height"] == 32
        assert result["num_patches"]["width"] == 32
        assert result["sequence_length"] == 4 * 32 * 32
        assert result["spatial_patches_per_frame"] == 32 * 32

    def test_estimate_sequence_length_too_small(self):
        """Test sequence length with too small latent dimensions."""
        analyzer = PatchifierAnalyzer()
        latent_shape = (4, 8, 8)
        result = analyzer.estimate_sequence_length(latent_shape, 16)

        assert "warning" in result
        assert "too small" in result["warning"]

    def test_analyze_compression(self):
        """Test total compression ratio calculation."""
        analyzer = PatchifierAnalyzer()
        input_shape = (16, 3, 512, 512)
        result = analyzer.analyze_compression(input_shape, 2, 128)

        assert result["input_tokens"] == 16 * 512 * 512
        assert result["final_sequence_length"] > 0
        assert result["total_compression_ratio"] > 0
        assert "compression_breakdown" in result
        assert result["compression_breakdown"]["vae_spatial"] == 64
        assert result["compression_breakdown"]["vae_temporal"] == 4
        assert result["compression_breakdown"]["patchification"] == 4

    def test_compare_patch_sizes(self):
        """Test comparison of different patch sizes."""
        analyzer = PatchifierAnalyzer()
        latent_shape = (4, 64, 64)
        result = analyzer.compare_patch_sizes([2, 4, 8], latent_shape)

        assert len(result["comparisons"]) == 3
        assert result["shortest_sequence"]["patch_size"] == 8
        assert result["longest_sequence"]["patch_size"] == 2

    def test_power_of_2_check(self):
        """Test _is_power_of_2 helper method."""
        analyzer = PatchifierAnalyzer()

        assert analyzer._is_power_of_2(1) is True
        assert analyzer._is_power_of_2(2) is True
        assert analyzer._is_power_of_2(4) is True
        assert analyzer._is_power_of_2(8) is True
        assert analyzer._is_power_of_2(16) is True
        assert analyzer._is_power_of_2(3) is False
        assert analyzer._is_power_of_2(6) is False
        assert analyzer._is_power_of_2(0) is False

    def test_compression_realistic_scenario(self):
        """Test compression with realistic video parameters."""
        analyzer = PatchifierAnalyzer()
        # 720p video, 24 frames
        input_shape = (24, 3, 720, 1280)
        result = analyzer.analyze_compression(input_shape, 2, 128)

        # Input: 24 * 720 * 1280 = 22,118,400 pixels
        # After VAE: 6 * 90 * 160 = 86,400 latents
        # After patch: 6 * 45 * 80 = 21,600 tokens
        assert result["input_tokens"] == 24 * 720 * 1280
        assert result["final_sequence_length"] == 6 * 45 * 80


class TestPipelineAnalyzer:
    """Test PipelineAnalyzer class (8 tests)."""

    def test_analyze_config_complete(self):
        """Test complete pipeline configuration analysis."""
        analyzer = PipelineAnalyzer()
        config = {
            "scheduler": {
                "sampler": "LinearQuadratic",
                "num_train_timesteps": 1000,
            },
            "transformer": {
                "num_layers": 12,
                "num_heads": 12,
                "hidden_size": 768,
                "cross_attention_dim": 768,
            },
            "vae": {
                "spatial_downsample_factor": 8,
                "temporal_downsample_factor": 4,
                "latent_channels": 128,
            },
            "generation": {
                "num_inference_steps": 50,
                "guidance_scale": 7.5,
            },
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is True
        assert "scheduler" in result
        assert "transformer" in result
        assert "vae" in result
        assert "generation" in result

    def test_analyze_config_missing_components(self):
        """Test missing required components."""
        analyzer = PipelineAnalyzer()
        config = {
            "generation": {
                "num_inference_steps": 50,
            },
        }
        result = analyzer.analyze_config(config)

        assert result["valid"] is False
        assert any("Missing required component" in issue for issue in result["issues"])

    def test_estimate_generation_cost_low(self):
        """Test generation cost estimation (low cost)."""
        analyzer = PipelineAnalyzer()
        config = {
            "generation": {
                "num_inference_steps": 25,
                "resolution": (256, 256),
                "num_frames": 8,
            },
            "transformer": {
                "hidden_size": 512,
                "num_layers": 6,
            },
            "vae": {
                "spatial_downsample_factor": 8,
                "temporal_downsample_factor": 4,
            },
            "patchifier": {
                "patch_size": 2,
            },
        }
        result = analyzer.estimate_generation_cost(config)

        assert result["cost_class"] in ["low", "medium"]
        assert result["num_inference_steps"] == 25
        assert result["resolution"] == (256, 256)

    def test_estimate_generation_cost_high(self):
        """Test generation cost estimation (high cost)."""
        analyzer = PipelineAnalyzer()
        config = {
            "generation": {
                "num_inference_steps": 100,
                "resolution": (1024, 1024),
                "num_frames": 32,
            },
            "transformer": {
                "hidden_size": 1024,
                "num_layers": 24,
            },
            "vae": {
                "spatial_downsample_factor": 8,
                "temporal_downsample_factor": 4,
            },
            "patchifier": {
                "patch_size": 2,
            },
        }
        result = analyzer.estimate_generation_cost(config)

        assert result["cost_class"] in ["high", "very_high"]

    def test_analyze_prompt_config(self):
        """Test prompt configuration analysis."""
        analyzer = PipelineAnalyzer()
        config = {
            "generation": {
                "guidance_scale": 7.5,
                "prompt_enhancement": True,
                "negative_prompt": "blurry, low quality",
            },
        }
        result = analyzer.analyze_prompt_config(config)

        assert result["guidance_scale"] == 7.5
        assert result["prompt_enhancement"] is True
        assert result["has_negative_prompt"] is True
        assert result["negative_prompt_length"] > 0
        assert "guidance_recommendation" in result
        assert "enhancement_note" in result

    def test_analyze_prompt_config_extremes(self):
        """Test prompt config with extreme guidance values."""
        analyzer = PipelineAnalyzer()

        # Very low guidance
        config_low = {"generation": {"guidance_scale": 0.5}}
        result_low = analyzer.analyze_prompt_config(config_low)
        assert "Very low guidance" in result_low["guidance_recommendation"]

        # Very high guidance
        config_high = {"generation": {"guidance_scale": 15.0}}
        result_high = analyzer.analyze_prompt_config(config_high)
        assert "High guidance" in result_high["guidance_recommendation"]

    def test_generate_diagnostic_report_healthy(self):
        """Test diagnostic report for healthy configuration."""
        analyzer = PipelineAnalyzer()
        config = {
            "scheduler": {
                "sampler": "LinearQuadratic",
                "num_train_timesteps": 1000,
            },
            "transformer": {
                "num_layers": 12,
                "num_heads": 12,
                "hidden_size": 768,
                "cross_attention_dim": 768,
            },
            "vae": {
                "spatial_downsample_factor": 8,
                "temporal_downsample_factor": 4,
                "latent_channels": 128,
            },
            "generation": {
                "num_inference_steps": 50,
                "guidance_scale": 7.5,
                "resolution": (512, 512),
                "num_frames": 16,
            },
        }
        result = analyzer.generate_diagnostic_report(config)

        assert result["overall_status"] == "healthy"
        assert "component_status" in result
        assert result["component_status"]["scheduler"] == "ok"
        assert result["component_status"]["transformer"] == "ok"
        assert result["component_status"]["vae"] == "ok"
        assert "summary" in result

    def test_generate_diagnostic_report_unhealthy(self):
        """Test diagnostic report for unhealthy configuration."""
        analyzer = PipelineAnalyzer()
        config = {
            "scheduler": {
                "sampler": "InvalidSampler",
            },
            "transformer": {
                "num_layers": -1,
                "num_heads": 0,
                "hidden_size": 0,
            },
            "generation": {
                "num_inference_steps": -10,
            },
        }
        result = analyzer.generate_diagnostic_report(config)

        assert result["overall_status"] == "unhealthy"
        assert len(result["critical_issues"]) > 0
        assert result["summary"]["num_issues"] > 0
