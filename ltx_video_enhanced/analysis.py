"""
LTX-Video Enhanced - Analysis Module

Static configuration analysis for LTX-Video components.
All analyzers work with plain Python dicts, no heavy dependencies required.
"""

import math
from typing import Dict, List, Tuple, Any, Optional


class SchedulerAnalyzer:
    """Analyze RectifiedFlowScheduler configurations."""

    VALID_SAMPLERS = {"Uniform", "LinearQuadratic", "Constant"}
    VALID_SHIFTING = {None, "SD3", "SimpleDiffusion"}

    def analyze_config(self, config: dict) -> dict:
        """Validate scheduler params, detect issues, report schedule type."""
        result = {
            "valid": True,
            "issues": [],
            "warnings": [],
            "schedule_type": config.get("sampler", "Uniform"),
            "num_train_timesteps": config.get("num_train_timesteps", 1000),
            "shifting_strategy": config.get("shifting"),
        }

        # Validate sampler
        sampler = config.get("sampler", "Uniform")
        if sampler not in self.VALID_SAMPLERS:
            result["valid"] = False
            result["issues"].append(f"Invalid sampler: {sampler}. Must be one of {self.VALID_SAMPLERS}")

        # Validate shifting
        shifting = config.get("shifting")
        if shifting not in self.VALID_SHIFTING:
            result["valid"] = False
            result["issues"].append(f"Invalid shifting: {shifting}. Must be one of {self.VALID_SHIFTING}")

        # Check for Constant sampler without shift
        if sampler == "Constant" and config.get("shift") is None:
            result["warnings"].append("Constant sampler typically requires 'shift' parameter")

        # Validate resolution-dependent shifting parameters
        if shifting in {"SD3", "SimpleDiffusion"}:
            if "base_resolution" not in config:
                result["warnings"].append(f"{shifting} shifting requires base_resolution parameter")
            if shifting == "SD3" and "target_shift_terminal" not in config:
                result["warnings"].append("SD3 shifting typically uses target_shift_terminal parameter")

        # Validate num_train_timesteps
        num_steps = config.get("num_train_timesteps", 1000)
        if not isinstance(num_steps, int) or num_steps <= 0:
            result["valid"] = False
            result["issues"].append(f"num_train_timesteps must be positive integer, got {num_steps}")

        return result

    def compare_schedules(self, num_steps_list: List[int], sampler: str = "LinearQuadratic") -> dict:
        """Compare timestep distributions across different step counts."""
        if sampler not in self.VALID_SAMPLERS:
            return {"error": f"Invalid sampler: {sampler}"}

        comparisons = {}
        for num_steps in num_steps_list:
            if sampler == "LinearQuadratic":
                # Linear quadratic schedule: t = sqrt(i / (N-1))
                timesteps = [math.sqrt(i / max(1, num_steps - 1)) for i in range(num_steps)]
            elif sampler == "Uniform":
                # Uniform schedule: t = i / (N-1)
                timesteps = [i / max(1, num_steps - 1) for i in range(num_steps)]
            else:  # Constant
                # Constant schedule (requires shift parameter, use 1.0 as default)
                timesteps = [1.0] * num_steps

            comparisons[num_steps] = {
                "min_timestep": min(timesteps) if timesteps else 0,
                "max_timestep": max(timesteps) if timesteps else 0,
                "mean_timestep": sum(timesteps) / len(timesteps) if timesteps else 0,
                "step_spacing": "linear_quadratic" if sampler == "LinearQuadratic" else "uniform" if sampler == "Uniform" else "constant",
            }

        return {
            "sampler": sampler,
            "comparisons": comparisons,
            "recommendation": self._get_schedule_recommendation(num_steps_list, sampler),
        }

    def _get_schedule_recommendation(self, num_steps_list: List[int], sampler: str) -> str:
        """Generate recommendation based on schedule analysis."""
        max_steps = max(num_steps_list) if num_steps_list else 0

        if max_steps < 10:
            return "Very low step count may produce poor quality. Consider 20+ steps for better results."
        elif max_steps < 20:
            return "Low step count. Acceptable for fast previews, but quality may suffer."
        elif max_steps <= 50:
            return "Good balance of quality and speed. Recommended for most use cases."
        else:
            return "High step count provides excellent quality but slower generation."

    def estimate_quality_vs_speed(self, num_steps: int) -> dict:
        """Rate quality/speed tradeoff based on step count."""
        if num_steps <= 0:
            return {"error": "num_steps must be positive"}

        # Quality estimate (logarithmic scaling)
        quality_score = min(100, int(30 + 50 * math.log(num_steps + 1) / math.log(51)))

        # Speed estimate (inverse linear)
        speed_score = max(10, int(100 - (num_steps - 1) * 90 / 99))

        # Overall rating
        if num_steps < 10:
            rating = "fast_low_quality"
        elif num_steps < 20:
            rating = "fast_medium_quality"
        elif num_steps <= 50:
            rating = "balanced"
        else:
            rating = "slow_high_quality"

        return {
            "num_steps": num_steps,
            "quality_score": quality_score,
            "speed_score": speed_score,
            "rating": rating,
            "relative_time": round(num_steps / 25, 2),  # Normalized to 25 steps = 1.0x
        }

    def analyze_shifting_strategy(self, shifting: Optional[str], resolution: Tuple[int, int]) -> dict:
        """Analyze resolution-dependent timestep shifting."""
        result = {
            "shifting": shifting,
            "resolution": resolution,
            "base_resolution": 1024,  # Default base resolution
        }

        if shifting is None:
            result["description"] = "No shifting applied. Timesteps used directly."
            result["shift_factor"] = 1.0
            return result

        height, width = resolution
        num_pixels = height * width
        base_pixels = result["base_resolution"] ** 2
        ratio = num_pixels / base_pixels

        if shifting == "SD3":
            # SD3 uses sqrt-based shifting with target_shift_terminal
            shift_factor = math.sqrt(ratio)
            result["description"] = "SD3 shifting: sqrt(resolution_ratio) scaling"
            result["shift_factor"] = round(shift_factor, 4)
            result["effect"] = "Increases noise schedule strength for higher resolutions"
        elif shifting == "SimpleDiffusion":
            # SimpleDiffusion uses linear ratio-based shifting
            shift_factor = ratio
            result["description"] = "SimpleDiffusion shifting: linear resolution_ratio scaling"
            result["shift_factor"] = round(shift_factor, 4)
            result["effect"] = "Directly scales noise schedule by resolution ratio"
        else:
            result["description"] = f"Unknown shifting strategy: {shifting}"
            result["shift_factor"] = 1.0

        return result


class TransformerArchAnalyzer:
    """Analyze transformer architecture configurations."""

    def analyze_config(self, config: dict) -> dict:
        """Validate transformer params, compute parameter estimates, detect issues."""
        result = {
            "valid": True,
            "issues": [],
            "warnings": [],
        }

        # Extract key parameters
        num_layers = config.get("num_layers", 12)
        num_heads = config.get("num_heads", 12)
        hidden_size = config.get("hidden_size", 768)
        cross_attention_dim = config.get("cross_attention_dim", 768)

        # Validate parameters
        if num_layers <= 0:
            result["valid"] = False
            result["issues"].append(f"num_layers must be positive, got {num_layers}")

        if num_heads <= 0:
            result["valid"] = False
            result["issues"].append(f"num_heads must be positive, got {num_heads}")

        if hidden_size <= 0:
            result["valid"] = False
            result["issues"].append(f"hidden_size must be positive, got {hidden_size}")

        # Check head dimension divisibility
        if num_heads > 0 and hidden_size % num_heads != 0:
            result["warnings"].append(f"hidden_size ({hidden_size}) not divisible by num_heads ({num_heads})")

        head_dim = hidden_size // num_heads if num_heads > 0 else 0

        # Estimate parameter count (rough approximation)
        # Each layer: self-attn (4 * hidden_size^2) + cross-attn (4 * hidden_size * cross_attn_dim) + FFN (8 * hidden_size^2)
        params_per_layer = (4 * hidden_size ** 2) + (4 * hidden_size * cross_attention_dim) + (8 * hidden_size ** 2)
        total_params = num_layers * params_per_layer

        result.update({
            "num_layers": num_layers,
            "num_heads": num_heads,
            "hidden_size": hidden_size,
            "head_dim": head_dim,
            "cross_attention_dim": cross_attention_dim,
            "estimated_params_millions": round(total_params / 1e6, 2),
            "attention_patterns": "self_attention + cross_attention per block",
        })

        return result

    def estimate_attention_complexity(self, seq_length: int, num_heads: int, head_dim: int) -> dict:
        """O(n²) attention cost estimation."""
        if seq_length <= 0 or num_heads <= 0 or head_dim <= 0:
            return {"error": "All parameters must be positive"}

        # Attention computation: O(L^2 * H * D) where L=seq_length, H=num_heads, D=head_dim
        total_ops = seq_length ** 2 * num_heads * head_dim

        # Memory for attention matrix: L^2 * H (for storing attention weights)
        attention_memory_mb = (seq_length ** 2 * num_heads * 4) / (1024 ** 2)  # 4 bytes per float32

        # Classify complexity
        if seq_length < 256:
            complexity_class = "low"
        elif seq_length < 1024:
            complexity_class = "medium"
        elif seq_length < 4096:
            complexity_class = "high"
        else:
            complexity_class = "very_high"

        return {
            "seq_length": seq_length,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "total_ops": total_ops,
            "attention_memory_mb": round(attention_memory_mb, 2),
            "complexity_class": complexity_class,
            "quadratic_scaling": f"O({seq_length}²) = {seq_length ** 2} positions",
        }

    def analyze_positional_encoding(self, embed_dim: int, grid_shape: Tuple[int, int, int]) -> dict:
        """Analyze 3D sincos positional encoding properties."""
        t, h, w = grid_shape
        total_positions = t * h * w

        # 3D sinusoidal encoding uses embed_dim features split across 3 dimensions
        features_per_dim = embed_dim // 3

        result = {
            "embed_dim": embed_dim,
            "grid_shape": {"temporal": t, "height": h, "width": w},
            "total_positions": total_positions,
            "features_per_dim": features_per_dim,
            "encoding_type": "3D sinusoidal (sincos)",
        }

        if embed_dim % 3 != 0:
            result["warning"] = f"embed_dim ({embed_dim}) not divisible by 3; some features will be unbalanced"

        # Estimate memory for positional embeddings
        pos_embed_memory_mb = (total_positions * embed_dim * 4) / (1024 ** 2)
        result["pos_embed_memory_mb"] = round(pos_embed_memory_mb, 2)

        return result

    def compare_architectures(self, configs: List[dict]) -> dict:
        """Compare multiple transformer configs side-by-side."""
        if not configs:
            return {"error": "No configs provided"}

        comparisons = []
        for i, config in enumerate(configs):
            analysis = self.analyze_config(config)
            comparisons.append({
                "config_id": i,
                "num_layers": analysis.get("num_layers"),
                "num_heads": analysis.get("num_heads"),
                "hidden_size": analysis.get("hidden_size"),
                "head_dim": analysis.get("head_dim"),
                "estimated_params_millions": analysis.get("estimated_params_millions"),
                "valid": analysis.get("valid"),
            })

        # Find lightest and heaviest
        valid_comparisons = [c for c in comparisons if c["valid"]]
        if valid_comparisons:
            lightest = min(valid_comparisons, key=lambda x: x["estimated_params_millions"])
            heaviest = max(valid_comparisons, key=lambda x: x["estimated_params_millions"])
        else:
            lightest = heaviest = None

        return {
            "num_configs": len(configs),
            "comparisons": comparisons,
            "lightest": lightest,
            "heaviest": heaviest,
        }


class VAEAnalyzer:
    """Analyze video autoencoder configurations."""

    def analyze_config(self, config: dict) -> dict:
        """Validate VAE params, estimate compression ratio, spatial/temporal downsampling."""
        result = {
            "valid": True,
            "issues": [],
            "warnings": [],
        }

        # Extract downsampling factors
        spatial_downsample = config.get("spatial_downsample_factor", 8)
        temporal_downsample = config.get("temporal_downsample_factor", 4)
        latent_channels = config.get("latent_channels", 128)

        # Validate
        if spatial_downsample <= 0:
            result["valid"] = False
            result["issues"].append(f"spatial_downsample_factor must be positive, got {spatial_downsample}")

        if temporal_downsample <= 0:
            result["valid"] = False
            result["issues"].append(f"temporal_downsample_factor must be positive, got {temporal_downsample}")

        if latent_channels <= 0:
            result["valid"] = False
            result["issues"].append(f"latent_channels must be positive, got {latent_channels}")

        # Compute compression ratio
        # Input: 3 channels (RGB), Output: latent_channels
        # Spatial: downsample by spatial_downsample^2
        # Temporal: downsample by temporal_downsample
        pixel_reduction = (spatial_downsample ** 2) * temporal_downsample
        channel_change = latent_channels / 3
        total_compression = pixel_reduction / channel_change

        result.update({
            "spatial_downsample_factor": spatial_downsample,
            "temporal_downsample_factor": temporal_downsample,
            "latent_channels": latent_channels,
            "pixel_reduction_factor": pixel_reduction,
            "compression_ratio": round(total_compression, 2),
            "architecture": "causal_3d_conv",
        })

        return result

    def estimate_latent_shape(self, input_shape: Tuple[int, int, int, int], config: dict) -> dict:
        """Compute output latent dimensions given input video shape."""
        # input_shape: (frames, channels, height, width)
        frames, channels, height, width = input_shape

        spatial_downsample = config.get("spatial_downsample_factor", 8)
        temporal_downsample = config.get("temporal_downsample_factor", 4)
        latent_channels = config.get("latent_channels", 128)

        # Compute output shape
        latent_frames = frames // temporal_downsample
        latent_height = height // spatial_downsample
        latent_width = width // spatial_downsample

        result = {
            "input_shape": {"frames": frames, "channels": channels, "height": height, "width": width},
            "latent_shape": {
                "frames": latent_frames,
                "channels": latent_channels,
                "height": latent_height,
                "width": latent_width,
            },
            "reduction_factors": {
                "temporal": temporal_downsample,
                "spatial": spatial_downsample,
            },
        }

        # Check for dimension issues
        if latent_frames == 0 or latent_height == 0 or latent_width == 0:
            result["warning"] = "One or more latent dimensions collapsed to zero. Input resolution too small for downsample factors."

        return result

    def analyze_causal_conv_properties(self, kernel_size: int, dilation: int = 1) -> dict:
        """Analyze receptive field and temporal properties."""
        if kernel_size <= 0 or dilation <= 0:
            return {"error": "kernel_size and dilation must be positive"}

        # Effective kernel size with dilation
        effective_kernel = (kernel_size - 1) * dilation + 1

        # Causal convolution: only looks at past frames
        receptive_field = effective_kernel - 1  # Number of past frames visible

        result = {
            "kernel_size": kernel_size,
            "dilation": dilation,
            "effective_kernel_size": effective_kernel,
            "receptive_field_frames": receptive_field,
            "causality": "causal (only past frames)",
            "description": f"Each output frame sees {receptive_field} past frames",
        }

        return result

    def estimate_memory_footprint(self, input_shape: Tuple[int, int, int, int], config: dict) -> dict:
        """Estimate memory usage for encoding/decoding."""
        frames, channels, height, width = input_shape

        # Input video memory
        input_memory_mb = (frames * channels * height * width * 4) / (1024 ** 2)

        # Latent representation
        latent_info = self.estimate_latent_shape(input_shape, config)
        latent_shape = latent_info["latent_shape"]
        latent_memory_mb = (
            latent_shape["frames"] * latent_shape["channels"] *
            latent_shape["height"] * latent_shape["width"] * 4
        ) / (1024 ** 2)

        # Intermediate activations (rough estimate: 2x input for encoder, 2x latent for decoder)
        encoder_intermediate_mb = 2 * input_memory_mb
        decoder_intermediate_mb = 2 * latent_memory_mb

        return {
            "input_shape": input_shape,
            "input_memory_mb": round(input_memory_mb, 2),
            "latent_memory_mb": round(latent_memory_mb, 2),
            "encoder_intermediate_mb": round(encoder_intermediate_mb, 2),
            "decoder_intermediate_mb": round(decoder_intermediate_mb, 2),
            "peak_encoding_mb": round(input_memory_mb + encoder_intermediate_mb + latent_memory_mb, 2),
            "peak_decoding_mb": round(latent_memory_mb + decoder_intermediate_mb + input_memory_mb, 2),
        }


class PatchifierAnalyzer:
    """Analyze patchification strategies."""

    def analyze_config(self, patch_size: int) -> dict:
        """Validate and describe patchification properties."""
        result = {
            "valid": True,
            "issues": [],
        }

        if patch_size <= 0:
            result["valid"] = False
            result["issues"].append(f"patch_size must be positive, got {patch_size}")
            return result

        if not self._is_power_of_2(patch_size):
            result["warnings"] = [f"patch_size {patch_size} is not a power of 2. May cause alignment issues."]

        result.update({
            "patch_size": patch_size,
            "patch_shape": {"temporal": 1, "height": patch_size, "width": patch_size},
            "description": f"Spatial patchification with {patch_size}x{patch_size} patches (temporal axis not patched)",
            "common_sizes": [2, 4, 8, 16],
        })

        return result

    def _is_power_of_2(self, n: int) -> bool:
        """Check if n is a power of 2."""
        return n > 0 and (n & (n - 1)) == 0

    def estimate_sequence_length(self, latent_shape: Tuple[int, int, int], patch_size: int) -> dict:
        """Compute token count after patchification."""
        frames, height, width = latent_shape

        if patch_size <= 0:
            return {"error": "patch_size must be positive"}

        # Patchify spatial dimensions only
        num_patches_h = height // patch_size
        num_patches_w = width // patch_size

        # Total sequence length: frames * spatial_patches
        sequence_length = frames * num_patches_h * num_patches_w

        result = {
            "latent_shape": {"frames": frames, "height": height, "width": width},
            "patch_size": patch_size,
            "num_patches": {"height": num_patches_h, "width": num_patches_w},
            "sequence_length": sequence_length,
            "spatial_patches_per_frame": num_patches_h * num_patches_w,
        }

        if num_patches_h == 0 or num_patches_w == 0:
            result["warning"] = "Latent dimensions too small for patch_size. No patches generated."

        return result

    def analyze_compression(self, input_shape: Tuple[int, int, int, int], patch_size: int, latent_channels: int) -> dict:
        """Total compression ratio from pixel to tokens."""
        frames, channels, height, width = input_shape

        # After VAE encoding (assume 8x spatial, 4x temporal downsample, typical values)
        vae_spatial_downsample = 8
        vae_temporal_downsample = 4

        latent_frames = frames // vae_temporal_downsample
        latent_height = height // vae_spatial_downsample
        latent_width = width // vae_spatial_downsample

        # After patchification
        patch_info = self.estimate_sequence_length((latent_frames, latent_height, latent_width), patch_size)
        sequence_length = patch_info["sequence_length"]

        # Total compression
        input_tokens = frames * height * width  # Treat each pixel as a token
        compression_ratio = input_tokens / sequence_length if sequence_length > 0 else 0

        return {
            "input_shape": input_shape,
            "input_tokens": input_tokens,
            "latent_shape": {"frames": latent_frames, "height": latent_height, "width": latent_width},
            "patch_size": patch_size,
            "final_sequence_length": sequence_length,
            "total_compression_ratio": round(compression_ratio, 2),
            "compression_breakdown": {
                "vae_spatial": vae_spatial_downsample ** 2,
                "vae_temporal": vae_temporal_downsample,
                "patchification": patch_size ** 2,
            },
        }

    def compare_patch_sizes(self, sizes: List[int], latent_shape: Tuple[int, int, int]) -> dict:
        """Compare different patch sizes."""
        comparisons = []

        for size in sizes:
            analysis = self.estimate_sequence_length(latent_shape, size)
            comparisons.append({
                "patch_size": size,
                "sequence_length": analysis.get("sequence_length", 0),
                "spatial_patches_per_frame": analysis.get("spatial_patches_per_frame", 0),
                "warning": analysis.get("warning"),
            })

        # Find optimal (shortest valid sequence)
        valid = [c for c in comparisons if not c.get("warning")]
        if valid:
            shortest = min(valid, key=lambda x: x["sequence_length"])
            longest = max(valid, key=lambda x: x["sequence_length"])
        else:
            shortest = longest = None

        return {
            "latent_shape": latent_shape,
            "comparisons": comparisons,
            "shortest_sequence": shortest,
            "longest_sequence": longest,
        }


class PipelineAnalyzer:
    """Analyze full inference pipeline configurations."""

    def __init__(self):
        self.scheduler_analyzer = SchedulerAnalyzer()
        self.transformer_analyzer = TransformerArchAnalyzer()
        self.vae_analyzer = VAEAnalyzer()
        self.patchifier_analyzer = PatchifierAnalyzer()

    def analyze_config(self, config: dict) -> dict:
        """Validate pipeline config, detect issues, summarize settings."""
        result = {
            "valid": True,
            "issues": [],
            "warnings": [],
        }

        # Check required components
        required_components = ["scheduler", "transformer", "vae"]
        for component in required_components:
            if component not in config:
                result["valid"] = False
                result["issues"].append(f"Missing required component: {component}")

        # Analyze each component if present
        if "scheduler" in config:
            scheduler_analysis = self.scheduler_analyzer.analyze_config(config["scheduler"])
            if not scheduler_analysis["valid"]:
                result["valid"] = False
                result["issues"].extend(scheduler_analysis["issues"])
            result["warnings"].extend(scheduler_analysis.get("warnings", []))
            result["scheduler"] = scheduler_analysis

        if "transformer" in config:
            transformer_analysis = self.transformer_analyzer.analyze_config(config["transformer"])
            if not transformer_analysis["valid"]:
                result["valid"] = False
                result["issues"].extend(transformer_analysis["issues"])
            result["warnings"].extend(transformer_analysis.get("warnings", []))
            result["transformer"] = transformer_analysis

        if "vae" in config:
            vae_analysis = self.vae_analyzer.analyze_config(config["vae"])
            if not vae_analysis["valid"]:
                result["valid"] = False
                result["issues"].extend(vae_analysis["issues"])
            result["warnings"].extend(vae_analysis.get("warnings", []))
            result["vae"] = vae_analysis

        # Check generation settings
        gen_config = config.get("generation", {})
        num_inference_steps = gen_config.get("num_inference_steps", 50)
        guidance_scale = gen_config.get("guidance_scale", 7.5)

        if num_inference_steps <= 0:
            result["issues"].append(f"num_inference_steps must be positive, got {num_inference_steps}")
            result["valid"] = False

        if guidance_scale < 1.0:
            result["warnings"].append(f"guidance_scale {guidance_scale} < 1.0 may reduce prompt adherence")

        result["generation"] = {
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        }

        return result

    def estimate_generation_cost(self, config: dict) -> dict:
        """Estimate compute cost based on resolution, steps, model size."""
        # Extract parameters
        gen_config = config.get("generation", {})
        num_steps = gen_config.get("num_inference_steps", 50)
        resolution = gen_config.get("resolution", (512, 512))
        num_frames = gen_config.get("num_frames", 16)

        transformer_config = config.get("transformer", {})
        hidden_size = transformer_config.get("hidden_size", 768)
        num_layers = transformer_config.get("num_layers", 12)

        vae_config = config.get("vae", {})
        spatial_downsample = vae_config.get("spatial_downsample_factor", 8)
        temporal_downsample = vae_config.get("temporal_downsample_factor", 4)

        # Compute latent dimensions
        height, width = resolution
        latent_frames = num_frames // temporal_downsample
        latent_h = height // spatial_downsample
        latent_w = width // spatial_downsample

        # Sequence length (assuming patch_size=2)
        patch_size = config.get("patchifier", {}).get("patch_size", 2)
        seq_length = latent_frames * (latent_h // patch_size) * (latent_w // patch_size)

        # Rough cost estimate: num_steps * seq_length^2 * hidden_size * num_layers
        # Normalized to relative cost units
        base_cost = num_steps * (seq_length ** 2) * hidden_size * num_layers / 1e9

        # Classify cost
        if base_cost < 10:
            cost_class = "low"
        elif base_cost < 100:
            cost_class = "medium"
        elif base_cost < 1000:
            cost_class = "high"
        else:
            cost_class = "very_high"

        return {
            "num_inference_steps": num_steps,
            "resolution": resolution,
            "num_frames": num_frames,
            "sequence_length": seq_length,
            "estimated_cost_units": round(base_cost, 2),
            "cost_class": cost_class,
            "breakdown": {
                "steps": num_steps,
                "seq_length_squared": seq_length ** 2,
                "model_size": f"{hidden_size}x{num_layers}",
            },
        }

    def analyze_prompt_config(self, config: dict) -> dict:
        """Analyze prompt enhancement and guidance settings."""
        gen_config = config.get("generation", {})

        guidance_scale = gen_config.get("guidance_scale", 7.5)
        prompt_enhancement = gen_config.get("prompt_enhancement", False)
        negative_prompt = gen_config.get("negative_prompt", "")

        result = {
            "guidance_scale": guidance_scale,
            "prompt_enhancement": prompt_enhancement,
            "has_negative_prompt": bool(negative_prompt),
            "negative_prompt_length": len(negative_prompt),
        }

        # Guidance recommendations
        if guidance_scale < 1.0:
            result["guidance_recommendation"] = "Very low guidance. Minimal prompt adherence."
        elif guidance_scale < 5.0:
            result["guidance_recommendation"] = "Low guidance. More creative, less prompt-adherent."
        elif guidance_scale <= 10.0:
            result["guidance_recommendation"] = "Moderate guidance. Balanced creativity and adherence."
        else:
            result["guidance_recommendation"] = "High guidance. Strong prompt adherence, may reduce diversity."

        # Prompt enhancement info
        if prompt_enhancement:
            result["enhancement_note"] = "Prompt enhancement enabled. Input prompts will be expanded/refined."
        else:
            result["enhancement_note"] = "Prompt enhancement disabled. Using raw input prompts."

        return result

    def generate_diagnostic_report(self, config: dict) -> dict:
        """Comprehensive pipeline health check."""
        report = {
            "overall_status": "healthy",
            "critical_issues": [],
            "warnings": [],
            "recommendations": [],
        }

        # Run full config analysis
        full_analysis = self.analyze_config(config)

        if not full_analysis["valid"]:
            report["overall_status"] = "unhealthy"
            report["critical_issues"].extend(full_analysis["issues"])

        report["warnings"].extend(full_analysis.get("warnings", []))

        # Check generation cost
        cost_analysis = self.estimate_generation_cost(config)
        if cost_analysis["cost_class"] in {"high", "very_high"}:
            report["warnings"].append(
                f"High computational cost detected ({cost_analysis['cost_class']}). Consider reducing resolution or steps."
            )

        # Check prompt config
        prompt_analysis = self.analyze_prompt_config(config)
        report["recommendations"].append(prompt_analysis["guidance_recommendation"])

        # Add component summaries
        report["component_status"] = {
            "scheduler": "ok" if full_analysis.get("scheduler", {}).get("valid", False) else "error",
            "transformer": "ok" if full_analysis.get("transformer", {}).get("valid", False) else "error",
            "vae": "ok" if full_analysis.get("vae", {}).get("valid", False) else "error",
        }

        report["summary"] = {
            "num_issues": len(report["critical_issues"]),
            "num_warnings": len(report["warnings"]),
            "num_recommendations": len(report["recommendations"]),
        }

        return report
