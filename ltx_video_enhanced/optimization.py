"""
Optimization module for LTX-Video Enhanced.

Provides static analysis and recommendations for:
- Timestep schedules
- Attention configurations
- VAE settings
- Inference pipelines
- Resolution and frame settings

All optimizations work with pure Python configs (no torch dependencies).
"""

from typing import Dict, List, Tuple, Literal
import math


class ScheduleOptimizer:
    """Optimize timestep schedules for speed/quality tradeoffs."""

    @staticmethod
    def recommend_schedule(target: str, resolution: Tuple[int, int]) -> Dict:
        """
        Recommend sampler + steps based on target quality level.

        Args:
            target: One of "quality", "balanced", "speed"
            resolution: (height, width) tuple

        Returns:
            dict with keys: sampler, num_steps, shifting, rationale
        """
        if target not in ["quality", "balanced", "speed"]:
            raise ValueError(f"Invalid target: {target}. Must be quality/balanced/speed")

        height, width = resolution
        pixels = height * width

        # High resolution benefits from better shifting
        high_res = pixels > 1024 * 1024

        if target == "quality":
            return {
                "sampler": "LinearQuadratic",
                "num_steps": 50,
                "shifting": "SD3" if high_res else "SimpleDiffusion",
                "rationale": "LinearQuadratic sampler with 50 steps provides best quality. SD3 shifting for high-res."
            }
        elif target == "balanced":
            return {
                "sampler": "Uniform",
                "num_steps": 30,
                "shifting": "SimpleDiffusion" if high_res else None,
                "rationale": "Uniform sampler with 30 steps balances quality and speed. SimpleDiffusion for high-res."
            }
        else:  # speed
            return {
                "sampler": "Uniform",
                "num_steps": 15,
                "shifting": None,
                "rationale": "Minimal steps with Uniform sampler for fastest inference."
            }

    @staticmethod
    def optimize_steps(current_steps: int, target_quality: float) -> Dict:
        """
        Suggest optimal step count for target quality (0-1 scale).

        Args:
            current_steps: Current number of inference steps
            target_quality: Target quality from 0.0 (low) to 1.0 (high)

        Returns:
            dict with keys: recommended_steps, change, expected_quality, speedup
        """
        if not 0.0 <= target_quality <= 1.0:
            raise ValueError("target_quality must be between 0.0 and 1.0")

        # Map quality to steps: 0.0->10, 0.5->30, 1.0->50
        recommended_steps = int(10 + target_quality * 40)

        # Quality follows logarithmic curve with steps
        current_quality = min(1.0, math.log(current_steps + 1) / math.log(51))
        expected_quality = min(1.0, math.log(recommended_steps + 1) / math.log(51))

        change = recommended_steps - current_steps
        speedup = current_steps / recommended_steps if recommended_steps > 0 else 1.0

        return {
            "recommended_steps": recommended_steps,
            "change": change,
            "current_quality": round(current_quality, 3),
            "expected_quality": round(expected_quality, 3),
            "speedup": round(speedup, 2) if change < 0 else round(1 / speedup, 2)
        }

    @staticmethod
    def recommend_shifting(resolution: Tuple[int, int], content_type: str) -> Dict:
        """
        Recommend shifting strategy based on resolution and content type.

        Args:
            resolution: (height, width) tuple
            content_type: One of "static", "dynamic", "complex"

        Returns:
            dict with keys: shifting, shift_param, rationale
        """
        if content_type not in ["static", "dynamic", "complex"]:
            raise ValueError(f"Invalid content_type: {content_type}")

        height, width = resolution
        pixels = height * width

        # Resolution thresholds
        is_high_res = pixels > 1024 * 1024  # > 1MP
        is_ultra_high_res = pixels > 2048 * 2048  # > 4MP

        if content_type == "static":
            # Simple content works well without shifting
            return {
                "shifting": None,
                "shift_param": None,
                "rationale": "Static content doesn't need temporal shifting for quality."
            }
        elif content_type == "dynamic":
            # Dynamic content benefits from simple shifting
            if is_high_res:
                return {
                    "shifting": "SimpleDiffusion",
                    "shift_param": None,
                    "rationale": "SimpleDiffusion shifting helps with high-res dynamic content."
                }
            else:
                return {
                    "shifting": None,
                    "shift_param": None,
                    "rationale": "Lower resolution dynamic content doesn't need shifting."
                }
        else:  # complex
            # Complex content needs best shifting
            if is_ultra_high_res:
                return {
                    "shifting": "SD3",
                    "shift_param": None,
                    "rationale": "SD3 resolution-dependent shifting optimal for ultra-high-res complex content."
                }
            elif is_high_res:
                return {
                    "shifting": "SimpleDiffusion",
                    "shift_param": None,
                    "rationale": "SimpleDiffusion shifting balances quality for high-res complex content."
                }
            else:
                return {
                    "shifting": "SimpleDiffusion",
                    "shift_param": None,
                    "rationale": "SimpleDiffusion provides quality boost for complex content."
                }

    @staticmethod
    def analyze_step_efficiency(steps_list: List[int]) -> Dict:
        """
        Rank step counts by efficiency (quality per compute unit).

        Args:
            steps_list: List of step counts to analyze

        Returns:
            dict with keys: rankings (list of dicts), most_efficient
        """
        if not steps_list:
            raise ValueError("steps_list cannot be empty")

        rankings = []
        for steps in steps_list:
            # Quality follows log curve
            quality = min(1.0, math.log(steps + 1) / math.log(51))

            # Efficiency = quality / normalized_compute
            # Normalize steps to 0-1 scale
            normalized_compute = steps / 100.0
            efficiency = quality / max(normalized_compute, 0.01)

            rankings.append({
                "steps": steps,
                "quality": round(quality, 3),
                "efficiency": round(efficiency, 3)
            })

        # Sort by efficiency descending
        rankings.sort(key=lambda x: x["efficiency"], reverse=True)

        return {
            "rankings": rankings,
            "most_efficient": rankings[0]["steps"]
        }


class AttentionOptimizer:
    """Optimize attention configurations for memory and speed."""

    @staticmethod
    def recommend_heads(hidden_size: int, seq_length: int) -> Dict:
        """
        Recommend optimal head count for given dimensions.

        Args:
            hidden_size: Hidden dimension size
            seq_length: Sequence length

        Returns:
            dict with keys: num_heads, head_dim, rationale
        """
        if hidden_size <= 0 or seq_length <= 0:
            raise ValueError("hidden_size and seq_length must be positive")

        # Standard head dimensions: 32, 64, 128
        # Prefer 64 as default, adjust based on hidden_size

        if hidden_size >= 2048:
            # Large models: use more heads with 64 or 128 dim
            if hidden_size % 128 == 0:
                num_heads = hidden_size // 128
                head_dim = 128
            else:
                num_heads = hidden_size // 64
                head_dim = 64
            rationale = "Large hidden_size benefits from more heads with 64-128 dim each."
        elif hidden_size >= 768:
            # Medium models: prefer 64 dim heads
            num_heads = hidden_size // 64
            head_dim = 64
            rationale = "Medium hidden_size works well with 64-dim heads."
        else:
            # Small models: use 32 or 64 dim
            if hidden_size % 64 == 0:
                num_heads = hidden_size // 64
                head_dim = 64
            else:
                num_heads = hidden_size // 32
                head_dim = 32
            rationale = "Smaller hidden_size uses fewer heads with 32-64 dim each."

        return {
            "num_heads": num_heads,
            "head_dim": head_dim,
            "rationale": rationale
        }

    @staticmethod
    def optimize_for_memory(config: Dict, memory_budget_gb: float) -> Dict:
        """
        Suggest attention config changes to fit memory budget.

        Args:
            config: dict with keys: hidden_size, num_heads, seq_length, num_layers
            memory_budget_gb: Available GPU memory in GB

        Returns:
            dict with keys: fits_budget, recommended_changes, estimated_memory_gb
        """
        hidden_size = config.get("hidden_size", 1024)
        num_heads = config.get("num_heads", 16)
        seq_length = config.get("seq_length", 4096)
        num_layers = config.get("num_layers", 24)

        # Estimate memory: attention matrix is O(seq_length^2 * num_heads * num_layers)
        # Plus activations: O(seq_length * hidden_size * num_layers)
        # Rough estimate in bytes
        attention_memory = seq_length * seq_length * num_heads * num_layers * 2  # fp16
        activation_memory = seq_length * hidden_size * num_layers * 2
        total_bytes = attention_memory + activation_memory
        estimated_gb = total_bytes / (1024 ** 3)

        fits_budget = estimated_gb <= memory_budget_gb

        if fits_budget:
            return {
                "fits_budget": True,
                "recommended_changes": None,
                "estimated_memory_gb": round(estimated_gb, 2)
            }

        # Suggest reductions
        recommended_changes = {}

        # Try reducing sequence length first (most impactful)
        reduction_factor = math.sqrt(memory_budget_gb / estimated_gb)
        new_seq_length = int(seq_length * reduction_factor)
        recommended_changes["seq_length"] = new_seq_length

        # If still over budget, reduce heads
        if reduction_factor < 0.7:
            new_num_heads = max(4, num_heads // 2)
            recommended_changes["num_heads"] = new_num_heads

        return {
            "fits_budget": False,
            "recommended_changes": recommended_changes,
            "estimated_memory_gb": round(estimated_gb, 2),
            "target_memory_gb": memory_budget_gb
        }

    @staticmethod
    def recommend_flash_attention(config: Dict) -> Dict:
        """
        Analyze if flash attention would help and estimate speedup.

        Args:
            config: dict with keys: seq_length, hidden_size, num_heads

        Returns:
            dict with keys: recommended, estimated_speedup, rationale
        """
        seq_length = config.get("seq_length", 4096)
        hidden_size = config.get("hidden_size", 1024)
        num_heads = config.get("num_heads", 16)

        # Flash attention helps most with long sequences
        if seq_length >= 4096:
            speedup = 2.5
            recommended = True
            rationale = "Long sequences (>=4096) benefit significantly from flash attention's O(N) memory."
        elif seq_length >= 2048:
            speedup = 1.8
            recommended = True
            rationale = "Medium sequences (>=2048) see moderate speedup with flash attention."
        elif seq_length >= 1024:
            speedup = 1.3
            recommended = True
            rationale = "Sequences >=1024 see some benefit from flash attention."
        else:
            speedup = 1.1
            recommended = False
            rationale = "Short sequences (<1024) have minimal benefit from flash attention overhead."

        return {
            "recommended": recommended,
            "estimated_speedup": round(speedup, 2),
            "rationale": rationale
        }

    @staticmethod
    def compare_attention_strategies(seq_length: int, hidden_size: int) -> Dict:
        """
        Compare standard vs flash vs linear attention tradeoffs.

        Args:
            seq_length: Sequence length
            hidden_size: Hidden dimension size

        Returns:
            dict with keys: strategies (list of dicts), recommended
        """
        strategies = []

        # Standard attention
        standard_memory = seq_length * seq_length * 2 / (1024 ** 2)  # MB
        standard_speed = 1.0
        strategies.append({
            "name": "standard",
            "memory_mb": round(standard_memory, 2),
            "relative_speed": standard_speed,
            "quality": "exact",
            "use_case": "Short sequences, research"
        })

        # Flash attention
        flash_memory = seq_length * hidden_size * 2 / (1024 ** 2)  # Linear memory
        flash_speed = 2.0 if seq_length >= 2048 else 1.2
        strategies.append({
            "name": "flash",
            "memory_mb": round(flash_memory, 2),
            "relative_speed": flash_speed,
            "quality": "exact",
            "use_case": "Long sequences, production"
        })

        # Linear attention (approximation)
        linear_memory = seq_length * hidden_size * 2 / (1024 ** 2)
        linear_speed = 3.0
        strategies.append({
            "name": "linear",
            "memory_mb": round(linear_memory, 2),
            "relative_speed": linear_speed,
            "quality": "approximate",
            "use_case": "Very long sequences, quality tradeoff acceptable"
        })

        # Recommend based on sequence length
        if seq_length >= 8192:
            recommended = "linear"
        elif seq_length >= 2048:
            recommended = "flash"
        else:
            recommended = "standard"

        return {
            "strategies": strategies,
            "recommended": recommended
        }


class VAEOptimizer:
    """Optimize video autoencoder settings."""

    @staticmethod
    def recommend_latent_channels(input_resolution: Tuple[int, int], quality_target: str) -> Dict:
        """
        Recommend latent channel count based on resolution and quality.

        Args:
            input_resolution: (height, width) tuple
            quality_target: One of "low", "medium", "high"

        Returns:
            dict with keys: latent_channels, compression_ratio, rationale
        """
        if quality_target not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid quality_target: {quality_target}")

        height, width = input_resolution
        pixels = height * width

        # Base latent channels on quality and resolution
        if quality_target == "high":
            if pixels > 2048 * 2048:
                latent_channels = 16
            elif pixels > 1024 * 1024:
                latent_channels = 12
            else:
                latent_channels = 8
            rationale = "High quality needs more latent channels to preserve detail."
        elif quality_target == "medium":
            if pixels > 2048 * 2048:
                latent_channels = 8
            else:
                latent_channels = 4
            rationale = "Medium quality balances latent channels with efficiency."
        else:  # low
            latent_channels = 4
            rationale = "Low quality uses minimal latent channels for fastest encoding."

        # Typical spatial compression is 8x8 = 64x
        compression_ratio = 64

        return {
            "latent_channels": latent_channels,
            "compression_ratio": compression_ratio,
            "rationale": rationale
        }

    @staticmethod
    def optimize_encoding_pipeline(config: Dict) -> Dict:
        """
        Suggest encoding optimizations (tiling, slicing, precision).

        Args:
            config: dict with keys: resolution, num_frames, memory_budget_gb

        Returns:
            dict with keys: use_tiling, tile_size, use_slicing, slice_frames, precision
        """
        resolution = config.get("resolution", (512, 512))
        num_frames = config.get("num_frames", 16)
        memory_budget_gb = config.get("memory_budget_gb", 8.0)

        height, width = resolution
        pixels = height * width

        # Estimate memory needed (rough)
        frame_memory_gb = (pixels * 3 * 4) / (1024 ** 3)  # RGB fp32
        total_memory_gb = frame_memory_gb * num_frames

        use_tiling = False
        tile_size = None
        use_slicing = False
        slice_frames = None
        precision = "fp32"

        # High resolution -> use tiling
        if pixels > 1024 * 1024:
            use_tiling = True
            tile_size = (512, 512)

        # Long videos -> use temporal slicing
        if num_frames > 32:
            use_slicing = True
            slice_frames = 16

        # Memory constrained -> reduce precision
        if total_memory_gb > memory_budget_gb * 0.8:
            precision = "fp16"

        return {
            "use_tiling": use_tiling,
            "tile_size": tile_size,
            "use_slicing": use_slicing,
            "slice_frames": slice_frames,
            "precision": precision
        }

    @staticmethod
    def recommend_compression_ratio(input_shape: Tuple[int, int, int], target_quality: str) -> Dict:
        """
        Recommend optimal compression settings.

        Args:
            input_shape: (frames, height, width) tuple
            target_quality: One of "low", "medium", "high"

        Returns:
            dict with keys: spatial_factor, temporal_factor, total_compression, rationale
        """
        if target_quality not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid target_quality: {target_quality}")

        frames, height, width = input_shape

        # Standard spatial compression
        if target_quality == "high":
            spatial_factor = 8
            temporal_factor = 4
            rationale = "Conservative compression for high quality."
        elif target_quality == "medium":
            spatial_factor = 8
            temporal_factor = 8
            rationale = "Balanced compression for medium quality."
        else:  # low
            spatial_factor = 16
            temporal_factor = 8
            rationale = "Aggressive compression for low quality/high speed."

        total_compression = spatial_factor * spatial_factor * temporal_factor

        return {
            "spatial_factor": spatial_factor,
            "temporal_factor": temporal_factor,
            "total_compression": total_compression,
            "rationale": rationale
        }

    @staticmethod
    def analyze_bottleneck(config: Dict) -> Dict:
        """
        Identify and suggest fixes for VAE bottlenecks.

        Args:
            config: dict with keys: resolution, num_frames, latent_channels, encoding_time_ms

        Returns:
            dict with keys: bottleneck, severity, suggestions
        """
        resolution = config.get("resolution", (512, 512))
        num_frames = config.get("num_frames", 16)
        latent_channels = config.get("latent_channels", 4)
        encoding_time_ms = config.get("encoding_time_ms", 1000)

        height, width = resolution
        pixels = height * width

        bottleneck = None
        severity = "low"
        suggestions = []

        # Check spatial bottleneck
        if pixels > 2048 * 2048:
            bottleneck = "spatial_resolution"
            severity = "high"
            suggestions.append("Enable spatial tiling with 512x512 or 1024x1024 tiles")
            suggestions.append("Consider reducing input resolution or using progressive encoding")
        elif pixels > 1024 * 1024:
            bottleneck = "spatial_resolution"
            severity = "medium"
            suggestions.append("Consider enabling spatial tiling for faster encoding")

        # Check temporal bottleneck
        if num_frames > 64:
            if not bottleneck:
                bottleneck = "temporal_length"
            severity = "high"
            suggestions.append("Enable temporal slicing with 16-32 frame chunks")
        elif num_frames > 32:
            if not bottleneck:
                bottleneck = "temporal_length"
                severity = "medium"
            suggestions.append("Consider temporal slicing for long videos")

        # Check latent channel bottleneck
        if latent_channels > 16:
            if not bottleneck:
                bottleneck = "latent_channels"
                severity = "medium"
            suggestions.append("Reduce latent channels if quality target allows")

        # Check encoding time
        expected_time_ms = (pixels * num_frames) / 10000  # Rough heuristic
        if encoding_time_ms > expected_time_ms * 3:
            if not bottleneck:
                bottleneck = "encoding_speed"
                severity = "high"
            suggestions.append("Use fp16 precision for faster encoding")
            suggestions.append("Enable GPU optimizations if not already enabled")

        if not bottleneck:
            bottleneck = "none"
            suggestions.append("Configuration appears well-optimized")

        return {
            "bottleneck": bottleneck,
            "severity": severity,
            "suggestions": suggestions
        }


class InferenceOptimizer:
    """Optimize full inference pipeline."""

    @staticmethod
    def recommend_config(resolution: Tuple[int, int], target_fps: float, quality: str) -> Dict:
        """
        Recommend full inference config.

        Args:
            resolution: (height, width) tuple
            target_fps: Target frames per second
            quality: One of "low", "medium", "high"

        Returns:
            dict with keys: num_steps, guidance_scale, precision, batch_size, use_skip_layers
        """
        if quality not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid quality: {quality}")

        height, width = resolution
        pixels = height * width

        if quality == "high":
            num_steps = 50
            guidance_scale = 7.5
            precision = "fp32"
            use_skip_layers = False
        elif quality == "medium":
            num_steps = 30
            guidance_scale = 5.0
            precision = "fp16"
            use_skip_layers = False
        else:  # low
            num_steps = 15
            guidance_scale = 3.0
            precision = "fp16"
            use_skip_layers = True

        # Batch size based on resolution
        if pixels > 2048 * 2048:
            batch_size = 1
        elif pixels > 1024 * 1024:
            batch_size = 2
        else:
            batch_size = 4

        return {
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
            "precision": precision,
            "batch_size": batch_size,
            "use_skip_layers": use_skip_layers
        }

    @staticmethod
    def optimize_batch_processing(num_videos: int, gpu_memory_gb: float) -> Dict:
        """
        Recommend batch size and parallelism.

        Args:
            num_videos: Number of videos to generate
            gpu_memory_gb: Available GPU memory in GB

        Returns:
            dict with keys: batch_size, num_batches, parallel_workers, estimated_time_multiplier
        """
        # Estimate memory per video (rough heuristic)
        memory_per_video_gb = 2.0  # Assume ~2GB per video

        max_batch_size = max(1, int(gpu_memory_gb / memory_per_video_gb * 0.8))
        batch_size = min(max_batch_size, num_videos)
        num_batches = (num_videos + batch_size - 1) // batch_size

        # Parallel workers based on available memory
        if gpu_memory_gb >= 24:
            parallel_workers = 4
        elif gpu_memory_gb >= 16:
            parallel_workers = 2
        else:
            parallel_workers = 1

        # Time multiplier (batching is faster than sequential)
        sequential_time = num_videos
        batched_time = num_batches / parallel_workers
        estimated_time_multiplier = batched_time / sequential_time

        return {
            "batch_size": batch_size,
            "num_batches": num_batches,
            "parallel_workers": parallel_workers,
            "estimated_time_multiplier": round(estimated_time_multiplier, 2)
        }

    @staticmethod
    def recommend_precision(config: Dict) -> Dict:
        """
        Recommend fp16/bf16/fp32 based on hardware and quality needs.

        Args:
            config: dict with keys: quality_target, has_tensor_cores, has_bf16_support

        Returns:
            dict with keys: precision, rationale, expected_speedup
        """
        quality_target = config.get("quality_target", "medium")
        has_tensor_cores = config.get("has_tensor_cores", False)
        has_bf16_support = config.get("has_bf16_support", False)

        if quality_target == "high":
            precision = "fp32"
            rationale = "High quality target requires fp32 precision."
            expected_speedup = 1.0
        elif has_bf16_support and has_tensor_cores:
            precision = "bf16"
            rationale = "bf16 provides best speed with tensor cores while maintaining quality."
            expected_speedup = 2.0
        elif has_tensor_cores:
            precision = "fp16"
            rationale = "fp16 leverages tensor cores for 2x speedup."
            expected_speedup = 2.0
        else:
            precision = "fp16"
            rationale = "fp16 provides modest speedup even without tensor cores."
            expected_speedup = 1.3

        return {
            "precision": precision,
            "rationale": rationale,
            "expected_speedup": round(expected_speedup, 2)
        }

    @staticmethod
    def estimate_speedup(current_config: Dict, optimized_config: Dict) -> Dict:
        """
        Estimate speedup from config changes.

        Args:
            current_config: dict with keys: num_steps, precision, use_skip_layers
            optimized_config: dict with keys: num_steps, precision, use_skip_layers

        Returns:
            dict with keys: total_speedup, breakdown (dict), recommendations
        """
        current_steps = current_config.get("num_steps", 30)
        current_precision = current_config.get("precision", "fp32")
        current_skip = current_config.get("use_skip_layers", False)

        opt_steps = optimized_config.get("num_steps", 30)
        opt_precision = optimized_config.get("precision", "fp32")
        opt_skip = optimized_config.get("use_skip_layers", False)

        # Step reduction speedup
        step_speedup = current_steps / opt_steps if opt_steps > 0 else 1.0

        # Precision speedup
        precision_speedup = 1.0
        if current_precision == "fp32" and opt_precision in ["fp16", "bf16"]:
            precision_speedup = 1.8

        # Skip layers speedup
        skip_speedup = 1.2 if opt_skip and not current_skip else 1.0

        total_speedup = step_speedup * precision_speedup * skip_speedup

        recommendations = []
        if step_speedup > 1.1:
            recommendations.append(f"Reduce steps from {current_steps} to {opt_steps}")
        if precision_speedup > 1.1:
            recommendations.append(f"Switch from {current_precision} to {opt_precision}")
        if skip_speedup > 1.1:
            recommendations.append("Enable skip layer strategy")

        return {
            "total_speedup": round(total_speedup, 2),
            "breakdown": {
                "steps": round(step_speedup, 2),
                "precision": round(precision_speedup, 2),
                "skip_layers": round(skip_speedup, 2)
            },
            "recommendations": recommendations
        }


class ResolutionOptimizer:
    """Optimize resolution and frame settings."""

    @staticmethod
    def recommend_resolution(target_aspect: float, quality: str, memory_gb: float) -> Dict:
        """
        Recommend optimal resolution.

        Args:
            target_aspect: Target aspect ratio (width/height)
            quality: One of "low", "medium", "high"
            memory_gb: Available GPU memory in GB

        Returns:
            dict with keys: resolution, aspect_ratio, rationale
        """
        if quality not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid quality: {quality}")

        # Base resolutions by quality
        if quality == "high":
            base_height = 1024
        elif quality == "medium":
            base_height = 768
        else:  # low
            base_height = 512

        # Adjust based on memory
        if memory_gb < 8:
            base_height = min(base_height, 512)
        elif memory_gb < 16:
            base_height = min(base_height, 768)

        # Calculate width from aspect ratio
        width = int(base_height * target_aspect)

        # Round to multiples of 64 for optimal processing
        height = (base_height // 64) * 64
        width = (width // 64) * 64

        actual_aspect = width / height

        return {
            "resolution": (height, width),
            "aspect_ratio": round(actual_aspect, 3),
            "rationale": f"Optimized for {quality} quality with {memory_gb}GB memory, rounded to 64-pixel boundaries."
        }

    @staticmethod
    def optimize_frame_count(duration_seconds: float, target_fps: float, memory_gb: float) -> Dict:
        """
        Recommend frames for given constraints.

        Args:
            duration_seconds: Desired video duration in seconds
            target_fps: Target frames per second
            memory_gb: Available GPU memory in GB

        Returns:
            dict with keys: num_frames, actual_fps, actual_duration, rationale
        """
        ideal_frames = int(duration_seconds * target_fps)

        # Memory constraints
        # Rough estimate: 0.5GB per frame at 512x512
        max_frames_by_memory = int(memory_gb / 0.5)

        # Also consider temporal coherence limits (VAE typically handles 16-32 frames well)
        max_coherent_frames = 64

        num_frames = min(ideal_frames, max_frames_by_memory, max_coherent_frames)
        num_frames = max(1, num_frames)  # At least 1 frame

        actual_duration = num_frames / target_fps
        actual_fps = target_fps

        rationale = f"Limited by "
        if num_frames == max_frames_by_memory:
            rationale += f"memory constraint ({memory_gb}GB)"
        elif num_frames == max_coherent_frames:
            rationale += "temporal coherence limits (64 frames max)"
        else:
            rationale += "target duration achieved"

        return {
            "num_frames": num_frames,
            "actual_fps": actual_fps,
            "actual_duration": round(actual_duration, 2),
            "rationale": rationale
        }

    @staticmethod
    def analyze_resolution_scaling(base_resolution: Tuple[int, int], scale_factors: List[float]) -> Dict:
        """
        Analyze quality/cost at different scales.

        Args:
            base_resolution: (height, width) tuple
            scale_factors: List of scaling factors to analyze

        Returns:
            dict with keys: analyses (list of dicts), recommended_scale
        """
        if not scale_factors:
            raise ValueError("scale_factors cannot be empty")

        base_height, base_width = base_resolution
        base_pixels = base_height * base_width

        analyses = []
        for scale in scale_factors:
            if scale <= 0:
                raise ValueError("scale_factors must be positive")

            scaled_height = int(base_height * scale)
            scaled_width = int(base_width * scale)
            scaled_pixels = scaled_height * scaled_width

            # Compute cost multiplier (quadratic with resolution)
            compute_multiplier = (scaled_pixels / base_pixels)

            # Quality improvement is logarithmic
            quality_score = math.log(scaled_pixels / 100000 + 1) / math.log(base_pixels / 100000 + 1)
            quality_score = min(quality_score, 2.0)  # Cap at 2x

            # Efficiency = quality per compute
            efficiency = quality_score / compute_multiplier

            analyses.append({
                "scale": scale,
                "resolution": (scaled_height, scaled_width),
                "compute_multiplier": round(compute_multiplier, 2),
                "quality_score": round(quality_score, 3),
                "efficiency": round(efficiency, 3)
            })

        # Recommend most efficient scale
        best = max(analyses, key=lambda x: x["efficiency"])
        recommended_scale = best["scale"]

        return {
            "analyses": analyses,
            "recommended_scale": recommended_scale
        }

    @staticmethod
    def recommend_tiling_strategy(resolution: Tuple[int, int], memory_gb: float) -> Dict:
        """
        Recommend spatial tiling for large resolutions.

        Args:
            resolution: (height, width) tuple
            memory_gb: Available GPU memory in GB

        Returns:
            dict with keys: use_tiling, tile_size, num_tiles, overlap, rationale
        """
        height, width = resolution
        pixels = height * width

        # Estimate memory needed (rough)
        estimated_memory_gb = (pixels * 3 * 4) / (1024 ** 3)  # RGB fp32

        use_tiling = estimated_memory_gb > memory_gb * 0.7

        if not use_tiling:
            return {
                "use_tiling": False,
                "tile_size": None,
                "num_tiles": 1,
                "overlap": 0,
                "rationale": f"Resolution fits in memory ({estimated_memory_gb:.2f}GB < {memory_gb}GB)"
            }

        # Determine tile size based on memory
        if memory_gb >= 16:
            tile_size = (1024, 1024)
        elif memory_gb >= 8:
            tile_size = (768, 768)
        else:
            tile_size = (512, 512)

        tile_height, tile_width = tile_size

        # Calculate number of tiles needed
        tiles_h = (height + tile_height - 1) // tile_height
        tiles_w = (width + tile_width - 1) // tile_width
        num_tiles = tiles_h * tiles_w

        # Overlap for smooth blending
        overlap = 64

        return {
            "use_tiling": True,
            "tile_size": tile_size,
            "num_tiles": num_tiles,
            "overlap": overlap,
            "rationale": f"Tiling required for {height}x{width} with {memory_gb}GB memory. Using {tile_height}x{tile_width} tiles."
        }
