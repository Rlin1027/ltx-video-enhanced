"""
LTX-Video Enhanced Benchmark Module

Provides estimation-based benchmarking for video generation models.
All metrics are theoretical computations, no runtime measurements required.
"""

import math
from typing import Dict, List, Tuple, Any


class FLOPSEstimator:
    """Estimate computational cost of model components."""

    def estimate_attention_flops(self, seq_length: int, hidden_size: int, num_heads: int) -> dict:
        """
        Estimate FLOPs for single attention layer.

        Attention computation:
        - Q, K, V projections: 3 * (seq_len * hidden * hidden)
        - QK^T: seq_len^2 * hidden
        - Softmax: ~3 * seq_len^2 (exp, sum, div)
        - Attention * V: seq_len^2 * hidden
        - Output projection: seq_len * hidden * hidden

        Args:
            seq_length: Number of tokens
            hidden_size: Hidden dimension
            num_heads: Number of attention heads

        Returns:
            dict with breakdown of FLOPs
        """
        # QKV projections
        qkv_flops = 3 * seq_length * hidden_size * hidden_size

        # Attention matrix computation (per head)
        head_dim = hidden_size // num_heads
        attn_matrix_flops = num_heads * seq_length * seq_length * head_dim

        # Softmax (approximate)
        softmax_flops = 3 * num_heads * seq_length * seq_length

        # Attention output
        attn_output_flops = num_heads * seq_length * seq_length * head_dim

        # Output projection
        output_proj_flops = seq_length * hidden_size * hidden_size

        total = qkv_flops + attn_matrix_flops + softmax_flops + attn_output_flops + output_proj_flops

        return {
            "qkv_projection": qkv_flops,
            "attention_matrix": attn_matrix_flops,
            "softmax": softmax_flops,
            "attention_output": attn_output_flops,
            "output_projection": output_proj_flops,
            "total": total,
            "gflops": total / 1e9
        }

    def estimate_transformer_flops(self, config: dict, seq_length: int) -> dict:
        """
        Estimate total FLOPs for full transformer.

        Args:
            config: dict with num_layers, hidden_size, num_heads, intermediate_size, cross_attention_dim (optional)
            seq_length: Token sequence length

        Returns:
            dict with per-layer and total FLOPs
        """
        num_layers = config.get("num_layers", 24)
        hidden_size = config.get("hidden_size", 1024)
        num_heads = config.get("num_heads", 16)
        intermediate_size = config.get("intermediate_size", hidden_size * 4)
        cross_attn_dim = config.get("cross_attention_dim", 0)

        # Self-attention per layer
        self_attn = self.estimate_attention_flops(seq_length, hidden_size, num_heads)
        self_attn_total = self_attn["total"]

        # Cross-attention per layer (if enabled)
        cross_attn_total = 0
        if cross_attn_dim > 0:
            # Cross-attention uses text conditioning sequence (assume 77 tokens)
            text_seq_len = 77
            # Q from video, K/V from text
            q_proj = seq_length * hidden_size * hidden_size
            kv_proj = 2 * text_seq_len * hidden_size * cross_attn_dim
            attn_matrix = num_heads * seq_length * text_seq_len * (hidden_size // num_heads)
            softmax = 3 * num_heads * seq_length * text_seq_len
            attn_out = num_heads * seq_length * text_seq_len * (hidden_size // num_heads)
            out_proj = seq_length * hidden_size * hidden_size
            cross_attn_total = q_proj + kv_proj + attn_matrix + softmax + attn_out + out_proj

        # Feed-forward per layer
        # Two linear layers: hidden -> intermediate, intermediate -> hidden
        ff_total = 2 * seq_length * hidden_size * intermediate_size

        # Layer norm (negligible, ~5 * seq_len * hidden for two norms)
        ln_total = 5 * seq_length * hidden_size

        # Per layer total
        per_layer = self_attn_total + cross_attn_total + ff_total + ln_total

        # All layers
        total = per_layer * num_layers

        return {
            "self_attention_per_layer": self_attn_total,
            "cross_attention_per_layer": cross_attn_total,
            "feedforward_per_layer": ff_total,
            "layer_norm_per_layer": ln_total,
            "flops_per_layer": per_layer,
            "num_layers": num_layers,
            "total": total,
            "gflops": total / 1e9,
            "tflops": total / 1e12
        }

    def estimate_vae_flops(self, input_shape: tuple, config: dict) -> dict:
        """
        Estimate FLOPs for VAE encode/decode.

        Args:
            input_shape: (batch, channels, frames, height, width)
            config: dict with num_blocks, base_channels, latent_channels

        Returns:
            dict with encode/decode FLOPs
        """
        batch, in_channels, frames, height, width = input_shape
        num_blocks = config.get("num_blocks", 4)
        base_channels = config.get("base_channels", 128)
        latent_channels = config.get("latent_channels", 16)

        # Encoder: progressive downsampling
        # Each block: 3D conv (k=3) + downsampling (k=2, stride=2)
        encode_flops = 0
        c, f, h, w = in_channels, frames, height, width

        for i in range(num_blocks):
            out_c = base_channels * (2 ** i)
            # 3D conv: kernel_vol * in_c * out_c * output_vol
            kernel_vol = 3 * 3 * 3
            output_vol = batch * f * h * w
            conv_flops = kernel_vol * c * out_c * output_vol
            encode_flops += conv_flops

            # Downsample (spatial only for first blocks, temporal+spatial later)
            if i < num_blocks - 1:
                h //= 2
                w //= 2
                if i >= num_blocks // 2:
                    f //= 2
            c = out_c

        # Final projection to latent
        final_conv_flops = 3 * 3 * 3 * c * latent_channels * batch * f * h * w
        encode_flops += final_conv_flops

        # Decoder: reverse process (upsampling)
        decode_flops = 0
        c, f, h, w = latent_channels, frames // 4, height // 16, width // 16

        for i in range(num_blocks):
            out_c = base_channels * (2 ** (num_blocks - 1 - i))
            kernel_vol = 3 * 3 * 3
            output_vol = batch * f * h * w
            conv_flops = kernel_vol * c * out_c * output_vol
            decode_flops += conv_flops

            # Upsample
            if i < num_blocks - 1:
                h *= 2
                w *= 2
                if i >= num_blocks // 2:
                    f *= 2
            c = out_c

        # Final projection to pixel space
        final_conv_flops = 3 * 3 * 3 * c * in_channels * batch * frames * height * width
        decode_flops += final_conv_flops

        return {
            "encode_flops": encode_flops,
            "decode_flops": decode_flops,
            "total": encode_flops + decode_flops,
            "encode_gflops": encode_flops / 1e9,
            "decode_gflops": decode_flops / 1e9,
            "total_gflops": (encode_flops + decode_flops) / 1e9
        }

    def estimate_pipeline_flops(self, pipeline_config: dict) -> dict:
        """
        Estimate total FLOPs for full inference pipeline.

        Args:
            pipeline_config: dict with:
                - resolution: (height, width)
                - num_frames: int
                - num_steps: int
                - transformer_config: dict
                - vae_config: dict
                - patch_size: int (default 2)
                - guidance_scale: float (default 1.0, >1 = CFG with 2x forward passes)

        Returns:
            dict with component-wise and total FLOPs
        """
        resolution = pipeline_config.get("resolution", (512, 512))
        num_frames = pipeline_config.get("num_frames", 16)
        num_steps = pipeline_config.get("num_steps", 50)
        transformer_config = pipeline_config.get("transformer_config", {})
        vae_config = pipeline_config.get("vae_config", {})
        patch_size = pipeline_config.get("patch_size", 2)
        guidance_scale = pipeline_config.get("guidance_scale", 1.0)

        height, width = resolution

        # VAE encode (initial noise is random, no encode needed for T2V)
        # VAE decode (final step)
        latent_frames = num_frames // 4  # Temporal compression
        latent_h = height // 8  # Spatial compression
        latent_w = width // 8
        latent_channels = vae_config.get("latent_channels", 16)

        vae_input_shape = (1, 3, num_frames, height, width)
        vae_flops = self.estimate_vae_flops(vae_input_shape, vae_config)
        # Only decode for T2V
        vae_total = vae_flops["decode_flops"]

        # Transformer denoising steps
        # Sequence length after patchification
        seq_len = latent_frames * (latent_h // patch_size) * (latent_w // patch_size)

        transformer_flops = self.estimate_transformer_flops(transformer_config, seq_len)

        # CFG doubles the forward passes
        cfg_multiplier = 2.0 if guidance_scale > 1.0 else 1.0

        transformer_total = transformer_flops["total"] * num_steps * cfg_multiplier

        total = vae_total + transformer_total

        return {
            "vae_decode": vae_total,
            "transformer_denoising": transformer_total,
            "transformer_steps": num_steps,
            "cfg_multiplier": cfg_multiplier,
            "sequence_length": seq_len,
            "total": total,
            "total_gflops": total / 1e9,
            "total_tflops": total / 1e12
        }


class MemoryEstimator:
    """Estimate GPU memory requirements."""

    def estimate_model_memory(self, config: dict) -> dict:
        """
        Estimate memory for model parameters.

        Args:
            config: dict with model architecture details
                - num_layers: int
                - hidden_size: int
                - num_heads: int
                - intermediate_size: int
                - cross_attention_dim: int (optional)
                - vae_channels: list[int] (VAE channel progression)
                - latent_channels: int

        Returns:
            dict with parameter counts and memory in MB/GB
        """
        num_layers = config.get("num_layers", 24)
        hidden_size = config.get("hidden_size", 1024)
        intermediate_size = config.get("intermediate_size", hidden_size * 4)
        cross_attn_dim = config.get("cross_attention_dim", 0)

        # Transformer parameters per layer
        # Self-attention: QKV (3 * h * h) + output (h * h)
        self_attn_params = 4 * hidden_size * hidden_size

        # Cross-attention (if enabled)
        cross_attn_params = 0
        if cross_attn_dim > 0:
            # Q (h * h), K/V (2 * h * cross_dim), output (h * h)
            cross_attn_params = 2 * hidden_size * hidden_size + 2 * hidden_size * cross_attn_dim

        # Feed-forward: two linear layers
        ff_params = 2 * hidden_size * intermediate_size

        # Layer norms: 2 * hidden_size (scale + bias) * 2-3 norms
        ln_params = 6 * hidden_size

        params_per_layer = self_attn_params + cross_attn_params + ff_params + ln_params
        transformer_params = params_per_layer * num_layers

        # VAE parameters (rough estimate)
        vae_channels = config.get("vae_channels", [128, 256, 512, 512])
        latent_channels = config.get("latent_channels", 16)

        vae_params = 0
        for i in range(len(vae_channels)):
            in_c = vae_channels[i - 1] if i > 0 else 3
            out_c = vae_channels[i]
            # 3D conv: k^3 * in * out (kernel=3)
            vae_params += 27 * in_c * out_c

        # Decoder (reverse)
        for i in range(len(vae_channels)):
            in_c = vae_channels[len(vae_channels) - 1 - i]
            out_c = vae_channels[len(vae_channels) - 2 - i] if i < len(vae_channels) - 1 else 3
            vae_params += 27 * in_c * out_c

        # Latent projections
        vae_params += 27 * vae_channels[-1] * latent_channels
        vae_params += 27 * latent_channels * vae_channels[-1]

        total_params = transformer_params + vae_params

        # Memory calculation (fp32 = 4 bytes, fp16 = 2 bytes)
        memory_fp32 = total_params * 4 / (1024 ** 2)  # MB
        memory_fp16 = total_params * 2 / (1024 ** 2)

        return {
            "transformer_params": transformer_params,
            "vae_params": vae_params,
            "total_params": total_params,
            "params_millions": total_params / 1e6,
            "params_billions": total_params / 1e9,
            "memory_fp32_mb": memory_fp32,
            "memory_fp16_mb": memory_fp16,
            "memory_fp32_gb": memory_fp32 / 1024,
            "memory_fp16_gb": memory_fp16 / 1024
        }

    def estimate_activation_memory(self, config: dict, input_shape: tuple) -> dict:
        """
        Estimate peak activation memory during forward pass.

        Args:
            config: model config
            input_shape: (batch, channels, frames, height, width)

        Returns:
            dict with activation memory estimates
        """
        batch, channels, frames, height, width = input_shape
        hidden_size = config.get("hidden_size", 1024)
        num_layers = config.get("num_layers", 24)
        patch_size = config.get("patch_size", 2)

        # Latent space (after VAE encode)
        latent_frames = frames // 4
        latent_h = height // 8
        latent_w = width // 8
        latent_channels = config.get("latent_channels", 16)

        latent_elements = batch * latent_channels * latent_frames * latent_h * latent_w
        latent_memory = latent_elements * 2 / (1024 ** 2)  # fp16, MB

        # Transformer sequence
        seq_len = latent_frames * (latent_h // patch_size) * (latent_w // patch_size)

        # Activations per layer
        # Hidden states: batch * seq_len * hidden_size
        hidden_elements = batch * seq_len * hidden_size

        # Attention matrix: batch * num_heads * seq_len * seq_len
        num_heads = config.get("num_heads", 16)
        attn_elements = batch * num_heads * seq_len * seq_len

        # Intermediate FF: batch * seq_len * intermediate_size
        intermediate_size = config.get("intermediate_size", hidden_size * 4)
        ff_elements = batch * seq_len * intermediate_size

        # Peak per layer (attention + intermediate)
        peak_per_layer = (hidden_elements + attn_elements + ff_elements) * 2 / (1024 ** 2)

        # Gradient checkpointing reduces memory (store only every N layers)
        checkpoint_factor = config.get("gradient_checkpointing", False)
        effective_layers = num_layers // 4 if checkpoint_factor else num_layers

        total_activation_memory = latent_memory + peak_per_layer * effective_layers

        return {
            "latent_memory_mb": latent_memory,
            "hidden_states_per_layer_mb": hidden_elements * 2 / (1024 ** 2),
            "attention_matrix_per_layer_mb": attn_elements * 2 / (1024 ** 2),
            "feedforward_per_layer_mb": ff_elements * 2 / (1024 ** 2),
            "peak_per_layer_mb": peak_per_layer,
            "effective_layers": effective_layers,
            "total_mb": total_activation_memory,
            "total_gb": total_activation_memory / 1024
        }

    def estimate_inference_memory(self, pipeline_config: dict) -> dict:
        """
        Estimate total memory for inference.

        Args:
            pipeline_config: dict with resolution, num_frames, batch_size, model configs

        Returns:
            dict with total memory breakdown
        """
        resolution = pipeline_config.get("resolution", (512, 512))
        num_frames = pipeline_config.get("num_frames", 16)
        batch_size = pipeline_config.get("batch_size", 1)
        model_config = pipeline_config.get("model_config", {})

        height, width = resolution
        input_shape = (batch_size, 3, num_frames, height, width)

        # Model parameters
        model_mem = self.estimate_model_memory(model_config)

        # Activations
        activation_mem = self.estimate_activation_memory(model_config, input_shape)

        # Optimizer states (not needed for inference)
        optimizer_mem = 0

        # Intermediate buffers (rough estimate: 20% of activations)
        buffer_mem = activation_mem["total_mb"] * 0.2

        total_mb = model_mem["memory_fp16_mb"] + activation_mem["total_mb"] + buffer_mem

        return {
            "model_memory_mb": model_mem["memory_fp16_mb"],
            "activation_memory_mb": activation_mem["total_mb"],
            "buffer_memory_mb": buffer_mem,
            "total_mb": total_mb,
            "total_gb": total_mb / 1024,
            "batch_size": batch_size,
            "resolution": f"{height}x{width}",
            "num_frames": num_frames
        }

    def compare_precision_memory(self, config: dict, precisions: List[str]) -> dict:
        """
        Compare memory usage across different precisions.

        Args:
            config: model config
            precisions: list of precision modes ["fp32", "fp16", "bf16", "int8"]

        Returns:
            dict with memory for each precision
        """
        model_mem = self.estimate_model_memory(config)
        total_params = model_mem["total_params"]

        bytes_per_param = {
            "fp32": 4,
            "fp16": 2,
            "bf16": 2,
            "int8": 1,
            "int4": 0.5
        }

        results = {}
        for precision in precisions:
            if precision not in bytes_per_param:
                continue

            bytes_val = bytes_per_param[precision]
            memory_mb = total_params * bytes_val / (1024 ** 2)
            memory_gb = memory_mb / 1024

            results[precision] = {
                "memory_mb": memory_mb,
                "memory_gb": memory_gb,
                "bytes_per_param": bytes_val,
                "compression_ratio": 4.0 / bytes_val  # vs fp32
            }

        return {
            "total_params": total_params,
            "precisions": results
        }


class ThroughputEstimator:
    """Estimate generation throughput."""

    def estimate_tokens_per_second(self, config: dict, hardware: dict) -> dict:
        """
        Estimate theoretical token generation rate.

        Args:
            config: model config
            hardware: dict with:
                - gpu_tflops: peak TFLOPS (e.g., A100 = 312, H100 = 989)
                - memory_bandwidth_gb_s: GB/s (e.g., A100 = 2000, H100 = 3350)
                - efficiency: utilization factor (0.5 = 50%)

        Returns:
            dict with throughput estimates
        """
        gpu_tflops = hardware.get("gpu_tflops", 312)  # A100 default
        memory_bw = hardware.get("memory_bandwidth_gb_s", 2000)
        efficiency = hardware.get("efficiency", 0.5)

        hidden_size = config.get("hidden_size", 1024)
        num_layers = config.get("num_layers", 24)

        # FLOPs per token (rough estimate)
        # Each layer: self-attn (4 * h^2) + FF (2 * h * intermediate)
        intermediate_size = config.get("intermediate_size", hidden_size * 4)
        flops_per_token = num_layers * (4 * hidden_size ** 2 + 2 * hidden_size * intermediate_size)

        # Compute-bound throughput
        effective_tflops = gpu_tflops * efficiency
        compute_tokens_per_sec = (effective_tflops * 1e12) / flops_per_token

        # Memory-bound throughput
        # Each token requires loading model params (~4 * h * h per layer)
        bytes_per_token = num_layers * 4 * hidden_size * hidden_size * 2  # fp16
        memory_tokens_per_sec = (memory_bw * 1e9) / bytes_per_token

        # Actual throughput is min of compute and memory
        tokens_per_sec = min(compute_tokens_per_sec, memory_tokens_per_sec)

        bottleneck = "compute" if compute_tokens_per_sec < memory_tokens_per_sec else "memory"

        return {
            "compute_tokens_per_sec": compute_tokens_per_sec,
            "memory_tokens_per_sec": memory_tokens_per_sec,
            "actual_tokens_per_sec": tokens_per_sec,
            "bottleneck": bottleneck,
            "flops_per_token": flops_per_token,
            "gpu_tflops": gpu_tflops,
            "efficiency": efficiency
        }

    def estimate_video_generation_time(self, resolution: Tuple[int, int], num_frames: int,
                                       num_steps: int, config: dict, hardware: dict = None) -> dict:
        """
        Estimate wall-clock time for video generation.

        Args:
            resolution: (height, width)
            num_frames: number of frames
            num_steps: denoising steps
            config: model config
            hardware: hardware specs (optional, defaults to A100)

        Returns:
            dict with time estimates
        """
        if hardware is None:
            hardware = {"gpu_tflops": 312, "memory_bandwidth_gb_s": 2000, "efficiency": 0.5}

        height, width = resolution
        patch_size = config.get("patch_size", 2)

        # Sequence length
        latent_frames = num_frames // 4
        latent_h = height // 8
        latent_w = width // 8
        seq_len = latent_frames * (latent_h // patch_size) * (latent_w // patch_size)

        # Tokens per second
        throughput = self.estimate_tokens_per_second(config, hardware)
        tokens_per_sec = throughput["actual_tokens_per_sec"]

        # Time per denoising step
        time_per_step = seq_len / tokens_per_sec

        # CFG doubles the time
        guidance_scale = config.get("guidance_scale", 1.0)
        cfg_multiplier = 2.0 if guidance_scale > 1.0 else 1.0

        # Total denoising time
        denoising_time = time_per_step * num_steps * cfg_multiplier

        # VAE decode time (rough estimate: 10% of denoising)
        vae_time = denoising_time * 0.1

        total_time = denoising_time + vae_time

        return {
            "sequence_length": seq_len,
            "time_per_step_sec": time_per_step,
            "denoising_steps": num_steps,
            "cfg_multiplier": cfg_multiplier,
            "denoising_time_sec": denoising_time,
            "vae_decode_time_sec": vae_time,
            "total_time_sec": total_time,
            "total_time_min": total_time / 60,
            "frames_per_sec": num_frames / total_time if total_time > 0 else 0
        }

    def estimate_batch_throughput(self, batch_size: int, config: dict, hardware: dict) -> dict:
        """
        Estimate throughput with batching.

        Args:
            batch_size: number of videos in batch
            config: model config
            hardware: hardware specs

        Returns:
            dict with batch throughput metrics
        """
        # Single-item throughput
        single_throughput = self.estimate_tokens_per_second(config, hardware)
        single_tokens_per_sec = single_throughput["actual_tokens_per_sec"]

        # Batching improves compute utilization but increases memory
        # Efficiency gain plateaus after batch_size ~8-16
        batch_efficiency = min(1.0, 0.5 + 0.5 * math.log2(batch_size) / 4)

        # Effective throughput
        batch_tokens_per_sec = single_tokens_per_sec * batch_size * batch_efficiency
        videos_per_hour = batch_tokens_per_sec * 3600 / config.get("sequence_length", 1024)

        return {
            "batch_size": batch_size,
            "single_tokens_per_sec": single_tokens_per_sec,
            "batch_tokens_per_sec": batch_tokens_per_sec,
            "batch_efficiency": batch_efficiency,
            "videos_per_hour": videos_per_hour,
            "speedup_vs_single": batch_efficiency * batch_size
        }

    def compare_configurations(self, configs: List[dict]) -> dict:
        """
        Rank configurations by throughput.

        Args:
            configs: list of dicts with name, model_config, hardware

        Returns:
            dict with ranked configs
        """
        results = []

        for cfg in configs:
            name = cfg.get("name", "unnamed")
            model_config = cfg.get("model_config", {})
            hardware = cfg.get("hardware", {"gpu_tflops": 312, "memory_bandwidth_gb_s": 2000, "efficiency": 0.5})

            throughput = self.estimate_tokens_per_second(model_config, hardware)

            results.append({
                "name": name,
                "tokens_per_sec": throughput["actual_tokens_per_sec"],
                "bottleneck": throughput["bottleneck"],
                "gpu_tflops": hardware.get("gpu_tflops", 312)
            })

        # Sort by throughput descending
        results.sort(key=lambda x: x["tokens_per_sec"], reverse=True)

        return {
            "ranked_configs": results,
            "fastest": results[0]["name"] if results else None,
            "slowest": results[-1]["name"] if results else None
        }


class QualityEstimator:
    """Estimate generation quality metrics."""

    def estimate_quality_score(self, num_steps: int, resolution: Tuple[int, int],
                               guidance_scale: float) -> dict:
        """
        Estimate synthetic quality score based on generation parameters.

        Quality factors:
        - Denoising steps: diminishing returns after 50 steps
        - Resolution: higher is better, but returns diminish above 1024
        - Guidance scale: optimal around 7-9, too low/high hurts quality

        Args:
            num_steps: denoising steps
            resolution: (height, width)
            guidance_scale: CFG scale

        Returns:
            dict with quality score (0-100) and breakdown
        """
        height, width = resolution

        # Step quality: sigmoid curve, saturates at 100 steps
        step_quality = 100 * (1 - math.exp(-num_steps / 30))

        # Resolution quality: log scale, reference 512x512 = 50
        pixel_count = height * width
        reference_pixels = 512 * 512
        resolution_quality = 50 + 20 * math.log2(pixel_count / reference_pixels)
        resolution_quality = max(0, min(100, resolution_quality))

        # Guidance quality: quadratic penalty from optimal range [7, 9]
        optimal_guidance = 8.0
        guidance_penalty = min(20, ((guidance_scale - optimal_guidance) ** 2) * 2)
        guidance_quality = 100 - guidance_penalty

        # Weighted combination
        overall_quality = (
            step_quality * 0.5 +
            resolution_quality * 0.3 +
            guidance_quality * 0.2
        )

        return {
            "overall_quality": overall_quality,
            "step_quality": step_quality,
            "resolution_quality": resolution_quality,
            "guidance_quality": guidance_quality,
            "num_steps": num_steps,
            "resolution": f"{height}x{width}",
            "guidance_scale": guidance_scale,
            "rating": self._quality_rating(overall_quality)
        }

    def _quality_rating(self, score: float) -> str:
        """Convert quality score to rating."""
        if score >= 90:
            return "excellent"
        elif score >= 75:
            return "good"
        elif score >= 60:
            return "fair"
        elif score >= 40:
            return "poor"
        else:
            return "very_poor"

    def analyze_step_quality_curve(self, max_steps: int = 100) -> dict:
        """
        Analyze quality vs steps curve to find diminishing returns point.

        Args:
            max_steps: maximum steps to analyze

        Returns:
            dict with curve analysis
        """
        steps = [10, 20, 30, 40, 50, 60, 75, 100]
        if max_steps not in steps:
            steps.append(max_steps)
        steps.sort()

        quality_curve = []
        marginal_gains = []

        prev_quality = 0
        for s in steps:
            q = 100 * (1 - math.exp(-s / 30))
            quality_curve.append({"steps": s, "quality": q})

            if prev_quality > 0:
                marginal_gain = q - prev_quality
                marginal_gains.append({"steps": s, "marginal_gain": marginal_gain})

            prev_quality = q

        # Find elbow point (where marginal gain drops below 2)
        elbow_point = 50  # default
        for mg in marginal_gains:
            if mg["marginal_gain"] < 2:
                elbow_point = mg["steps"]
                break

        return {
            "quality_curve": quality_curve,
            "marginal_gains": marginal_gains,
            "elbow_point": elbow_point,
            "recommendation": f"Use {elbow_point} steps for optimal quality/speed tradeoff"
        }

    def estimate_temporal_consistency(self, num_frames: int, resolution: Tuple[int, int]) -> dict:
        """
        Estimate temporal coherence score.

        Longer videos and higher resolutions make temporal consistency harder.

        Args:
            num_frames: number of frames
            resolution: (height, width)

        Returns:
            dict with temporal consistency estimate
        """
        height, width = resolution

        # Base consistency (100 for ideal case)
        base_consistency = 100

        # Frame count penalty: harder to maintain consistency over long sequences
        frame_penalty = (num_frames - 16) * 0.5 if num_frames > 16 else 0
        frame_penalty = min(30, frame_penalty)

        # Resolution penalty: higher res = more spatial detail to keep consistent
        pixel_count = height * width
        reference_pixels = 512 * 512
        resolution_penalty = max(0, 10 * math.log2(pixel_count / reference_pixels))
        resolution_penalty = min(20, resolution_penalty)

        consistency_score = base_consistency - frame_penalty - resolution_penalty
        consistency_score = max(0, consistency_score)

        # Flicker risk (inverse of consistency)
        flicker_risk = 100 - consistency_score

        return {
            "consistency_score": consistency_score,
            "flicker_risk": flicker_risk,
            "num_frames": num_frames,
            "resolution": f"{height}x{width}",
            "frame_penalty": frame_penalty,
            "resolution_penalty": resolution_penalty,
            "rating": self._consistency_rating(consistency_score)
        }

    def _consistency_rating(self, score: float) -> str:
        """Convert consistency score to rating."""
        if score >= 85:
            return "very_stable"
        elif score >= 70:
            return "stable"
        elif score >= 55:
            return "moderate"
        elif score >= 40:
            return "unstable"
        else:
            return "very_unstable"

    def compare_quality_configs(self, configs: List[dict]) -> dict:
        """
        Rank configurations by estimated quality.

        Args:
            configs: list of dicts with name, num_steps, resolution, guidance_scale

        Returns:
            dict with ranked configs
        """
        results = []

        for cfg in configs:
            name = cfg.get("name", "unnamed")
            num_steps = cfg.get("num_steps", 50)
            resolution = cfg.get("resolution", (512, 512))
            guidance_scale = cfg.get("guidance_scale", 7.5)

            quality = self.estimate_quality_score(num_steps, resolution, guidance_scale)

            results.append({
                "name": name,
                "overall_quality": quality["overall_quality"],
                "rating": quality["rating"],
                "num_steps": num_steps,
                "resolution": f"{resolution[0]}x{resolution[1]}",
                "guidance_scale": guidance_scale
            })

        # Sort by quality descending
        results.sort(key=lambda x: x["overall_quality"], reverse=True)

        return {
            "ranked_configs": results,
            "best": results[0]["name"] if results else None,
            "worst": results[-1]["name"] if results else None
        }


class BenchmarkReporter:
    """Generate comprehensive benchmark reports."""

    def __init__(self):
        self.flops_estimator = FLOPSEstimator()
        self.memory_estimator = MemoryEstimator()
        self.throughput_estimator = ThroughputEstimator()
        self.quality_estimator = QualityEstimator()

    def run_full_benchmark(self, config: dict) -> dict:
        """
        Run complete benchmark combining all estimators.

        Args:
            config: dict with:
                - name: str
                - resolution: tuple
                - num_frames: int
                - num_steps: int
                - guidance_scale: float
                - model_config: dict
                - hardware: dict (optional)

        Returns:
            dict with complete benchmark results
        """
        name = config.get("name", "benchmark")
        resolution = config.get("resolution", (512, 512))
        num_frames = config.get("num_frames", 16)
        num_steps = config.get("num_steps", 50)
        guidance_scale = config.get("guidance_scale", 7.5)
        model_config = config.get("model_config", {})
        hardware = config.get("hardware", {"gpu_tflops": 312, "memory_bandwidth_gb_s": 2000, "efficiency": 0.5})

        # Pipeline config
        pipeline_config = {
            "resolution": resolution,
            "num_frames": num_frames,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
            "transformer_config": model_config,
            "vae_config": model_config.get("vae_config", {}),
            "patch_size": model_config.get("patch_size", 2),
            "batch_size": 1,
            "model_config": model_config
        }

        # Run all estimators
        flops = self.flops_estimator.estimate_pipeline_flops(pipeline_config)
        memory = self.memory_estimator.estimate_inference_memory(pipeline_config)
        model_mem = self.memory_estimator.estimate_model_memory(model_config)
        gen_time = self.throughput_estimator.estimate_video_generation_time(
            resolution, num_frames, num_steps, model_config, hardware
        )
        quality = self.quality_estimator.estimate_quality_score(num_steps, resolution, guidance_scale)
        temporal = self.quality_estimator.estimate_temporal_consistency(num_frames, resolution)

        return {
            "name": name,
            "config": config,
            "flops": flops,
            "memory": memory,
            "model_params": model_mem,
            "generation_time": gen_time,
            "quality": quality,
            "temporal_consistency": temporal,
            "summary": {
                "total_tflops": flops["total_tflops"],
                "total_memory_gb": memory["total_gb"],
                "model_params_billions": model_mem["params_billions"],
                "generation_time_sec": gen_time["total_time_sec"],
                "quality_score": quality["overall_quality"],
                "quality_rating": quality["rating"],
                "consistency_score": temporal["consistency_score"]
            }
        }

    def generate_report(self, benchmark_result: dict) -> str:
        """
        Generate human-readable benchmark report.

        Args:
            benchmark_result: output from run_full_benchmark

        Returns:
            formatted report string
        """
        name = benchmark_result.get("name", "Benchmark")
        summary = benchmark_result.get("summary", {})
        config = benchmark_result.get("config", {})

        report = f"""
{'=' * 60}
LTX-Video Enhanced Benchmark Report: {name}
{'=' * 60}

Configuration:
  Resolution: {config.get('resolution', 'N/A')}
  Frames: {config.get('num_frames', 'N/A')}
  Denoising Steps: {config.get('num_steps', 'N/A')}
  Guidance Scale: {config.get('guidance_scale', 'N/A')}

Model:
  Parameters: {summary.get('model_params_billions', 0):.2f}B
  Memory (fp16): {summary.get('total_memory_gb', 0):.2f} GB

Computational Cost:
  Total FLOPs: {summary.get('total_tflops', 0):.2f} TFLOPS

Generation Time:
  Estimated: {summary.get('generation_time_sec', 0):.1f} seconds
  ({summary.get('generation_time_sec', 0) / 60:.2f} minutes)

Quality Estimates:
  Overall Quality: {summary.get('quality_score', 0):.1f}/100 ({summary.get('quality_rating', 'N/A')})
  Temporal Consistency: {summary.get('consistency_score', 0):.1f}/100

{'=' * 60}
"""
        return report.strip()

    def compare_configs(self, configs: List[dict]) -> dict:
        """
        Side-by-side comparison of multiple configurations.

        Args:
            configs: list of config dicts (same format as run_full_benchmark)

        Returns:
            dict with comparison results
        """
        results = []

        for cfg in configs:
            benchmark = self.run_full_benchmark(cfg)
            results.append(benchmark)

        # Sort by quality score
        results.sort(key=lambda x: x["summary"]["quality_score"], reverse=True)

        comparison = {
            "configs": results,
            "best_quality": results[0]["name"] if results else None,
            "fastest": min(results, key=lambda x: x["summary"]["generation_time_sec"])["name"] if results else None,
            "most_efficient": min(results, key=lambda x: x["summary"]["total_tflops"])["name"] if results else None
        }

        return comparison

    def suggest_optimizations(self, benchmark_result: dict) -> List[dict]:
        """
        Generate optimization suggestions based on benchmark.

        Args:
            benchmark_result: output from run_full_benchmark

        Returns:
            list of optimization suggestions
        """
        suggestions = []

        config = benchmark_result.get("config", {})
        summary = benchmark_result.get("summary", {})
        quality = benchmark_result.get("quality", {})
        gen_time = benchmark_result.get("generation_time", {})

        # Check memory usage
        memory_gb = summary.get("total_memory_gb", 0)
        if memory_gb > 40:
            suggestions.append({
                "category": "memory",
                "severity": "high",
                "issue": f"High memory usage: {memory_gb:.1f} GB",
                "suggestion": "Enable gradient checkpointing or reduce batch size"
            })

        # Check generation time
        gen_time_sec = summary.get("generation_time_sec", 0)
        if gen_time_sec > 60:
            suggestions.append({
                "category": "speed",
                "severity": "medium",
                "issue": f"Slow generation: {gen_time_sec:.1f}s",
                "suggestion": "Reduce denoising steps or use distilled model"
            })

        # Check quality
        quality_score = summary.get("quality_score", 0)
        if quality_score < 60:
            num_steps = config.get("num_steps", 50)
            if num_steps < 40:
                suggestions.append({
                    "category": "quality",
                    "severity": "high",
                    "issue": f"Low quality score: {quality_score:.1f}",
                    "suggestion": f"Increase denoising steps from {num_steps} to 50+"
                })

        # Check guidance scale
        guidance_scale = config.get("guidance_scale", 7.5)
        if guidance_scale < 5 or guidance_scale > 12:
            suggestions.append({
                "category": "quality",
                "severity": "medium",
                "issue": f"Suboptimal guidance scale: {guidance_scale}",
                "suggestion": "Use guidance_scale between 7-9 for best quality"
            })

        # Check temporal consistency
        consistency = summary.get("consistency_score", 0)
        num_frames = config.get("num_frames", 16)
        if consistency < 60 and num_frames > 32:
            suggestions.append({
                "category": "consistency",
                "severity": "high",
                "issue": f"Low temporal consistency: {consistency:.1f}",
                "suggestion": f"Reduce frames from {num_frames} or use temporal attention"
            })

        # Compute efficiency
        bottleneck = gen_time.get("bottleneck", "unknown")
        if bottleneck == "memory":
            suggestions.append({
                "category": "efficiency",
                "severity": "low",
                "issue": "Memory-bound generation",
                "suggestion": "Optimize model architecture or use larger batch sizes"
            })

        return suggestions
