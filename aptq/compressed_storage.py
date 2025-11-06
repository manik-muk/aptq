"""Compressed storage for quantized models with actual memory reduction."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any


class CompressedLinearLayer(nn.Module):
    """Memory-efficient quantized linear layer with bit-packed storage"""
    
    def __init__(self, in_features: int, out_features: int, bits: int = 8, 
                 has_bias: bool = True):
        """
        Initialize a compressed linear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features
            bits: Bitwidth for quantization (2, 4, or 8)
            has_bias: Whether to include bias
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.has_bias = has_bias
        
        # Validate bitwidth
        if bits not in [2, 4, 8]:
            raise ValueError(f"Bits must be 2, 4, or 8, got {bits}")
        
        # Store quantized weights as packed integers
        # For efficiency, pack multiple values into uint8 tensors
        num_weights = in_features * out_features
        
        if bits == 8:
            # One weight per byte
            self.register_buffer('packed_weights', torch.zeros(num_weights, dtype=torch.uint8))
        elif bits == 4:
            # Two weights per byte
            packed_size = (num_weights + 1) // 2
            self.register_buffer('packed_weights', torch.zeros(packed_size, dtype=torch.uint8))
        elif bits == 2:
            # Four weights per byte
            packed_size = (num_weights + 3) // 4
            self.register_buffer('packed_weights', torch.zeros(packed_size, dtype=torch.uint8))
        
        # Quantization parameters (stored as FP32, but only 2 values)
        self.register_buffer('weight_scale', torch.ones(1))
        self.register_buffer('weight_zero_point', torch.zeros(1))
        
        # Bias stays in FP32 (typically small contribution to memory)
        if has_bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def pack_weights(self, weights_fp32: torch.Tensor):
        """
        Quantize and pack weights into compressed format.
        
        Args:
            weights_fp32: Original FP32 weights [out_features, in_features]
        """
        # Compute quantization parameters
        q_min = 0  # Use unsigned for simplicity
        q_max = (2 ** self.bits) - 1
        
        w_min = weights_fp32.min().item()
        w_max = weights_fp32.max().item()
        
        # Avoid division by zero
        if w_max == w_min:
            w_max = w_min + 1e-8
        
        self.weight_scale[0] = (w_max - w_min) / (q_max - q_min)
        self.weight_zero_point[0] = -w_min / self.weight_scale[0]
        
        # Quantize to integers
        weights_q = torch.clamp(
            torch.round(weights_fp32 / self.weight_scale + self.weight_zero_point),
            q_min, q_max
        ).flatten().to(torch.uint8)
        
        # Pack into compressed format
        if self.bits == 8:
            self.packed_weights.copy_(weights_q)
        elif self.bits == 4:
            # Pack two 4-bit values into each byte
            for i in range(0, len(weights_q), 2):
                low_nibble = weights_q[i]
                high_nibble = weights_q[i + 1] if i + 1 < len(weights_q) else 0
                self.packed_weights[i // 2] = (high_nibble << 4) | low_nibble
        elif self.bits == 2:
            # Pack four 2-bit values into each byte
            for i in range(0, len(weights_q), 4):
                byte_val = 0
                for j in range(4):
                    if i + j < len(weights_q):
                        byte_val |= (weights_q[i + j] << (j * 2))
                self.packed_weights[i // 4] = byte_val
    
    def unpack_weights(self) -> torch.Tensor:
        """
        Unpack and dequantize weights for computation.
        
        Returns:
            Dequantized weights [out_features, in_features]
        """
        num_weights = self.in_features * self.out_features
        
        if self.bits == 8:
            weights_q = self.packed_weights[:num_weights].to(torch.float32)
        elif self.bits == 4:
            # Unpack 4-bit values
            weights_q = torch.zeros(num_weights, dtype=torch.float32, device=self.packed_weights.device)
            for i in range(len(self.packed_weights)):
                byte_val = self.packed_weights[i]
                idx = i * 2
                if idx < num_weights:
                    weights_q[idx] = (byte_val & 0x0F).to(torch.float32)
                if idx + 1 < num_weights:
                    weights_q[idx + 1] = ((byte_val >> 4) & 0x0F).to(torch.float32)
        elif self.bits == 2:
            # Unpack 2-bit values
            weights_q = torch.zeros(num_weights, dtype=torch.float32, device=self.packed_weights.device)
            for i in range(len(self.packed_weights)):
                byte_val = self.packed_weights[i]
                idx = i * 4
                for j in range(4):
                    if idx + j < num_weights:
                        weights_q[idx + j] = ((byte_val >> (j * 2)) & 0x03).to(torch.float32)
        
        # Dequantize
        weights_dq = (weights_q - self.weight_zero_point) * self.weight_scale
        
        # Reshape to original dimensions
        return weights_dq.view(self.out_features, self.in_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with compressed weights.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        # Unpack and dequantize weights
        weights = self.unpack_weights()
        
        # Linear operation
        output = torch.nn.functional.linear(x, weights, self.bias)
        
        return output
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get memory statistics for this layer."""
        # Packed weights
        packed_memory = self.packed_weights.numel() * self.packed_weights.element_size()
        
        # Quantization parameters
        param_memory = (self.weight_scale.numel() * self.weight_scale.element_size() +
                       self.weight_zero_point.numel() * self.weight_zero_point.element_size())
        
        # Bias (if present)
        bias_memory = 0
        if self.bias is not None:
            bias_memory = self.bias.numel() * self.bias.element_size()
        
        total_memory = packed_memory + param_memory + bias_memory
        
        # Theoretical FP32 memory
        fp32_memory = (self.in_features * self.out_features + 
                      (self.out_features if self.has_bias else 0)) * 4  # 4 bytes per FP32
        
        return {
            'packed_memory_mb': packed_memory / (1024 ** 2),
            'param_memory_mb': param_memory / (1024 ** 2),
            'bias_memory_mb': bias_memory / (1024 ** 2),
            'total_memory_mb': total_memory / (1024 ** 2),
            'fp32_memory_mb': fp32_memory / (1024 ** 2),
            'compression_ratio': fp32_memory / total_memory if total_memory > 0 else 1.0,
            'bits': self.bits
        }


def convert_to_compressed(model: nn.Module, bitwidth_allocation: Dict[str, int]) -> nn.Module:
    """
    Convert a model to use compressed storage.
    
    Args:
        model: Original PyTorch model
        bitwidth_allocation: Dictionary mapping layer names to bitwidths
        
    Returns:
        Model with compressed layers
    """
    print("\nConverting to compressed storage...")
    
    # Create a mapping of layer names to modules
    module_dict = dict(model.named_modules())
    
    for name, bits in bitwidth_allocation.items():
        if name not in module_dict:
            continue
            
        module = module_dict[name]
        
        if isinstance(module, nn.Linear):
            print(f"  Compressing {name}: {bits}-bit")
            
            # Create compressed layer
            compressed_layer = CompressedLinearLayer(
                module.in_features,
                module.out_features,
                bits=bits,
                has_bias=module.bias is not None
            )
            
            # Pack the weights
            compressed_layer.pack_weights(module.weight.data)
            
            # Copy bias if present
            if module.bias is not None:
                compressed_layer.bias.data = module.bias.data.clone()
            
            # Replace in model
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            
            if parent_name:
                parent = module_dict[parent_name]
            else:
                parent = model
            
            setattr(parent, child_name, compressed_layer)
    
    return model


def save_compressed_model(model: nn.Module, path: str):
    """
    Save a compressed model to disk.
    
    Args:
        model: Model with compressed layers
        path: Path to save the model
    """
    torch.save(model.state_dict(), path)
    print(f"\nSaved compressed model to {path}")


def load_compressed_model(model: nn.Module, path: str) -> nn.Module:
    """
    Load a compressed model from disk.
    
    Args:
        model: Model architecture (with compressed layers)
        path: Path to load the model from
        
    Returns:
        Loaded model
    """
    model.load_state_dict(torch.load(path))
    return model


def get_compressed_model_stats(model: nn.Module) -> Dict[str, Any]:
    """
    Get detailed statistics for a compressed model.
    
    Args:
        model: Model with compressed layers
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'total_compressed_mb': 0.0,
        'total_fp32_mb': 0.0,
        'layers': {},
        'bitwidth_distribution': {}
    }
    
    for name, module in model.named_modules():
        if isinstance(module, CompressedLinearLayer):
            layer_stats = module.get_memory_stats()
            stats['layers'][name] = layer_stats
            stats['total_compressed_mb'] += layer_stats['total_memory_mb']
            stats['total_fp32_mb'] += layer_stats['fp32_memory_mb']
            
            # Track bitwidth distribution
            bits = layer_stats['bits']
            if bits not in stats['bitwidth_distribution']:
                stats['bitwidth_distribution'][bits] = {'count': 0, 'memory_mb': 0.0}
            stats['bitwidth_distribution'][bits]['count'] += 1
            stats['bitwidth_distribution'][bits]['memory_mb'] += layer_stats['total_memory_mb']
    
    if stats['total_compressed_mb'] > 0:
        stats['overall_compression_ratio'] = stats['total_fp32_mb'] / stats['total_compressed_mb']
        stats['memory_savings_percent'] = (1 - stats['total_compressed_mb'] / stats['total_fp32_mb']) * 100
    else:
        stats['overall_compression_ratio'] = 1.0
        stats['memory_savings_percent'] = 0.0
    
    return stats


def print_compression_stats(stats: Dict[str, Any]):
    """Print compression statistics."""
    print("COMPRESSED MODEL STATISTICS")
    
    print(f"\nOverall Memory Usage:")
    print(f"  Original (FP32):  {stats['total_fp32_mb']:.2f} MB")
    print(f"  Compressed:       {stats['total_compressed_mb']:.2f} MB")
    print(f"  Compression:      {stats['overall_compression_ratio']:.2f}x")
    print(f"  Savings:          {stats['memory_savings_percent']:.1f}%")
    
    print(f"\nBitwidth Distribution:")
    for bits in sorted(stats['bitwidth_distribution'].keys()):
        info = stats['bitwidth_distribution'][bits]
        print(f"  {bits}-bit: {info['count']} layers, {info['memory_mb']:.2f} MB")
    
    print(f"\nPer-Layer Statistics:")
    print(f"{'Layer':<30} {'Bits':<6} {'Memory (MB)':<12} {'FP32 (MB)':<12} {'Ratio':<8}")
    print("\n")
    
    for name, layer_stats in stats['layers'].items():
        print(f"{name:<30} {layer_stats['bits']:<6} "
              f"{layer_stats['total_memory_mb']:<12.4f} "
              f"{layer_stats['fp32_memory_mb']:<12.4f} "
              f"{layer_stats['compression_ratio']:<8.2f}x")

