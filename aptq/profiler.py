"""Memory profiling utilities for comparing quantized and original models."""

import torch
import torch.nn as nn
from typing import Dict

from .quantization import QuantizedLayer


class MemoryProfiler:
    """Profile and compare memory usage of models"""
    
    @staticmethod
    def get_model_size_mb(model: nn.Module) -> float:
        """
        Calculate model size in MB.
        
        Args:
            model: PyTorch model to profile
            
        Returns:
            Model size in megabytes
        """
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        total_size = param_size + buffer_size
        return total_size / (1024 ** 2)
    
    @staticmethod
    def get_layer_memory_breakdown(model: nn.Module) -> Dict[str, Dict]:
        """
        Get detailed memory breakdown by layer.
        
        Args:
            model: PyTorch model to analyze
            
        Returns:
            Dictionary with layer-wise memory information
        """
        breakdown = {}
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, QuantizedLayer)):
                layer_info = {
                    'params': sum(p.numel() for p in module.parameters()),
                    'size_mb': sum(p.numel() * p.element_size() 
                                  for p in module.parameters()) / (1024 ** 2)
                }
                
                if isinstance(module, QuantizedLayer):
                    layer_info['bits'] = module.bits
                    # Theoretical quantized size
                    weight_params = module.weight.numel()
                    bias_params = module.bias.numel() if module.bias is not None else 0
                    layer_info['theoretical_size_mb'] = (
                        (weight_params + bias_params) * module.bits / 8
                    ) / (1024 ** 2)
                else:
                    layer_info['bits'] = 32  # FP32
                
                breakdown[name] = layer_info
        
        return breakdown
    
    @staticmethod
    def calculate_theoretical_quantized_size(model: nn.Module, 
                                            allocation: Dict[str, int]) -> float:
        """
        Calculate theoretical size after quantization.
        
        Args:
            model: Original PyTorch model
            allocation: Dictionary mapping layer names to bitwidths
            
        Returns:
            Theoretical model size in megabytes
        """
        total_bits = 0
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name in allocation:
                num_params = module.weight.numel()
                if module.bias is not None:
                    num_params += module.bias.numel()
                
                bits = allocation[name]
                total_bits += num_params * bits
        
        return total_bits / 8 / (1024 ** 2)  # Convert to MB

