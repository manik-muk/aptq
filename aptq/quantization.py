import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedLayer(nn.Module):
    
    def __init__(self, in_features: int, out_features: int, bits: int = 8):
        """
        Initialize a quantized linear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features
            bits: Bitwidth for quantization (e.g., 2, 4, 8)
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        
        # Quantization parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.register_buffer('weight_scale', torch.ones(1))
        self.register_buffer('weight_zero_point', torch.zeros(1))
        
    def quantize_weight(self):
        """
        Quantize weights to specified bitwidth.
        
        Returns:
            Quantized weight tensor
        """
        q_min = -(2 ** (self.bits - 1))
        q_max = 2 ** (self.bits - 1) - 1
        
        # Compute scale and zero point
        w_min = self.weight.min()
        w_max = self.weight.max()
        
        self.weight_scale = (w_max - w_min) / (q_max - q_min)
        self.weight_zero_point = q_min - w_min / self.weight_scale
        
        # Quantize
        w_quant = torch.clamp(
            torch.round(self.weight / self.weight_scale + self.weight_zero_point),
            q_min, q_max
        )
        
        return w_quant
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with quantized weights.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        # Quantize weights
        w_quant = self.quantize_weight()
        
        # Dequantize for computation (in practice, use integer arithmetic)
        w_dequant = (w_quant - self.weight_zero_point) * self.weight_scale
        
        return F.linear(x, w_dequant)

