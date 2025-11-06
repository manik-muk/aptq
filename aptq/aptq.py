import torch
import torch.nn as nn
from typing import List, Dict

from .sensitivity import LayerSensitivity
from .allocator import BitwidthAllocator
from .quantization import QuantizedLayer
from .compressed_storage import convert_to_compressed


class APTQ:
    
    def __init__(self, 
                 model: nn.Module,
                 calibration_data: List[torch.Tensor],
                 available_bits: List[int] = [2, 4, 8],
                 target_avg_bits: float = 4.0):
        """
        Initialize APTQ quantizer.
        
        Args:
            model: PyTorch model to quantize
            calibration_data: List of calibration data tensors
            available_bits: List of available bitwidth options
            target_avg_bits: Target average bitwidth across all layers
        """
        self.model = model
        self.calibration_data = calibration_data
        self.available_bits = available_bits
        self.target_avg_bits = target_avg_bits
        
        self.sensitivity_analyzer = LayerSensitivity(num_samples=10)
        self.bitwidth_allocator = BitwidthAllocator(available_bits, target_avg_bits)
        
        # Store allocation for later use
        self.layer_sensitivities = {}
        self.layer_sizes = {}
        self.bitwidth_allocation = {}
    
    def quantize(self, use_compressed_storage: bool = False) -> nn.Module:
        """
        Apply APTQ quantization to the model.
        
        Args:
            use_compressed_storage: If True, use bit-packed storage for actual memory reduction
        
        Returns:
            Quantized model
        """
        
        # First, capture the actual inputs to each layer
        layer_inputs = self.sensitivity_analyzer.capture_layer_inputs(
            self.model, 
            self.calibration_data[:5]  # Use subset for speed
        )
        
        for name, module in self.model.named_modules():
            # Handle both regular Linear layers and MultiheadAttention
            if isinstance(module, (nn.Linear, nn.MultiheadAttention)):
                print(f"  Analyzing {name} ({type(module).__name__})...")
                
                # Determine if this is part of attention
                is_attention = ('attn' in name.lower() or 
                               'attention' in name.lower() or 
                               isinstance(module, nn.MultiheadAttention))
                
                # Get the captured activations for this layer
                if name in layer_inputs and len(layer_inputs[name]) > 0:
                    layer_calib_data = layer_inputs[name]
                else:
                    # Fallback to model input if no activations captured
                    layer_calib_data = self.calibration_data[:5]
                
                # Compute sensitivity using actual layer inputs
                sensitivity = self.sensitivity_analyzer.compute_sensitivity(
                    module, 
                    layer_calib_data,
                    is_attention_layer=is_attention,
                    layer_name=name
                )
                
                self.layer_sensitivities[name] = sensitivity
                
                # Count parameters
                num_params = sum(p.numel() for p in module.parameters())
                self.layer_sizes[name] = num_params
                
                print(f"    Sensitivity: {sensitivity:.4f}, Params: {num_params:,}")
        
        if not self.layer_sensitivities:
            print("No quantizable layers found!")
            return self.model
        
        self.bitwidth_allocation = self.bitwidth_allocator.allocate(
            self.layer_sensitivities, 
            self.layer_sizes
        )
        
        if not self.bitwidth_allocation:
            print("Please add a bitwidth allocation model")
            return self.model
        
        # Print allocation
        print("\n  Final allocation:")
        for name, bits in sorted(self.bitwidth_allocation.items(), 
                                key=lambda x: self.layer_sensitivities[x[0]], 
                                reverse=True):
            sens = self.layer_sensitivities[name]
            params = self.layer_sizes[name]
            print(f"    {name:<30} {bits}-bit  (sensitivity: {sens:>8.4f}, params: {params:>8,})")
        
        avg_bits = sum(self.bitwidth_allocation[name] * self.layer_sizes[name] 
                      for name in self.bitwidth_allocation) / sum(self.layer_sizes.values())
        print(f"\n  Achieved average bitwidth: {avg_bits:.2f} bits")
        
        if use_compressed_storage:
            # Use compressed storage for actual memory reduction
            quantized_model = convert_to_compressed(self.model, self.bitwidth_allocation)
        else:
            # Use simulated quantization (FP32 storage)
            quantized_model = self._replace_layers_with_quantized(
                self.model, 
                self.bitwidth_allocation
            )
        
        return quantized_model
    
    def _replace_layers_with_quantized(self, 
                                       model: nn.Module, 
                                       allocation: Dict[str, int]) -> nn.Module:
        """
        Replace linear layers with quantized versions.
        
        Args:
            model: Original model
            allocation: Bitwidth allocation dictionary
            
        Returns:
            Model with quantized layers
        """
        
        # We only quantize nn.Linear layers, not nn.MultiheadAttention
        # (MultiheadAttention contains internal linear layers that aren't directly accessible)
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name in allocation:
                bits = allocation[name]
                
                # Create quantized layer
                quant_layer = QuantizedLayer(
                    module.in_features,
                    module.out_features,
                    bits=bits
                )
                
                # Copy weights
                quant_layer.weight.data = module.weight.data.clone()
                if module.bias is not None:
                    quant_layer.bias = nn.Parameter(module.bias.data.clone())
                
                # Replace in model
                parent_name = '.'.join(name.split('.')[:-1])
                child_name = name.split('.')[-1]
                
                if parent_name:
                    parent = dict(model.named_modules())[parent_name]
                else:
                    parent = model
                
                setattr(parent, child_name, quant_layer)
        
        return model

