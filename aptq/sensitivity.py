import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict

from .hessian import HessianTraceEstimator


class AttentionAwareLoss:
    
    def __init__(self):
        pass
    
    def compute_attention_loss(self, 
                               query: torch.Tensor, 
                               key: torch.Tensor, 
                               value: torch.Tensor,
                               attn_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Compute loss through attention mechanism.
        This captures the non-linear effects of softmax.
        
        Args:
            query: Query tensor
            key: Key tensor
            value: Value tensor
            attn_mask: Optional attention mask
            
        Returns:
            Computed attention loss
        """
        # Compute attention scores
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(d_k)
        
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e9)
        
        # Apply softmax (the non-linear part that APTQ focuses on)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Compute output
        output = torch.matmul(attn_weights, value)
        
        # Use variance as a proxy for sensitivity
        loss = torch.var(attn_weights) + torch.var(output)
        
        return loss


class LayerSensitivity:
    """Compute sensitivity for each layer using Hessian trace"""
    
    def __init__(self, num_samples: int = 10):
        """
        Initialize the layer sensitivity analyzer.
        
        Args:
            num_samples: Number of samples for Hessian trace estimation
        """
        self.hessian_estimator = HessianTraceEstimator(num_samples)
        self.attention_loss = AttentionAwareLoss()
        self.layer_activations = {}  # Cache for layer activations
    
    def capture_layer_inputs(self, 
                            model: nn.Module, 
                            calibration_data: List[torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        """
        Capture the actual inputs to each layer by running the model.
        
        This is crucial for accurate sensitivity measurement: instead of using
        synthetic random data, we capture the real activation patterns as data
        flows through the network. This ensures each layer is analyzed with
        the actual distribution of inputs it receives from previous layers.
        
        Args:
            model: The model to analyze
            calibration_data: List of input tensors
            
        Returns:
            Dictionary mapping layer names to their captured input activations
        """
        layer_inputs = {}
        hooks = []
        
        def make_hook(name):
            def hook(module, input, output):
                if name not in layer_inputs:
                    layer_inputs[name] = []
                # Store the input to this layer
                if isinstance(input, tuple):
                    layer_inputs[name].append(input[0].detach().clone())
                else:
                    layer_inputs[name].append(input.detach().clone())
            return hook
        
        # Register hooks for all Linear layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(make_hook(name))
                hooks.append(hook)
        
        # Run model to capture activations
        model.eval()
        with torch.no_grad():
            for batch in calibration_data:
                try:
                    model(batch)
                except Exception as e:
                    print(f"    Could not run model for activation capture: {e}")
                    continue
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        return layer_inputs
    
    def compute_sensitivity(self,
                           layer: nn.Module,
                           calibration_data: List[torch.Tensor],
                           is_attention_layer: bool = False,
                           layer_name: str = None) -> float:
        """
        Compute Hessian-based sensitivity for a layer.
        
        Args:
            layer: The layer to analyze
            calibration_data: List of actual input activations for this layer
            is_attention_layer: Whether this is an attention layer
            layer_name: Name of the layer (for caching)
            
        Returns:
            Average sensitivity score for the layer
        """
        sensitivities = []
        
        # Use the provided calibration data (which should be actual activations)
        layer_calibration_data = calibration_data
        
        for batch in layer_calibration_data:
            try:
                # Forward pass
                if is_attention_layer or isinstance(layer, nn.MultiheadAttention):
                    # For MultiheadAttention, need query, key, value
                    if isinstance(layer, nn.MultiheadAttention):
                        output, attn_weights = layer(batch, batch, batch)
                        loss = torch.var(attn_weights) + torch.var(output)
                    else:
                        output = layer(batch)
                        if isinstance(output, tuple) and len(output) == 4:
                            _, q, k, v = output
                            loss = self.attention_loss.compute_attention_loss(q, k, v)
                        else:
                            loss = torch.var(output)
                else:
                    # For other layers, use simple reconstruction loss
                    output = layer(batch)
                    if isinstance(output, tuple):
                        output = output[0]
                    loss = torch.var(output)
                
                # Get layer parameters
                params = [p for p in layer.parameters() if p.requires_grad]
                
                if len(params) > 0:
                    # Compute Hessian trace
                    trace = self.hessian_estimator.estimate_trace(loss, params)
                    sensitivities.append(abs(trace))
            except Exception as e:
                print(f"    Could not compute sensitivity: {e}")
                continue
        
        return np.mean(sensitivities) if sensitivities else 0.0

