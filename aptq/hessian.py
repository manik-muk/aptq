import torch
from typing import List


class HessianTraceEstimator:
    """
    Compute Hessian trace using Hutchinson's estimator.
    The APTQ paper uses a Levenberg-Marquardt algorithm to estimate the hessian trace,
    but for the purpose of this project, I chose a simpler approach.
    """
    
    def __init__(self, num_samples: int = 10):
        """
        Initialize the Hessian trace estimator.
        
        Args:
            num_samples: Number of random samples for Monte Carlo estimation
        """
        self.num_samples = num_samples
    
    def estimate_trace(self, loss: torch.Tensor, params: List[torch.Tensor]) -> float:
        """
        Estimate Hessian trace for given parameters.
        
        Args:
            loss: The loss tensor to compute Hessian for
            params: List of parameters to compute Hessian trace over
            
        Returns:
            Estimated Hessian trace value
        """
        trace = 0.0
        
        for _ in range(self.num_samples):
            # Rademacher random vector (+1 or -1)
            v_list = [torch.randint_like(p, high=2).float() * 2 - 1 for p in params]
            
            # Compute gradient
            grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
            
            # Compute Hessian-vector product
            grad_v = sum((g * v).sum() for g, v in zip(grads, v_list))
            hvp = torch.autograd.grad(grad_v, params, retain_graph=True)
            
            # Trace contribution: v^T H v
            trace += sum((h * v).sum().item() for h, v in zip(hvp, v_list))
        
        return trace / self.num_samples

