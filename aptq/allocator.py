from typing import List, Dict


class BitwidthAllocator:
    
    def __init__(self, 
                 available_bits: List[int] = [2, 4, 8], 
                 target_avg_bits: float = 4.0):
        """
        Initialize the bitwidth allocator.
        
        Args:
            available_bits: List of available bitwidth options
            target_avg_bits: Target average bitwidth across all layers
        """
        self.available_bits = sorted(available_bits)
        self.target_avg_bits = target_avg_bits
    
    def allocate(self, 
                 layer_sensitivities: Dict[str, float],
                 layer_sizes: Dict[str, int]) -> Dict[str, int]:
        """
        Allocate bitwidths to minimize quantization error.
        
        Uses a greedy algorithm: allocate higher bitwidths to more sensitive layers
        while meeting the average bitwidth target.
        
        Args:
            layer_sensitivities: Dict mapping layer names to sensitivity scores
            layer_sizes: Dict mapping layer names to number of parameters
        
        Returns:
            Dict mapping layer names to assigned bitwidths
        """
        # Handle empty case
        if not layer_sensitivities or not layer_sizes:
            print("No layers found for quantization")
            return {}
        
        # Sort layers by sensitivity (high to low)
        sorted_layers = sorted(layer_sensitivities.items(), 
                             key=lambda x: x[1], 
                             reverse=True)
        
        # Initialize all layers to minimum bits
        allocation = {name: self.available_bits[0] for name in layer_sensitivities}
        
        total_params = sum(layer_sizes.values())
        
        if total_params == 0:
            print("Total number of parameters is zero")
            return allocation
        
        # Calculate initial average
        initial_avg = sum(allocation[name] * layer_sizes[name] 
                         for name in allocation) / total_params
        
        print(f"\n  Initial allocation: all layers at {self.available_bits[0]}-bit")
        print(f"  Initial average: {initial_avg:.2f} bits")
        print(f"  Target average: {self.target_avg_bits:.2f} bits")
        
        # If we're already above target, use minimum for all
        if initial_avg >= self.target_avg_bits:
            print(f"  Note: Cannot reach target of {self.target_avg_bits:.2f} bits")
            return allocation
        
        # Greedy allocation: increase bits for most sensitive layers
        iterations = 0
        while True:
            current_avg = sum(allocation[name] * layer_sizes[name] 
                            for name in allocation) / total_params
            
            if current_avg >= self.target_avg_bits:
                break
            
            # Find layer with highest sensitivity that can be upgraded
            upgraded = False
            for layer_name, sensitivity in sorted_layers:
                current_bits = allocation[layer_name]
                
                # Check if we can upgrade
                try:
                    next_bits_idx = self.available_bits.index(current_bits) + 1
                except ValueError:
                    continue
                
                if next_bits_idx < len(self.available_bits):
                    # Try upgrading this layer
                    test_allocation = allocation.copy()
                    test_allocation[layer_name] = self.available_bits[next_bits_idx]
                    
                    test_avg = sum(test_allocation[name] * layer_sizes[name] 
                                 for name in test_allocation) / total_params
                    
                    if test_avg <= self.target_avg_bits:
                        allocation = test_allocation
                        upgraded = True
                        print(f"  Upgraded {layer_name}: {current_bits}-bit -> {self.available_bits[next_bits_idx]}-bit "
                              f"(avg: {test_avg:.2f} bits)")
                        break
            
            iterations += 1
            if not upgraded or iterations > 100:  # Safety check
                break
        
        final_avg = sum(allocation[name] * layer_sizes[name] 
                       for name in allocation) / total_params
        print(f"  Final average: {final_avg:.2f} bits")
        
        return allocation

