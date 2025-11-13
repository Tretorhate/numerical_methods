import numpy as np


def lowest_cost_entry(supply, demand, costs):
    """
    Lowest-Cost Entry Method (Matrix Minima Method) for transportation problem.
    
    Args:
        supply: List of supply values for each source
        demand: List of demand values for each destination
        costs: 2D list/matrix of transportation costs
    
    Returns:
        alloc: Allocation matrix
        total_cost: Total transportation cost
    """
    m = len(supply)
    n = len(demand)
    alloc = np.zeros((m, n))
    
    supply = supply.copy()  # Avoid modifying originals
    demand = demand.copy()
    costs = np.array(costs)
    
    # Create masks to track available rows and columns
    available_rows = np.ones(m, dtype=bool)
    available_cols = np.ones(n, dtype=bool)
    
    while np.any(available_rows) and np.any(available_cols):
      
        min_cost = np.inf
        min_i, min_j = -1, -1
        
        for i in range(m):
            if not available_rows[i]:
                continue
            for j in range(n):
                if not available_cols[j]:
                    continue
                if costs[i, j] < min_cost:
                    min_cost = costs[i, j]
                    min_i, min_j = i, j
        
       
        allocation = min(supply[min_i], demand[min_j])
        alloc[min_i, min_j] = allocation
        supply[min_i] -= allocation
        demand[min_j] -= allocation
        
       
        if supply[min_i] == 0:
            available_rows[min_i] = False
        if demand[min_j] == 0:
            available_cols[min_j] = False
    
    total_cost = np.sum(alloc * costs)
    return alloc, total_cost


if __name__ == "__main__":
    # supply = [20, 30]
    # demand = [15, 35]
    # costs = [
    #     [3, 4],
    #     [2, 5]
    # ]
    supply = [150, 175, 275]
    demand = [200, 100, 300]
    costs = [
        [6, 8, 10],
        [7, 11, 11],
        [4, 5, 12]
    ]
    
    alloc, total_cost = lowest_cost_entry(supply, demand, costs)
    
    print("Allocation:")
    print(alloc)
    print(f"\nTotal cost: {total_cost}")

