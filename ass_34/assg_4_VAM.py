import numpy as np


def vogels_approximation(supply, demand, costs):
    m = len(supply)
    n = len(demand)
    alloc = np.zeros((m, n))
    
    supply = supply.copy()
    demand = demand.copy()
    costs = np.array(costs)
    
    while np.any(supply > 0) and np.any(demand > 0):
        # Calculate row penalties
        row_penalties = []
        for i in range(m):
            if supply[i] == 0:
                row_penalties.append(-1)
                continue
            row_costs = [costs[i, j] for j in range(n) if demand[j] > 0]
            if len(row_costs) >= 2:
                row_costs.sort()
                row_penalties.append(row_costs[1] - row_costs[0])
            elif len(row_costs) == 1:
                row_penalties.append(row_costs[0])
            else:
                row_penalties.append(-1)
        
        # Calculate column penalties
        col_penalties = []
        for j in range(n):
            if demand[j] == 0:
                col_penalties.append(-1)
                continue
            col_costs = [costs[i, j] for i in range(m) if supply[i] > 0]
            if len(col_costs) >= 2:
                col_costs.sort()
                col_penalties.append(col_costs[1] - col_costs[0])
            elif len(col_costs) == 1:
                col_penalties.append(col_costs[0])
            else:
                col_penalties.append(-1)
        
        # Find max penalty
        max_row = max(row_penalties)
        max_col = max(col_penalties)
        
        # Select row or column with highest penalty
        if max_row >= max_col:
            i = row_penalties.index(max_row)
            min_cost = np.inf
            min_j = -1
            for j in range(n):
                if demand[j] > 0 and costs[i, j] < min_cost:
                    min_cost = costs[i, j]
                    min_j = j
        else:
            j = col_penalties.index(max_col)
            min_cost = np.inf
            min_i = -1
            for i in range(m):
                if supply[i] > 0 and costs[i, j] < min_cost:
                    min_cost = costs[i, j]
                    min_i = i
            i = min_i
            min_j = j
        
        # Allocate
        allocation = min(supply[i], demand[min_j])
        alloc[i, min_j] = allocation
        supply[i] -= allocation
        demand[min_j] -= allocation
    
    total_cost = np.sum(alloc * costs)
    return alloc, total_cost


# Example
if __name__ == "__main__":
    supply = [20, 30]
    demand = [15, 35]
    costs = [
        [3, 4],
        [2, 5]
    ]
    
    alloc, total_cost = vogels_approximation(supply, demand, costs)
    
    print("Allocation:")
    print(alloc)
    print(f"\nTotal cost: {total_cost}")

