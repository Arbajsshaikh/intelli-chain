from pulp import *

def optimize_allocation(forecast_dict, total_stock):

    model = LpProblem("Allocation", LpMaximize)

    allocation = {
        k: LpVariable(f"alloc_{k}", lowBound=0)
        for k in forecast_dict.keys()
    }

    model += lpSum(allocation[k] * forecast_dict[k] for k in allocation)

    model += lpSum(allocation.values()) <= total_stock

    model.solve()

    return {k: allocation[k].value() for k in allocation}