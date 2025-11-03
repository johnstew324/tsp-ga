#file contains test functions for the crossover and mutation operators,
#to verify they work properly and for visualising their effects on the routes.
from src.preprocessing.data_loader import TSPDataLoader
from src.ga.crossover import (order_crossover, partially_mapped_crossover, 
                                 cycle_crossover, edge_recombination_crossover)
from src.ga.mutation import (swap_mutation, inversion_mutation, 
                                scramble_mutation, insertion_mutation)
import numpy as np

# test crossover operators
def test_crossover_operators():
    # sample parents
    parent1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    parent2 = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    
    print("Testing Crossover Operators:")
    print(f"Parent 1: {parent1}")
    print(f"Parent 2: {parent2}")
    
    # Test crossover operators
    print("\nOrder Crossover:")
    child = order_crossover(parent1, parent2)
    print(f"Child: {child}")
    
    print("\nPartially Mapped Crossover:")
    child = partially_mapped_crossover(parent1, parent2)
    print(f"Child: {child}")
    
    print("\nCycle Crossover:")
    child = cycle_crossover(parent1, parent2)
    print(f"Child: {child}")
    
    print("\nEdge Recombination Crossover:")
    child = edge_recombination_crossover(parent1, parent2)
    print(f"Child: {child}")


# test mutation operators
def test_mutation_operators():
    #sample route
    route = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    
    print("\nTesting Mutation Operators:")
    print(f"Original route: {route}")
    
    #Test mutation operators
    print("\nSwap Mutation:")
    mutated = swap_mutation(route)
    print(f"Mutated route: {mutated}")
    
    print("\nInversion Mutation:")
    mutated = inversion_mutation(route)
    print(f"Mutated route: {mutated}")
    
    print("\nScramble Mutation:")
    mutated = scramble_mutation(route)
    print(f"Mutated route: {mutated}")
    
    print("\nInsertion Mutation:")
    mutated = insertion_mutation(route)
    print(f"Mutated route: {mutated}")

# function to verify solution is valid (i.e. contains all cities)
def verify_solution_validity(route):

    size = len(route)
    expected_cities = set(range(size))
    actual_cities = set(route)
    
    is_valid = (len(route) == size and 
                expected_cities == actual_cities)
    
    return is_valid

if __name__ == "__main__":
    #set random seed for reproducibility
    np.random.seed(42)
    test_crossover_operators()
    test_mutation_operators()