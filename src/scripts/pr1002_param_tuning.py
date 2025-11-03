from src.preprocessing.data_loader import TSPDataLoader
from src.ga.genetic_algorithm import GeneticAlgorithm
import numpy as np
import pandas as pd
import time

# 1 run for 100 generations 
def test_parameter_set(distance_matrix, params, generations=100, num_runs=1):
    results = []
    for run in range(num_runs):
        ga = GeneticAlgorithm(
            distance_matrix=distance_matrix,
            **params
        )
        result = ga.evolve(generations=generations)
        results.append(result['best_fitness'])
        print(f"Run {run + 1} fitness: {result['best_fitness']:.2f}")
        
    # Return average, best and standard deviation of fitness
    return {
        'avg_fitness': np.mean(results),
        'best_fitness': min(results),
        'std_fitness': np.std(results),
        'gap_to_optimal': ((min(results) - 259045) / 259045 * 100)
    }

def quick_parameter_tuning():
    # Load PR1002 dataset
    loader = TSPDataLoader('src/data/pr1002.tsp')
    distance_matrix = loader.load_data()
    
    # Base configuration for PR1002
    base_params = {
        'population_size': 1000,     # Scaled up for larger problem
        'elite_size': 100,           # 10% of population
        'tournament_size': 7,
        'mutation_rate': 0.02,  
        'crossover_rate': 0.85,
        'selection_method': 'tournament',
        'crossover_method': 'PMX',   # Using PMX based on kroA100 results
        'mutation_method': 'inversion'
    }
    
    # Test configurations for PR1002
    test_configs = [
        # Base configuration test 
        base_params,
        
        # Test for larger population
        {**base_params, 
         'population_size': 1500,
         'elite_size': 150},
        
        # Test for lower mutation and crossover rates
        {**base_params, 
         'mutation_rate': 0.01,
         'crossover_rate': 0.9},
        
        # Test using different crossover method and mutation rate
        {**base_params, 
         'crossover_method': 'ERX',
         'mutation_rate': 0.015},
        
        # Test a more Balanced approach 
        {**base_params, 
         'population_size': 1200,
         'elite_size': 120,
         'mutation_rate': 0.015},
    ]
    
    results = []
    for i, params in enumerate(test_configs, 1):
        print(f"\nTesting configuration {i}/{len(test_configs)}...")
        test_results = test_parameter_set(distance_matrix, params)
        results.append({
            **params,
            **test_results
        })
        print(f"Best distance: {test_results['best_fitness']:.2f}")
    
    #converts the results to dataFrame and sort by performance
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('best_fitness')
    
    #gets best configuration
    best_config = results_df.iloc[0]
    
    # Print best parameters
    print("\nBest Parameters:")
    print(f"Best Fitness: {best_config['best_fitness']:.2f}")
    print(f"Population Size: {best_config['population_size']}")
    print(f"Elite Size: {best_config['elite_size']}")
    print(f"Tournament Size: {best_config['tournament_size']}")
    print(f"Mutation Rate: {best_config['mutation_rate']}")
    print(f"Crossover Rate: {best_config['crossover_rate']}")
    print(f"Selection Method: {best_config['selection_method']}")
    print(f"Crossover Method: {best_config['crossover_method']}")
    print(f"Mutation Method: {best_config['mutation_method']}")
    
    return dict(best_config)

if __name__ == "__main__":
    print("Starting PR1002 parameter tuning...")
    start_time = time.time()
    best_params = quick_parameter_tuning()
    print(f"\nTotal tuning time: {time.time() - start_time:.2f} seconds")