from src.preprocessing.data_loader import TSPDataLoader
from src.ga.genetic_algorithm import GeneticAlgorithm
import numpy as np
import pandas as pd
import time

def test_parameter_set(distance_matrix, params, generations=250, num_runs=2):
    results = []
    for run in range(num_runs):
        ga = GeneticAlgorithm(
            distance_matrix=distance_matrix,
            population_size=params['population_size'],
            elite_size=params['elite_size'],
            tournament_size=params['tournament_size'],
            mutation_rate=params['mutation_rate'],
            crossover_rate=params['crossover_rate'],
            selection_method=params['selection_method'],
            crossover_method=params['crossover_method'],
            mutation_method=params['mutation_method']
        )
        result = ga.evolve(generations=generations)
        results.append(result['best_fitness'])
    # Return average, best and standard deviation of fitness
    return {
        'avg_fitness': np.mean(results),
        'best_fitness': min(results),
        'std_fitness': np.std(results),
        'gap_to_optimal': ((min(results) - 21282) / 21282 * 100)
    }

def quick_parameter_tuning():
    # Load KroA100 dataset
    loader = TSPDataLoader('src/data/kroA100.tsp')
    distance_matrix = loader.load_data()
    
    #Base configuration - 
    #common heuristics and research for genetic algorithms on TSP problems    
    base_params = {
        'population_size': 400,
        'elite_size': 40,
        'tournament_size': 5,
        'mutation_rate': 0.03,
        'crossover_rate': 0.85,
        'selection_method': 'tournament',
        'crossover_method': 'ERX',
        'mutation_method': 'inversion'
    }
    
    # Test configurations for KroA100
    test_configs = [
        # Base configuration test 
        base_params,
        
       # Test for larger population and increased elite size 
        {**base_params, 
         'population_size': 500,
         'elite_size': 50},
        
        # Different mutation settings
        {**base_params, 
         'mutation_rate': 0.04,
         'mutation_method': 'scramble'},
        
        #Different crossover method an rate
        {**base_params, 
         'crossover_method': 'PMX',
         'crossover_rate': 0.9},
        
        #more balanced approach in between parameters
        {**base_params, 
         'population_size': 450,
         'elite_size': 45,
         'mutation_rate': 0.035},
        
        # Aggressive mutation approach 
        {**base_params, 
         'mutation_rate': 0.05,
         'crossover_rate': 0.8,
         'tournament_size': 7},
    ]
    # enumerate through the all the set test configurations
    results = []
    for i, params in enumerate(test_configs, 1):
        print(f"\nTesting configuration {i}/{len(test_configs)}...")
        test_results = test_parameter_set(distance_matrix, params)
        results.append({
            **params,
            **test_results
        })
        print(f"Best fitness : {test_results['best_fitness']:.2f}")
    
    # converts the results to dataFrame and sort by performance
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
    print("Starting kroA100 parameter tuning...")
    start_time = time.time()
    best_params = quick_parameter_tuning()
    print(f"\nTotal tuning time: {time.time() - start_time:.2f} seconds")