from src.preprocessing.data_loader import TSPDataLoader
from src.ga.genetic_algorithm import GeneticAlgorithm
from src.ga.local_search import two_opt_improvement
import matplotlib.pyplot as plt
import numpy as np
import time

#apply iteratiions of 2-opt with different starting points
class PR1002GeneticAlgorithm(GeneticAlgorithm):
    def apply_intensive_local_search(self, route, current_best):
        """Apply multiple iterations of 2-opt with different starting points"""
        best_route = route.copy()
        best_distance = self.calculate_fitness(route)
        
        # Try multiple starting points for 2-opt
        for i in range(2):  #fewer attempts than other datasets due to problem size
            perturbed_route = self.mutation_method(route.copy())
            improved_route, improved_distance = two_opt_improvement(
                perturbed_route, 
                self.distance_matrix,
                max_iterations=50  # Fewer iterations due to problem size
            )
            
            if improved_distance < best_distance:
                best_route = improved_route
                best_distance = improved_distance
        
        return best_route, best_distance

    def evolve(self, generations: int = 500) -> dict:
        population = self.initialize_population()
        best_fitness_history = []
        best_solution = None
        best_fitness = float('inf')
        generations_without_improvement = 0
        
        for gen in range(generations):
            #calculate fitness for all individuals
            fitness_scores = [self.calculate_fitness(ind) for ind in population]
            
            gen_best_fitness = min(fitness_scores)
            
             #early stopping condition if no improvement for 75 generations for better runtimes
            if gen > 75 and all(abs(gen_best_fitness - prev_best) < 0.001 
                               for prev_best in best_fitness_history[-75:]):
                print(f"No significant improvement for 75 generations, stopping at generation {gen}")
                break
            
            # Apply local search every 50 generations due to problem size
            if gen % 50 == 0 or generations_without_improvement > 15:
                current_best = population[fitness_scores.index(min(fitness_scores))]
                improved_route, improved_fitness = self.apply_intensive_local_search(
                    current_best, best_fitness)
                
                if improved_fitness < best_fitness:
                    best_solution = improved_route
                    best_fitness = improved_fitness
                    generations_without_improvement = 0
                    population[fitness_scores.index(max(fitness_scores))] = improved_route
            
            #update to keep just the  best solution
            if gen_best_fitness < best_fitness:
                best_fitness = gen_best_fitness
                best_solution = population[fitness_scores.index(gen_best_fitness)]
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
            
            best_fitness_history.append(best_fitness)
            
            # Create new population
            new_population = []
            
            # Elitism
            elite_indices = np.argsort(fitness_scores)[:self.elite_size]
            new_population.extend([population[i] for i in elite_indices])
            
            # Fill rest of population
            while len(new_population) < self.population_size:
                if np.random.random() < self.crossover_rate:
                    parent1 = self.selection_method(population)
                    parent2 = self.selection_method(population)
                    child = self.crossover_method(parent1, parent2)
                    
                    if np.random.random() < self.mutation_rate:
                        child = self.mutation_method(child)
                    
                    new_population.append(child)
                else:
                    new_population.append(self.selection_method(population))
            
            population = new_population
            
            # print progress every 25 generations 
            if gen % 25 == 0:
                print(f"Generation {gen}: Best Fitness = {best_fitness:.2f}")
        
        return {
            'best_solution': best_solution,
            'best_fitness': best_fitness,
            'best_fitness_history': best_fitness_history
        }

def run_pr1002_ga(num_runs=1):  #changed to just a single run due to problem size
    loader = TSPDataLoader('src/data/pr1002.tsp')
    distance_matrix = loader.load_data()
    
    #optimal parameters found from tuning
    params = {
        'distance_matrix': distance_matrix,
        'population_size': 1000,
        'elite_size': 100,
        'tournament_size': 7,
        'mutation_rate': 0.01,
        'crossover_rate': 0.9,
        'selection_method': 'tournament',
        'crossover_method': 'PMX',
        'mutation_method': 'inversion'
    }
    
    print("Running PR1002 GA with following parameters:")
    for key, value in params.items():
        if key != 'distance_matrix':
            print(f"{key}: {value}")
    
    best_overall_fitness = float('inf')
    best_overall_solution = None
    best_overall_history = None
    
    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        ga = PR1002GeneticAlgorithm(**params)
        
        results = ga.evolve(generations=500)  # 500 generations for larger problem
        
        if results['best_fitness'] < best_overall_fitness:
            best_overall_fitness = results['best_fitness']
            best_overall_solution = results['best_solution']
            best_overall_history = results['best_fitness_history']
            
        print(f"Run {run + 1} best fitness: {results['best_fitness']:.2f}")
    
    # Convert path to 1-based indexing
    path = [int(city + 1) for city in best_overall_solution]
    
    return best_overall_fitness, path, best_overall_history

if __name__ == "__main__":
    start_time = time.time()
    best_fitness, best_path, history = run_pr1002_ga()
    total_time = time.time() - start_time
    
    print("\nResults:")
    print("-" * 50)
    print(f"Best fitness found: {best_fitness:.2f}")
    print(f"Optimal solution is: 259,045")
    print(f"Gap to optimal: {((best_fitness - 259045) / 259045 * 100):.2f}%")
    print(f"Total execution time: {total_time:.2f} seconds")
    
    # Save path to file
    with open('pr1002_best_path.txt', 'w') as f:
        f.write(f"Best distance: {best_fitness:.2f}\n")
        f.write(f"Gap to optimal: {((best_fitness - 259045) / 259045 * 100):.2f}%\n")
        f.write(f"Path: [{', '.join(map(str, best_path))}]\n")
    
    print(f"\nBest path saved to 'pr1002_best_path.txt'")
    
    #plot
    plt.figure(figsize=(12, 6))
    plt.plot(history, label='Best Fitness', color='blue')
    plt.axhline(y=259045, color='r', linestyle='--', label='Optimal')
    plt.xlabel('Generation')
    plt.ylabel('Distance (fitness)')
    plt.title(f'Best Solution Found: {best_fitness:.2f}')
    plt.legend()
    plt.grid(True)
    plt.savefig('pr1002_evolution.png')
    plt.show()