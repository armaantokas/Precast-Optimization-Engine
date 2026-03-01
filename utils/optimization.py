from deap import base, creator, tools, algorithms
import random
from utils.simulation import run_simulation

def optimize(boq_qty, curing_time):
    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("moulds", random.randint, 5, 20)
    toolbox.register("beds", random.randint, 2, 10)
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     (toolbox.moulds, toolbox.beds), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(ind):
        moulds, beds = ind
        result = run_simulation(boq_qty, moulds, beds, curing_time)
        total_time = result["total_time"]

        capital_cost = moulds*5000 + beds*3000
        delay_penalty = max(0, total_time-400)*200

        total_cost = capital_cost + delay_penalty

        return total_time, total_cost

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutUniformInt, low=2, up=20, indpb=0.2)
    toolbox.register("select", tools.selNSGA2)

    pop = toolbox.population(40)
    algorithms.eaMuPlusLambda(pop, toolbox, 20, 40, 0.7, 0.2, 20)

    return pop

def pareto_filter(pop):
    pareto = []
    for ind in pop:
        dominated = False
        for other in pop:
            if other.fitness.values[0] <= ind.fitness.values[0] and \
               other.fitness.values[1] <= ind.fitness.values[1] and \
               other != ind:
                dominated = True
                break
        if not dominated:
            pareto.append(ind)
    return pareto