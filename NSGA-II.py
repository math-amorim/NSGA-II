import math
import random 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def index_of(a, list):
    try:
        return list.index(a)
    except ValueError:
        return -1

def sort_by_values(list1, values):
    sorted_list = []
    values_copy = values[:]
    while len(sorted_list) != len(list1):
        min_index = index_of(min(values_copy), values_copy)
        if min_index in list1:
            sorted_list.append(min_index)
        values_copy[min_index] = math.inf
    return sorted_list

def fast_non_dominated_sort(values1, values2, values3):
    S = [[] for _ in range(len(values1))]
    front = [[]]
    n = [0 for _ in range(len(values1))]
    rank = [0 for _ in range(len(values1))]

    for p in range(len(values1)):
        S[p] = []
        n[p] = 0
        for q in range(len(values1)):
            if (values1[p] > values1[q] and values2[p] > values2[q] and values3[p] > values3[q]) or \
               (values1[p] >= values1[q] and values2[p] > values2[q] and values3[p] > values3[q]) or \
               (values1[p] > values1[q] and values2[p] >= values2[q] and values3[p] > values3[q]):
                S[p].append(q)
            elif (values1[q] > values1[p] and values2[q] > values2[p] and values3[q] > values3[p]) or \
                 (values1[q] >= values1[p] and values2[q] > values2[p] and values3[q] > values3[p]) or \
                 (values1[q] > values1[p] and values2[q] >= values2[p] and values3[q] > values3[p]):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            if p not in front[0]:
                front[0].append(p)

    i = 0
    while front[i]:
        Q = []
        for p in front[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    if q not in Q:
                        Q.append(q)
        i += 1
        front.append(Q)
    del front[-1]
    return front

def crowding_distance(values1, values2, values3, front):
    distance = [0 for _ in range(len(front))]
    sorted1 = sort_by_values(front, values1[:])
    sorted2 = sort_by_values(front, values2[:])
    sorted3 = sort_by_values(front, values3[:])
    distance[0] = distance[-1] = float('inf')
    for k in range(1, len(front) - 1):
        distance[k] += (values1[sorted1[k + 1]] - values1[sorted1[k - 1]]) / (max(values1) - min(values1))
        distance[k] += (values2[sorted2[k + 1]] - values2[sorted2[k - 1]]) / (max(values2) - min(values2))
        distance[k] += (values3[sorted3[k + 1]] - values3[sorted3[k - 1]]) / (max(values3) - min(values3))
    return distance

def crossover_sbx (a , b ) :
    if random.random() > pc :
       return mutacao_polinomial(a[:])

    filho = []
    for i in range (n_var):
        u = random.random()
        if u <= 0.5:
            beta = (2 * u) ** (1.0 / (eta_c + 1))

        else :
            beta = (1.0 / (2 * (1 - u ))) ** (1.0 / (eta_c + 1))

        y = 0.5 * ((1 + beta ) * a [ i ] + (1 - beta ) * b [ i ])
        y = max (min_x , min (max_x , y))
        filho.append(y)

    return mutacao_polinomial(filho)

def mutacao_polinomial(x):
    x_mut = x [:]
    for i in range ( n_var ) :
        if random . random () < pm :
            u = random . random ()
            if u < 0.5:
                delta = (2 * u ) ** (1.0 / ( eta_m + 1) ) - 1
            else :
                delta = 1 - (2 * (1 - u ) ) ** (1.0 / ( eta_m + 1) )
            x_mut [ i ] = x_mut [i] + delta * (max_x - min_x)
            x_mut [ i ] = max ( min_x , min (max_x , x_mut [i]))
    return x_mut

def calcular_pesos(x):
    pesos = np.zeros(len(df))
    for i in range(n_seg):
        d_max = x [3 * i + 0] # tolerancia a distancia
        t_max = x [3 * i + 1] # tolerancia a condicoes adversas
        f_multi = x [3 * i + 2] # tolerancia a multiplas entregas
    
        mask = df ["seg_idx"] == i
        if mask .sum () == 0:
           continue

        seg = df [ mask ]

        w_dist = np . exp ( - np . maximum (0 , seg ["distance_norm"] - d_max ) * 10)
        w_adv = np . exp ( - np . maximum (0 , seg ["adverse_cond_norm"] - t_max) * 10)
        w_multi = 1.0 - ( seg ["multiple_deliveries"] / 3.0) * (1.0 - f_multi)

        pesos [ mask ] = w_dist * w_adv * w_multi

    return pesos


def f(x):

    w = calcular_pesos(x)

    return np.sum(
        w * df["tempo_estimado"]
    ) / np.sum(w)

def f2(x):

    w = calcular_pesos(x)

    return np.sum(
        w * df["is_late"]
    ) / np.sum(w)

def f3(x):

    w = calcular_pesos(x)

    return np.sum(
        w * df["rating"]
    ) / np.sum(w)


pop_size = 20
max_gen = 50

min_x = 0
max_x = 1
n_var = 27
eta_m = 20
pm = 1 / n_var
pc = 0.9
eta_c = 20
n_seg = 9

solution = [
    [random.random() for _ in range(n_var)]
    for _ in range(pop_size)
]
gen_no = 0

progress = []

while gen_no < max_gen:
    f1_values = [f1(solution[i]) for i in range(pop_size)]
    f2_values = [f2(solution[i]) for i in range(pop_size)]
    f3_values = [f3(solution[i]) for i in range(pop_size)]
    non_dominated_sorted_solution = fast_non_dominated_sort(f1_values[:], f2_values[:], f3_values[:])
    print(f"The best front for Generation number {gen_no} is")
    for value in non_dominated_sorted_solution[0]:
        print(round(solution[value], 3), end=" ")
    print("\n")
    
    progress.append((f1_values, f2_values, f3_values))
    
    crowding_distance_values = []
    for i in range(len(non_dominated_sorted_solution)):
        crowding_distance_values.append(crowding_distance(f1_values[:], f2_values[:], f3_values[:], non_dominated_sorted_solution[i][:]))
    solution2 = solution[:]
    
    while len(solution2) != 2 * pop_size:
        a1 = random.randint(0, pop_size - 1)
        b1 = random.randint(0, pop_size - 1)
        solution2.append(crossover_sbx(solution[a1], solution[b1]))
    
    f1_values2 = [f1(solution2[i]) for i in range(2 * pop_size)]
    f2_values2 = [f2(solution2[i]) for i in range(2 * pop_size)]
    f3_values2 = [f3(solution2[i]) for i in range(2 * pop_size)]
    non_dominated_sorted_solution2 = fast_non_dominated_sort(f1_values2[:], f2_values2[:], f3_values2[:])
    crowding_distance_values2 = []
    for i in range(len(non_dominated_sorted_solution2)):
        crowding_distance_values2.append(crowding_distance(f1_values2[:], f2_values2[:], f3_values2[:], non_dominated_sorted_solution2[i][:]))
    
    new_solution = []
    for i in range(len(non_dominated_sorted_solution2)):
        non_dominated_sorted_solution2_1 = [index_of(non_dominated_sorted_solution2[i][j], non_dominated_sorted_solution2[i]) for j in range(len(non_dominated_sorted_solution2[i]))]
        front22 = sort_by_values(non_dominated_sorted_solution2_1[:], crowding_distance_values2[i][:])
        front = [non_dominated_sorted_solution2[i][front22[j]] for j in range(len(non_dominated_sorted_solution2[i]))]
        front.reverse()
        for value in front:
            new_solution.append(value)
            if len(new_solution) == pop_size:
                break
        if len(new_solution) == pop_size:
            break
    solution = [solution2[i] for i in new_solution]
    gen_no += 1

f1_values = [f1(solution[i]) for i in range(pop_size)]
f2_values = [f2(solution[i]) for i in range(pop_size)]
f3_values = [f3(solution[i]) for i in range(pop_size)]

plt.xlabel('f 1', fontsize=15)
plt.ylabel('f 2', fontsize=15)
plt.title('Final Front')
plt.scatter(f1_values, f2_values)
plt.show()

for gen, (f1_vals, f2_vals, f3_vals) in enumerate(progress):
    plt.figure(figsize=(10, 6))
    plt.scatter(f1_vals, f2_vals)
    plt.xlabel('f 1', fontsize=15)
    plt.ylabel('f 2', fontsize=15)
    plt.title(f'Generation {gen}')
    plt.show()
