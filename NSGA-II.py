import math
import random 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('delivery_dataset.csv')

def index_of(a, list):
    try:
        return list.index(a)
    except ValueError:
        return -1

def sort_by_values(list1, values):
    sorted_list = []
    tmp = sorted(list1, key=lambda i: values[i])
    return tmp

def tournament_selection(pop_size, rank, crowding):
    i = random.randint(0, pop_size - 1)
    j = random.randint(0, pop_size - 1)
    if rank[i] < rank[j] or (rank[i] == rank[j] and crowding[i] > crowding[j]):
        return i
    return j

# Function to carry out NSGA-II's fast non dominated sort
def fast_non_dominated_sort(values1, values2, values3):
    S = [[] for _ in range(len(values1))]
    front = [[]]
    n = [0 for _ in range(len(values1))]
    rank = [0 for _ in range(len(values1))]

    def dominates(p, q):
        if values1[p] < values1[q]:
            return False
        if values2[p] < values2[q]:
            return False
        if values3[p] < values3[q]:
            return False
        return values1[p] > values1[q] or values2[p] > values2[q] or values3[p] > values3[q]

    for p in range(len(values1)):
        S[p] = []
        n[p] = 0
        for q in range(len(values1)):
            if dominates(p, q):
                S[p].append(q)
            elif dominates(q, p):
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
    l = len(front)
    if l <= 2:
        return [float('inf')] * l

    sorted1 = sort_by_values(front, values1[:])
    sorted2 = sort_by_values(front, values2[:])
    sorted3 = sort_by_values(front, values3[:])

    crowding = {idx: 0.0 for idx in front}
    crowding[sorted1[0]] = crowding[sorted1[-1]] = float('inf')

    front_vals1 = [values1[i] for i in front]
    front_vals2 = [values2[i] for i in front]
    front_vals3 = [values3[i] for i in front]

    denom1 = max(front_vals1) - min(front_vals1)
    denom2 = max(front_vals2) - min(front_vals2)
    denom3 = max(front_vals3) - min(front_vals3)

    if denom1 == 0: denom1 = 1
    if denom2 == 0: denom2 = 1
    if denom3 == 0: denom3 = 1

    for k in range(1, l - 1):
        idx = sorted1[k]
        crowding[idx] += (values1[sorted1[k + 1]] - values1[sorted1[k - 1]]) / denom1

    for k in range(1, l - 1):
        idx = sorted2[k]
        crowding[idx] += (values2[sorted2[k + 1]] - values2[sorted2[k - 1]]) / denom2

    for k in range(1, l - 1):
        idx = sorted3[k]
        crowding[idx] += (values3[sorted3[k + 1]] - values3[sorted3[k - 1]]) / denom3

    return [crowding[idx] for idx in front]

def crossover_sbx (a , b) :
    if random.random() > pc :
       return mutacao_polinomial(a[:])

    filho = []
    for i in range (n_var):
        u = random.random()
        if u <= 0.5:
            beta = (2 * u) ** (1.0 / (eta_c + 1))

        else :
            beta = (1.0 / (2 * (1 - u))) ** (1.0 / (eta_c + 1))

        y = 0.5 * ((1 + beta ) * a [i] + (1 - beta ) * b [i])
        y = max (min_x , min (max_x, y))
        filho.append(y)

    return mutacao_polinomial(filho)

def mutacao_polinomial(x):
    x_mut = x [:]
    for i in range (n_var) :
        if random.random () < pm :
            u = random.random()
            if u < 0.5:
                delta = (2 * u) ** (1.0 / (eta_m + 1)) - 1
            else :
                delta = 1 - (2 * (1 - u )) ** (1.0 / (eta_m + 1))
            x_mut[i]  = x_mut[i] + delta * (max_x - min_x)
            x_mut[i] = max( min_x,min (max_x,x_mut [i]))
    return x_mut

def calcular_pesos(x):
    pesos = np.zeros(len(df))
    for i in range(n_seg):
        d_max = x [3 * i + 0] # tolerancia a distancia
        t_max = x [3 * i + 1] # tolerancia a condicoes adversas
        f_multi = x [3 * i + 2] # tolerancia a multiplas entregas
    
        mask = df["seg_idx"] == i
        if mask.sum() == 0:
           continue

        seg = df[mask]

        w_dist = np.exp(-np.maximum (0 , seg ["dist_norm"] - d_max ) * 10)
        w_adv = np.exp (-np.maximum (0 , seg ["adverso_norm"] - t_max) * 10)
        w_multi = 1.0 - ( seg["multiple_deliveries"] / 3.0) * (1.0 - f_multi)

        pesos [mask] = w_dist * w_adv * w_multi

    return pesos


def f1(x, w=None):
    if w is None:
        w = calcular_pesos(x)

    return np.sum(w * df["tempo_estimado"])/np.sum(w)

def f2(x, w=None):
    if w is None:
        w = calcular_pesos(x)

    return np.sum(w * df["is_late"])/np.sum(w)

def f3(x, w=None):
    if w is None:
        w = calcular_pesos(x)

    return np.sum(w * df["Delivery_person_Ratings"])/np.sum(w)

pop_size = 150
max_gen = 200
n_seg = 9

min_x = 0
max_x = 1

n_var = 27
eta_m = 10
eta_c = 10
pm = 1 / n_var
pc = 0.9

solution = [
    [random.random() for _ in range(n_var)]
    for _ in range(pop_size)
]
gen_no = 0

progress = []

while gen_no < max_gen:
    weights = [calcular_pesos(solution[i]) for i in range(pop_size)]
    f1_values = [f1(solution[i], weights[i]) for i in range(pop_size)]
    f2_values = [f2(solution[i], weights[i]) for i in range(pop_size)]
    f3_values = [f3(solution[i], weights[i]) for i in range(pop_size)]

    f1_neg = [-v for v in f1_values]
    f2_neg = [-v for v in f2_values]

    non_dominated_sorted_solution = fast_non_dominated_sort(f1_neg[:], f2_neg[:], f3_values[:])
    print(f"The best front for Generation number {gen_no} is")
    for value in non_dominated_sorted_solution[0]:
        print(round(solution[value][0], 3), end=" ")
    print("\n")
    
    progress.append((f1_values, f2_values))
    
    crowding_distance_values = []
    for i in range(len(non_dominated_sorted_solution)):
        crowding_distance_values.append(crowding_distance(f1_neg[:], f2_neg[:], f3_values[:], non_dominated_sorted_solution[i][:]))
    solution2 = solution[:]

    rank_flat = [0] * pop_size
    crowding_flat = [0.0] * pop_size
    for front_idx, front in enumerate(non_dominated_sorted_solution):
        for pos, indiv_idx in enumerate(front):
            rank_flat[indiv_idx] = front_idx
            crowding_flat[indiv_idx] = crowding_distance_values[front_idx][pos]

    while len(solution2) != 2 * pop_size:
        a1 = tournament_selection(pop_size, rank_flat, crowding_flat)
        b1 = tournament_selection(pop_size, rank_flat, crowding_flat)
        solution2.append(crossover_sbx(solution[a1], solution[b1]))
    
    weights2 = [calcular_pesos(solution2[i]) for i in range(2 * pop_size)]
    f1_values2 = [f1(solution2[i], weights2[i]) for i in range(2 * pop_size)]
    f2_values2 = [f2(solution2[i], weights2[i]) for i in range(2 * pop_size)]
    f3_values2 = [f3(solution2[i], weights2[i]) for i in range(2 * pop_size)]

    f1_neg2 = [-v for v in f1_values2]
    f2_neg2 = [-v for v in f2_values2]

    non_dominated_sorted_solution2 = fast_non_dominated_sort(f1_neg2[:], f2_neg2[:], f3_values2[:])
    crowding_distance_values2 = []

    for i in range(len(non_dominated_sorted_solution2)):
        crowding_distance_values2.append(crowding_distance(f1_neg2[:], f2_neg2[:], f3_values2[:], non_dominated_sorted_solution2[i][:]))
    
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

weights_final = [calcular_pesos(solution[i]) for i in range(pop_size)]
f1_values = [f1(solution[i], weights_final[i]) for i in range(pop_size)]
f2_values = [f2(solution[i], weights_final[i]) for i in range(pop_size)]
f3_values = [f3(solution[i], weights_final[i]) for i in range(pop_size)]

f1_neg_final = [-v for v in f1_values]
f2_neg_final = [-v for v in f2_values]
fronts = fast_non_dominated_sort(f1_neg_final, f2_neg_final, f3_values[:])
pareto_idx = fronts[0]

f1_pareto = [f1_values[i] for i in pareto_idx]
f2_pareto = [f2_values[i] for i in pareto_idx]
f3_pareto = [f3_values[i] for i in pareto_idx]

print(f"\nFrente de Pareto final: {len(pareto_idx)} soluções não-dominadas")

fig1, ax1 = plt.subplots(figsize=(8, 6))
sc1 = ax1.scatter(f1_pareto, f2_pareto, c=f3_pareto, cmap='viridis')
ax1.set_xlabel('f1 - Tempo médio', fontsize=11)
ax1.set_ylabel('f2 - Taxa de atraso', fontsize=11)
ax1.set_title('Frente de Pareto: f1 × f2 (cor = f3 Rating)', fontsize=12)
plt.colorbar(sc1, ax=ax1, label='f3 (Rating)')
plt.tight_layout()
plt.savefig('pareto_f1_f2.png', dpi=150, bbox_inches='tight')
plt.close(fig1)

fig2, ax2 = plt.subplots(figsize=(8, 6))
sc2 = ax2.scatter(f1_pareto, f3_pareto, c=f2_pareto, cmap='plasma')
ax2.set_xlabel('f1 - Tempo médio', fontsize=11)
ax2.set_ylabel('f3 - Rating médio', fontsize=11)
ax2.set_title('Frente de Pareto: f1 × f3 (cor = f2 Atraso)', fontsize=12)
plt.colorbar(sc2, ax=ax2, label='f2 (Taxa de atraso)')
plt.tight_layout()
plt.savefig('pareto_f1_f3.png', dpi=150, bbox_inches='tight')
plt.close(fig2)

fig3, ax3 = plt.subplots(figsize=(8, 6))
sc3 = ax3.scatter(f2_pareto, f3_pareto, c=f1_pareto, cmap='inferno')
ax3.set_xlabel('f2 - Taxa de atraso', fontsize=11)
ax3.set_ylabel('f3 - Rating médio', fontsize=11)
ax3.set_title('Frente de Pareto: f2 × f3 (cor = f1 Tempo)', fontsize=12)
plt.colorbar(sc3, ax=ax3, label='f1 (Tempo)')
plt.tight_layout()
plt.savefig('pareto_f2_f3.png', dpi=150, bbox_inches='tight')
plt.close(fig3)
