#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from itertools import combinations
from sklearn.manifold import MDS
from scipy.optimize import minimize
import os
import re

# Ruta donde guardar todas las figuras


SAVE_DIR = r"C:\Users\raque\OneDrive\Documentos\Física Master\Master UNED fisica teorica\Primer año\Segundo cuatri\Fundamentos de la computacion e informacion cuantica"
os.makedirs(SAVE_DIR, exist_ok=True)

def clean_filename(name):
    name = name.replace("–", "-").replace("—", "-")
    name = re.sub(r"[^\w\-_. ]", "_", name)
    return name

def savefig(name):
    name = clean_filename(name)
    path = os.path.join(SAVE_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Figura guardada en: {path}")

# 1. Cargar los dos estados

def load_state(path):
    df = pd.read_excel(path, header=None, skiprows=1)
    psi = df[1].to_numpy(dtype=float)
    psi /= np.linalg.norm(psi)
    N = int(np.log2(len(psi)))
    return psi, N

psi1, N1 = load_state(
    r"C:\Users\raque\OneDrive\Documentos\Física Master\Master UNED fisica teorica\Primer año\Segundo cuatri\Fundamentos de la computacion e informacion cuantica\wavefunction_1.xlsx"
)
print("Número de qubits estado 1:", N1)

psi2, N2 = load_state(
    r"C:\Users\raque\OneDrive\Documentos\Física Master\Master UNED fisica teorica\Primer año\Segundo cuatri\Fundamentos de la computacion e informacion cuantica\wavefunction_2.xlsx"
)
print("Número de qubits estado 2:", N2)

# 2. Funciones auxiliares

def reduced_density_matrix_fast(psi, N, A):
    A = list(A)
    B = [i for i in range(N) if i not in A]

    psi_tensor = psi.reshape([2]*N)
    psi_perm = np.transpose(psi_tensor, axes=A+B)

    dimA = 2**len(A)
    dimB = 2**len(B)

    psi_mat = psi_perm.reshape(dimA, dimB)
    rhoA = psi_mat @ psi_mat.conj().T
    return (rhoA + rhoA.conj().T) / 2

def entropy(rho):
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = eigvals[eigvals > 1e-15]
    return -np.sum(eigvals * np.log(eigvals))

def build_linear_system(psi, N):
    pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
    subsets = [list(A) for r in range(1, N) for A in combinations(range(N), r)]

    M = len(subsets)
    P = len(pairs)

    Mmat = np.zeros((M, P))
    Svec = np.zeros(M)

    for k, A in enumerate(subsets):
        rhoA = reduced_density_matrix_fast(psi, N, A)
        Svec[k] = entropy(rhoA)

        Aset = set(A)
        Bset = set(range(N)) - Aset

        for p_idx, (i, j) in enumerate(pairs):
            if (i in Aset and j in Bset) or (j in Aset and i in Bset):
                Mmat[k, p_idx] = 1.0

    return Mmat, Svec, pairs

# 3. Reconstrucción sparse de la EAM

def compute_J_sparse(psi, N, lambda_l1=0.1):
    Mmat, Svec, pairs = build_linear_system(psi, N)

    def cost(J_vec):
        res = Mmat @ J_vec - Svec
        return np.dot(res, res) + lambda_l1 * np.sum(np.abs(J_vec))

    J_ls, *_ = np.linalg.lstsq(Mmat, Svec, rcond=None)
    J0 = np.maximum(J_ls, 0)

    bounds = [(0, None)] * len(pairs)
    result = minimize(cost, J0, bounds=bounds, method="L-BFGS-B")
    J_vec = result.x

    J = np.zeros((N, N))
    for val, (i, j) in zip(J_vec, pairs):
        J[i, j] = val
        J[j, i] = val

    return J

# 4. Visualización

def plot_heatmap(J, title=""):
    plt.figure(figsize=(4,4))
    plt.imshow(np.abs(J), cmap="Blues", origin="lower")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    savefig(title + ".png")
    plt.show()

def J_to_graph_relative(J, frac=0.4):
    Jabs = np.abs(J)
    thr = frac * np.max(Jabs)
    N = J.shape[0]

    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in range(i+1, N):
            if Jabs[i,j] > thr:
                G.add_edge(i, j, weight=Jabs[i,j])

    return G

def plot_graph(G, title=""):
    plt.figure(figsize=(5,5))
    pos = nx.spring_layout(G, seed=0, weight="weight")
    nx.draw(G, pos, with_labels=True, node_color="lightblue", edge_color="blue")
    plt.title(title)
    plt.tight_layout()
    savefig(title + ".png")
    plt.show()

# 5. Distancias y MDS

def J_to_distances_inverse(J):
    eps = 1e-12
    D = 1 / (np.abs(J) + eps)
    np.fill_diagonal(D, 0)
    return D

def J_to_distances_log(J):
    eps = 1e-12
    Jabs = np.abs(J)
    Jmax = np.max(Jabs)
    D = -np.log((Jabs + eps) / (Jmax + eps))
    np.fill_diagonal(D, 0)
    return D

def embed_MDS(D, title=""):
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0)
    X = mds.fit_transform(D)

    plt.figure(figsize=(5,5))
    plt.scatter(X[:,0], X[:,1], c="blue")
    for i in range(len(X)):
        plt.text(X[i,0], X[i,1], str(i))
    plt.title(title)
    plt.tight_layout()
    savefig(title + ".png")
    plt.show()

    return X

def process_state(J, name):
    embed_MDS(J_to_distances_inverse(J), f"{name} - Distancia inversa")
    embed_MDS(J_to_distances_log(J), f"{name} - Distancia logaritmica")



def distance_log(J, eps=1e-12):
    Jabs = np.abs(J)
    Jmax = np.max(Jabs)
    X = (Jabs + eps) / (Jmax + eps)
    D = -np.log(X)
    np.fill_diagonal(D, 0.0)
    return D

def distance_inverse(J, eps=1e-12, d_max=1e6):
    Jabs = np.abs(J)
    D = np.zeros_like(Jabs)
    mask = Jabs > eps
    D[mask] = 1.0 / Jabs[mask]
    D[~mask] = d_max
    np.fill_diagonal(D, 0.0)
    return D

def plot_matrix(M, title):
    plt.figure(figsize=(5,4))
    plt.imshow(M, cmap="Blues", origin="lower", interpolation="nearest")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    savefig(title + ".png")
    plt.show()

# 7. Estados de referencia

bell = np.array([0, 1/np.sqrt(2), -1/np.sqrt(2), 0])

def dimer_state(N=8):
    psi = bell
    for _ in range(N//2 - 1):
        psi = np.kron(psi, bell)
    return psi / np.linalg.norm(psi)

def rainbow_state(N=8):
    assert N % 2 == 0
    dim = 2**N
    psi = np.zeros(dim, dtype=complex)

    for b in range(dim):
        bits = [(b >> k) & 1 for k in range(N)]
        amp = 1.0
        for k in range(N//2):
            i = k
            j = N-1-k
            bi, bj = bits[i], bits[j]
            if bi == 0 and bj == 1:
                amp *= 1/np.sqrt(2)
            elif bi == 1 and bj == 0:
                amp *= -1/np.sqrt(2)
            else:
                amp = 0.0
                break
        psi[b] = amp

    return psi / np.linalg.norm(psi)

psi_dimer = dimer_state(8)
psi_rainbow = rainbow_state(8)

# 8. Reconstrucción sparse de estados 1, 2, dimer, rainbow

J1_sp = compute_J_sparse(psi1, N1)
J2_sp = compute_J_sparse(psi2, N2)
J_dimer_sp = compute_J_sparse(psi_dimer, 8)
J_rainbow_sp = compute_J_sparse(psi_rainbow, 8)

plot_heatmap(J1_sp, "Estado 1 - |J_ij|")
plot_heatmap(J2_sp, "Estado 2 - |J_ij|")
plot_heatmap(J_dimer_sp, "Dimer - |J_ij|")
plot_heatmap(J_rainbow_sp, "Rainbow - |J_ij|")

plot_graph(J_to_graph_relative(J1_sp, 0.1), "Grafo - Estado 1")
plot_graph(J_to_graph_relative(J2_sp, 0.1), "Grafo - Estado 2")
plot_graph(J_to_graph_relative(J_dimer_sp, 0.1), "Grafo - Dimer")
plot_graph(J_to_graph_relative(J_rainbow_sp, 0.1), "Grafo - Rainbow")

process_state(J1_sp, "Estado 1")
process_state(J2_sp, "Estado 2")
process_state(J_dimer_sp, "Dimer")
process_state(J_rainbow_sp, "Rainbow")

# 9. Estado aleatorio

def random_pure_state(N):
    dim = 2**N
    psi = np.random.normal(size=dim) + 1j*np.random.normal(size=dim)
    psi /= np.linalg.norm(psi)
    return psi

psi_rand = random_pure_state(8)
J_rand = compute_J_sparse(psi_rand, 8)

plot_heatmap(J_rand, "Estado aleatorio - |J_ij|")


plot_graph(J_to_graph_relative(J_rand, 0.1), "Grafo - Estado aleatorio")

process_state(J_rand, "Estado aleatorio")

# 10. Matrices de Pauli y Hamiltonianos (Ising)

sx = np.array([[0,1],[1,0]], float)
sz = np.array([[1,0],[0,-1]], float)
id2 = np.eye(2)

def kronN(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out

def ising_hamiltonian(N, J=1, h=1):
    H = np.zeros((2**N, 2**N))
    for i in range(N-1):
        ops = [id2]*N
        ops[i] = sz
        ops[i+1] = sz
        H -= J * kronN(ops)
    for i in range(N):
        ops = [id2]*N
        ops[i] = sx
        H -= h * kronN(ops)
    return H

def ground_state_ising(N=8, J=1, h=1):
    H = ising_hamiltonian(N, J, h)
    eigvals, eigvecs = np.linalg.eigh(H)
    return eigvecs[:,0]

psi_ising = ground_state_ising(8)
J_ising = compute_J_sparse(psi_ising, 8)

plot_heatmap(J_ising, "Ising critico - |J_ij|")
plot_graph(J_to_graph_relative(J_ising, 0.1), "Grafo - Ising critico")
process_state(J_ising, "Ising critico")

# 11. Correladores

def two_point_corr(psi, N, i, j, op):
    ops = [id2]*N
    ops[i] = op
    ops[j] = op
    return np.vdot(psi, kronN(ops) @ psi).real

def build_corr_matrix(psi, N, op):
    C = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            C[i,j] = two_point_corr(psi, N, i, j, op)
    return C

Czz = build_corr_matrix(psi_ising, 8, sz)
plot_heatmap(np.abs(Czz), "Ising critico - correladores zz")

def compare_J_vs_corr(J, C, N):
    J_vals, C_vals = [], []
    for i in range(N):
        for j in range(i+1, N):
            J_vals.append(J[i,j])
            C_vals.append(abs(C[i,j]))

    plt.figure(figsize=(5,5))
    plt.scatter(C_vals, J_vals)
    plt.xlabel("|<σz_i σz_j>|")
    plt.ylabel("J_ij")
    plt.title("J_ij vs correlador")
    plt.tight_layout()
    savefig("J_vs_correlador.png")
    plt.show()

compare_J_vs_corr(J_ising, Czz, 8)

def compare_decay(J, C, N):
    dist, J_vals, C_vals = [], [], []
    for i in range(N):
        for j in range(i+1, N):
            dist.append(abs(i-j))
            J_vals.append(abs(J[i,j]))
            C_vals.append(abs(C[i,j]))

    plt.figure(figsize=(6,5))
    plt.scatter(dist, J_vals, label="|J_ij|")
    plt.scatter(dist, C_vals, label="|<σz_i σz_j>|")
    plt.xlabel("|i-j|")
    plt.ylabel("Magnitud")
    plt.title("Decaimiento con la distancia")
    plt.legend()
    plt.tight_layout()
    savefig("Decaimiento_distancia.png")
    plt.show()

compare_decay(J_ising, Czz, 8)

# 12. Ising PBC

def ising_hamiltonian_PBC(N, J=1, h=1):
    H = np.zeros((2**N, 2**N))
    for i in range(N):
        ops = [id2]*N
        ops[i] = sz
        ops[(i+1)%N] = sz
        H -= J * kronN(ops)
    for i in range(N):
        ops = [id2]*N
        ops[i] = sx
        H -= h * kronN(ops)
    return H

def ground_state_ising_PBC(N=8, J=1, h=1):
    H = ising_hamiltonian_PBC(N, J, h)
    eigvals, eigvecs = np.linalg.eigh(H)
    return eigvecs[:,0]

psi_ising_pbc = ground_state_ising_PBC(8)
J_ising_pbc = compute_J_sparse(psi_ising_pbc, 8)

plot_heatmap(J_ising_pbc, "Ising critico PBC - |J_ij|")
plot_graph(J_to_graph_relative(J_ising_pbc, 0.1), "Grafo - Ising critico PBC")
process_state(J_ising_pbc, "Ising critico PBC")


# In[ ]:




