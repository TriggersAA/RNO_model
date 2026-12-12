## RNO dataset -generation

import numpy as np
import pandas

#constants from the Ivaylo N. Vladimirov, Stefanie Reese and Gunther Eggeler paper

temp = 1020
m = 7.15
k_oct = 545.0
k_cub = 665.0

r0 = 29.0
q = 10.0

b_oct = 400.0
b_cub = 500.0

# SIMULATION PARAMETERS

total_time =200 * 3600
num_steps = 200
num_samples = 2000

min_stress = 160
max_stress = 240.0
time = np.linspace(0, total_time, num_steps+1)
rng = np.random.default_rng()
# 18 slip system for plane normal and slips directions

oct_planes = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])
cub_planes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
possible_directions = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1],
                                [0, 1, 1], [0, 1, -1]])

#valid slip systems for octahedral and cubic slip planes
slip_normals = []
slip_directions = []
slip_systems = []
P = []
for i, plane in [("oct", oct_planes), ("cub", cub_planes)]:
    for p in plane:
        for d in possible_directions:
            if np.dot(p, d) == 0:
                #normalize vectors
                p = p / np.linalg.norm(p)
                d = d / np.linalg.norm(d)
                schmid = 0.5*(np.outer(p, d) + np.outer(d, p))
                slip_normals.append(p)
                slip_directions.append(d)
                slip_systems.append((i, p, d))
                P.append(schmid)
#values to numpy arrays
slip_normals = np.array(slip_normals)
slip_directions = np.array(slip_directions) 
slip_systems = np.array(slip_systems, dtype=object)
P = np.array(P)

#Assign material to each slip system
k = np.where(slip_systems[:, 0] == "oct", k_oct, k_cub)
b = np.where(slip_systems[:, 0] == "oct", b_oct, b_cub)
#interaction matrix for slip systems
interaction_matrix = np.eye(len(P))

#load generation in stress space
def uniaxial_stress(stress_val, direction):
    direction = np.array(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    stress = np.zeros((len(stress_val),3, 3))
    for i in range(len(stress_val)):
        stress[i] = stress_val[i] * np.outer(direction, direction)
    return stress

def const_loading():
    # between min_stress and max_stress, random direction
    stress_val = np.full(time.shape, rng.uniform(min_stress, max_stress))
    stress = uniaxial_stress(stress_val, random_direction())
    return stress

def step_loading():
    # between min_stress and max_stress, 5 steps, stage_duration = total_time / num_stages
    num_stages = 5
    stage_duration = total_time / num_stages
    stages = np.minimum((time / stage_duration).astype(int), num_stages - 1)
    stress_val = rng.uniform(min_stress, max_stress, size=num_stages)[stages]
    stress = uniaxial_stress(stress_val, random_direction())
    return stress

def unloading_reloading():
    # five triangular cycles between zero and a peak from min_stress to max_stress
    period = total_time / 5
    cycle_time = time % period
    peak = rng.uniform(min_stress, max_stress)
    stress_val = peak * (1 - np.abs(2 * cycle_time / period - 1))
    stress = uniaxial_stress(stress_val, random_direction())
    return stress

def cyclic_loading():
    # five sinusoidal cycles, keeping stress between min_stress and max_stress
    amplitude = rng.uniform(10, 40)
    mean_stress = rng.uniform(min_stress + amplitude, max_stress - amplitude)
    stress_val = mean_stress + amplitude * np.sin(2 * np.pi * 5 * time / total_time)
    stress = uniaxial_stress(stress_val, random_direction())
    return stress

def random_direction():
    direction = rng.normal(size=3)
    return direction / np.linalg.norm(direction)

# constitutive model
def constitutive_model(stress, nu):
    """Take a (3, 3) stress and 18 accumulated slips; return creep_rate, nu_dot."""
    nu = np.asarray(nu, dtype=float)
    tau = np.zeros(len(P))
    for i in range(len(P)):
        tau[i] = np.sum(stress * P[i])

    # Saturating hardening from accumulated slip on each system.
    hardening = q * (1 - np.exp(-b * nu))
    r = r0 + interaction_matrix @ hardening
    F = (np.abs(tau) - r) / k

    nu_dot = np.maximum(F, 0)**m
    gamma_dot = np.sign(tau) * nu_dot

    creep_rate = np.zeros((3, 3))
    for alpha in range(len(P)):
        creep_rate += gamma_dot[alpha] * P[alpha]
   
    return creep_rate, nu_dot

# numerical integration using forward Euler method

def simulate_creep(stress, time,loading_type,n_substeps=4):

    N = len(time)
    creep_strain = np.zeros((N, 3, 3))
    nu_hist = np.zeros((N, len(P)))
    creep_rate_hist = np.zeros((N, 3, 3))

    nu = np.zeros(len(P))
    epsilon = np.zeros((3, 3))

    for i in range(N - 1):
        S0 = stress[i]
        S1 = stress[i + 1]
        #preserve discontinuity in step loding
        if loading_type in ["step", "unloading_reloading"]:
            S1 = S0
        dt = time[i + 1] - time[i]
        h = dt / n_substeps
        #instantaneous stress for substeps
        creep_rate_hist[i], _ = constitutive_model(S0, nu)

        for j in range(n_substeps):
            S = S0 + (j / n_substeps) * (S1 - S0)
            creep_rate, nu_dot = constitutive_model(S, nu)
            epsilon += h * creep_rate
            nu += h * nu_dot

        creep_strain[i + 1] = epsilon
        nu_hist[i + 1] = nu

    if N > 0:
        creep_rate_hist[-1], _ = constitutive_model(stress[-1], nu)

    return creep_strain, nu_hist, creep_rate_hist

#Dataset generation

loading_functions = {
    "Constant": const_loading,
    "Step": step_loading,
    "Unloading": unloading_reloading,
    "Cyclic": cyclic_loading,
    "axial": uniaxial_stress,
}

sample_counts = {
    "Constant": num_samples // 5,
    "Step": num_samples // 5,
    "Unloading": num_samples // 5,
    "Cyclic": num_samples // 5,
    "axial": num_samples // 5
}

def tensor_to_voigt(tensor):
    """Convert a 3x3 tensor to Voigt notation (6 components)."""
    return np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                     tensor[1, 2], tensor[0, 2], tensor[0, 1]])


#run all simulalation and export a text file with the dataset
def generate_dataset(filename="dataset.txt"):
    components = ["xx", "yy", "zz", "yz", "xz", "xy"]
    columns = ["sample_id", "loading_type", "time"]
    for name in ["stress", "creep_strain", "creep_rate"]:
        columns.extend(f"{name}_{component}" for component in components)
    columns.extend(f"nu_{i + 1}" for i in range(len(P)))

    sample_id = 0
    with open(filename, "w", encoding="utf-8", newline="") as file:
        for loading_type, count in sample_counts.items():
            for _ in range(count):
                if loading_type == "axial":
                    stress_val = np.linspace(0, rng.uniform(min_stress, max_stress), len(time))
                    stress = uniaxial_stress(stress_val, random_direction())
                else:
                    stress = loading_functions[loading_type]()

                model_type = {"Step": "step", "Unloading": "unloading_reloading"}.get(
                    loading_type, loading_type.lower()
                )
                strain, nu, rate = simulate_creep(stress, time, model_type)
                rows = []
                for i, t in enumerate(time):
                    rows.append([
                        sample_id, loading_type, t,
                        *tensor_to_voigt(stress[i]),
                        *tensor_to_voigt(strain[i]),
                        *tensor_to_voigt(rate[i]),
                        *nu[i],
                    ])
                pandas.DataFrame(rows, columns=columns).to_csv(
                    file, sep="\t", index=False, header=(sample_id == 0),
                    float_format="%.10e"
                )
                sample_id += 1
                if sample_id % 50 == 0:
                    print(f"Generated {sample_id}/{sum(sample_counts.values())} samples", flush=True)
    print(f"Saved {sample_id} samples to {filename}", flush=True)


if __name__ == "__main__":
    generate_dataset()
