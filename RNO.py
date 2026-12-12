import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import train_test_split

import copy

random_seed = 42

#dataset import


#splits
train_split = 0.7
val_split = 0.15
test_split = 0.15

#Architecture parameters
stress_comp = 5
creep_comp = 5

n_internal_vars = 8
hiddenLayers = 3
hidden_size = 64
#train parameters

learning_rate = 0.001
batch_size = 128
epochs = 2000

#loss weights
strain_loss_weight = 1.0 
rate_loss_weight = 1.0

#try cuda
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
print(f"Using device: {device}")

###### Read dataset

dataset = pd.read_csv("dataset.txt", sep="\t")
sample_lengths = dataset.groupby("sample_id", sort=False).size()
sequence_length = int(sample_lengths.iloc[0])

stress = dataset.filter(like="stress_").to_numpy(dtype="float32")
creep = dataset.filter(like="creep_strain_").to_numpy(dtype="float32")
rate = dataset.filter(like="creep_rate_").to_numpy(dtype="float32")
time = dataset["time"].to_numpy(dtype="float32")

stress = stress.reshape(-1, sequence_length, stress.shape[1])
creep = creep.reshape(-1, sequence_length, creep.shape[1])
rate = rate.reshape(-1, sequence_length, rate.shape[1])
time = time.reshape(-1, sequence_length)
"""
# Visualize one sample; change this index to view another.
sample = 152
components = ["xx", "yy", "zz", "yz", "xz", "xy"]
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for i, component in enumerate(components):
    axes[0].plot(time[sample], stress[sample, :, i], label=component)
    axes[1].plot(time[sample], creep[sample, :, i], label=component)

loading_type = dataset["loading_type"].iloc[sample * sequence_length]
axes[0].set_title(f"Sample {sample}: {loading_type}")
axes[0].set_ylabel("Stress (MPa)")
axes[0].legend(ncol=3)
axes[1].set_ylabel("Creep strain")
axes[1].set_xlabel("Time (s)")
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("sample_plot.png", dpi=150)
plt.show()

"""
#remove the hydrostatic component from the stress and strain tensors
stress_mean = stress[:, :, :3].mean(axis=2, keepdims=True)
stress[:, :, :3] -= stress_mean

#stress consitency, a33 = -a11-a12
indepedent_components = [0, 1, 3, 4, 5]
stress_5 = stress[:, :, indepedent_components]
creep_5 = creep[:, :, indepedent_components]
rate_5 = rate[:, :, indepedent_components]

#split the dataset into training, validation, and test sets
loading_types = dataset["loading_type"].to_numpy()[::sequence_length]
indices = np.arange(len(stress_5))
# Keep complete histories and balance loading types across the splits.
train_idx, remaining_idx = train_test_split(indices, test_size=val_split + test_split,stratify=loading_types, random_state=random_seed)
val_idx, test_idx = train_test_split(remaining_idx, test_size=test_split / (val_split + test_split),stratify=loading_types[remaining_idx], random_state=random_seed)

splits = [train_idx, val_idx, test_idx]
stress_train, stress_val, stress_test = [stress_5[i] for i in splits]
creep_train, creep_val, creep_test = [creep_5[i] for i in splits]
rate_train, rate_val, rate_test = [rate_5[i] for i in splits]
time_train, time_val, time_test = [time[i] for i in splits]

print(f"Samples: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")
#normalize the stress and creep data using the training set statistics
stress_scale=np.max(stress_5[train_idx])
creep_scale=np.max(creep_5[train_idx])
rate_scale=np.max(rate_5[train_idx])
time_scale=np.max(time[train_idx])

stress_norm = stress_5 / stress_scale
creep_norm = creep_5 / creep_scale
rate_norm = rate_5 / rate_scale
time_norm = time / time_scale
#scale
rate_to_strain_scale = time_scale * rate_scale / creep_scale
#data to pytorch tensors
stress_tensor = torch.from_numpy(stress_norm)
creep_tensor = torch.from_numpy(creep_norm)
rate_tensor = torch.from_numpy(rate_norm)
time_tensor = torch.from_numpy(time_norm)
# Match the stress-holding rule used in Dataset.py.
held_tensor = torch.from_numpy(np.isin(loading_types, ["Step", "Unloading"]))

# Each item contains one complete loading history.
history_dataset = TensorDataset(stress_tensor, creep_tensor, rate_tensor, time_tensor, held_tensor)
train_dataset = Subset(history_dataset, train_idx.tolist())
val_dataset = Subset(history_dataset, val_idx.tolist())
test_dataset = Subset(history_dataset, test_idx.tolist())

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True,
    generator=torch.Generator().manual_seed(random_seed)
)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#construct a neural operator model
def build_model(input_size, output_size):
    layers = []
    for _ in range(hiddenLayers):
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.Tanh())
        input_size = hidden_size

    layers.append(nn.Linear(hidden_size, output_size))

    return nn.Sequential(*layers)

class NeuralOperator(nn.Module):
    def __init__(self):
        super().__init__()
        input_size = (stress_comp +n_internal_vars)  # stress components + internal variables
        #internal variable evolution network
        self.G = build_model(input_size, n_internal_vars)
        self.F = build_model(input_size, creep_comp)  # creep strain and rate network

    def forward(self, stress,time,held):
        B,N = stress.shape[0], stress.shape[1]
        # Initialize internal variables to zero for the first time step
        xi = stress.new_zeros(B, n_internal_vars)
        epsilon = stress.new_zeros(B, creep_comp)
        creep_strain_hist = [epsilon]
        rate_hist = []

        for i in range(N-1):
            dt = (time[:, i + 1] - time[:, i]).unsqueeze(1)
            S0 = stress[:, i, :]
            S1 = stress[:, i + 1, :]
            #preserve discontinuity in step loding
            S_mid = torch.where(held.unsqueeze(1), S0, 0.5 * (S1+ S0))

            x = torch.cat([S0, xi], dim=1)

            #create rates
            rate_n = self.F(x)
            xi_dot = self.G(x)
            rate_hist.append(rate_n)
            xi_mid = xi + 0.5 * dt * xi_dot
            x_mid = torch.cat([S_mid, xi_mid], dim=1)
            rate_mid = self.F(x_mid)
            xi_dot_mid = self.G(x_mid)
            xi = xi + dt * xi_dot_mid
            epsilon = epsilon + dt * rate_mid*rate_to_strain_scale

            creep_strain_hist.append(epsilon)

        x_final = torch.cat([stress[:, -1, :], xi], dim=1)
        rate_hist.append(self.F(x_final))

        #Assemble complete predicted trajectories for creep strain and rate
        creep_strain_hist = torch.stack(creep_strain_hist, dim=1)
        rate_hist = torch.stack(rate_hist, dim=1)

        return creep_strain_hist, rate_hist

model = NeuralOperator().to(device)

def loss_mse(predicted, target):
    error = predicted - target
    e11 = error[:, :, 0]
    e22 = error[:, :, 1]
    e33 = -e11 - e22  # Enforce stress consistency
    shear_error = error[:, :, 2:]
    mse = (e11 ** 2 + e22 ** 2 + e33 ** 2 + shear_error.pow(2).sum(dim=2)).mean()
    return mse

def loss_function(predicted_strain, target_strain, predicted_rate, target_rate):
    strain_loss = loss_mse(predicted_strain, target_strain)
    rate_loss = loss_mse(predicted_rate, target_rate)
    total_loss = strain_loss_weight * strain_loss + rate_loss_weight * rate_loss
    return total_loss



optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

def run_epoch(loader, training =True):
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for stress_batch, creep_batch, rate_batch, time, held in loader:
            stress_batch = stress_batch.to(device)
            creep_batch = creep_batch.to(device)
            rate_batch = rate_batch.to(device)
            time = time.to(device)
            held = held.to(device)

            #foward calculation
            pred_creep, pred_rate = model(stress_batch,time,held)

            #loss calc
            loss = loss_function(
                pred_creep, creep_batch, pred_rate, rate_batch
            )

            if training:
                optimizer.zero_grad()

                #backpropagation
                loss.backward()

                optimizer.step()

            B = stress_batch.shape[0]
            total_loss += loss.item()*B
            total_samples += B

    return total_loss / total_samples


if __name__ == "__main__":
    print(model)
    train_losses = []
    val_losses = []

    best_val_loss = float('inf')
    best_model = None

    for epoch in range(epochs):
        train_loss = run_epoch(train_loader, training=True)

        val_loss = run_epoch(val_loader, training=False)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch + 1}/{epochs} | "
              f"Train: {train_loss:.6e} | Val: {val_loss:.6e}")

    model.load_state_dict(best_model)
    torch.save(model.state_dict(), "rno_model.pt")

    print("Training completed.")
    print("Best validation loss:", best_val_loss)

    plt.figure(figsize=(8,5))
    plt.semilogy(train_losses, label="train_loss")
    plt.semilogy(val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("RNO training convergence")

    plt.legend()
    plt.tight_layout()
    plt.savefig("training_plot.png")
