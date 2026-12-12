import random
import torch
from RNO import model, device, train_dataset, creep_scale, rate_scale

test_dataset = train_dataset
if __name__ == "__main__":
    weights = torch.load("rno_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    sample_index = random.randrange(len(test_dataset))
    stress, creep, rate, time, held = test_dataset[sample_index]
    stress = stress.unsqueeze(0).to(device)
    time = time.unsqueeze(0).to(device)
    held = held.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_creep, pred_rate = model(stress, time, held)

    sample_id = test_dataset.indices[sample_index]
    print(f"Test sample: {sample_id}")

    # Compare the final time point in physical units.
    print("Components: xx, yy, yz, xz, xy")
    print("Actual final creep:   ", creep[-1].numpy() * creep_scale)
    print("Predicted final creep:", pred_creep[0, -1].cpu().numpy() * creep_scale)
    print("Actual final rate:    ", rate[-1].numpy() * rate_scale)
    print("Predicted final rate: ", pred_rate[0, -1].cpu().numpy() * rate_scale)
