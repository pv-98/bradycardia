import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# Import your dataset utilities
from dataloader import   ECGInfantDataset    # adjust filename
from model import MiniMambaECG                    # adjust filename

import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix


# ================================
# Training Function
# ================================
def train_model(model, train_loader, val_loader, device,
                epochs=30, lr=1e-4, save_path="best_model.pt"):

    # Handle class imbalance
    y_train_all = torch.cat([y for _, y in train_loader.dataset], dim=0)
    pos_ratio = y_train_all.mean().item()

    pos_weight = torch.tensor([(1 - pos_ratio) / (pos_ratio + 1e-8)]).to(device)

    print(f"Positive class ratio: {pos_ratio:.4f}")
    print(f"Using pos_weight: {pos_weight.item():.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")

    model.to(device)

    for epoch in range(epochs):

        # ======== TRAIN ========
        model.train()
        train_loss = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            print(f"Logits shape: {logits.shape}, Labels shape: {y.shape}")
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ======== VALIDATION ========
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item()

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()

                correct += (preds == y).sum().item()
                total += y.size(0)

                all_preds.extend(preds.cpu().numpy().flatten())
                all_labels.extend(y.cpu().numpy().flatten())

        val_loss /= len(val_loader)
        val_acc = correct / total

        scheduler.step()

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val   Loss: {val_loss:.4f}")
        print(f"Val   Acc : {val_acc:.4f}")
        print("-" * 50)


        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, digits=4))

        print("Confusion Matrix:")
        print(confusion_matrix(all_labels, all_preds))
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print("Saved best model.")

    print("Training complete.")


if __name__ == "__main__":
    
    root_dir = "preterm-infant-cardio-respiratory-signals-database-1.0.0"

    # Infant-wise split (IMPORTANT for medical data)
    train_ids = [1,2,3,5,6,8,9,10]
    val_ids   = [4,7]



    train_dataset = ECGInfantDataset(root_dir, train_ids,max_minutes=1000)
    val_dataset   = ECGInfantDataset(root_dir, val_ids,max_minutes=1000)



    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=16)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MiniMambaECG(d_model=32, n_layers=2)

    train_model(model, train_loader, val_loader, device,
                epochs=10, lr=1e-4)
    
    # Load best model
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()

    # Take one batch from validation set
    x_sample, y_sample = next(iter(val_loader))
    x_sample = x_sample.to(device)

    # Forward with dt extraction
    with torch.no_grad():
        logits, dt_list = model(x_sample, return_dt=True)

    print("Number of layers:", len(dt_list))
    print("dt shape from first layer:", dt_list[0].shape)

    # Choose first sample in batch
    sample_idx = 0
    layer_idx = 0
    channel_idx = 0

    dt_values = dt_list[layer_idx][sample_idx, :, channel_idx].detach().cpu()

    plt.figure(figsize=(12,4))
    plt.plot(dt_values)
    plt.title("dt over time")
    plt.xlabel("Time step")
    plt.ylabel("dt")
    plt.savefig("dt_plot.png")
    plt.close()

    block = model.layers[layer_idx]
    A = (-torch.exp(block.A_log)).detach().cpu()

    A_first = A[channel_idx, 0].abs()

    tau = 1 / (A_first * dt_values + 1e-8)

    plt.figure(figsize=(12,4))
    plt.plot(tau)
    plt.title("Effective Memory Time Constant")
    plt.xlabel("Time step")
    plt.ylabel("Tau")
    plt.savefig("tau_plot.png")
    plt.close()
