# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    history = []

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_samples = len(X_train)
    n_batches = (n_samples + batch_size - 1) // batch_size

    for epoch in range(epochs):
        epoch_loss = 0

        # Shuffle training data
        indices = torch.randperm(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        # Training
        model.train()

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_samples)

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            optimizer.zero_grad()

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * X_batch.shape[0]

        avg_loss = epoch_loss / n_samples

        # Validation
        model.eval()

        with torch.no_grad():
            val_outputs = model(X_val)
            val_preds = val_outputs.argmax(dim=1)

            val_accuracy = (val_preds == y_val).float().mean().item()
            val_loss = criterion(val_outputs, y_val).item()

        # Save epoch metrics
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy
        })

    return history