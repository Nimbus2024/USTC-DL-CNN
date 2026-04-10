import torch
import matplotlib.pyplot as plt  # 绘图必备

import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import seaborn as sns

from datetime import datetime
import os

def test(model, test_loader, criterion, device):
    model.eval()
    test_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = test_loss / len(test_loader)
    return avg_loss, all_labels, all_preds

def plot_confusion_matrix(y_true, y_pred, num_classes=10):
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs("confusion_matrix", exist_ok=True)
    save_path = f"./confusion_matrix/{timestamp}.png"

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f" 混淆矩阵已保存：{save_path}")
    