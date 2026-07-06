import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import random
import numpy as np
from ewkd import EntropyWeightedDistiller


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_set = torchvision.datasets.MNIST(
    root='./data', train=True, download=False, transform=transform
)
test_set = torchvision.datasets.MNIST(
    root='./data', train=False, download=False, transform=transform
)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)


class TeacherModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class StudentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*7*7, 32), nn.ReLU(),
            nn.Linear(32, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

def train_teacher(model, loader, epochs=3):
    model.to(DEVICE)
    model.train()
    opt = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        total_loss = 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        acc = evaluate(model, loader)
        print(f"Teacher Epoch {ep+1}: Loss = {avg_loss:.4f}, Acc = {acc:.4f}")


print("Training teacher...")
teacher = TeacherModel()
train_teacher(teacher, train_loader, epochs=3)

print("\nDistillation with EW-KD...")
student = StudentModel()
distiller = EntropyWeightedDistiller(
    alpha=0.5,
    studentLayers=[0, 1],
    teacherLayers=[0, 1]
)

optimizer = optim.Adam(student.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Test Acc':<12}")
print("-" * 50)

history = []
for epoch in range(10):
    metrics = distiller.train_step(
        student=student,
        teacher=teacher,
        dataloader=train_loader,
        optimizer=optimizer,
        objective=criterion,
        distillObjective=None
    )
    train_acc = metrics['Train/Accuracy']
    train_loss = metrics['Train/Loss']
    test_acc = evaluate(student, test_loader)
    history.append({'epoch': epoch+1, 'train_loss': train_loss, 'train_acc': train_acc, 'test_acc': test_acc})
    print(f"{epoch+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {test_acc:<12.4f}")

final_acc = history[-1]['test_acc'] if history else 0
print(f"\nFinal Test Accuracy: {final_acc*100:.2f}%")