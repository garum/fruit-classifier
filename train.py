from fruit_dataset import get_dataloader
import matplotlib.pyplot as plt
import torchvision
import torch
import torch
import torch.nn as nn
import torch.optim as optim
import config
def train_model(model, train_loader, num_epochs=10, learning_rate = 0.001):
    #1 select device
    device = config.DEVICE
    model = model.to(device)

    # Define loss funciton 
    criterion = nn.CrossEntropyLoss()

    # Define optimizer 
    optimizer = optim.Adam(model.parameters(),lr = learning_rate)

    # Trainnig loop
    for  epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images,labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs,labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()* images.size(0)

            _,predicted = torch.max(outputs,1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        epoch_loss = running_loss / total
        epoch_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/ {num_epochs}]"
            f"Loss: {epoch_loss}"
            f"Accuracy: {epoch_accuracy}"
        )
    return model

if __name__ == "__main__":
    train_loader,test_loader = get_dataloader()
    images, labels = next(iter(train_loader))

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Labels:", labels)


    # Reverse normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images = images * std + mean

    # Create a grid of images
    grid = torchvision.utils.make_grid(images, nrow=4)

    # Convert tensor to NumPy
    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0))

    plt.axis("off")
    plt.savefig("training_images.png", bbox_inches="tight")
    plt.close()