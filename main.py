from train import train_model
from model import SimpleCNN
from fruit_dataset import get_dataloader
import config
import torch 

def main():
    model = SimpleCNN(num_classes = config.NUM_CLASSES)

    train_dataloader, test_dataloader = get_dataloader()
    model = train_model(model=model, 
                        train_loader=train_dataloader,
                        num_epochs= config.NUM_EPOCHS,
                        learning_rate= config.LEARNING_RATE)
    
    torch.save(model.state_dict(), "fruit_classifier.pth")


if __name__ == "__main__":
    main()