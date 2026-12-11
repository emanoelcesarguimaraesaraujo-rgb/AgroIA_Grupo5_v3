"""CNN PyTorch equivalente à CNN Keras: três blocos conv/pooling, dropout e cabeça densa."""
def construir_cnn_torch(num_classes):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Dropout(.25),
        nn.Linear(128,64),nn.ReLU(),nn.Dropout(.30),nn.Linear(64,num_classes))
