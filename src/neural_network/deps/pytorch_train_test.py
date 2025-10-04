"""Pytorch prepare train and test functions"""

import torch


# pylint: disable=R0913, R0917, R0914, C0209
def train(train_loader, val_loader, optimizer, loss_function, model, device):
    """
    :param train_loader: train data loader
    :param val_loader: val data loader
    :param optimizer: model optimizer
    :param loss_function: selected loss function
    :param model: model to train
    :param device: device to train on
    """
    model = model.to(device)  # przenieśmy nasz model na GPU
    correct = 0
    total = 0

    for epoch in range(10):  # przejdźmy po naszym zbiorze uczącym kilka razy
        running_loss = 0.0
        for i, data in enumerate(train_loader):
            # wczytajmy wsad (batch) wejściowy: dane i etykiety
            inputs, labels = data

            # przenieśmy nasze dane na GPU
            inputs = inputs.to(device)
            labels = labels.to(device)

            # wyzerujmy gradienty parametrów
            optimizer.zero_grad()

            # propagacja w przód, w tył i optymalizacja
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            # drukowanie statystyk
            running_loss += loss.item()
            if i % 10 == 9:  # drukujmy co dziesiąty batch
                print("[%d, %5d] loss: %.3f" % (epoch + 1, i + 1, running_loss / 10))
                running_loss = 0.0

        loss_sum = 0
        with torch.no_grad():
            for data in val_loader:
                images, labels = data
                images = images.to(device)
                labels = labels.to(device)

                # wyznaczamy wyjście modelu
                outputs = model(images)
                loss = loss_function(outputs, labels)
                loss_sum += loss
                # klasę której sieć przypisuje największą wartość uznajemy za wybraną
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

    print("Accuracy of the network on the val images: %d %%" % (100 * correct / total))


def test(test_loader, device, model):
    """
    :param test_loader: test data loader
    :param device: device to train on
    :param model: model to train
    """
    correct = 0
    total = 0

    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)

            # wyznaczamy wyjście modelu
            outputs = model(images)
            # klasę której sieć przypisuje największą wartość uznajemy za wybraną
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print("Accuracy of the network on the test images: %d %%" % (100 * correct / total))
