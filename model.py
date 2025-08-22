import pandas as pd
import numpy as np
#load and process the data
data = pd.read_csv('boston-housing-dataset.csv')
data['RM'] = data['RM'].fillna(data['RM'].mean())
data['LSTAT'] = data['LSTAT'].fillna(data['RM'].mean())

x = data[['RM', 'LSTAT']].values
y = data['MEDV'].values
x = x/225.0 #normalize features

#loss descent function
def compute_loss(weight,bias,features,actual_values):
    predictions = features.dot(weight) + bias
    loss = np.mean((predictions - actual_values) ** 2)
    return loss
print("Loss:", compute_loss(np.zeros(x.shape[1]), 0, x, y))

#average loss
average_loss = np.mean(compute_loss(np.zeros(x.shape[1]), 0, x, y))
print("Average Loss:", average_loss)

#gradient descent function
def gradient_descent(features, actual_values, weight, bias, learning_rate=0.01, epochs=1000):
    n = len(actual_values)
    for _ in range(epochs):
        predictions = features.dot(weight) + bias
        error = predictions - actual_values
        
        #calculate gradients
        weight_gradient = (2/n) * features.T.dot(error)
        bias_gradient = (2/n) * np.sum(error)
        
        #update weights and bias
        weight -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient
        
    return weight, bias

def compute_mse(weight,bias,x,y):
    prediction= x @ weight + bias
    return np.mean((prediction - y) ** 2)
print("MSE before training:", compute_mse(np.zeros(x.shape[1]), 0, x, y))

#implement manual gradient descent with:
#1 learning rate 0.01
weight, bias = gradient_descent(x, y, np.zeros(x.shape[1]), 0, learning_rate=0.01, epochs=1000)
print("MSE after training:", compute_mse(weight, bias, x, y))
#2 batch size:full batch
weight, bias = gradient_descent(x, y, np.zeros(x.shape[1]), 0, learning_rate=0.01, epochs=1000)
print("full size: ", weight)
#3 epochs:500
weight, bias = gradient_descent(x, y, np.zeros(x.shape[1]), 0, learning_rate=0.01, epochs=500)
print("epochs 500 : ", compute_mse(weight, bias, x, y))

#plot the loss curve
import matplotlib.pyplot as plt
random_loss_values = [100, 50, 25, 12.5]
def plot_loss_curve(loss_values):
    plt.plot(loss_values)
    plt.title("Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("MSE")
    plt.show()
plot_loss_curve(random_loss_values)
print("Loss curve plotted:", plot_loss_curve(random_loss_values))