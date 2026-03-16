import numpy as np
import argparse
import matplotlib.pyplot as plt


def unpack(file):
    """
    Return:
    theta- np.ndarray
    X- np.ndarray
    Y- np.ndarray
    """
    Y=[]
    X=[]
    matrix = np.loadtxt(file, delimiter='\t')
    X = matrix[:,1:]
    y = matrix[:,0]

    X = np.hstack((X, np.ones((len(X), 1))))
    return X, y



def main(args):
    train_X, train_Y = unpack(args.train_input)
    valid_X, valid_Y = unpack(args.validation_input)

    theta1 = np.zeros(train_X.shape[1])
    theta2 = np.zeros(train_X.shape[1])
    theta3 = np.zeros(train_X.shape[1])
    theta_val = np.zeros(train_X.shape[1])

    ll_1 = train(theta1, train_X, train_Y, 1000, 10**(-1))
    ll_2 = train(theta2, train_X, train_Y, 1000, 10**(-2))
    ll_3 = train(theta3, train_X, train_Y, 1000, 10**(-3))
    ll_val = train(theta_val, valid_X, valid_Y, 1000, 10**(-1))

    # 2. Plot the data
    plt.plot(range(1000), ll_1, label="learn_rate:10^(-1)")
    plt.plot(range(1000), ll_2, label="learn_rate:10^(-2)")
    plt.plot(range(1000), ll_3, label="learn_rate:10^(-3)")
    # plt.plot(range(1000), ll_1, label="validation")
    # plt.plot(range(1000), ll_val, label="training")
    # 3. Customize the plot
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('average negative log-likelihood')
    plt.title('average negative log-likelihood over 1000 epochs')
    plt.grid(True)

    # 4. Display the plot
    plt.show()

    return

def sigmoid(x : np.ndarray):
    """
    Implementation of the sigmoid function.

    Parameters:
        x (np.ndarray): Input np.ndarray.

    Returns:
        An np.ndarray after applying the sigmoid function element-wise to the
        input.
    """
    e = np.exp(x)
    
    return e / (1 + e)

def train(
    theta : np.ndarray, # shape (?,)
    X : np.ndarray,     # shape (?, ?)
    y : np.ndarray,     # shape (?,)
    num_epoch : int, 
    learning_rate : float
) -> None:
    # TODO: Implement `train` using vectorization
    # converged: J(theta_i)-J(theta_star) < num_epoch
    out_ll = []
    for e in range(num_epoch):
        log_likelihood = y*sigmoid(X@theta)+(1-y)*np.log(1-sigmoid(X@theta))
        average_log_likelihood = np.mean((-1)*log_likelihood)
        out_ll.append(average_log_likelihood)
        for i in range(len(X)):
            y_i = y[i]
            x_i = X[i]
            prediction = sigmoid(np.dot(x_i, theta))
            gradient = x_i*(prediction-y_i)
            theta -= learning_rate * gradient

        
    return out_ll

if __name__ == '__main__':
    # This takes care of command line argument parsing for you!
    # To access a specific argument, simply access args.<argument name>.
    # For example, to get the learning rate, you can use `args.learning_rate`.
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str, help='path to formatted training data')
    parser.add_argument("validation_input", type=str, help='path to formatted validation data')
    args = parser.parse_args()
    main(args)