import numpy as np
import argparse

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

    print("max feature magnitude:", np.max(np.abs(X)))
    theta = np.zeros(X.shape[1]+1)
    X = np.hstack((X, np.ones((len(X), 1))))
    return theta, X, y



def main(args):
    train_theta, train_X, train_Y = unpack(args.train_input)
    test_theta, test_X, test_Y = unpack(args.test_input)

    train(train_theta, train_X, train_Y, args.num_epoch, args.learning_rate)

    trainOut = predict(train_theta, train_X)
    testOut = predict(train_theta, test_X)

    np.savetxt(args.train_out, trainOut, delimiter='\n', fmt='%d')
    np.savetxt(args.test_out, testOut, delimiter='\n', fmt='%d')
    
    with open(args.metrics_out, 'w') as file:
        file.write("error(train): "+str(compute_error(trainOut, train_Y))+"\n")
        file.write("error(test): "+str(compute_error(testOut, test_Y))+"\n")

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
    for e in range(num_epoch):
        for i in range(len(X)):
            y_i = y[i]
            x_i = X[i]
            prediction = sigmoid(np.dot(x_i, theta))
            gradient = x_i*(prediction-y_i)
            theta -= learning_rate * gradient

        
    return


def predict(
    theta : np.ndarray, # shape (?,)
    X : np.ndarray      # shape (?, ?)
) -> np.ndarray:
    
    # TODO: Implement `predict` using vectorization
    prob = sigmoid(np.dot(X, theta))
    res = (prob >= 0.5).astype(int)
    return res


def compute_error(
    y_pred : np.ndarray, 
    y : np.ndarray
) -> float:
    # TODO: Implement `compute_error` using vectorization
    return np.mean(np.abs(y-y_pred))


if __name__ == '__main__':
    # This takes care of command line argument parsing for you!
    # To access a specific argument, simply access args.<argument name>.
    # For example, to get the learning rate, you can use `args.learning_rate`.
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str, help='path to formatted training data')
    parser.add_argument("validation_input", type=str, help='path to formatted validation data')
    parser.add_argument("test_input", type=str, help='path to formatted test data')
    parser.add_argument("train_out", type=str, help='file to write train predictions to')
    parser.add_argument("test_out", type=str, help='file to write test predictions to')
    parser.add_argument("metrics_out", type=str, help='file to write metrics to')
    parser.add_argument("num_epoch", type=int, 
                        help='number of epochs of stochastic gradient descent to run')
    parser.add_argument("learning_rate", type=float,
                        help='learning rate for stochastic gradient descent')
    args = parser.parse_args()
    main(args)