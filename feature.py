import csv
import numpy as np
import argparse

VECTOR_LEN = 300   # Length of glove vector
MAX_WORD_LEN = 64  # Max word length in dict.txt and glove_embeddings.txt

################################################################################
# We have provided you the functions for loading the tsv and txt files. Feel   #
# free to use them! No need to change them at all.                             #
################################################################################


def load_tsv_dataset(file):
    """
    Loads raw data and returns a tuple containing the reviews and their ratings.

    Parameters:
        file (str): File path to the dataset tsv file.

    Returns:
        An np.ndarray of shape N. N is the number of data points in the tsv file.
        Each element dataset[i] is a tuple (label, review), where the label is
        an integer (0 or 1) and the review is a string.
    """
    dataset = np.loadtxt(file, delimiter='\t', comments=None, encoding='utf-8',
                         dtype='l,O')
    return dataset


def load_feature_dictionary(file):
    """
    Creates a map of words to vectors using the file that has the glove
    embeddings.

    Parameters:
        file (str): File path to the glove embedding file.

    Returns:
        A dictionary indexed by words, returning the corresponding glove
        embedding np.ndarray.
    """
    glove_map = dict()
    with open(file, encoding='utf-8') as f:
        read_file = csv.reader(f, delimiter='\t')
        for row in read_file:
            word, embedding = row[0], row[1:]
            glove_map[word] = np.array(embedding, dtype=float)
    return glove_map

def main(args):
    train = load_tsv_dataset(args.train_input)
    test = load_tsv_dataset(args.test_input)
    validation = load_tsv_dataset(args.validation_input)
    dictionary = load_feature_dictionary(args.feature_dictionary_in)
    feat_extract(train, dictionary, args.train_out)
    feat_extract(test, dictionary, args.test_out)
    feat_extract(validation, dictionary, args.validation_out)
    pass

def trim(review_arr, dictionary):
    """
    Inputs:
    - Review- string
    - Dictionary- An np.ndarray of shape N. N is the number of data points in 
        the tsv file.
        Each element dataset[i] is a tuple (label, review), where the label is
        an integer (0 or 1) and the review is a string.
    """
    trimmed = []
    for word in review_arr:
        if word in dictionary:
            trimmed.append(word)
    #assert all words in trimmed are in dictionary
    for word in trimmed:
        assert word in dictionary, f"Error: '{word}' not found in dictionary"
    
    return trimmed

def GloVe(review, dictionary):
    """
    Inputs:
    - List of significant words in review
    Action:
    - average feature value of each glove embedding of all words
    Output: 
    - array of VECTOR_LEN features
    """
    gloved = [0]*VECTOR_LEN
    M = len(review)
    for i in range(VECTOR_LEN):
        sum = 0
        for word in review:
            assert word in dictionary, f"Error: '{word}' not found in dictionary"
            sum += dictionary[word][i]
        average = sum/M
        gloved[i] = float(average)
    return gloved

def feat_extract(dataset, dictionary, outfile):
    """
    Inputs:
    - Dataset- An np.ndarray of shape N. N is the number of data points in the 
        tsv file. Each element dataset[i] is a tuple (label, review), where the 
        label is an integer (0 or 1) and the review is a string.
    - Dictionary- A dictionary indexed by words, returning the corresponding 
        glove embedding np.ndarray.
    Action:
    - average feature value of each glove embedding of all words
    Output: 
    - array of VECTOR_LEN features
    """

    with open(outfile, 'w', newline='') as file:
        for review in dataset:
            review_arr = review[1].split()
            printable = str(review[0])
            gloved = GloVe(trim(review_arr, dictionary), dictionary)
            for feature in gloved:
                printable += "\t" + f"{float(feature):.6f}"
            file.write(printable + "\n")
    return True

        

if __name__ == '__main__':
    # This takes care of command line argument parsing for you!
    # To access a specific argument, simply access args.<argument name>.
    # For example, to get the train_input path, you can use `args.train_input`.
    parser = argparse.ArgumentParser()
    parser.add_argument("train_input", type=str, help='path to training input .tsv file')
    parser.add_argument("validation_input", type=str, help='path to validation input .tsv file')
    parser.add_argument("test_input", type=str, help='path to the input .tsv file')
    parser.add_argument("feature_dictionary_in", type=str, 
                        help='path to the GloVe feature dictionary .txt file')
    parser.add_argument("train_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the training data should be written')
    parser.add_argument("validation_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the validation data should be written')
    parser.add_argument("test_out", type=str, 
                        help='path to output .tsv file to which the feature extractions on the test data should be written')
    args = parser.parse_args()
    main(args)
