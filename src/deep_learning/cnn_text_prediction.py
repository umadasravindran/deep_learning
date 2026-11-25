import configparser
import pandas as pd
import re
import sys
import json
import random
from collections import Counter
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import utils as np_utils
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from tensorflow.keras.layers import (Conv2D, MaxPool2D, Dense, Dropout, Flatten, Reshape, Embedding, Input, concatenate,
                                     LeakyReLU, ReLU)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score, classification_report)
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard, EarlyStopping
from imblearn.over_sampling import SMOTE
from distutils.util import strtobool
from numpy import savetxt
from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
config = configparser.ConfigParser()
config.read_file((PROJECT_ROOT / "config.txt").open(encoding="utf-8"))

input_file = PROJECT_ROOT / config.get("CNN_CLASSIFICATION", "input_file")
model_dir = PROJECT_ROOT / config.get("CNN_CLASSIFICATION", "model_dir")
model_dir.mkdir(parents=True, exist_ok=True)
epochs = int(config.get('CNN_CLASSIFICATION', 'epochs'))
input_layer_dim = int(config.get('CNN_CLASSIFICATION', 'max_len'))
batch_size = int(config.get('CNN_CLASSIFICATION', 'batch_size'))
learning_rate = float(config.get('CNN_CLASSIFICATION', 'learning_rate'))
train_test_ratio = float(config.get('CNN_CLASSIFICATION', 'validation_split'))
random_state = int(config.get('CNN_CLASSIFICATION', 'random_state'))
drop_rate = float(config.get('CNN_CLASSIFICATION', 'drop_rate'))
loss_function = config.get('CNN_CLASSIFICATION', 'loss_function')
activation_function = config.get('CNN_CLASSIFICATION', 'activation_function')
hl_activation_function = config.get('CNN_CLASSIFICATION', 'hl_activation_function')
optimizer = config.get('CNN_CLASSIFICATION', 'optimizer')
split_type = config.get('CNN_CLASSIFICATION', 'split_type')
misc_label = [config.get('CNN_CLASSIFICATION', 'misc_label')]
misc_ratio = float(config.get('CNN_CLASSIFICATION', 'misc_ratio'))
embedding_dim = int(config.get('CNN_CLASSIFICATION', 'embedding_dim'))
num_filters = int(config.get('CNN_CLASSIFICATION', 'num_filters'))
filter_sizes_var = config.get('CNN_CLASSIFICATION', 'filter_sizes').split(',')
filter_sizes = [int(filter_sizes_var[0]), int(filter_sizes_var[1])]
padding = config.get('CNN_CLASSIFICATION', 'padding')
strides_var = config.get('CNN_CLASSIFICATION', 'strides').split(',')
strides = (int(strides_var[0]), int(strides_var[1]))

model_file_path = model_dir / "cnn_test.keras"
result_folder = model_dir


def clean_data(sentence_list):
    try:
        words = (re.sub(' +', ' ', re.compile(r"[^\w \n]|[0-9]|(_{2,})|('{2,}')").sub(
            " ", str(sentence_list))).lower()).strip()
        return words
    except Exception as e:
        print(e)


def process(X_sentences, input_len, y_labels, w2i=None):
            if not len(X_sentences) > 0:
                print("Empty List")
            X_text = [clean_data(sent).split(" ") for sent in X_sentences]
            # transform X in to numbers and assign to unk token if word does not exist in vocab
            X_tfm = [[w2i[word] if word in w2i.keys() else w2i['unk'] for word in sent] for sent in X_text]
            X = pad_sequences(X_tfm, maxlen=input_len, padding='post', truncating='post')
            print(f"shape of X after padding and truncating: {str(X.shape)}")
            # below if condition on y_labels is added to make it re-usable for prediction code as well.
            # while predicting, there will be no labels, and only input sentences needs to pre-processed.
            if y_labels is not None:
                clause_2_id = dict(map(reversed, id_2_clause.items()))
                # processed labels of the data
                y_labels = [clause_2_id[i.upper()] for i in y_labels]
                # remember to_categorical is different from sklearn one hot encoding & pd.get_dummies.
                # if you have labels in y as (0,2,3) then it means 4 classes i.e. (0,1,2,3) in keras to_categorical function
                # where as in sklearn one hot encoding and pd.get_dummies it would be 3 classes only i.e. (0,2,3)
                y = np_utils.to_categorical(np.array(y_labels))
                print(f"shape of y: {str(y.shape)}")
            else:
                y, clause_2_id = None, None
            return X, y, clause_2_id, X_text, X

def gen_top_n_pred(probabilities, id2label, n=3):
    top_n_probs = np.sort(probabilities, axis=1)[:, ::-1][:, :n]
    top_n_preds = np.argsort(probabilities, axis=1)[:, ::-1][:, :n]
    top_n_preds_labels = [[id2label[i] for i in pred] for pred in top_n_preds]
    return top_n_probs, top_n_preds_labels


print("Reading w2i mapping...")
# read the clause2id
w2ipath = f"{model_dir}/w2i.json"
w2i = {}
with open(w2ipath) as f:
    w2i = json.load(f)
print(f"w2i : {w2i}")

print("Reading clause2id mapping...")
# read the clause2id
config_updated_path = f"{model_dir}/clause2id.json"
clause2id = {}
with open(config_updated_path) as f:
    clause2id = json.load(f)
print(f"Clause 2 Id : {clause2id}")
id2clause = dict(map(reversed, clause2id.items()))

# ------------------------------------------------Prediction-----------------------------------------------------
print("\nPrediction Section......")

cnn_model = load_model(model_file_path)
seq_len = cnn_model.input_shape[1]

prediction_sentences = ["Narendra modi is the prime minister of India and he belong to BJP."]

print("Prediction_sentences size : ", len(prediction_sentences))
# actual_targets = ["US_STATE_OF_CORPORATION"] * len(prediction_sentences)
X, _, _, pred_clean_sentences, pred_pad = process(
    prediction_sentences, seq_len, None, w2i=w2i
)
print("Seq Length for prediction: ", seq_len)
# print(len(pred_clean_sentences[sample_pred_index_for_debug]))
# print(f"Word Tokens for : {sample_pred_index_for_debug} sample", pred_clean_sentences[sample_pred_index_for_debug])
# print(f"Predict Word Embeddings for {sample_pred_index_for_debug} sample: ", X[sample_pred_index_for_debug])

# the first array contains the weights of the keras layer of shape (num_words, embedding_dim)
# weights_array = cnn_model.get_layer('embedding').get_weights()[0]
# print("Weights Shape: ", weights_array.shape)
# # for i in range(len(weights_array)):
# #     print(i, "===", weights_array[i])
# word_1_index = "position"
# word_2_index = "positions"
# # Reshape the two vectors to have a shape of (1, embedding_dim)
# vector1 = weights_array[w2i[word_1_index]].reshape((1, embedding_dim))
# vector2 = weights_array[w2i[word_2_index]].reshape((1, embedding_dim))
# print("Cosine similarity between ", w2i[word_1_index], "and", w2i[word_2_index], "is:", cosine_similarity(vector1,
#                                                                                                             vector2))

y_pred = cnn_model.predict(X)
top_probs, top_preds_labels = gen_top_n_pred(y_pred, id2clause)
result = list(zip(prediction_sentences, top_preds_labels, top_probs))
sent_label = []
# store the positive pred in list so as to dump in csv
for i in range(len(prediction_sentences)):
    # if top_preds_labels[i][0] == 'MISCELLANEOUS':
    #     print("Hello:", [prediction_sentences[i].strip(), top_preds_labels[i][0], top_probs[i][0]])
    sent_label.append([prediction_sentences[i].strip(), top_preds_labels[i][0], top_probs[i][0]])
print("Result :", sent_label)
res = pd.DataFrame(sent_label, columns=['Sentence', 'Intent', 'Score'])
res.to_csv(result_folder / "res.csv", index=False)