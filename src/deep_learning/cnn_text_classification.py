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

# -----------Points------------
# input CSV file with 'sentences' and 'label' column as per input_file param
# output model dumped as per model_dir parameter
# random and stratified split available
# class distribution/imbalance prints available  # PROD DON'T HAVE
# correct class imbalance with SMOTE on minority sample class available # PROD DON'T HAVE
# prediction class: cnn_text_prediction
# ToDo : Use of third party embeddings instead of dataset embeddings
# -----------------------------


PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/deep_learning -> project root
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
handle_imbalance = bool(strtobool(config.get('CNN_CLASSIFICATION', 'handle_imbalance')))
dynamic_max_length = bool(strtobool(config.get('PREPROCESSING', 'dynamic_max_length')))

# other params
l1l2 = [0.01, 0.01]
momentum = 0
metrics = ['accuracy']
score_type = "macro"
filepath = model_dir / "cnn_test.keras"

def create_callbacks(file_path, tensorboard_log_dir, early_stop=False, patience=20):
    try:
        checkpoint_callback = ModelCheckpoint(filepath=file_path, save_best_only=True)
        callback = [checkpoint_callback]
        tensorboard = TensorBoard(log_dir=tensorboard_log_dir, write_graph=True, write_images=True,
                                  profile_batch=0)

        if early_stop:
            es = EarlyStopping(monitor='val_loss', mode='min', patience=patience, restore_best_weights=True)
            callback.append(es)

        callback.append(tensorboard)

        return callback
    except Exception as e:
        print("Exception occurred in create_callbacks function.", e)

def create_model(seq_len, vocab_size, num_classes):
    try:
        inputs = Input(shape=(seq_len,), dtype='int32')
        # embedding = Embedding(output_dim=embedding_dim, input_dim=vocab_size, input_length=seq_len,
        #                       embeddings_initializer='TruncatedNormal')(inputs)
        embedding = Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            embeddings_initializer="TruncatedNormal",
        )(inputs)
        reshape = Reshape((seq_len, embedding_dim, 1))(embedding)

        conv_0 = Conv2D(num_filters, (filter_sizes[0], embedding_dim), padding=padding,
                        kernel_initializer='normal', data_format='channels_last')(reshape)
        if hl_activation_function == 'leaky_relu':
            activation_0 = LeakyReLU(alpha=0.3)(conv_0)
        else:
            activation_0 = ReLU()(conv_0)

        conv_1 = Conv2D(num_filters, (filter_sizes[1], embedding_dim), padding=padding,
                        kernel_initializer='normal', data_format='channels_last')(reshape)
        if hl_activation_function == 'leaky_relu':
            activation_1 = LeakyReLU(alpha=0.3)(conv_1)
        else:
            activation_1 = ReLU()(conv_1)

        maxpool_0 = MaxPool2D(pool_size=(seq_len - filter_sizes[0] + 1, 1), strides=strides,
                              padding=padding, data_format='channels_last')(activation_0)
        maxpool_1 = MaxPool2D(pool_size=(seq_len - filter_sizes[1] + 1, 1), strides=strides,
                              padding=padding, data_format='channels_last')(activation_1)
        merged_tensor = concatenate([maxpool_0, maxpool_1], axis=-1)
        flatten = Flatten()(merged_tensor)
        dropout = Dropout(drop_rate)(flatten)
        output = Dense(units=num_classes, activation='softmax', activity_regularizer=l1_l2(l1l2[0],
                                                                                           l1l2[1]))(dropout)
        model = Model(inputs=inputs, outputs=output)
        return model
    except Exception as e:
        print("Exception occurred in create_model function.", e)

def gen_vocab(sentence_list, clauses_list, sent_len):
    words = clean_data(sentence_list)
    vocab = sorted(list(set(words.split(" "))))
    vocab_size = len(vocab)
    # print(f"vocab_size: {vocab_size}")
    # word to index mapping generation
    w2i = dict((c, i + 1) for i, c in enumerate(vocab))
    w2i['unk'] = 0
    w2i['<pad/>'] = 0
    vocab_size += 2
    # print(f"Updated vocab_size: {vocab_size}")
    # clause dict and mapping
    clause_vocab = sorted(list(set(clauses_list)))
    clause_2_id = dict((c, i) for i, c in enumerate(clause_vocab))
    id_2_clause = dict(map(reversed, clause_2_id.items()))
    # number of classes to classify
    num_classes = len(clause_vocab)
    # max length of words in sentences after cleaning and tokenization
    if len(sentence_list) > 0:
        length_words = [len(clean_data(i).split()) for i in sentence_list]
        if dynamic_max_length:
            max_length = int(np.percentile(length_words, 90 / 100))
        else:
            max_length = max(length_words)
        print(f"Max length of the sentences in corpus is: {max_length}")
        # NOTE seq_len is changed here
        seq_len = min(max_length, sent_len)
    else:
        seq_len = sent_len

    print("Sequence Length Set is :", seq_len)

    return vocab_size, num_classes, seq_len, w2i, id_2_clause

def over_sample(X_sentences, y_labels):
        print(f"(Oversample Before)X_sentences length & y_labels length: {str(len(X_sentences))}, {str(len(y_labels))}")
        label_counts = Counter(y_labels)
        for label in label_counts.keys():
            if label_counts[label] == 1:
                # index gives the first occurance of the label
                idx = y_labels.index(label)
                X_sentences.append(X_sentences[idx])
                y_labels.append(y_labels[idx])
        print(f"(Oversample After)X_sentences & y_labels length: {str(len(X_sentences))}, {str(len(y_labels))}")
        data_distribution = Counter(y_labels)
        # percentage distribution of the total samples label wise
        label_percent_distr = {label: "{0:.2f}".format(label_count / len(y_labels) * 100) for label, label_count in
                               dict(data_distribution).items()}

        print("\nLabel distribution after oversampling(check imbalance):")
        for key, value in data_distribution.items():
            print(f"{key}--> {value}-->{label_percent_distr[key]}")
        return X_sentences, y_labels

def under_sample(X_sentences, y_labels, ratio, label="MISCELLANEOUS"):
    if ratio == 1:
        return X_sentences, y_labels
    if label not in y_labels:
        print("MISC Label not in", y_labels)
        return X_sentences, y_labels
    misc_data = [data_point for data_point in zip(X_sentences, y_labels) if data_point[1] == label]
    class_data = [data_point for data_point in zip(X_sentences, y_labels) if data_point[1] != label]
    data = random.sample(misc_data, int(len(misc_data) * ratio)) + class_data
    sentence, label = (list(t) for t in zip(*data))
    # dump training data in csv for ref later
    zip_list = list(zip(sentence, label))
    df = pd.DataFrame(zip_list, columns=['sentence', 'label'])
    df.to_csv(model_dir / 'final_sample.csv', index=False)
    print(f"length of misc_data,class_data,under sample data: {str(len(misc_data))}, {str(len(class_data))},"
              f" {str(len(data))}")
    return sentence, label

def _get_multi_class_scores(y_true, y_pred, average=None, labels=None):
    precision = np.round(precision_score(y_true, y_pred, average=average, labels=labels), decimals=2)
    recall = np.round(recall_score(y_true, y_pred, average=average, labels=labels), decimals=2)
    f1 = np.round(f1_score(y_true, y_pred, average=average, labels=labels), decimals=2)
    return precision, recall, f1

def split_process(split_type, X, y, split_ratio):
    # y_val would be one hot encoded form
    if split_type == "stratified":
        # Another option :StratifiedShuffleSplit
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=split_ratio, random_state=random_state,
            stratify=y
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=split_ratio, random_state=random_state
        )
        y_val_sum = y_val.sum(axis=0, dtype=np.int32)
        print(f"(Before Check)Class Wise Val & Train Samples: {y_val_sum}, {y_train.sum(axis=0, dtype=np.int32)}")
        for label_index, label_count in enumerate(y_val_sum):
            # no validation sample for any class then add one for that class
            if label_count == 0:
                # get all samples of this class(label_index) in [True, False...] form
                mask = (np.argmax(y_train, axis=1) == label_index)
                X_temp = X_train[mask].copy()
                y_temp = y_train[mask].copy()
                X_val = np.vstack((X_val, X_temp[0]))
                y_val = np.vstack((y_val, y_temp[0]))

                # stats
    val_class_distribution = y_val.sum(axis=0, dtype=np.int32)
    train_class_distribution = y_train.sum(axis=0, dtype=np.int32)
    sum_val = sum(val_class_distribution)
    sum_train = sum(train_class_distribution)
    perc_val = ["{0:.2f}".format(i / sum_val * 100) for i in val_class_distribution]
    perc_train = ["{0:.2f}".format(i / sum_train * 100) for i in train_class_distribution]
    sample_distr_zip = list(zip(val_class_distribution, train_class_distribution))
    perc_distr_zip = list(zip(perc_val, perc_train))
    print("\nFinal distribution(val,train):")
    for key in id_2_clause:
        print(id_2_clause[key], ":", sample_distr_zip[key], perc_distr_zip[key])
    return X_train, X_val, y_train, y_val

def gen_cnn_metrics(model, X_test, y_test, clause2id):
        try:
            y_pred = model.predict(X_test)
            y_argmax = np.argmax(y_test, axis=1)
            y_pred_argmax = np.argmax(y_pred, axis=1)
            cm = confusion_matrix(y_argmax, y_pred_argmax)
            print(f"CM Ravel : {cm}")
            print("Classification Report: ")
            print(classification_report(y_argmax, y_pred_argmax, target_names=clause2id.keys()))
            classes = [i for i in clause2id]
            cm_df = pd.DataFrame(data=cm, columns=classes, index=classes)
            precision, recall, f1 = _get_multi_class_scores(y_argmax, y_pred_argmax, average=None)
            overall_precision, overall_recall, overall_f1 = _get_multi_class_scores(
                    y_argmax, y_pred_argmax, average=score_type
            )

            df_scores = pd.DataFrame(
                    data=np.array([precision, recall, f1]).T,
                    index=classes,
                    columns=['Precision', 'Recall', 'F1']
            )
            class_metrics, total_metrics, class_counts, metric = {}, {}, {}, {}
            final_metrics = {}
            total_metrics['TP'], total_metrics['FP'], total_metrics['FN'], total_metrics['TN'] = 0, 0, 0, 0
            for label in classes:
                metric['TP'] = cm_df.loc[label, label]
                metric['FP'] = cm_df[label].sum() - metric['TP']
                metric['FN'] = cm_df.loc[label].sum() - metric['TP']
                metric['TN'] = np.diag(cm_df.values).sum() - cm_df.loc[label, label]
                metric['Precision'] = df_scores.loc[label, 'Precision']
                metric['Recall'] = df_scores.loc[label, 'Recall']
                metric['F1'] = df_scores.loc[label, 'F1']
                class_metrics[label] = metric.copy()
                total_metrics['TP'] += metric['TP']
                total_metrics['FP'] += metric['FP']
                total_metrics['FN'] += metric['FN']
                total_metrics['TN'] += metric['TN']
                class_counts[label] = json.loads(cm_df[label].to_json())
                class_counts[label]['TOTAL'] = cm_df[label].sum()
            total_metrics['Precision_weighted'] = overall_precision
            total_metrics['Recall_weighted'] = overall_recall
            total_metrics['F1_weighted'] = overall_f1
            final_metrics['TOTAL'] = total_metrics
            return class_counts, class_metrics, final_metrics
        except Exception as e:
            print(f"Error occurred metrics generation: {str(e)}")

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

def process_train_data(sentence, label, misc_label, misc_ratio, input_dim):
    if len(misc_label) > 0:
            print("miscellaneous_label is executed for undersampling")
            sentence, label = under_sample(sentence, label, misc_ratio, label=misc_label[0].upper())
    sentence, label = over_sample(sentence, label)
    X, y, c2id, _, _ = process(sentence, input_dim, label, w2i=w2i)
    return X, y, c2id

def clean_data(sentence_list):
        try:
            words = (re.sub(' +', ' ', re.compile(r"[^\w \n]|[0-9]|(_{2,})|('{2,}')").sub(
                    " ", str(sentence_list))).lower()).strip()
            return words
        except Exception as e:
            print(e)

if __name__ == "__main__":
    print("\n====================DATA==========================")
    print("Input File :", input_file)
    # Read the data from the source...
    df = pd.read_csv(input_file)
    # print(df.groupby('label').describe())
    sentences = list(df.sentence.values)
    labels = list(df['label'].apply(lambda x: x.upper()))
    print("\nTotal Sentences :", len(sentences), ", Total Labels : ", len(labels))
    vocab_size, num_classes, seq_len, w2i, id_2_clause = gen_vocab(sentences, labels, input_layer_dim)
    print("id_2_clause:")
    for key in id_2_clause:
        print(key, '->', id_2_clause[key])
    print("Length of w2i corpus:", len(w2i))
    print("Vocab Size:", vocab_size, "Total Labels:", num_classes, "Seq Len:", seq_len)

    print("\n================Sampling and Splitting===========================")
    # performs under sampling, oversampling, processing(clean/convert to numpy array)
    X, y, clause2id = process_train_data(sentences, labels, misc_label, misc_ratio, seq_len)
    if handle_imbalance:
        # oversampling using SMOTE before train test split
        smote = SMOTE(sampling_strategy='minority')
        X, y = smote.fit_resample(X, y)
        y = np_utils.to_categorical(np.array(y))
        print("Minority Class Sampled, Total Distribution:")
        print(pd.DataFrame(y).value_counts())

    print(f"\nSplitting the data with Split type: {split_type} and TTR: {train_test_ratio}")
    X_train, X_val, y_train, y_val = split_process(split_type, X, y, train_test_ratio)
    print(f"Shapes: {(X_train.shape, y_train.shape, X_val.shape, y_val.shape)}")

    print("\n====================Training============================")
    cnn_model = create_model(seq_len, vocab_size, num_classes)
    print("\nCNN Model Summary:")
    cnn_model.summary()

    if optimizer == 'sgd':
        opt = tf.keras.optimizers.SGD(momentum=momentum, learning_rate=learning_rate)
    elif optimizer == 'adam':
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    else:
        opt = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    cnn_model.compile(optimizer=opt, loss=loss_function, metrics=metrics)

    callbacks = create_callbacks(filepath, model_dir / "logs")
    history = cnn_model.fit(X_train, y_train, batch_size=batch_size, epochs=epochs,
                            validation_data=(X_val, y_val),
                            callbacks=callbacks)

    _, class_metrics, final_metrics = gen_cnn_metrics(cnn_model, X_val, y_val, clause2id)
    print("\nClass metrics:")
    for item in class_metrics:
        label = class_metrics[item]
        print("Label: ", item)
        for x in label:
            print(x, ":", label[x])
    print("\nFinal metrics:")
    for item in final_metrics:
        label = final_metrics[item]
        print("Label: ", item)
        for x in label:
            print(x, ":", label[x])

    result = {}
    idx = np.argmin(history.history['val_loss'])
    for key in history.history.keys():
        result[key] = history.history[key][idx]

    print("\nSaving w2i mapping...")
    # Add class2id into a file
    w2ipath = f"{model_dir}/w2i.json"
    with open(w2ipath, "w") as f:
        json.dump(w2i, f)
    print("\nSaving clause2id mapping...")
    # Add class2id into a file
    config_upd_path = f"{model_dir}/clause2id.json"
    with open(config_upd_path, "w") as f:
        json.dump(clause2id, f)

    print("\nSaving trainPad sequence...")
    train_pad = f"{model_dir}/train_pad.csv"
    # save to csv file
    savetxt(train_pad, X_train, delimiter=',')
