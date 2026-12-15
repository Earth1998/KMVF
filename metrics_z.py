from math import sqrt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, precision_recall_curve, auc, average_precision_score, matthews_corrcoef, mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def get_accuracy(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    return accuracy

def get_precision(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    return precision

def get_recall(y_true, y_pred):
    recall = recall_score(y_true, y_pred)
    return recall

def get_f1(y_true, y_pred):
    f1 = f1_score(y_true, y_pred)
    return f1

def get_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    return specificity

def get_auroc(y_true, y_score):
    auroc = roc_auc_score(y_true, y_score)
    return auroc

def get_auprc(y_true, y_score):
    lr_precision, lr_recall, _ = precision_recall_curve(y_true, y_score)
    auprc = auc(lr_recall, lr_precision)
    return auprc

def get_aps(y_true, y_score):
    aps = average_precision_score(y_true, y_score)
    return aps

def get_mcc(y_true, y_pred):
    mcc = matthews_corrcoef(y_true, y_pred)
    return mcc

def get_classification_metrics(y, f):
    metrics = {}
