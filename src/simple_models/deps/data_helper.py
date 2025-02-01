"""Data helper functions"""

import numpy as np


def split_features(features, features_standardized):
    """Splitting features and standardized features"""
    train_features = features.loc['train'].drop('Id', axis=1).select_dtypes(include=[np.number]).values
    test_features = features.loc['test'].drop('Id', axis=1).select_dtypes(include=[np.number]).values

    train_features_st = features_standardized.loc['train'].drop('Id', axis=1).select_dtypes(include=[np.number]).values
    test_features_st = features_standardized.loc['test'].drop('Id', axis=1).select_dtypes(include=[np.number]).values

    return train_features, test_features, train_features_st, test_features_st
