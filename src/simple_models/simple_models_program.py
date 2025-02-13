"""Simple Models program implementation"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import ensemble, linear_model
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.utils import shuffle
from mlflow import log_metric
import mlflow

from program_base.program import Program
from simple_models.simple_models_settings import SimpleModelsSettings as Sms
from simple_models.deps import DataProcessor as Dp, split_features
from custom_logging import ProgramLogger as Pl


# pylint: disable=R0914, R0913, R0917, W1201, C0209
class SimpleModelsProgram(Program):
    """Simple Models program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings: Sms = self.bind_settings(Sms)
        self.train_df, self.test_df = Dp.load_data(self.settings)
        self.log = Pl.get_logger()

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        Dp.check_na(self.train_df, self.test_df)
        features, train_labels = Dp.split_features_labels(self.train_df, self.test_df)
        features = Dp.fill_na_and_convert_features(features)
        train_labels = np.log(train_labels)

        # Our SalesPrice is skewed right (check plot below). I'm log transforming it.
        sns.histplot(train_labels, kde=True, stat="density")
        plt.show()

        numeric_features = features.loc[:, ['LotFrontage', 'LotArea', 'GrLivArea', 'TotalSF']]
        numeric_features_standardized = (numeric_features - numeric_features.mean()) / numeric_features.std()
        sns.pairplot(numeric_features_standardized)
        plt.show()

        features = Dp.convert_categorical_data(features) * 1
        # standardize features
        features_standardized = features.copy()
        features_standardized.update(numeric_features_standardized)

        train_features, test_features, train_features_st, test_features_st = split_features(features,
                                                                                            features_standardized)

        # shuffle
        train_features_st, train_features, train_labels = shuffle(train_features_st, train_features, train_labels,
                                                                  random_state=5)

        # get splits for training
        x_train, x_test, y_train, y_test = train_test_split(train_features, train_labels, test_size=0.1,
                                                            random_state=200)
        x_train_st, x_test_st, y_train_st, y_test_st = train_test_split(train_features_st, train_labels, test_size=0.1,
                                                                        random_state=200)
        with mlflow.start_run():
            mlflow.sklearn.autolog()
            ens_test = self.run_elastic_net(x_train_st, x_test_st,
                                            y_train_st, y_test_st,
                                            train_features_st, train_labels.to_numpy())
            gbest = self.run_gradient_boosting(x_train, x_test,
                                               y_train, y_test,
                                               train_features_st, train_labels.to_numpy())
            self.retrain_final(gbest, ens_test,
                               train_features, train_labels,
                               train_features_st, test_features,
                               test_features_st)

    @staticmethod
    def get_score(prediction, labels, model_name):
        """Prints R2 and RMSE scores"""
        r2 = r2_score(prediction, labels)
        print(f'R2: {r2}')
        mlflow.log_metric(f"R2-{model_name}", r2)
        rmse = np.sqrt(mean_squared_error(prediction, labels))
        print(f'RMSE: {rmse}')
        mlflow.log_metric(f"RMSE-{model_name}", rmse)

    @staticmethod
    def train_test(estimator, x_trn, x_tst, y_trn, y_tst, model_name):
        """Shows scores for train and validation sets"""
        prediction_train = estimator.predict(x_trn)
        # Printing estimator
        print(estimator)
        # Printing train scores
        SimpleModelsProgram.get_score(prediction_train, y_trn, model_name)
        prediction_test = estimator.predict(x_tst)
        # Printing test scores
        print("Test")
        SimpleModelsProgram.get_score(prediction_test, y_tst, model_name)

    def run_elastic_net(self,
                        x_train_st,
                        x_test_st,
                        y_train_st,
                        y_test_st,
                        train_features_st,
                        train_labels):
        """
        :param x_train_st: train standardized features
        :param x_test_st: test standardized features
        :param y_train_st: train standardized labels
        :param y_test_st: test standardized labels
        :param train_features_st: train standardized features
        :param train_labels: train labels
        :return:
        """
        # Elastic Net
        ens_test = linear_model.ElasticNetCV(alphas=[0.0001, 0.0005, 0.001, 0.01, 0.1, 1, 10],
                                             l1_ratio=[.01, .1, .5, .9, .99], max_iter=5000).fit(x_train_st, y_train_st)
        SimpleModelsProgram.train_test(ens_test, x_train_st, x_test_st, y_train_st, y_test_st, "ELASTIC")
        scores = cross_val_score(ens_test, train_features_st, train_labels, cv=5)
        accuracy = scores.mean()
        std = scores.std() * 2
        self.log.info("Accuracy: %0.2f (+/- %0.2f)" % (accuracy, std))
        log_metric("EL_ACCURACY", accuracy)
        log_metric("EL_STD", std)
        return ens_test

    def run_gradient_boosting(self,
                              x_train,
                              x_test,
                              y_train,
                              y_test,
                              train_features_st,
                              train_labels):
        """Train gradient boost
        :param x_train: train data
        :param x_test: test data
        :param y_train: train labels
        :param y_test: test labels
        :param train_features_st: train features standardized
        :param train_labels: train labels
        :return:
        """
        gbest = ensemble.GradientBoostingRegressor(n_estimators=3000, learning_rate=0.05, max_depth=3,
                                                   max_features='sqrt',
                                                   min_samples_leaf=15, min_samples_split=10, loss='huber').fit(x_train,
                                                                                                                y_train)
        SimpleModelsProgram.train_test(gbest, x_train, x_test, y_train, y_test, "GB")
        scores = cross_val_score(gbest, train_features_st, train_labels, cv=5)
        accuracy = scores.mean()
        std = scores.std() * 2
        self.log.info("Accuracy: %0.2f (+/- %0.2f)" % (accuracy, std))
        log_metric("GB_ACCURACY", accuracy)
        log_metric("GB_STD", std)
        return gbest

    def retrain_final(self,
                      gbest,
                      ens_test,
                      train_features,
                      train_labels,
                      train_features_st,
                      test_features,
                      test_features_st):
        """Retrain models function"""
        gb_model = gbest.fit(train_features, train_labels)
        enst_model = ens_test.fit(train_features_st, train_labels)
        final_labels = (np.exp(gb_model.predict(test_features)) + np.exp(enst_model.predict(test_features_st))) / 2
        df_res = pd.DataFrame({'Id': self.test_df.Id, 'SalePrice': final_labels})
        # df_res.to_csv('result.csv', index=False)
        df_res.set_index("Id")
        df_res.plot()
        plt.show()
