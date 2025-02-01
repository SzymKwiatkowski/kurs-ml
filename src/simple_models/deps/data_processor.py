"""Data processor"""
import numpy as np
import pandas as pd


class DataProcessor:
    """Data processor class definition"""

    @staticmethod
    def check_na(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """Check not assigned values in data
        :param test_df: test dataframe
        :param train_df: train dataframe
        """
        nas = pd.concat([train_df.isnull().sum(), test_df.isnull().sum()], axis=1, keys=['Train', 'Test'])
        print(nas[nas.sum(axis=1) > 0])

    @staticmethod
    def load_data(settings) -> [pd.DataFrame, pd.DataFrame]:
        """
        Load dataframes provided in settings
        :param settings: settings from simple program model class
        """
        return pd.read_csv(settings.train_data_path), pd.read_csv(settings.test_data_path)

    @staticmethod
    def split_features_labels(train: pd.DataFrame, test: pd.DataFrame) -> [pd.DataFrame, pd.DataFrame]:
        """
        Splitting to features and labels and deleting variable I don't need
        :param train: train dataframe
        :param test: test dataframe
        """
        train_labels = train.pop('SalePrice')

        features = pd.concat([train, test], keys=['train', 'test'])

        # I decided to get rid of features that have more than half of missing
        # information or do not correlate to SalePrice
        features.drop(
            ['Utilities', 'RoofMatl', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'Heating', 'LowQualFinSF',
             'BsmtFullBath', 'BsmtHalfBath', 'Functional', 'GarageYrBlt', 'GarageArea', 'GarageCond', 'WoodDeckSF',
             'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'PoolQC', 'Fence', 'MiscFeature',
             'MiscVal'],
            axis=1, inplace=True)

        return features, train_labels

    @staticmethod
    def fill_na_and_convert_features(features: pd.DataFrame) -> pd.DataFrame:
        """fill missing values and convert feature types"""
        # MSSubClass as str
        features['MSSubClass'] = features['MSSubClass'].astype(str)

        # MSZoning NA in pred. filling with most popular values
        features['MSZoning'] = features['MSZoning'].fillna(features['MSZoning'].mode()[0])

        # LotFrontage  NA in all. I suppose NA means 0
        features['LotFrontage'] = features['LotFrontage'].fillna(features['LotFrontage'].mean())

        # Alley  NA in all. NA means no access
        features['Alley'] = features['Alley'].fillna('NOACCESS')

        # Converting OverallCond to str
        features.OverallCond = features.OverallCond.astype(str)

        # MasVnrType NA in all. filling with most popular values
        features['MasVnrType'] = features['MasVnrType'].fillna(features['MasVnrType'].mode()[0])

        # BsmtQual, BsmtCond, BsmtExposure, BsmtFinType1, BsmtFinType2
        # NA in all. NA means No basement
        for col in ('BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2'):
            features[col] = features[col].fillna('NoBSMT')

        # TotalBsmtSF  NA in pred. I suppose NA means 0
        features['TotalBsmtSF'] = features['TotalBsmtSF'].fillna(0)

        # Electrical NA in pred. filling with most popular values
        features['Electrical'] = features['Electrical'].fillna(features['Electrical'].mode()[0])

        # KitchenAbvGr to categorical
        features['KitchenAbvGr'] = features['KitchenAbvGr'].astype(str)

        # KitchenQual NA in pred. filling with most popular values
        features['KitchenQual'] = features['KitchenQual'].fillna(features['KitchenQual'].mode()[0])

        # FireplaceQu  NA in all. NA means No Fireplace
        features['FireplaceQu'] = features['FireplaceQu'].fillna('NoFP')

        # GarageType, GarageFinish, GarageQual  NA in all. NA means No Garage
        for col in ('GarageType', 'GarageFinish', 'GarageQual'):
            features[col] = features[col].fillna('NoGRG')

        # GarageCars  NA in pred. I suppose NA means 0
        features['GarageCars'] = features['GarageCars'].fillna(0.0)

        # SaleType NA in pred. filling with most popular values
        features['SaleType'] = features['SaleType'].fillna(features['SaleType'].mode()[0])

        # Year and Month to categorical
        features['YrSold'] = features['YrSold'].astype(str)
        features['MoSold'] = features['MoSold'].astype(str)

        # Adding total sqfootage feature and removing Basement, 1st and 2nd floor features
        features['TotalSF'] = features['TotalBsmtSF'] + features['1stFlrSF'] + features['2ndFlrSF']
        features.drop(['TotalBsmtSF', '1stFlrSF', '2ndFlrSF'], axis=1, inplace=True)

        return features

    @staticmethod
    def convert_categorical_data(features: pd.DataFrame) -> pd.DataFrame:
        """Convert categorical data"""
        # Getting Dummies from Condition1 and Condition2
        conditions = set(list(features['Condition1']) + list(features['Condition2']))
        dummies = pd.DataFrame(data=np.zeros((len(features.index), len(conditions))),
                               index=features.index, columns=list(conditions))
        for i, cond in enumerate(zip(features['Condition1'], features['Condition2'])):
            dummies.iloc[i].loc[list(cond)] = 1
        features = pd.concat([features, dummies.add_prefix('Condition_')], axis=1)
        features.drop(['Condition1', 'Condition2'], axis=1, inplace=True)

        # Getting Dummies from Exterior1st and Exterior2nd
        exteriors = set(list(features['Exterior1st']) + list(features['Exterior2nd']))
        dummies = pd.DataFrame(data=np.zeros((len(features.index), len(exteriors))),
                               index=features.index, columns=list(exteriors))
        for i, ext in enumerate(zip(features['Exterior1st'], features['Exterior2nd'])):
            dummies.iloc[i].loc[list(ext)] = 1
        features = pd.concat([features, dummies.add_prefix('Exterior_')], axis=1)
        features.drop(['Exterior1st', 'Exterior2nd', 'Exterior_nan'], axis=1, inplace=True)

        # Getting Dummies from all other categorical vars
        for col in features.dtypes[features.dtypes == 'object'].index:
            for_dummy = features.pop(col)
            features = pd.concat([features, pd.get_dummies(for_dummy, prefix=col)], axis=1)

        return features
