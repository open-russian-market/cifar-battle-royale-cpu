import time

import xgboost
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

from utils.data_loader import get_cifar_data

# The xgboost version is 2.1.3.
# Train time: 571.65 s
# Test score: 53.89 %

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Flatten images for XGBoost (from (N, 32, 32, 3) to (N, 3072))
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    print('-' * 60)
    print('The xgboost version is {}.'.format(xgboost.__version__))

    t0 = time.time()
    clf = XGBClassifier(random_state=0)
    clf.fit(X_train, y_train)
    print("Train time: %.2f s" % (time.time() - t0))

    y_pred = clf.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print("Test score: %.2f %%" % (score * 100.0))


