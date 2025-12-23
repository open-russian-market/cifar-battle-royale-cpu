import time

import catboost
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score

from utils.data_loader import get_cifar_data

# The catboost version is 1.2.7.
# Train time: 5606.46 s
# Test score: 56.73 %

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Flatten images for CatBoost (from (N, 32, 32, 3) to (N, 3072))
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    print('-' * 60)
    print('The catboost version is {}.'.format(catboost.__version__))

    t0 = time.time()
    clf = CatBoostClassifier(random_state=0, verbose=False)
    clf.fit(X_train, y_train)
    print("Train time: %.2f s" % (time.time() - t0))

    y_pred = clf.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print("Test score: %.2f %%" % (score * 100.0))





