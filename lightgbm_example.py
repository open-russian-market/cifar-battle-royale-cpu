import time

import lightgbm
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score

from utils.data_loader import get_cifar_data

# The lightgbm version is 4.5.0.
# Train time: 267.34 s
# Test score: 53.11 %

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Flatten images for LightGBM (from (N, 32, 32, 3) to (N, 3072))
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    print('-' * 60)
    print('The lightgbm version is {}.'.format(lightgbm.__version__))
    t0 = time.time()
    clf = LGBMClassifier(random_state=0)
    clf.fit(X_train, y_train)
    print("Train time: %.2f s" % (time.time() - t0))

    y_pred = clf.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print("Test score: %.2f %%" % (score * 100.0))




