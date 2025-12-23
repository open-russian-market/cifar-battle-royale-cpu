import time

import sklearn
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

from utils.data_loader import get_cifar_data

# The scikit-learn version is 1.5.1.
# Train time: 3849.76 s
# Test score: 37.57 %

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Flatten images for sklearn (from (N, 32, 32, 3) to (N, 3072))
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    print('-' * 60)
    print('The scikit-learn version is {}.'.format(sklearn.__version__))

    t0 = time.time()
    clf = LinearSVC(random_state=0)
    clf.fit(X_train, y_train)
    print("Train time: %.2f s" % (time.time() - t0))

    y_pred = clf.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print("Test score: %.2f %%" % (score * 100.0))
