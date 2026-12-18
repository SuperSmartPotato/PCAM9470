import numpy as np
from .preprocess import classifier_features

def predict_from_parameters(spectra,parameters):
    features=classifier_features(spectra)
    scaled=(features-parameters["scaler_mean"])/parameters["scaler_scale"]
    reduced=(scaled-parameters["pca_mean"])@parameters["pca_components"].T
    scores=reduced@parameters["clf_coef"].T+parameters["clf_intercept"]
    return parameters["classes"][np.argmax(scores,axis=1)]

def accuracy(y_true,y_pred):
    return float(np.mean(np.asarray(y_true)==np.asarray(y_pred)))
