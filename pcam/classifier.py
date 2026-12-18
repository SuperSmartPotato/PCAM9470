import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from .preprocess import classifier_features

def train_linear_svc(synthetic_spectra,synthetic_labels,real_mixture_spectra,real_mixture_labels,reference_indices,seed=100,pca_components=160,reference_repeats=200):
    synthetic_features=classifier_features(synthetic_spectra)
    mixture_features=classifier_features(real_mixture_spectra)
    scaler=StandardScaler().fit(synthetic_features)
    synthetic_scaled=scaler.transform(synthetic_features)
    mixture_scaled=scaler.transform(mixture_features)
    pca=PCA(pca_components,random_state=seed).fit(synthetic_scaled)
    synthetic_reduced=pca.transform(synthetic_scaled)
    mixture_reduced=pca.transform(mixture_scaled)
    reference_indices=np.asarray(reference_indices,dtype=np.int64)
    train_x=np.concatenate([synthetic_reduced,np.repeat(mixture_reduced[reference_indices],reference_repeats,axis=0)],axis=0)
    train_y=np.concatenate([synthetic_labels,np.repeat(real_mixture_labels[reference_indices],reference_repeats,axis=0)],axis=0)
    classifier=LinearSVC(C=0.5,max_iter=8000,dual=False,tol=1e-2,random_state=seed)
    classifier.fit(train_x,train_y)
    return {"scaler":scaler,"pca":pca,"classifier":classifier}

def predict(model,spectra):
    features=classifier_features(spectra)
    scaled=model["scaler"].transform(features)
    reduced=model["pca"].transform(scaled)
    scores=model["classifier"].decision_function(reduced)
    return model["classifier"].classes_[np.argmax(scores,axis=1)]

def numerical_parameters(model):
    return {
        "scaler_mean":model["scaler"].mean_,
        "scaler_scale":model["scaler"].scale_,
        "pca_mean":model["pca"].mean_,
        "pca_components":model["pca"].components_,
        "clf_coef":model["classifier"].coef_,
        "clf_intercept":model["classifier"].intercept_,
        "classes":model["classifier"].classes_
    }

