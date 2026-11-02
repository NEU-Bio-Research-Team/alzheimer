from sklearn.preprocessing import StandardScaler

try:
    from imblearn.pipeline import Pipeline
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    from sklearn.pipeline import Pipeline
    HAS_SMOTE = False

def build_ml_pipeline(classifier):
    """
    Tao mot Pipeline tich hop chuan hoa Z-score, can bang du lieu SMOTE (neu co imblearn),
    va mot bo phan loai (Classifier) o cuoi.
    
    Args:
        classifier: Mo hinh phan loai cuoi cung (vi du: RandomForestClassifier, XGBClassifier)
        
    Returns:
        Pipeline
    """
    steps = [
        ('scaler', StandardScaler())
    ]
    
    if HAS_SMOTE:
        steps.append(('smote', SMOTE(random_state=42)))
        
    steps.append(('clf', classifier))
    
    return Pipeline(steps)
