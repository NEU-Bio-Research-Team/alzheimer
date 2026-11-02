import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
# For ReliefF, we can use skrebate or a simplified custom implementation if skrebate is not available.
try:
    from skrebate import ReliefF
    HAS_SKREBATE = True
except ImportError:
    HAS_SKREBATE = False

class SMOTETransformer(BaseEstimator, TransformerMixin):
    """
    Custom Transformer đóng gói SMOTE để tương thích với sklearn.pipeline.Pipeline.
    Lưu ý: Chỉ áp dụng trên tập Train (khi gọi fit_transform), không áp dụng trên tập Test (khi gọi transform).
    Tuy nhiên, chuẩn của sklearn Pipeline không hỗ trợ thay đổi số lượng mẫu y trong quá trình transform.
    Do đó, trong thực tế với imblearn, ta nên dùng imblearn.pipeline.Pipeline thay vì sklearn.pipeline.Pipeline.
    Transformer này được thiết kế để minh họa việc đóng gói, nhưng khuyến nghị dùng `imblearn.pipeline.Pipeline`
    kết hợp với trực tiếp `SMOTE()`.
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.smote = SMOTE(random_state=random_state)
        
    def fit(self, X, y):
        # Lưu lại y để dùng trong fit_resample nếu cần
        self.y_ = y
        return self
        
    def transform(self, X):
        # sklearn transform không cho phép trả về y, nên không thể oversample trong bước này
        # nếu chỉ dùng sklearn Pipeline cơ bản.
        return X
        
    def fit_resample(self, X, y):
        """Dùng cho imblearn.pipeline.Pipeline"""
        return self.smote.fit_resample(X, y)

class PCATransformer(BaseEstimator, TransformerMixin):
    """
    Đóng gói PCA. PCA chuẩn của sklearn vốn đã là Transformer,
    việc đóng gói này giúp tùy biến thêm nếu cần.
    """
    def __init__(self, n_components=0.95):
        self.n_components = n_components
        self.pca = PCA(n_components=self.n_components)
        
    def fit(self, X, y=None):
        self.pca.fit(X)
        return self
        
    def transform(self, X):
        return self.pca.transform(X)

class ReliefFTransformer(BaseEstimator, TransformerMixin):
    """
    Đóng gói thuật toán ReliefF chọn lọc đặc trưng.
    """
    def __init__(self, n_features_to_select=10, n_neighbors=100):
        self.n_features_to_select = n_features_to_select
        self.n_neighbors = n_neighbors
        if HAS_SKREBATE:
            self.relieff = ReliefF(n_features_to_select=self.n_features_to_select, n_neighbors=self.n_neighbors)
        else:
            self.relieff = None
            print("Warning: skrebate not installed. ReliefFTransformer will act as identity mapping.")
            
    def fit(self, X, y):
        if self.relieff is not None:
            self.relieff.fit(X, y)
        return self
        
    def transform(self, X):
        if self.relieff is not None:
            return self.relieff.transform(X)
        return X
