"""
Model training utilities
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


class WineClassifier:
    """
    Wrapper class for wine classification models
    """
    
    def __init__(self, model_type='lr', random_state=42):
        """
        Initialize classifier
        
        Args:
            model_type: Type of model ('lr', 'dt', or 'svm')
            random_state: Random seed
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = self._create_model()
    
    def _create_model(self):
        """Create model based on type"""
        if self.model_type == 'lr':
            return LogisticRegression(max_iter=1000, random_state=self.random_state)
        elif self.model_type == 'dt':
            return DecisionTreeClassifier(random_state=self.random_state)
        elif self.model_type == 'svm':
            return SVC(kernel='rbf', random_state=self.random_state)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Features
        
        Returns:
            np.array: Predictions
        """
        return self.model.predict(X)
    
    def get_model(self):
        """Get the underlying model"""
        return self.model


def train_all_models(X_train, X_test, y_train, X_train_scaled, X_test_scaled, random_state=42):
    """
    Train all three models
    
    Args:
        X_train: Unscaled training features
        X_test: Unscaled test features
        y_train: Training labels
        X_train_scaled: Scaled training features
        X_test_scaled: Scaled test features
        random_state: Random seed
    
    Returns:
        dict: Dictionary of trained models
    """
    models = {}
    
    # Logistic Regression (needs scaling)
    lr = WineClassifier('lr', random_state)
    lr.train(X_train_scaled, y_train)
    models['Logistic Regression'] = {
        'model': lr.get_model(),
        'predictions': lr.predict(X_test_scaled),
        'needs_scaling': True
    }
    
    # Decision Tree (no scaling needed)
    dt = WineClassifier('dt', random_state)
    dt.train(X_train, y_train)
    models['Decision Tree'] = {
        'model': dt.get_model(),
        'predictions': dt.predict(X_test),
        'needs_scaling': False
    }
    
    # SVM (needs scaling)
    svm = WineClassifier('svm', random_state)
    svm.train(X_train_scaled, y_train)
    models['SVM'] = {
        'model': svm.get_model(),
        'predictions': svm.predict(X_test_scaled),
        'needs_scaling': True
    }
    
    return models