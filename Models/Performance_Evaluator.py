import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc
import logging

class PerformanceEvaluator:
    #handles visual and statistical evaluation of the model performance
    
    def __init__(self):
        logging.info("Initialized PerformanceEvaluator.")
        
    def plot_confusion_matrix(self,y_true,y_pred,title="Maintenance Prediction Confusion Matrix"):
        #Generate a heatmap of True Positives,False Positives,etc
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Normal', 'Failure'], 
                    yticklabels=['Normal', 'Failure'])
        plt.ylabel('Actual Status')
        plt.xlabel('Predicted Status')
        plt.title(title)
        plt.show()
        
    def plot_precision_recall_curve(self,y_true,y_probs):
        #plots PR Curve
        precision, recall, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = auc(recall, precision)

        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True)
        plt.show()
        
        logging.info(f"PR-AUC Score: {pr_auc:.4f}")