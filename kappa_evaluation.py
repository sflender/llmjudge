#!/usr/bin/env python3
"""
Cohen's Kappa Evaluation Script
Measures agreement between LLM judge and human ground truth annotations
"""

import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import json
import os

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types"""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

class KappaEvaluator:
    def __init__(self):
        """Initialize the Kappa evaluator"""
        self.labels = [0, 1, 2, 3]  # Relevance levels
        self.label_names = ['Irrelevant', 'Somewhat Relevant', 'Relevant', 'Highly Relevant']
    
    def load_results(self, filepath):
        """Load results from CSV file"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Results file not found: {filepath}")
        
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_cols = ['relevance', 'llm_relevance']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        return df
    
    def calculate_kappa(self, ground_truth, predictions, weights=None):
        """
        Calculate Cohen's Kappa with optional weighting
        
        Args:
            ground_truth: Array of true labels
            predictions: Array of predicted labels  
            weights: Optional weighting scheme ('linear', 'quadratic', or None)
        
        Returns:
            float: Cohen's Kappa score
        """
        return cohen_kappa_score(ground_truth, predictions, weights=weights)
    
    def detailed_evaluation(self, df):
        """
        Perform comprehensive evaluation of LLM judge performance
        
        Args:
            df: DataFrame with 'relevance' and 'llm_relevance' columns
            
        Returns:
            dict: Comprehensive evaluation metrics
        """
        # Remove rows with missing values
        valid_df = df.dropna(subset=['relevance', 'llm_relevance'])
        
        if len(valid_df) == 0:
            return {"error": "No valid prediction pairs found"}
        
        ground_truth = valid_df['relevance'].astype(int).values
        predictions = valid_df['llm_relevance'].astype(int).values
        
        # Basic metrics
        accuracy = accuracy_score(ground_truth, predictions)
        
        # Different kappa calculations
        kappa_unweighted = self.calculate_kappa(ground_truth, predictions)
        kappa_linear = self.calculate_kappa(ground_truth, predictions, weights='linear')
        kappa_quadratic = self.calculate_kappa(ground_truth, predictions, weights='quadratic')
        
        # Classification report
        class_report = classification_report(
            ground_truth, predictions, 
            labels=self.labels,
            target_names=self.label_names,
            output_dict=True,
            zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(ground_truth, predictions, labels=self.labels)
        
        # Per-class agreement
        per_class_agreement = {}
        for i, label in enumerate(self.labels):
            true_positives = cm[i, i]
            total_actual = np.sum(cm[i, :])
            total_predicted = np.sum(cm[:, i])
            
            precision = true_positives / total_predicted if total_predicted > 0 else 0
            recall = true_positives / total_actual if total_actual > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            per_class_agreement[self.label_names[i]] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': total_actual,
                'predicted_count': total_predicted
            }
        
        # Off-diagonal analysis (types of disagreements)
        disagreement_analysis = self._analyze_disagreements(cm)
        
        # Distribution comparison
        gt_distribution = np.bincount(ground_truth, minlength=4) / len(ground_truth)
        pred_distribution = np.bincount(predictions, minlength=4) / len(predictions)
        
        return {
            'total_samples': len(valid_df),
            'accuracy': accuracy,
            'kappa_unweighted': kappa_unweighted,
            'kappa_linear_weighted': kappa_linear,
            'kappa_quadratic_weighted': kappa_quadratic,
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'per_class_metrics': per_class_agreement,
            'disagreement_analysis': disagreement_analysis,
            'ground_truth_distribution': gt_distribution.tolist(),
            'prediction_distribution': pred_distribution.tolist()
        }
    
    def _analyze_disagreements(self, cm):
        """Analyze types of disagreements between judge and ground truth"""
        total_disagreements = np.sum(cm) - np.trace(cm)
        total_samples = np.sum(cm)
        
        if total_disagreements == 0:
            return {"perfect_agreement": True}
        
        # Analyze over/under estimation
        over_estimation = 0  # LLM rates higher than truth
        under_estimation = 0  # LLM rates lower than truth
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    if j > i:  # LLM predicted higher relevance
                        over_estimation += cm[i, j]
                    else:  # LLM predicted lower relevance
                        under_estimation += cm[i, j]
        
        # Adjacent disagreements (off by 1) vs distant disagreements (off by 2+)
        adjacent_disagreements = 0
        distant_disagreements = 0
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    distance = abs(i - j)
                    if distance == 1:
                        adjacent_disagreements += cm[i, j]
                    else:
                        distant_disagreements += cm[i, j]
        
        return {
            'total_disagreements': total_disagreements,
            'disagreement_rate': total_disagreements / total_samples,
            'over_estimation_count': over_estimation,
            'under_estimation_count': under_estimation,
            'over_estimation_rate': over_estimation / total_disagreements if total_disagreements > 0 else 0,
            'under_estimation_rate': under_estimation / total_disagreements if total_disagreements > 0 else 0,
            'adjacent_disagreements': adjacent_disagreements,
            'distant_disagreements': distant_disagreements,
            'adjacent_disagreement_rate': adjacent_disagreements / total_disagreements if total_disagreements > 0 else 0
        }
    
    def interpret_kappa(self, kappa_score):
        """
        Interpret Cohen's Kappa score according to standard benchmarks
        
        Args:
            kappa_score: The kappa value to interpret
            
        Returns:
            str: Interpretation of the kappa score
        """
        if kappa_score < 0:
            return "Poor (worse than random)"
        elif kappa_score < 0.20:
            return "Slight agreement"
        elif kappa_score < 0.40:
            return "Fair agreement" 
        elif kappa_score < 0.60:
            return "Moderate agreement"
        elif kappa_score < 0.80:
            return "Substantial agreement"
        else:
            return "Almost perfect agreement"
    
    def generate_report(self, df, output_file=None):
        """
        Generate a comprehensive evaluation report
        
        Args:
            df: DataFrame with evaluation results
            output_file: Optional file to save the report
            
        Returns:
            str: Formatted report text
        """
        metrics = self.detailed_evaluation(df)
        
        if 'error' in metrics:
            return f"Error: {metrics['error']}"
        
        # _analyze_disagreements returns {"perfect_agreement": True} when the
        # confusion matrix diagonal is the entire matrix, so guard both paths.
        disagree = metrics['disagreement_analysis']
        if disagree.get('perfect_agreement'):
            disagree_lines = ["  Perfect agreement — no disagreements."]
        else:
            disagree_lines = [
                f"  Total disagreements: {disagree['total_disagreements']} ({disagree['disagreement_rate']:.1%})",
                f"  Over-estimation (LLM rates too high): {disagree['over_estimation_rate']:.1%}",
                f"  Under-estimation (LLM rates too low): {disagree['under_estimation_rate']:.1%}",
                f"  Adjacent disagreements (±1 level): {disagree['adjacent_disagreement_rate']:.1%}",
            ]

        # Generate report text
        report_lines = [
            "=" * 60,
            "LLM JUDGE EVALUATION REPORT",
            "=" * 60,
            f"Total samples evaluated: {metrics['total_samples']}",
            "",
            "AGREEMENT METRICS:",
            f"  Overall Accuracy: {metrics['accuracy']:.3f}",
            f"  Cohen's Kappa (unweighted): {metrics['kappa_unweighted']:.3f} ({self.interpret_kappa(metrics['kappa_unweighted'])})",
            f"  Cohen's Kappa (linear weighted): {metrics['kappa_linear_weighted']:.3f} ({self.interpret_kappa(metrics['kappa_linear_weighted'])})",
            f"  Cohen's Kappa (quadratic weighted): {metrics['kappa_quadratic_weighted']:.3f} ({self.interpret_kappa(metrics['kappa_quadratic_weighted'])})",
            "",
            "DISAGREEMENT ANALYSIS:",
            *disagree_lines,
            "",
            "PER-CLASS PERFORMANCE:",
        ]
        
        for class_name, class_metrics in metrics['per_class_metrics'].items():
            report_lines.extend([
                f"  {class_name}:",
                f"    Precision: {class_metrics['precision']:.3f}",
                f"    Recall: {class_metrics['recall']:.3f}", 
                f"    F1-Score: {class_metrics['f1_score']:.3f}",
                f"    Support: {class_metrics['support']} samples",
                ""
            ])
        
        report_lines.extend([
            "DISTRIBUTION COMPARISON:",
            "  Ground Truth vs Predictions:",
        ])
        
        for i, label_name in enumerate(self.label_names):
            gt_pct = metrics['ground_truth_distribution'][i] * 100
            pred_pct = metrics['prediction_distribution'][i] * 100
            report_lines.append(f"    {label_name}: {gt_pct:.1f}% → {pred_pct:.1f}%")
        
        report_text = "\n".join(report_lines)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {output_file}")
        
        return report_text
    
    def plot_confusion_matrix(self, df, output_file=None, figsize=(8, 6)):
        """
        Plot confusion matrix for the evaluation results
        
        Args:
            df: DataFrame with evaluation results
            output_file: Optional file to save the plot
            figsize: Figure size tuple
        """
        try:
            metrics = self.detailed_evaluation(df)
            cm = np.array(metrics['confusion_matrix'])
            
            plt.figure(figsize=figsize)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=self.label_names, 
                       yticklabels=self.label_names)
            plt.title('Confusion Matrix: LLM Judge vs Ground Truth')
            plt.xlabel('LLM Judge Prediction')
            plt.ylabel('Ground Truth')
            plt.tight_layout()
            
            if output_file:
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                print(f"Confusion matrix plot saved to {output_file}")
            else:
                plt.show()
                
        except Exception as e:
            print(f"Error creating confusion matrix plot: {e}")

def main():
    """Main function for standalone evaluation"""
    evaluator = KappaEvaluator()
    
    # Look for results file
    results_file = "data/llm_judgments.csv"
    if not os.path.exists(results_file):
        print(f"Results file not found: {results_file}")
        print("Please run the LLM judge script first.")
        return
    
    # Load and evaluate
    try:
        df = evaluator.load_results(results_file)
        print(f"Loaded {len(df)} evaluation results")
        
        # Generate comprehensive report
        report = evaluator.generate_report(df, "data/kappa_evaluation_report.txt")
        print(report)
        
        # Save detailed metrics as JSON
        metrics = evaluator.detailed_evaluation(df)
        with open("data/kappa_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, cls=NumpyEncoder)
        print("\nDetailed metrics saved to data/kappa_metrics.json")
        
        # Create confusion matrix plot
        evaluator.plot_confusion_matrix(df, "data/confusion_matrix.png")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")

if __name__ == "__main__":
    main()