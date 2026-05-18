#!/usr/bin/env python3
"""
Complete LLM Judge Evaluation Pipeline
Runs the entire process: dataset loading → LLM judging → Cohen's Kappa evaluation
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
import argparse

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

# Import our modules
from llm_judge import LLMJudge
from kappa_evaluation import KappaEvaluator

class LLMJudgePipeline:
    def __init__(self, config=None):
        """
        Initialize the pipeline
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or self._default_config()
        self.results_dir = "results"
        self.data_dir = "data"
        
        # Create directories
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize components
        self.llm_judge = LLMJudge(
            model=self.config.get('model', 'gpt-3.5-turbo')
        )
        self.evaluator = KappaEvaluator()
        
        # Setup result files with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"run_{timestamp}"
        self.results_prefix = os.path.join(self.results_dir, self.run_id)
    
    def _default_config(self):
        """Default configuration for the pipeline"""
        return {
            'model': 'gpt-4o-mini',
            'sample_size': 50,  # Number of examples to judge
            'batch_size': 10,   # Batch size for saving intermediate results
            'dataset_file': 'data/dataset.csv',
            'use_existing_judgments': True  # Reuse existing judgments if available
        }
    
    def load_dataset(self):
        """Load the query-document dataset, downloading it first if needed"""
        dataset_file = self.config['dataset_file']

        if not os.path.exists(dataset_file):
            print(f"Dataset not found at {dataset_file}, downloading now...")
            from download_dataset import build_dataset
            build_dataset(per_query=15, output_file=dataset_file)
        df = pd.read_csv(dataset_file)
        print(f"✓ Loaded dataset with {len(df)} query-document pairs")
        
        # Show dataset statistics
        print(f"  - Unique queries: {df['query_id'].nunique()}")
        print(f"  - Relevance distribution: {dict(df['relevance'].value_counts().sort_index())}")
        
        return df
    
    def prepare_sample(self, df):
        """Prepare a sample of the dataset for evaluation"""
        sample_size = min(self.config['sample_size'], len(df))
        
        if sample_size < len(df):
            # Stratified sampling to ensure we have examples from each relevance level.
            # Using explicit pd.concat to stay compatible with pandas 3.x, which no
            # longer passes the groupby key column into the apply callback by default.
            try:
                df_sampled = pd.concat([
                    group.sample(min(len(group), sample_size // 4 + 1), random_state=42)
                    for _, group in df.groupby('relevance')
                ]).reset_index(drop=True)

                # If we still have too many, take random sample
                if len(df_sampled) > sample_size:
                    df_sampled = df_sampled.sample(sample_size, random_state=42).reset_index(drop=True)

            except Exception:
                # Fallback to simple random sampling
                df_sampled = df.sample(sample_size, random_state=42).reset_index(drop=True)
        else:
            df_sampled = df.copy()

        print(f"✓ Prepared sample with {len(df_sampled)} examples")
        if 'relevance' in df_sampled.columns:
            print(f"  - Sample relevance distribution: {dict(df_sampled['relevance'].value_counts().sort_index())}")
        
        return df_sampled
    
    def run_llm_judging(self, df):
        """Run LLM judging on the dataset"""
        print(f"\n🤖 Running LLM Judge (Model: {self.config['model']})...")
        
        # Check if we should reuse existing judgments
        judgments_file = f"{self.results_prefix}_judgments.csv"
        
        if self.config['use_existing_judgments'] and os.path.exists(judgments_file):
            print(f"  - Loading existing judgments from {judgments_file}")
            results_df = pd.read_csv(judgments_file)
            
            # Check if we need to judge additional examples
            missing_judgments = results_df['llm_relevance'].isna().sum()
            if missing_judgments > 0:
                print(f"  - Found {missing_judgments} missing judgments, completing...")
                results_df = self.llm_judge.judge_dataset(
                    results_df, 
                    output_file=judgments_file,
                    batch_size=self.config['batch_size']
                )
        else:
            # Run fresh judging
            print(f"  - Judging {len(df)} query-document pairs...")
            results_df = self.llm_judge.judge_dataset(
                df, 
                output_file=judgments_file,
                batch_size=self.config['batch_size']
            )
        
        # Validate results
        valid_judgments = results_df['llm_relevance'].notna().sum()
        print(f"✓ Completed LLM judging: {valid_judgments}/{len(results_df)} valid judgments")
        
        return results_df
    
    def run_evaluation(self, df):
        """Run Cohen's Kappa evaluation"""
        print(f"\n📊 Running Cohen's Kappa Evaluation...")
        
        # Generate comprehensive evaluation
        metrics = self.evaluator.detailed_evaluation(df)
        
        if 'error' in metrics:
            print(f"❌ Evaluation failed: {metrics['error']}")
            return None
        
        # Save detailed metrics
        metrics_file = f"{self.results_prefix}_metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, cls=NumpyEncoder)
        
        # Generate and save report
        report_file = f"{self.results_prefix}_report.txt"
        report = self.evaluator.generate_report(df, output_file=report_file)
        
        # Create confusion matrix plot
        plot_file = f"{self.results_prefix}_confusion_matrix.png"
        self.evaluator.plot_confusion_matrix(df, output_file=plot_file)
        
        print(f"✓ Evaluation completed:")
        print(f"  - Cohen's Kappa (unweighted): {metrics['kappa_unweighted']:.3f}")
        print(f"  - Cohen's Kappa (quadratic weighted): {metrics['kappa_quadratic_weighted']:.3f}")
        print(f"  - Overall Accuracy: {metrics['accuracy']:.3f}")
        print(f"  - Interpretation: {self.evaluator.interpret_kappa(metrics['kappa_unweighted'])}")
        
        return metrics
    
    def generate_summary(self, df, metrics):
        """Generate a summary of the pipeline run"""
        summary = {
            'run_id': self.run_id,
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'dataset_info': {
                'total_samples': len(df),
                'valid_judgments': df['llm_relevance'].notna().sum(),
                'ground_truth_distribution': df['relevance'].value_counts().sort_index().to_dict(),
                'prediction_distribution': df['llm_relevance'].value_counts().sort_index().to_dict() if df['llm_relevance'].notna().any() else {}
            },
            'key_metrics': {
                'cohen_kappa_unweighted': metrics['kappa_unweighted'],
                'cohen_kappa_quadratic': metrics['kappa_quadratic_weighted'],
                'accuracy': metrics['accuracy'],
                'kappa_interpretation': self.evaluator.interpret_kappa(metrics['kappa_unweighted'])
            } if metrics else {},
            'output_files': {
                'judgments': f"{self.results_prefix}_judgments.csv",
                'metrics': f"{self.results_prefix}_metrics.json",
                'report': f"{self.results_prefix}_report.txt",
                'confusion_matrix': f"{self.results_prefix}_confusion_matrix.png"
            }
        }
        
        # Save summary
        summary_file = f"{self.results_prefix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, cls=NumpyEncoder)
        
        return summary
    
    def run_full_pipeline(self):
        """Run the complete pipeline"""
        print("🚀 Starting LLM Judge Evaluation Pipeline")
        print("=" * 60)
        
        try:
            # Step 1: Load dataset
            df = self.load_dataset()
            if df is None:
                return None
            
            # Step 2: Prepare sample
            df_sample = self.prepare_sample(df)
            
            # Step 3: Run LLM judging
            results_df = self.run_llm_judging(df_sample)
            
            # Step 4: Run evaluation
            metrics = self.run_evaluation(results_df)
            
            # Step 5: Generate summary
            summary = self.generate_summary(results_df, metrics)
            
            # Final results
            print("\n" + "=" * 60)
            print("🎉 Pipeline completed successfully!")
            print(f"Run ID: {self.run_id}")
            
            if metrics:
                print(f"\n📈 Final Results:")
                print(f"  Cohen's Kappa: {metrics['kappa_unweighted']:.3f} ({self.evaluator.interpret_kappa(metrics['kappa_unweighted'])})")
                print(f"  Accuracy: {metrics['accuracy']:.3f}")
                print(f"  Total samples: {metrics['total_samples']}")
            
            print(f"\n📁 Output files saved to: {self.results_dir}/")
            for file_type, filepath in summary['output_files'].items():
                if os.path.exists(filepath):
                    print(f"  - {file_type}: {filepath}")
            
            return summary
            
        except Exception as e:
            print(f"\n❌ Pipeline failed with error: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """Main function with command-line interface"""
    parser = argparse.ArgumentParser(description='Run LLM Judge Evaluation Pipeline')
    parser.add_argument('--model', default='gpt-4o-mini',
                        help='OpenAI model (e.g. gpt-4o-mini, gpt-4o, o3-mini, o4-mini, o1-mini)')
    parser.add_argument('--sample-size', type=int, default=50, help='Number of examples to evaluate')
    parser.add_argument('--dataset', default='data/trec_dataset.csv', help='Path to dataset file')
    parser.add_argument('--batch-size', type=int, default=10, help='Batch size for processing')
    parser.add_argument('--no-reuse', action='store_true', help='Don\'t reuse existing judgments')
    
    args = parser.parse_args()
    
    # Create config from arguments
    config = {
        'model': args.model,
        'sample_size': args.sample_size,
        'dataset_file': args.dataset,
        'batch_size': args.batch_size,
        'use_existing_judgments': not args.no_reuse
    }
    
    # Run pipeline
    pipeline = LLMJudgePipeline(config)
    summary = pipeline.run_full_pipeline()
    
    if summary:
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()