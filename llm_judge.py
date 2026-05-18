#!/usr/bin/env python3
"""
LLM Judge Script using ChatGPT to predict query-document relevance.
Evaluates relevance on a 4-point scale: 0=irrelevant, 1=somewhat relevant, 2=relevant, 3=highly relevant
"""

import os
import pandas as pd
import json
from openai import OpenAI
from tqdm import tqdm
import time
import numpy as np

# Reasoning models require different API parameters
REASONING_MODELS = {"o1", "o1-mini", "o1-preview", "o3", "o3-mini", "o4-mini", "o4"}

# GPT-5.x models use max_completion_tokens instead of max_tokens (but still support temperature)
GPT5_PREFIXES = ("gpt-5",)

class LLMJudge:
    def __init__(self, api_key=None, model="gpt-3.5-turbo"):
        """
        Initialize LLM Judge with OpenAI API
        
        Args:
            api_key: OpenAI API key (if None, looks for OPENAI_API_KEY environment variable)
            model: OpenAI model to use for judging (supports reasoning models like o3-mini)
        """
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            # Try to get from environment variable
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                print("Warning: No OpenAI API key found. Please set OPENAI_API_KEY environment variable or pass api_key parameter.")
                print("For demo purposes, will simulate API calls.")
                self.client = None
            else:
                self.client = OpenAI(api_key=api_key)
        
        self.model = model
        self.is_reasoning_model = any(model.startswith(r) for r in REASONING_MODELS)
        self.is_gpt5_model = model.startswith(GPT5_PREFIXES)
        # o1 doesn't support system messages
        self.supports_system_message = not model.startswith("o1")
        print(f"Model: {self.model} | Reasoning model: {self.is_reasoning_model} | GPT-5: {self.is_gpt5_model}")
        self.prompt_template = self._create_prompt_template()
    
    def _create_prompt_template(self):
        """Create the prompt template for relevance judgment (TREC DL 2019 scale)"""
        return """You are an expert TREC assessor evaluating passage relevance for information retrieval.

Judge how relevant the passage is to the query using the TREC Deep Learning 2019 scale:

  0 = Irrelevant        – The passage has nothing to do with the query topic.
  1 = Related           – The passage is about the same general topic but does NOT directly answer the query.
  2 = Highly relevant   – The passage directly answers the query (even if incomplete or somewhat off-topic).
  3 = Perfectly relevant – The passage is a complete, direct answer to the query with no irrelevant content.

Key distinction: score 1 ("Related") means topically connected but NOT a useful answer; score 2+ means it actually addresses the question.

Query: {query}

Passage: {document}

Respond with a single digit (0, 1, 2, or 3) and nothing else."""

    def judge_single_pair(self, query, document, max_retries=3):
        """
        Judge a single query-document pair
        
        Args:
            query: The search query
            document: The document text
            max_retries: Maximum number of API call retries
            
        Returns:
            int: Relevance score (0-3) or None if failed
        """
        if not self.client:
            # Simulate API call for demo
            return self._simulate_judgment(query, document)
        
        prompt = self.prompt_template.format(query=query, document=document)
        
        for attempt in range(max_retries):
            try:
                # Build messages — o1 models don't support system role
                if self.supports_system_message:
                    messages = [
                        {"role": "system", "content": "You are a relevance judgment expert. Always respond with only a single number (0, 1, 2, or 3)."},
                        {"role": "user", "content": prompt}
                    ]
                else:
                    # Fold system instruction into the user turn for o1
                    messages = [{"role": "user", "content": "You are a relevance judgment expert. Always respond with only a single number (0, 1, 2, or 3).\n\n" + prompt}]

                # Build kwargs — reasoning models don't support temperature or max_tokens
                kwargs = dict(model=self.model, messages=messages)
                if self.is_reasoning_model:
                    kwargs["max_completion_tokens"] = 1024  # reasoning tokens are hidden but consume budget
                elif self.is_gpt5_model:
                    kwargs["max_completion_tokens"] = 10   # gpt-5.x uses max_completion_tokens
                    kwargs["temperature"] = 0.1
                else:
                    kwargs["max_tokens"] = 10
                    kwargs["temperature"] = 0.1

                response = self.client.chat.completions.create(**kwargs)
                
                # Extract the relevance score
                response_text = (response.choices[0].message.content or "").strip()

                if not response_text:
                    print(f"Empty response from model (attempt {attempt + 1})")
                    continue
                
                # Try to extract a number from the response
                relevance_score = self._extract_score(response_text)
                
                if relevance_score is not None:
                    return relevance_score
                else:
                    print(f"Could not parse response: {response_text}")
                    
            except Exception as e:
                err_str = str(e)
                # Rate limit: wait longer before retrying
                if "429" in err_str or "rate_limit" in err_str:
                    wait = 20 * (attempt + 1)  # 20s, 40s, 60s
                    print(f"Rate limit hit (attempt {attempt + 1}/{max_retries}), waiting {wait}s...")
                    time.sleep(wait)
                elif attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                
                if attempt == max_retries - 1:
                    print(f"All API attempts failed ({err_str[:80]}), falling back to simulation...")
                    return self._simulate_judgment(query, document)
                
        return self._simulate_judgment(query, document)
    
    def _extract_score(self, response_text):
        """Extract relevance score from response text"""
        import re
        
        # Look for a single digit 0-3
        match = re.search(r'\b([0-3])\b', response_text)
        if match:
            return int(match.group(1))
        
        # Try to find the score in common patterns — order matters: check more specific
        # phrases before the generic "relevant" substring to avoid false matches
        # (e.g. "irrelevant" and "not relevant" both contain "relevant").
        text_lower = response_text.lower()
        if 'highly relevant' in text_lower or 'score: 3' in text_lower:
            return 3
        elif 'not relevant' in text_lower or 'irrelevant' in text_lower or 'score: 0' in text_lower:
            return 0
        elif 'somewhat' in text_lower or 'minimal' in text_lower or 'score: 1' in text_lower:
            return 1
        elif 'relevant' in text_lower or 'score: 2' in text_lower:
            return 2
        
        return None
    
    def _simulate_judgment(self, query, document):
        """Simulate API judgment for demo purposes"""
        # Simple keyword-based simulation for demo
        query_lower = query.lower()
        doc_lower = document.lower()
        
        # Extract key terms from query
        query_terms = set(query_lower.split())
        doc_terms = set(doc_lower.split())
        
        # Calculate simple overlap
        overlap = len(query_terms & doc_terms)
        query_len = len(query_terms)
        
        if query_len == 0:
            return 0
        
        overlap_ratio = overlap / query_len
        
        # Add some keywords-based logic
        high_relevance_indicators = 0
        medium_relevance_indicators = 0
        
        for term in query_terms:
            if term in doc_lower:
                if len(term) > 4:  # Longer terms are more significant
                    high_relevance_indicators += 1
                else:
                    medium_relevance_indicators += 1
        
        # Simulate some randomness but bias toward realistic scores
        noise = np.random.normal(0, 0.1)
        
        # Calculate base score
        if overlap_ratio > 0.7 or high_relevance_indicators >= 2:
            base_score = 3
        elif overlap_ratio > 0.4 or high_relevance_indicators >= 1:
            base_score = 2
        elif overlap_ratio > 0.2 or medium_relevance_indicators >= 2:
            base_score = 1
        else:
            base_score = 0
        
        # Add some realistic variation
        final_score = max(0, min(3, base_score + int(noise * 2)))
        
        return final_score
    
    def judge_dataset(self, df, output_file=None, batch_size=10):
        """
        Judge an entire dataset
        
        Args:
            df: DataFrame with columns 'query', 'document', and optionally 'relevance'
            output_file: Path to save results
            batch_size: Number of items to process before saving (for resumability)
            
        Returns:
            DataFrame with added 'llm_relevance' column
        """
        results_df = df.copy()
        
        # Initialize LLM relevance column if it doesn't exist
        if 'llm_relevance' not in results_df.columns:
            results_df['llm_relevance'] = None
        
        # Track progress
        total_items = len(results_df)
        processed_count = results_df['llm_relevance'].notna().sum()
        
        print(f"Processing {total_items - processed_count} remaining items...")
        
        for idx, row in tqdm(results_df.iterrows(), total=total_items, desc="Judging relevance"):
            # Skip if already processed
            if pd.notna(row['llm_relevance']):
                continue
                
            # Judge this pair
            relevance = self.judge_single_pair(row['query'], row['document'])
            results_df.at[idx, 'llm_relevance'] = relevance
            
            # Save periodically
            if output_file and (idx + 1) % batch_size == 0:
                results_df.to_csv(output_file, index=False)
                print(f"Saved intermediate results to {output_file}")
            
            # Small delay to avoid rate limiting
            time.sleep(0.1)
        
        # Final save
        if output_file:
            results_df.to_csv(output_file, index=False)
            print(f"Final results saved to {output_file}")
        
        return results_df
    
    def evaluate_performance(self, df):
        """
        Evaluate LLM judge performance against ground truth
        
        Args:
            df: DataFrame with 'relevance' (ground truth) and 'llm_relevance' columns
            
        Returns:
            dict: Performance metrics
        """
        if 'relevance' not in df.columns or 'llm_relevance' not in df.columns:
            raise ValueError("DataFrame must have both 'relevance' and 'llm_relevance' columns")
        
        # Remove rows with missing predictions
        valid_df = df.dropna(subset=['relevance', 'llm_relevance'])
        
        if len(valid_df) == 0:
            return {"error": "No valid predictions found"}
        
        ground_truth = valid_df['relevance'].values
        predictions = valid_df['llm_relevance'].values
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report, confusion_matrix
        
        accuracy = accuracy_score(ground_truth, predictions)
        kappa = cohen_kappa_score(ground_truth, predictions)
        
        # Get classification report as dict
        report = classification_report(ground_truth, predictions, output_dict=True, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(ground_truth, predictions, labels=[0, 1, 2, 3])
        
        return {
            'accuracy': accuracy,
            'cohen_kappa': kappa,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'total_predictions': len(valid_df)
        }

def main():
    """Main function to demonstrate the LLM judge"""
    
    # Load the dataset
    if os.path.exists("data/trec_dataset.csv"):
        df = pd.read_csv("data/trec_dataset.csv")
        print(f"Loaded dataset with {len(df)} examples")
    else:
        print("Dataset not found. Please run download_msmarco.py first.")
        return
    
    # Initialize LLM Judge
    judge = LLMJudge()
    
    # Judge the dataset (use a subset for demo)
    sample_size = min(50, len(df))  # Limit to 50 for demo
    df_sample = df.sample(sample_size, random_state=42).reset_index(drop=True)
    
    print(f"\nJudging {len(df_sample)} query-document pairs...")
    results_df = judge.judge_dataset(df_sample, "data/llm_judgments.csv")
    
    # Show sample results
    print("\nSample results:")
    print(results_df[['query', 'relevance', 'llm_relevance']].head(10))
    
    # Evaluate performance if we have ground truth
    if 'relevance' in results_df.columns:
        print("\nEvaluating performance...")
        metrics = judge.evaluate_performance(results_df)
        
        if 'error' not in metrics:
            print(f"Accuracy: {metrics['accuracy']:.3f}")
            print(f"Cohen's Kappa: {metrics['cohen_kappa']:.3f}")
            print(f"Total predictions: {metrics['total_predictions']}")
            
            # Save detailed results
            with open("data/llm_judge_evaluation.json", "w") as f:
                json.dump(metrics, f, indent=2)
            print("Detailed evaluation saved to data/llm_judge_evaluation.json")

if __name__ == "__main__":
    main()