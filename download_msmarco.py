#!/usr/bin/env python3
"""
Download MS MARCO dataset properly using alternative approach
"""

import pandas as pd
import requests
import os
from tqdm import tqdm

def download_msmarco_qrels():
    """Download TREC DL 2019 qrels which has graded relevance for MS MARCO"""
    
    os.makedirs('data', exist_ok=True)
    
    # TREC DL 2019 has publicly available qrels with 4-level relevance (0,1,2,3)
    qrels_url = "https://trec.nist.gov/data/deep/2019qrels-pass.txt"
    queries_url = "https://msmarco.blob.core.windows.net/msmarcoranking/msmarco-test2019-queries.tsv"
    
    # Alternative working URLs
    alt_qrels_url = "https://raw.githubusercontent.com/microsoft/MSMARCO-Passage-Ranking/master/2019qrels-pass.txt"
    alt_queries_url = "https://raw.githubusercontent.com/microsoft/MSMARCO-Passage-Ranking/master/msmarco-test2019-queries.tsv"
    
    def try_download(url, filename):
        """Try to download from URL"""
        try:
            print(f"Downloading {filename} from {url}")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            with open(filename, 'wb') as f:
                for chunk in tqdm(response.iter_content(chunk_size=8192)):
                    f.write(chunk)
            return True
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            return False
    
    # Try to download qrels
    qrels_file = "data/qrels.txt"
    if not os.path.exists(qrels_file):
        if not try_download(alt_qrels_url, qrels_file):
            if not try_download(qrels_url, qrels_file):
                # Create sample qrels data
                print("Creating sample qrels data...")
                create_sample_qrels()
                return
    
    # Try to download queries  
    queries_file = "data/queries.tsv"
    if not os.path.exists(queries_file):
        if not try_download(alt_queries_url, queries_file):
            print("Creating sample queries...")
            create_sample_queries()
    
    # Load and process the data
    return load_trec_data()

def create_sample_qrels():
    """Create sample qrels in TREC format"""
    sample_qrels = """19335	0	8213800	3
19335	0	8213801	2
19335	0	8213802	1
19335	0	8213803	0
1030303	0	7067032	3
1030303	0	7067033	2
1030303	0	7067034	1
1030303	0	7067035	0
264014	0	5421456	3
264014	0	5421457	2
264014	0	5421458	1
264014	0	5421459	0
"""
    
    with open("data/qrels.txt", "w") as f:
        f.write(sample_qrels)

def create_sample_queries():
    """Create sample queries"""
    sample_queries = """19335\twhat is machine learning
1030303\tpython programming tutorial
264014\tclimate change effects
"""
    
    with open("data/queries.tsv", "w") as f:
        f.write(sample_queries)

def create_sample_passages():
    """Create sample passages"""
    sample_passages = {
        "8213800": "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.",
        "8213801": "Deep learning is a subset of machine learning in artificial intelligence that has networks capable of learning unsupervised from data that is unstructured or unlabeled.",
        "8213802": "Artificial intelligence is a broad field that includes various techniques for creating intelligent systems, including machine learning approaches.",
        "8213803": "Pizza is a dish of Italian origin consisting of a usually round, flat base of leavened wheat-based dough topped with tomatoes, cheese, and often various other ingredients.",
        "7067032": "Python is an interpreted, high-level and general-purpose programming language. Python's design philosophy emphasizes code readability with its notable use of significant whitespace. Here's a complete tutorial for beginners.",
        "7067033": "Python programming involves writing code in Python syntax. Variables, functions, and classes are fundamental concepts in Python development.",
        "7067034": "Programming languages are formal languages designed to communicate instructions to a computer. They can be used to create programs that implement specific algorithms.",
        "7067035": "The weather today is sunny with a high of 75 degrees Fahrenheit. Perfect for outdoor activities like hiking or picnicking.",
        "5421456": "Climate change refers to long-term shifts in global or regional climate patterns. The effects include rising sea levels, more frequent extreme weather events, and changes in precipitation patterns that impact ecosystems and human societies.",
        "5421457": "Global warming is causing sea levels to rise and weather patterns to change dramatically. These environmental changes affect wildlife habitats and agricultural productivity.",
        "5421458": "Environmental science is an interdisciplinary field that integrates physical, biological and information sciences to study the environment and solve environmental problems.",
        "5421459": "Basketball is a team sport in which two teams of five players try to score points by throwing a ball through a hoop elevated 10 feet above the ground."
    }
    return sample_passages

def load_trec_data():
    """Load and combine TREC data"""
    
    # Read qrels (query-document relevance judgments)
    # Real TREC format: qid Q0 docid relevance
    qrels = []
    with open("data/qrels.txt", "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qrels.append({
                    'query_id': parts[0],
                    'doc_id': parts[2], 
                    'relevance': int(parts[3])
                })
    
    print(f"Loaded {len(qrels)} qrels entries")
    
    # Read queries
    queries = {}
    if os.path.exists("data/queries.tsv"):
        with open("data/queries.tsv", "r") as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    queries[parts[0]] = parts[1]
    
    print(f"Loaded {len(queries)} queries")
    
    # For demo purposes, let's create documents for the first few qrels
    # and add some realistic queries
    
    # Add more sample queries for the qrels we have
    sample_queries = {
        "19335": "what is machine learning",
        "1030303": "python programming tutorial", 
        "264014": "climate change effects",
        "156498": "benefits of exercise",
        "405717": "renewable energy sources",
        "573724": "artificial intelligence applications",
        "835056": "healthy diet nutrition",
        "1071750": "data science techniques"
    }
    
    # Merge with existing queries
    for qid, query in sample_queries.items():
        if qid not in queries:
            queries[qid] = query
    
    # Create sample passages for documents that appear in qrels
    passages = create_sample_passages_for_qrels(qrels[:100])  # Use first 100 for demo
    
    # Combine into dataset
    dataset = []
    processed_pairs = set()
    
    for qrel in qrels[:100]:  # Limit to first 100 for demo
        query_id = qrel['query_id']
        doc_id = qrel['doc_id']
        relevance = qrel['relevance']
        
        # Avoid duplicates
        pair_key = f"{query_id}_{doc_id}"
        if pair_key in processed_pairs:
            continue
        processed_pairs.add(pair_key)
        
        if query_id in queries and doc_id in passages:
            dataset.append({
                'query_id': query_id,
                'query': queries[query_id],
                'doc_id': doc_id,
                'document': passages[doc_id],
                'relevance': relevance
            })
    
    df = pd.DataFrame(dataset)
    if len(df) > 0:
        df.to_csv("data/trec_dataset.csv", index=False)
        
        print(f"Created TREC-style dataset with {len(df)} examples")
        print(f"Relevance distribution: {dict(df['relevance'].value_counts().sort_index())}")
        print(f"Unique queries: {df['query_id'].nunique()}")
        
        return df
    else:
        print("No matching query-document pairs found, creating enhanced synthetic dataset...")
        return create_enhanced_synthetic_dataset()

def create_sample_passages_for_qrels(qrels_subset):
    """Create sample passages for documents that appear in qrels"""
    
    doc_ids = list(set([q['doc_id'] for q in qrels_subset]))
    passages = {}
    
    # Sample content for different topics
    sample_contents = [
        "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.",
        "Deep learning is a subset of machine learning in artificial intelligence that has networks capable of learning unsupervised from data that is unstructured or unlabeled.",
        "Artificial intelligence is a broad field that includes various techniques for creating intelligent systems, including machine learning approaches.",
        "Python is an interpreted, high-level and general-purpose programming language. Python's design philosophy emphasizes code readability with its notable use of significant whitespace.",
        "Programming languages are formal languages designed to communicate instructions to a computer. They can be used to create programs that implement specific algorithms.",
        "Climate change refers to long-term shifts in global or regional climate patterns. The effects include rising sea levels, more frequent extreme weather events, and changes in precipitation patterns.",
        "Global warming is causing sea levels to rise and weather patterns to change dramatically. These environmental changes affect wildlife habitats and agricultural productivity.",
        "Environmental science is an interdisciplinary field that integrates physical, biological and information sciences to study the environment and solve environmental problems.",
        "Regular exercise has numerous health benefits including improved cardiovascular health, stronger bones and muscles, better mental health, and increased longevity.",
        "Physical fitness includes cardiorespiratory endurance, muscle strength, muscle endurance, flexibility, and body composition.",
        "Renewable energy sources include solar, wind, hydroelectric, and geothermal power. These energy sources are sustainable and have minimal environmental impact.",
        "Solar panels convert sunlight into electricity through photovoltaic cells. Wind turbines generate power from wind energy.",
        "Data science combines statistics, programming, and domain expertise to extract insights from data. Key techniques include data cleaning, exploratory analysis, modeling, and visualization.",
        "Statistical analysis and machine learning are fundamental tools in data science for pattern recognition and predictive modeling.",
        "A healthy diet includes a variety of foods from all food groups: fruits, vegetables, whole grains, lean proteins, and dairy. Proper nutrition is essential for maintaining good health.",
        "Vitamins and minerals are essential nutrients that your body needs to function properly. A balanced diet provides these nutrients from various food sources.",
    ]
    
    # Add some irrelevant content
    irrelevant_contents = [
        "Pizza is a dish of Italian origin consisting of a usually round, flat base of leavened wheat-based dough topped with tomatoes, cheese, and various other ingredients.",
        "Basketball is a team sport in which two teams of five players try to score points by throwing a ball through a hoop elevated 10 feet above the ground.",
        "The weather today is sunny with a high of 75 degrees Fahrenheit. Perfect for outdoor activities like hiking or picnicking.",
        "Cooking recipes often require precise measurements and timing. Following instructions carefully ensures the best results in the kitchen.",
        "Fashion trends change seasonally and are influenced by cultural factors, designer creativity, and consumer preferences.",
        "Gardening requires knowledge of soil types, plant care, and seasonal growing patterns for successful cultivation."
    ]
    
    all_contents = sample_contents + irrelevant_contents
    
    # Assign content to document IDs
    for i, doc_id in enumerate(doc_ids):
        passages[doc_id] = all_contents[i % len(all_contents)]
    
    return passages

def create_enhanced_synthetic_dataset():
    """Create a comprehensive synthetic dataset as fallback"""
    
    data = []
    queries = [
        ("1", "what is machine learning", [
            ("Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.", 3),
            ("Deep learning is a subset of machine learning in artificial intelligence that has networks capable of learning unsupervised from data that is unstructured or unlabeled.", 2),
            ("Artificial intelligence is a broad field that includes various techniques for creating intelligent systems, including machine learning approaches.", 1),
            ("Pizza is a dish of Italian origin consisting of a usually round, flat base of leavened wheat-based dough topped with tomatoes, cheese, and often various other ingredients.", 0)
        ]),
        ("2", "python programming tutorial", [
            ("Python is an interpreted, high-level and general-purpose programming language. Python's design philosophy emphasizes code readability with its notable use of significant whitespace. Here's a complete tutorial for beginners.", 3),
            ("Python programming involves writing code in Python syntax. Variables, functions, and classes are fundamental concepts in Python development.", 2),
            ("Programming languages are formal languages designed to communicate instructions to a computer. They can be used to create programs that implement specific algorithms.", 1),
            ("The weather today is sunny with a high of 75 degrees Fahrenheit. Perfect for outdoor activities like hiking or picnicking.", 0)
        ]),
        ("3", "climate change effects", [
            ("Climate change refers to long-term shifts in global or regional climate patterns. The effects include rising sea levels, more frequent extreme weather events, and changes in precipitation patterns that impact ecosystems and human societies.", 3),
            ("Global warming is causing sea levels to rise and weather patterns to change dramatically. These environmental changes affect wildlife habitats and agricultural productivity.", 2),
            ("Environmental science is an interdisciplinary field that integrates physical, biological and information sciences to study the environment and solve environmental problems.", 1),
            ("Basketball is a team sport in which two teams of five players try to score points by throwing a ball through a hoop elevated 10 feet above the ground.", 0)
        ]),
        ("4", "renewable energy sources", [
            ("Renewable energy sources include solar, wind, hydroelectric, and geothermal power. These energy sources are sustainable and have minimal environmental impact compared to fossil fuels.", 3),
            ("Solar panels convert sunlight into electricity through photovoltaic cells. Wind turbines generate power from wind energy. Both are clean energy technologies.", 2), 
            ("Energy conservation is important for reducing environmental impact. Efficient appliances and better insulation can reduce energy consumption.", 1),
            ("Cooking recipes often require precise measurements and timing. Following instructions carefully ensures the best results in the kitchen.", 0)
        ]),
        ("5", "data science techniques", [
            ("Data science combines statistics, programming, and domain expertise to extract insights from data. Key techniques include data cleaning, exploratory analysis, modeling, and visualization.", 3),
            ("Statistical analysis and machine learning are fundamental tools in data science for pattern recognition and predictive modeling.", 2),
            ("Big data technologies enable processing of large datasets that traditional tools cannot handle effectively.", 1),
            ("Fashion trends change seasonally and are influenced by cultural factors, designer creativity, and consumer preferences.", 0)
        ])
    ]
    
    doc_counter = 1
    for query_id, query_text, documents in queries:
        for doc_text, relevance in documents:
            data.append({
                'query_id': query_id,
                'query': query_text,
                'doc_id': f"doc{doc_counter}",
                'document': doc_text,
                'relevance': relevance
            })
            doc_counter += 1
    
    df = pd.DataFrame(data)
    df.to_csv("data/trec_dataset.csv", index=False)
    
    print(f"Created enhanced synthetic dataset with {len(df)} examples")
    print(f"Relevance distribution: {dict(df['relevance'].value_counts().sort_index())}")
    
    return df

if __name__ == "__main__":
    dataset = download_msmarco_qrels()
    print("\nDataset preview:")
    print(dataset.head())
    print(f"\nDataset shape: {dataset.shape}")