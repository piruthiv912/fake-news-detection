import pandas as pd
import ssl
import os

# Bypass SSL since MacOS python often lacks certificates
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    print("Downloading authentic fake/real news dataset from HuggingFace (this may take a minute)...")
    url = 'https://huggingface.co/datasets/GonzaloA/fake_news/resolve/main/train.csv'
    
    # Read the dataset robustly mapping bad CSV quotes smoothly
    df = pd.read_csv(url, on_bad_lines='skip', engine='python')
    
    # The dataset has 'title', 'text', and 'label' (0 for Fake, 1 for True)
    # To keep the training extremely fast but accurate, we'll sample 5000 random rows.
    df = df.sample(n=5000, random_state=42)
    
    os.makedirs('data', exist_ok=True)
    df[['title', 'text', 'label']].to_csv('data/news.csv', index=False)
    print(f"Successfully replaced dataset with {len(df)} real-world news articles!")

if __name__ == '__main__':
    main()
