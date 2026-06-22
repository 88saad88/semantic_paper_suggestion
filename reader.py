import argparse
import sys
import json
import os
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import KernelDensity

# Paths
HISTORY_FILE = "reading_history.json"

# Initialize model lazily
_model = None
def get_model():
    global _model
    if _model is None:
        print("Loading SentenceTransformer model...")
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model

def fetch_arxiv_metadata(arxiv_id):
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    response = urllib.request.urlopen(url)
    xml_data = response.read()
    root = ET.fromstring(xml_data)
    
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    entry = root.find('atom:entry', ns)
    if entry is None:
        return None
    
    title = entry.find('atom:title', ns)
    if title is None:
        return None
    
    title = title.text.strip().replace('\n', ' ')
    summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
    authors = [author.find('atom:name', ns).text for author in entry.findall('atom:author', ns)]
    published = entry.find('atom:published', ns).text
    link = entry.find("atom:link[@title='pdf']", ns)
    pdf_url = link.attrib['href'] if link is not None else f"https://arxiv.org/pdf/{arxiv_id}"
    
    return {
        "id": arxiv_id,
        "title": title,
        "abstract": summary,
        "authors": authors,
        "published": published,
        "pdf_url": pdf_url,
        "date_read": datetime.now().isoformat()
    }

def fetch_arxiv_recent(query="cat:stat.ML", max_results=50):
    query_str = urllib.parse.quote_plus(query)
    url = f"http://export.arxiv.org/api/query?search_query={query_str}&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    response = urllib.request.urlopen(url)
    xml_data = response.read()
    root = ET.fromstring(xml_data)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    
    papers = []
    for entry in root.findall('atom:entry', ns):
        arxiv_id_elem = entry.find('atom:id', ns)
        if arxiv_id_elem is None:
            continue
            
        arxiv_id = arxiv_id_elem.text.split('/')[-1].split('v')[0]
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
        authors = [author.find('atom:name', ns).text for author in entry.findall('atom:author', ns)]
        papers.append({
            "id": arxiv_id,
            "title": title,
            "abstract": summary,
            "authors": authors
        })
    return papers

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)



def compute_kl_divergence(P_samples, Q_samples):
    # Bandwidth selection could be improved (e.g., Scott's or Silverman's rule)
    bandwidth = 0.5
    kde_P = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(P_samples)
    kde_Q = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(Q_samples)
    
    # We estimate KL(P || Q) = E_P[log P(x) - log Q(x)]
    # Using samples from P
    log_p = kde_P.score_samples(P_samples)
    log_q = kde_Q.score_samples(P_samples)
    
    kl = np.mean(log_p - log_q)
    return max(0, kl)

def recommend():
    history = load_history()
    if not history:
        print("No reading history found. Please add a paper first.")
        return
        
    model = get_model()
    # Embed history
    hist_embeddings = np.array([p['embedding'] for p in history])
    
    print("Fetching recent papers from arXiv for candidates (stat.ML, cs.LG, cs.IT)...")
    candidates = fetch_arxiv_recent(max_results=100)
    
    # Filter candidates that are already in history
    hist_ids = set(p['id'] for p in history)
    candidates = [c for c in candidates if c['id'] not in hist_ids]
    
    if not candidates:
        print("No new candidates found.")
        return
        
    cand_texts = [p['title'] + " " + p['abstract'] for p in candidates]
    print("Embedding candidates...")
    cand_embeddings = model.encode(cand_texts)
    
    print("Computing Information Gain (KL Divergence) for each candidate...")
    results = []
    
    for i, c_emb in enumerate(cand_embeddings):
        # The 'prior' is the current reading history distribution
        # The 'posterior' is the distribution if we add the candidate
        new_embeddings = np.vstack([hist_embeddings, c_emb])
        
        if len(hist_embeddings) < 2:
            # Not enough samples for KDE, use L2 distance to mean as a proxy for exploration
            gain = np.linalg.norm(c_emb - np.mean(hist_embeddings, axis=0))
        else:
            try:
                # Information gain: D_KL(New || Old)
                gain = compute_kl_divergence(new_embeddings, hist_embeddings)
            except Exception as e:
                gain = 0
                
        results.append((gain, candidates[i]))
    
    # Sort by descending gain
    results.sort(key=lambda x: x[0], reverse=True)
    
    print("\n" + "="*60)
    print("TOP 3 RECOMMENDATIONS (MAX INFORMATION GAIN)")
    print("="*60)
    for i in range(min(3, len(results))):
        gain, paper = results[i]
        print(f"\n[{i+1}] {paper['title']}")
        print(f"    Authors: {', '.join(paper['authors'][:4])}")
        print(f"    ArXiv ID: {paper['id']} | KL-Gain: {gain:.4f}")
        print(f"    Abstract: {paper['abstract'][:250]}...")
        print(f"    To add: python reader.py add {paper['id']}")

def add_paper(arxiv_id):
    print(f"Fetching metadata for {arxiv_id}...")
    paper = fetch_arxiv_metadata(arxiv_id)
    if not paper:
        print(f"Could not find paper with ID {arxiv_id}")
        return
    
    history = load_history()
    if any(p['id'] == paper['id'] for p in history):
        print(f"Paper {arxiv_id} is already in your reading history.")
        return
    
    print(f"Computing embedding for '{paper['title'][:50]}...'")
    model = get_model()
    emb = model.encode(paper['title'] + " " + paper['abstract'])
    paper['embedding'] = emb.tolist()
    
    history.append(paper)
    save_history(history)
    print(f"Added to reading history: {paper['title']}")

if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description="KL-based Reading Assistant")
    subparsers = parser.add_subparsers(dest="command")
    
    add_parser = subparsers.add_parser("add", help="Add a paper to history")
    add_parser.add_argument("arxiv_id", help="ArXiv ID(s) of the paper", nargs="+")
    
    rec_parser = subparsers.add_parser("recommend", help="Recommend next papers based on KL divergence")
    
    args = parser.parse_args()
    
    if args.command == "add":
        for arxiv_id in args.arxiv_id:
            add_paper(arxiv_id)
    elif args.command == "recommend":
        recommend()
    else:
        parser.print_help()
