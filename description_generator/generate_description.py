import torch
from transformers import BertTokenizerFast, BertForTokenClassification
from sklearn.metrics import precision_score, recall_score, f1_score
import requests
import wikipedia
import time
import re
from typing import List, Dict

# 1️⃣ Load model and tokenizer
model_path = Path("political-bert")
tokenizer = BertTokenizerFast.from_pretrained(model_path)
model = BertForTokenClassification.from_pretrained(model_path)
model.eval()

# 2️⃣ Test sentences
test_sentences = [
    "PM Modi met INLD leader Abhay Chautala in Haryana.",
    "Rahul Gandhi from Congress will address the rally in Mumbai.",
    "Mamata Banerjee of TMC inaugurated a new project in Kolkata.",
    "KCR of TRS to meet political party members.",
    "Amit Shah from BJP visited Chennai to meet party members.",
    "Vaishnavi, Pragna, Rishmitha, Akhila, Sunitha, Modi are working on project.",
    "Decode Politics: What does stopping of share transfer mean for warring siblings Jagan, Sharmila.",
    "The National Company Law Tribunal (NCLT) Hyderabad Bench’s order on Tuesday allowed YSR Congress Party (YSRCP) chief Y S Jagan Mohan Reddy to cancel the transfer of his and his wife Y S Bharathi’s shareholdings in Saraswati Power and Industries to his sister Y S Sharmila and their mother Y S Vijaya Lakshmi.",
    "How is the order likely to affect the warring siblings and will it have a bearing on the political landscape of the state?",
    "What does the order say?",
    "The NCLT Bench, comprising judicial member Rajiv Bharadwaj and technical member Sanjay Puri, observed that the intended transfer of shareholdings had never happened.",
]

# 3️⃣ Expected entities (gold standard)
expected_entities = [
    [("PMModi", "POL_LEADER"), ("INLD", "PARTY"), ("AbhayChautala", "POL_LEADER")],
    [("RahulGandhi", "POL_LEADER"), ("Congress", "PARTY")],
    [("MamataBanerjee", "POL_LEADER"), ("TMC", "PARTY")],
    [("KCR", "POL_LEADER"), ("TRS", "PARTY")],
    [("AmitShah", "POL_LEADER"), ("BJP", "PARTY")],
    [("Modi", "POL_LEADER")],
    [("Jagan", "POL_LEADER"), ("Sharmila", "POL_LEADER")],
    [
        ("YSRCongressParty", "PARTY"),
        ("YSRCP", "PARTY"),
        ("YSJaganMohanReddy", "POL_LEADER"),
        ("YSBharathi", "POL_LEADER"),
        ("YSSharmila", "POL_LEADER"),
        ("YSVijayaLakshmi", "POL_LEADER"),
    ],
    [],
    [],
    [("NCLT", "PARTY"), ("RajivBharadwaj", "POL_LEADER"), ("SanjayPuri", "POL_LEADER")],
]

class PoliticalEntityDescriber:
    def __init__(self):
        self.cache = {}
        self.request_delay = 0.3
        
    def _get_wikipedia_summary(self, entity: str) -> str:
        """Get entity description from Wikipedia"""
        try:
            wikipedia.set_lang("en")
            try:
                summary = wikipedia.summary(entity, sentences=2, auto_suggest=False)
                return summary
            except wikipedia.DisambiguationError as e:
                try:
                    return wikipedia.summary(e.options[0], sentences=2)
                except:
                    return self._get_wikidata_description(entity)
            except wikipedia.PageError:
                return self._get_wikidata_description(entity)
        except Exception as e:
            return self._get_wikidata_description(entity)
    
    def _get_wikidata_description(self, entity: str) -> str:
        """Get entity description from Wikidata"""
        try:
            search_url = "https://www.wikidata.org/w/api.php"
            params = {
                'action': 'wbsearchentities',
                'format': 'json',
                'language': 'en',
                'search': entity,
                'type': 'item'
            }
            
            response = requests.get(search_url, params=params, timeout=10)
            data = response.json()
            
            if data.get('search'):
                entity_id = data['search'][0]['id']
                detail_params = {
                    'action': 'wbgetentities',
                    'format': 'json',
                    'ids': entity_id,
                    'languages': 'en',
                    'props': 'descriptions|labels'
                }
                
                response = requests.get(search_url, params=detail_params, timeout=10)
                data = response.json()
                
                description = data['entities'][entity_id].get('descriptions', {}).get('en', {}).get('value')
                if description:
                    return description
                
                label = data['entities'][entity_id].get('labels', {}).get('en', {}).get('value')
                if label:
                    return f"{label}"
                    
        except Exception:
            pass
            
        return f"Information about {entity}"
    
    def describe_entity(self, entity: str) -> str:
        """Get description for a single entity"""
        # Clean entity name
        entity = entity.strip()
        if not entity:
            return "No entity provided"
            
        if entity in self.cache:
            return self.cache[entity]
        
        print(f"Fetching description for: {entity}")
        description = self._get_wikipedia_summary(entity)
        self.cache[entity] = description
        time.sleep(self.request_delay)
        return description

# ======================================
# PROCESS PREDICT_ENTITIES OUTPUT
# ======================================
def add_descriptions_to_predictions(predict_entities_output):
    """
    Takes the output of predict_entities() function and adds descriptions
    Input format: [('Entity1', 'LABEL1'), ('Entity2', 'LABEL2'), ...]
    """
    # Initialize describer
    describer = PoliticalEntityDescriber()
    
    # Extract unique entities
    entities = [entity for entity, label in predict_entities_output]
    unique_entities = list(set(entities))
    
    print(f"Found {len(unique_entities)} unique entities")
    
    # Get descriptions for all unique entities
    descriptions = {}
    for entity in unique_entities:
        descriptions[entity] = describer.describe_entity(entity)
    
    # Create enriched results
    enriched_results = []
    for entity, label in predict_entities_output:
        enriched_results.append({
            'entity': entity,
            'label': label,
            'description': descriptions[entity]
        })
    
    return enriched_results

def print_enriched_results(enriched_results, original_sentence=""):
    """Print the enriched results in a nice format"""
    if original_sentence:
        print(f"\nSentence: {original_sentence}")
    print("=" * 70)
    
    for result in enriched_results:
        print(f"{result['entity']} ({result['label']})")
        print(f"{result['description']}")
        print("-" * 50)

# 4️⃣ Prediction function
id2label = model.config.id2label

def predict_entities(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**enc)
    predictions = torch.argmax(outputs.logits, dim=2)[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

    entities = []
    current_entity = ""
    current_label = None

    for token, label_id in zip(tokens, predictions):
        if token in tokenizer.all_special_tokens:
            continue
        label = id2label[label_id]
        if label.startswith("B-"):
            if current_entity:
                entities.append((current_entity, current_label))
            current_entity = token
            current_label = label[2:]
        elif label.startswith("I-") and current_label == label[2:]:
            if token.startswith("##"):
                current_entity += token[2:]  # append continuation without space
            else:
                current_entity += " " + token
        else:
            if current_entity:
                entities.append((current_entity, current_label))
                current_entity = ""
                current_label = None
    if current_entity:
        entities.append((current_entity, current_label))
    return entities

# 5️⃣ Compare and evaluate
y_true, y_pred = [], []

for text, gold in zip(test_sentences, expected_entities):
    pred = predict_entities(text)
    print(f" Text: {text}")
    print(" Predicted:", pred)
    print("-" * 60)
    
    enriched_entities = add_descriptions_to_predictions(pred)
    print_enriched_results(enriched_entities, text)
    # Convert to sets for simple comparison
    gold_set = set(gold)
    pred_set = set(pred)

    for e in gold_set.union(pred_set):
        y_true.append(1 if e in gold_set else 0)
        y_pred.append(1 if e in pred_set else 0)

