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
    "PM Modi addressed a public rally in Varanasi.",
    "Rahul Gandhi visited Kerala to meet party workers.",
    "Amit Shah inaugurated a new BJP office in Lucknow.",
    "Sonia Gandhi chaired a Congress Working Committee meeting in Delhi.",
    "Mamata Banerjee announced new welfare schemes in Kolkata.",
    "Arvind Kejriwal launched an education initiative in Delhi.",
    "Yogi Adityanath reviewed law and order in Uttar Pradesh.",
    "K Chandrashekar Rao met the Governor at Raj Bhavan in Hyderabad.",
    "Sharad Pawar attended an NCP meeting in Pune.",
    "Nitish Kumar met the Prime Minister to discuss flood relief.",
    "Naveen Patnaik inaugurated a health center in Bhubaneswar.",
    "Pinarayi Vijayan launched a digital literacy program in Kochi.",
    "Uddhav Thackeray addressed Shiv Sena workers in Mumbai.",
    "Devendra Fadnavis met industrialists to discuss investments.",
    "Himanta Biswa Sarma held talks with Assam civil officials.",
    "Bhupesh Baghel inaugurated an agricultural fair in Raipur.",
    "Ashok Gehlot announced a new pension scheme in Jaipur.",
    "Hemant Soren discussed tribal welfare in Ranchi.",
    "Basavaraj Bommai inaugurated a tech park in Bengaluru.",
    "MK Stalin met the Finance Minister in Chennai.",
    "Eknath Shinde chaired a cabinet meeting in Mumbai.",
    "Akhilesh Yadav criticized the government’s economic policy.",
    "Mayawati addressed a BSP rally in Lucknow.",
    "Kamal Nath launched a youth employment program in Bhopal.",
    "Manohar Lal Khattar inaugurated a sports complex in Gurugram.",
    "Bhagwant Mann announced free electricity for farmers in Punjab.",
    "Omar Abdullah called for peace talks in Jammu and Kashmir.",
    "Farooq Abdullah addressed party members in Srinagar.",
    "Mehbooba Mufti met the Home Minister in Delhi.",
    "Jagan Mohan Reddy reviewed irrigation projects in Andhra Pradesh.",
    "Chandrababu Naidu announced digital initiatives in Vijayawada.",
    "KTR from TRS met business leaders in Hyderabad.",
    "Smriti Irani launched a women empowerment campaign in Amethi.",
    "As JJP fades, Abhay Chautala eyes return, plans INLD rally in Jat heartland.",
    "As the Jannayak Janata Party (JJP) shrinks in Haryana, Indian National Lok Dal (INLD) chief Abhay Chautala is trying to reclaim the political space vacated by it.",
    "On September 25, the birth anniversary of the late Chautala family patriarch and former Deputy Prime Minister Devi Lal, Abhay will be holding a rally in Rohtak.",
    "It is the first big event being held by the Chautala family since the death of former Haryana Chief Minister and Devi Lal’s son Om Prakash Chautala (Abhay’s father) in December 2024.",
    "The site of the rally is also significant as Rohtak is the home turf of senior Congress leader and fellow Jat leader Bhupinder Singh Hooda.",
    "Abhay has invited Shiromani Akali Dal chief and ex-Punjab CM Sukhbir Singh Badal, Rajasthan MP Hanuman Beniwal of the Rashtriya Loktantrik Party, and Jammu and Kashmir Deputy Chief Minister Surinder Kumar Choudhary of the National Conference for the event.",
    "This is not a programme of the third front… Many of those leaders have already aligned themselves with either the BJP or the Congress.",
    "This event will bring together leaders who stand outside both camps, Abhay said.",
    "The INLD leader has toured all 90 Assembly constituencies in Haryana to mobilise support for the rally.",
    "He plans to hold meetings with key party leaders at district headquarters, while INLD cadre have been instructed to organise public gatherings in 35 constituencies surrounding Rohtak.",
    "Abhay denied outright the suggestion that the choice of the venue was dictated by the fact that it is Hooda’s turf.",
    "Hooda has no base here.",
    "Everyone in the country knows he is hand in glove with the BJP, he said.",
    "His denial notwithstanding, rallying Jat support is crucial for the INLD to claw back to the position it once held in the state.",
    "If grandfather Devi Lal remains the state’s preeminent Jat leader, Om Prakash also held much clout in his time.",
    "The larger Rohtak belt was a traditional stronghold of Devi Lal’s Lok Dal movement, particularly during the height of his political influence in Haryana.",
    "Hooda broke that streak by defeating Devi Lal successively in three closely contested Lok Sabha elections (1991, 1996, and 1998) from Rohtak.",
    "Since 2005, the Congress’s foremost Jat leader in the state has steadily consolidated his hold over the community in the state.",
    "In the past few years, the INLD has had to contend with the JJP, formed in 2018 by Abhay’s nephew Dushyant Chautala, who left the INLD following a family rift.",
    "In immediate success, the JJP won 10 seats in the 2019 Haryana Assembly polls.",
    "After the BJP fell short of a majority, the JJP offered support to it in return for Dushyant being made the Deputy Chief Minister.",
    "However, the JJP has since seen a decline.",
    "Its vote share nosedived from 14.8% in 2019 to a mere 0.90% in the 2024 Assembly polls, with none of its candidates securing their deposits last year, in a BJP sweep.",
    "The BJP and JJP contested separately.",
    "The INLD, which had won just one seat in 2019, did slightly better in 2024 – winning Dabwali and Rania.",
    "The INLD’s vote share, however, fell from 6.6% in 2019 to 4.14%.",
    "But it was way higher than the JJP’s, which is what is boosting Abhay’s hopes.",
    "Abhay told The Indian Express: All our workers have returned to the INLD.",
    "The JJP is finished.",
    "Even some of their office-bearers have joined us. The JJP is believed to have paid a price for Dushyant staying on with the BJP at the height of the farmers’ agitation in 2020 against three laws passed by the Centre.",
    "Abhay, on the other hand, resigned as an MLA in protest against the laws, earning the goodwill of the agrarian communities.",
    "Asked about Abhay’s rally, both the BJP and Congress downplayed its significance.",
    "Haryana BJP president Mohan Lal Badoli said the public has rejected the INLD.",
    "Congress media in-charge Chandvir Hooda claimed the INLD has no base left in Haryana.",
    "As PM Modi lands in Manipur today, what Kukis, Meteis have demanded.",
    "Prime Minister Narendra Modi on Saturday is set to make his first visit to Manipur since ethnic violence erupted in the state over two years ago.",
    "While his visit has been welcomed by the Meiteis and the Kuki-Zo, their statements have been framed in contrasting ways.",
    "While the Kuki-Zo have welcomed the revised Suspension of Operations pact with Kuki militant groups signed on September 4, the Coordinating Committee on Manipur Integrity (COCOMI), a Meitei civil society organisation, has condemned it.",
    "Kuki-Zo groups have also demanded that their areas be made a Union Territory, while COCOMI has demanded a National Register of Citizens and the detection of illegal immigrants.",
    "Here is how the two stakeholders in the Manipur conflict have reacted to Modi’s visit.",
    "The Zomi Council also welcomed the newly revised SoO agreement between the Union Ministry of Home Affairs and militant outfit United People’s Front as a positive step.",
    "The Centre, the Manipur government and two dozen Kuki militant groups had initially signed the SoO in 2008 to bring an end to hostilities.",
    "But in 2023, the Manipur government unilaterally scrapped the SoO.",
    "However, on September 5, 2025, the Home Ministry signed a revised SoO days before the PM’s visit to the state, at a time when Manipur is under President’s Rule.",
    "The new terms of the SoO include relocation of camps from near Meitei areas and honouring the territorial integrity of Manipur.",
    "Rahul Gandhi criticized the government’s foreign policy.",
    "Mamata Banerjee and Sonia Gandhi discussed opposition unity.",
    "Kejriwal launched an anti-corruption helpline in Delhi.",
    "Akhilesh Yadav met students at a youth convention in Kanpur.",
    "PM Modi interacted with scientists at ISRO headquarters."
]

# 3️⃣ Expected entities (gold standard)
expected_entities = [
    [("PM Modi", "POL_LEADER")],
    [("Rahul Gandhi", "POL_LEADER")],
    [("Amit Shah", "POL_LEADER"), ("BJP", "PARTY")],
    [("Sonia Gandhi", "POL_LEADER"), ("Congress", "PARTY")],
    [("Mamata Banerjee", "POL_LEADER")],
    [("Arvind Kejriwal", "POL_LEADER")],
    [("Yogi Adityanath", "POL_LEADER")],
    [("K Chandrashekar Rao", "POL_LEADER")],
    [("Sharad Pawar", "POL_LEADER"), ("NCP", "PARTY")],
    [("Nitish Kumar", "POL_LEADER")],
    [("Naveen Patnaik", "POL_LEADER")],
    [("Pinarayi Vijayan", "POL_LEADER")],
    [("Uddhav Thackeray", "POL_LEADER"), ("Shiv Sena", "PARTY")],
    [("Devendra Fadnavis", "POL_LEADER")],
    [("Himanta Biswa Sarma", "POL_LEADER")],
    [("Bhupesh Baghel", "POL_LEADER")],
    [("Ashok Gehlot", "POL_LEADER")],
    [("Hemant Soren", "POL_LEADER")],
    [("Basavaraj Bommai", "POL_LEADER")],
    [("M K Stalin", "POL_LEADER")],
    [("Eknath Shinde", "POL_LEADER")],
    [("Akhilesh Yadav", "POL_LEADER")],
    [("Mayawati", "POL_LEADER"), ("BSP", "PARTY")],
    [("Kamal Nath", "POL_LEADER")],
    [("Manohar Lal Khattar", "POL_LEADER")],
    [("Bhagwant Mann", "POL_LEADER")],
    [("Omar Abdullah", "POL_LEADER")],
    [("Farooq Abdullah", "POL_LEADER")],
    [("Mehbooba Mufti", "POL_LEADER")],
    [("Jagan Mohan Reddy", "POL_LEADER")],
    [("Chandrababu Naidu", "POL_LEADER")],
    [("K T Rama Rao", "POL_LEADER"), ("TRS", "PARTY")],
    [("Smriti Irani", "POL_LEADER")],
    [("JJP", "PARTY"), ("Abhay Chautala", "POL_LEADER"), ("INLD", "PARTY")],
    [("Jannayak Janata Party", "PARTY"), ("JJP", "PARTY"), ("Indian National Lok Dal", "PARTY"), ("INLD", "PARTY"), ("Abhay Chautala", "POL_LEADER")],
    [("Devi Lal", "POL_LEADER"), ("Abhay", "POL_LEADER")],
    [("Chautala family", "PARTY"), ("Devi Lal", "POL_LEADER"), ("Om Prakash Chautala", "POL_LEADER"), ("Abhay", "POL_LEADER")],
    [("Congress", "PARTY"), ("Bhupinder Singh Hooda", "POL_LEADER")],
    [("Abhay", "POL_LEADER"), ("Shiromani Akali Dal", "PARTY"), ("Sukhbir Singh Badal", "POL_LEADER"), ("Rashtriya Loktantrik Party", "PARTY"), ("Hanuman Beniwal", "POL_LEADER"), ("National Conference", "PARTY"), ("Surinder Kumar Choudhary", "POL_LEADER")],
    [("BJP", "PARTY"), ("Congress", "PARTY")],
    [("Abhay", "POL_LEADER")],
    [("INLD", "PARTY")],
    [("INLD", "PARTY")],
    [("Abhay", "POL_LEADER"), ("Hooda", "POL_LEADER")],
    [("Hooda", "POL_LEADER")],
    [("BJP", "PARTY")],
    [("INLD", "PARTY")],
    [("Devi Lal", "POL_LEADER"), ("Om Prakash", "POL_LEADER")],
    [("Devi Lal", "POL_LEADER"), ("Lok Dal", "PARTY")],
    [("Hooda", "POL_LEADER"), ("Devi Lal", "POL_LEADER")],
    [("Congress", "PARTY")],
    [("INLD", "PARTY"), ("JJP", "PARTY"), ("Abhay", "POL_LEADER"), ("Dushyant Chautala", "POL_LEADER")],
    [("JJP", "PARTY")],
    [("BJP", "PARTY"), ("JJP", "PARTY"), ("Dushyant", "POL_LEADER")],
    [("JJP", "PARTY")],
    [("BJP", "PARTY")],
    [("BJP", "PARTY"), ("JJP", "PARTY")],
    [("INLD", "PARTY"), ("Aditya Devi Lal", "POL_LEADER"), ("Jagdish Chander", "POL_LEADER"), ("Devi Lal", "POL_LEADER"), ("Abhay", "POL_LEADER")],
    [("INLD", "PARTY")],
    [("JJP", "PARTY"), ("Abhay", "POL_LEADER")],
    [("Abhay", "POL_LEADER"), ("INLD", "PARTY")],
    [("JJP", "PARTY")],
    [("JJP", "PARTY"), ("Dushyant", "POL_LEADER"), ("BJP", "PARTY")],
    [("Abhay", "POL_LEADER")],
    [("Abhay", "POL_LEADER"), ("BJP", "PARTY"), ("Congress", "PARTY")],
    [("BJP", "PARTY"), ("Mohan Lal Badoli", "POL_LEADER"), ("INLD", "PARTY")],
    [("Congress", "PARTY"), ("Chandvir Hooda", "POL_LEADER"), ("INLD", "PARTY")],
    [("PM Modi", "POL_LEADER")],
    [("Narendra Modi", "POL_LEADER")],
    [],
    [("Suspension of Operations", "SCHEME"), ("SoO", "SCHEME"), ("COCOMI", "PARTY")],
    [("COCOMI", "PARTY"), ("National Register of Citizens", "SCHEME"), ("NRC", "SCHEME")],
    [("Modi", "POL_LEADER")],
    [("SoO", "SCHEME")],
    [("SoO", "SCHEME")],
    [("SoO", "SCHEME")],
    [("SoO", "SCHEME"), ("PM", "POL_LEADER")],
    [("SoO", "SCHEME")],
    [("Rahul Gandhi", "POL_LEADER")],
    [("Mamata Banerjee", "POL_LEADER"), ("Sonia Gandhi", "POL_LEADER")],
    [("Arvind Kejriwal", "POL_LEADER")],
    [("Akhilesh Yadav", "POL_LEADER")],
    [("PM Modi", "POL_LEADER"), ("ISRO", "PARTY")]
]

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
    print(f"Text: {text}")
    print("Predicted:", pred)
    print("-" * 60)

    # Convert to sets for simple comparison
    gold_set = set(gold)
    pred_set = set(pred)

    for e in gold_set.union(pred_set):
        y_true.append(1 if e in gold_set else 0)
        y_pred.append(1 if e in pred_set else 0)

# 6️⃣ Compute scores
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

print("\nEvaluation Metrics:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
